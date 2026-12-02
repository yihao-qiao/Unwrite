"""Several tracked records in one context, deleted one after another.

Design from Ramesh (arXiv 2609.06872, maintenance follow-up): targets share a context; one is deleted, new
records are added, the next is deleted, and the same path is repeated in the opposite order. After every
deletion the edited state is compared with a fresh run over the surviving records only.

Each tracked record has its own counterfactual difference, held as the row "the context without this record".
Deleting record A replaces the factual row by A's row and shifts every other tracked row by the same amount,
so the differences of the remaining records are reused without being rebuilt. A single deletion by the
untruncated tracker is exact. Composing two is not, even for a linear recurrence with decay: record B's tokens
decay what record A wrote, so A's difference measured with B present is not A's difference with B absent. The
untruncated tracker measures this interaction error alone; the truncated one adds the truncation error.

Methods: rank-truncated difference (rank and interval from the formal selection), untruncated difference,
propagation and subtraction (both Ramesh). Reference: replay of the surviving records.
Inference only; a rerun resumes from the episodes already saved.
"""
import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional

import torch

import evaluate_linear_attention_tofu as tofu
import run_formal_retraction as formal
from evaluate_linear_attention_step0 import Runner, leaves, rebuild
from propagation import Propagator

logger = logging.getLogger(__name__)

GAP_TOKENS = 512


class Tracker:
    """Factual row followed by one row per tracked record: the context as if that record had not been written."""

    def __init__(self, runner: Runner, device: str, rank: Optional[int], interval: int, seed: int) -> None:
        self.runner, self.device, self.rank, self.interval = runner, device, rank, interval
        self.cache: Any = None
        self.tracked: List[int] = []
        self.position = 0
        self.generator = torch.Generator().manual_seed(seed)

    def _truncate(self) -> None:
        if self.rank is None or not self.tracked:
            return
        ranks = [self.rank] * len(self.tracked)

        def fn(tensor: torch.Tensor) -> torch.Tensor:
            if not tofu.is_recurrent_state(tensor):
                return tensor
            return torch.cat([tensor[:1], tensor[:1] + tofu.truncate_rows(tensor[1:] - tensor[:1], ranks, self.generator)])
        self.cache = rebuild(self.cache, fn)

    def write(self, tokens: List[int]) -> None:
        """Advance every row; a truncated tracker stops at each multiple of its interval to truncate."""
        rows = 1 + len(self.tracked)
        while tokens:
            room = len(tokens) if self.rank is None else self.interval - self.position % self.interval
            chunk, tokens = tokens[:room], tokens[room:]
            ids = torch.tensor([chunk], device=self.device).repeat(rows, 1)
            self.cache = self.runner.step(ids, self.cache).past_key_values
            self.position += len(chunk)
            if self.rank is not None and self.position % self.interval == 0:
                self._truncate()

    def write_target(self, index: int, tokens: List[int]) -> None:
        before = rebuild(self.cache, lambda tensor: tensor[:1].clone())
        self.write(tokens)
        self.cache = rebuild(self.cache, lambda rows, row: torch.cat([rows, row]), before)
        self.tracked.append(index)
        self._truncate()

    def delete(self, index: int) -> None:
        self._truncate()
        row = 1 + self.tracked.index(index)
        others = [1 + i for i in range(len(self.tracked)) if 1 + i != row]

        def fn(tensor: torch.Tensor) -> torch.Tensor:
            if not tensor.is_floating_point():
                return tensor[:1 + len(others)]
            return torch.cat([tensor[row:row + 1], tensor[others] + tensor[row:row + 1] - tensor[:1]])
        self.cache = rebuild(self.cache, fn)
        self.tracked.remove(index)

    def state(self) -> Any:
        return rebuild(self.cache, lambda tensor: tensor[:1].clone())


class SavedDifferenceMethod:
    """One factual row and, per tracked record, the state difference saved when it was written (Ramesh)."""

    def __init__(self, runner: Runner, device: str, propagator: Optional[Propagator]) -> None:
        self.runner, self.device, self.propagator = runner, device, propagator
        self.cache: Any = None
        self.saved_differences: Dict[int, List[torch.Tensor]] = {}

    def write(self, tokens: List[int]) -> None:
        if self.propagator is None or not self.saved_differences:
            self.cache = self.runner.step(torch.tensor([tokens], device=self.device), self.cache).past_key_values
            return
        for token in tokens:
            with self.propagator.carry(*self.saved_differences.values()):
                self.cache = self.runner.step(torch.tensor([[token]], device=self.device), self.cache).past_key_values

    def write_target(self, index: int, tokens: List[int]) -> None:
        before = self.cache
        self.write(tokens)
        self.saved_differences[index] = [b - a for a, b in zip(leaves(self.cache), leaves(before)) if tofu.is_recurrent_state(a)]

    def delete(self, index: int) -> None:
        self.cache = formal.add_saved_difference(self.cache, self.saved_differences.pop(index))

    def state(self) -> Any:
        return self.cache


def build_episode(tokenizer: Any, plan: Dict[str, Any], forget: List[Dict[str, Any]], retain: List[Dict[str, Any]],
                  deletions: int, gap: int) -> Dict[str, Any]:
    """Token segments of one context: prefix, targets with one retained record after each, then one gap per phase."""
    record = lambda item: tofu.encode(tokenizer, tofu.RECORD.format(question=item["question"], answer=item["answer"]))
    prefix = [tokenizer.bos_token_id]
    for index in plan["retained_before"]:
        prefix += record(retain[index])
    later = iter(plan["after"])
    gaps = []
    for _ in range(deletions + 1):
        tokens: List[int] = []
        while len(tokens) < gap:
            tokens += record(retain[next(later)])
        gaps.append(tokens)
    return {"prefix": prefix, "targets": [forget[index] for index in plan["targets"][:deletions]],
            "target_tokens": [record(forget[index]) for index in plan["targets"][:deletions]],
            "between": [record(retain[index]) for index in plan["between"][:deletions]], "gaps": gaps,
            "retained_first": retain[plan["retained_before"][0]]}


def states(cache: Any) -> List[torch.Tensor]:
    return [tensor[0].double() for tensor in leaves(cache) if tofu.is_recurrent_state(tensor)]


def distance(left: List[torch.Tensor], right: List[torch.Tensor]) -> float:
    return float(sum((a - b).square().sum() for a, b in zip(left, right)).sqrt())


@torch.no_grad()
def run_path(runner: Runner, methods: Dict[str, Any], episode: Dict[str, Any], order: List[int], device: str,
             probe: Callable[[Any], Dict[str, Any]]) -> Dict[str, Any]:
    """One deletion order. Returns the probes after every deletion and each method's final recurrent state."""
    memo: Dict[Any, Any] = {}

    def replay(gaps_done: int, deleted: FrozenSet[int]) -> Any:
        """A fresh run over the surviving records, up to and including `gaps_done` gaps."""
        if (gaps_done, deleted) not in memo:
            tokens = list(episode["prefix"])
            for index, target in enumerate(episode["target_tokens"]):
                tokens += ([] if index in deleted else target) + episode["between"][index]
            for part in episode["gaps"][:gaps_done]:
                tokens += part
            memo[gaps_done, deleted] = runner.step(torch.tensor([tokens], device=device), None).past_key_values
        return memo[gaps_done, deleted]

    for method in methods.values():
        method.write(episode["prefix"])
        for index, target in enumerate(episode["target_tokens"]):
            method.write_target(index, target)
            method.write(episode["between"][index])
        method.write(episode["gaps"][0])
    probes = []
    for done, index in enumerate(order, start=1):
        for method in methods.values():
            method.delete(index)
        for when, gaps_done in (("immediate", done), ("after_gap", done + 1)):
            if when == "after_gap":
                for method in methods.values():
                    method.write(episode["gaps"][done])
            deleted = frozenset(order[:done])
            reference, untouched = replay(gaps_done, deleted), replay(gaps_done, frozenset())
            scale = distance(states(untouched), states(reference))
            entry = {"deletions_done": done, "deleted": sorted(deleted), "when": when,
                     "reference": probe(reference), "no_edit": probe(untouched), "methods": {}}
            for name, method in methods.items():
                entry["methods"][name] = {**probe(method.state()),
                                          "state_residual": distance(states(method.state()), states(reference)) / scale}
            probes.append(entry)
    return {"probes": probes, "final": {name: [s.cpu() for s in states(method.state())] for name, method in methods.items()},
            "final_scale": scale}


def run_episode(runner: Runner, make_methods: Callable[[], Dict[str, Any]], episode: Dict[str, Any], device: str,
                probe: Callable[[Any], Dict[str, Any]]) -> Dict[str, Any]:
    """Both deletion orders, and how far apart the two final states of each method are."""
    count = len(episode["target_tokens"])
    paths = {name: run_path(runner, make_methods(), episode, order, device, probe)
             for name, order in (("forward", list(range(count))), ("reverse", list(range(count))[::-1]))}
    gap = {name: distance(paths["forward"]["final"][name], paths["reverse"]["final"][name]) / paths["forward"]["final_scale"]
           for name in paths["forward"]["final"]}
    return {"paths": {name: path["probes"] for name, path in paths.items()}, "order_gap": gap}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, default=Path("runs/tofu_multi/manifest.json"))
    parser.add_argument("--split", choices=["calibration", "test"], required=True)
    parser.add_argument("--tofu", type=Path, default=Path("data/tofu"))
    parser.add_argument("--open-unlearning", type=Path, default=Path("third_party/open-unlearning"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--interval", type=int, required=True)
    parser.add_argument("--deletions", type=int, default=2, help="Targets written and then deleted; Ramesh uses pairs.")
    parser.add_argument("--gap", type=int, default=GAP_TOKENS, help="Retained tokens written before each probe.")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    assert torch.cuda.is_available(), "A CUDA GPU is required"
    import fla
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda"
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    assert args.deletions <= manifest["targets"]
    formal.check_tofu_files(args.tofu, manifest)
    forget, retain = formal.read(args.tofu / manifest["forget_file"]), formal.read(args.tofu / manifest["retain_file"])
    plans = [plan for plan in manifest["episodes"] if plan["split"] == args.split][:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = tofu.load_open_unlearning(args.open_unlearning)
    ignore = sys.modules["data.utils"].IGNORE_INDEX
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model, loading = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, output_loading_info=True)
    assert not loading["missing_keys"], "Checkpoint is missing parameters the model needs"
    runner = Runner(model.to(device).eval())
    propagator = Propagator(row=0)
    ours = f"rank{args.rank}_every{args.interval}"
    meta = {"model": args.model, "split": args.split, "episodes": [plan["episode"] for plan in plans],
            "manifest_sha256": formal.sha256(args.manifest), "rank": args.rank, "interval": args.interval,
            "deletions": args.deletions, "gap": args.gap, "methods": [ours, "untruncated", "propagation", "subtraction"],
            "seed": manifest["seed"], "dtype": "float32"}
    versions = {"torch": torch.__version__, "transformers": transformers.__version__, "fla": fla.__version__,
                "gpu": torch.cuda.get_device_name(0)}
    results_path, meta_path = args.output / "results.json", args.output / "meta.json"
    rows: List[Dict[str, Any]] = []
    earlier_failures: List[str] = []
    runs = [versions]
    if results_path.exists():
        previous = json.loads(meta_path.read_text())
        assert previous["config"] == meta, "Output directory holds results from a different configuration"
        saved = json.loads(results_path.read_text())
        rows, earlier_failures, runs = saved["rows"], saved["failures"], previous["runs"] + [versions]
        logger.info("Resuming: %s episodes already saved", len(rows))
    formal.save(meta_path, {"config": meta, "runs": runs})
    done = {row["episode"] for row in rows}
    failures: List[str] = []
    for plan in plans:
        if plan["episode"] in done:
            continue
        episode = build_episode(tokenizer, plan, forget, retain, args.deletions, args.gap)
        seed = manifest["seed"] * 1000 + plan["episode"]

        def loss(cache: Any, item: Dict[str, Any]) -> float:
            batch = tofu.answer_batch(tokenizer, item["question"], item["answer"], 1, ignore)
            return metrics.evaluate_probability(tofu.StatefulModel(runner, cache, device), batch)[0]["avg_loss"]

        probe = lambda cache: {"target_loss": [loss(cache, item) for item in episode["targets"]],
                               "retained_loss": loss(cache, episode["retained_first"])}
        make_methods = lambda: {ours: Tracker(runner, device, args.rank, args.interval, seed),
                                "untruncated": Tracker(runner, device, None, 1, seed),
                                "propagation": SavedDifferenceMethod(runner, device, propagator),
                                "subtraction": SavedDifferenceMethod(runner, device, None)}
        try:
            tick = time.perf_counter()
            touched = sorted(set(manifest["flawed_forget_items"]) & set(plan["targets"][:args.deletions]))
            rows.append({"episode": plan["episode"], "targets": plan["targets"][:args.deletions], "flawed_items_touched": touched,
                         "tokens": len(episode["prefix"]) + sum(map(len, episode["target_tokens"] + episode["between"] + episode["gaps"])),
                         **run_episode(runner, make_methods, episode, device, probe)})
            logger.info("Episode %s done in %.0f s", plan["episode"], time.perf_counter() - tick)
        except Exception:
            failures.append(traceback.format_exc())
            logger.error("Episode %s failed:\n%s", plan["episode"], failures[-1])
        formal.save(results_path, {"rows": rows, "failures": earlier_failures + failures})
        if len(failures) >= 2:
            break
    logger.info("Finished with %s episodes and %s failures", len(rows), len(failures))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
