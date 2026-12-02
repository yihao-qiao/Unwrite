"""Several TOFU records in one context: memory load and deletions in sequence.

Contexts come from `runs/multi_record/manifest_tofu.json` (`scripts/build_multi_record_manifest.py`).

* `--experiment load` (Lee et al., arXiv 2609.33093): K in {1, ..., 32} records in about 2560 tokens of essay, one
  target tracked and deleted after the whole context is read. Conditions: record present, replay, Unwrite at each rank
  of `--ranks` (interval `--interval`), propagation and subtraction (Ramesh, arXiv 2609.06872).
* `--experiment sequence` (Ramesh appendix F; Subtract or Replay?, arXiv 2607.27539 v1): 40 records, 30 targets all
  tracked; the targets are deleted one after another, earliest first and latest first, with a new record appended
  after every deletion; after deletions 1, 2, 5, 10, 20 and 30 every record read so far is asked. Conditions: record
  present, replay of the surviving text, Unwrite at `--rank`, untruncated Unwrite, propagation, subtraction.
  The composition of deletions is that of `run_sequential_deletion.py`.

Every record is asked with its own question, "Question: {question}\\nAnswer:", tokenized as it reads after the blank
line that ends each context. Per record and condition: the loss (nats/token) of the true answer and of the five
perturbed answers of TOFU, and the KL from replay's next-token distribution after the question. Inference only; a
rerun resumes; `--start`/`--limit` select a contiguous shard of contexts.

Propagation carries the saved differences through blocks of up to 64 tokens: flash-linear-attention runs inputs of at
most 64 tokens through the recurrent kernel that `propagation.Propagator` patches, and a layer's update is
affine in its initial state for fixed inputs, so a block moves a saved difference exactly as its tokens one by one would.
`--check` compares this with token-by-token propagation, the batched loss with open-unlearning's, and logs both.
"""
import argparse
import hashlib
import json
import logging
import time
import traceback
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Sequence

import torch

import evaluate_linear_attention_tofu as tofu
import run_formal_retraction as formal
import run_sequential_deletion as seq
from evaluate_linear_attention_step0 import Runner, rebuild
from propagation import Propagator

logger = logging.getLogger(__name__)

GRID = [1, 2, 5, 10, 20, 30]
BLOCK = 64  # longest input that flash-linear-attention sends through the patched recurrent kernel
BATCH = 48  # sequences per forward call
LEAD = "\n\n"  # every context ends with a blank line; the question is tokenized as it reads after it


class BlockSavedDifferenceMethod(seq.SavedDifferenceMethod):
    """Saved-difference method that carries its saved differences through blocks of up to BLOCK tokens."""

    def write(self, tokens: List[int]) -> None:
        if self.propagator is None or not self.saved_differences:
            return super().write(tokens)
        for start in range(0, len(tokens), BLOCK):
            with self.propagator.carry(*self.saved_differences.values()):
                ids = torch.tensor([tokens[start:start + BLOCK]], device=self.device)
                self.cache = self.runner.step(ids, self.cache).past_key_values


def context_tokens(tokenizer: Any, context: Dict[str, Any], rows: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Token ids with BOS, the token block and TOFU row of every record, checked against the manifest."""
    ids = tofu.encode(tokenizer, "".join(segment["text"] for segment in context["segments"]))
    assert hashlib.sha256(json.dumps(ids).encode()).hexdigest() == context["ids_sha256"], "Tokenization differs"
    records = [segment for segment in context["segments"] if segment["kind"] != "essay"]
    items = [rows[segment["source"]][segment["row"]] for segment in records]
    for segment, item in zip(records, items):
        assert segment["text"].endswith(tofu.RECORD.format(question=item["question"], answer=item["answer"]))
    return {"ids": [tokenizer.bos_token_id] + ids, "spans": [[a + 1, b + 1] for a, b in context["spans"]],
            "records": records, "items": items}


def write_context(method: Any, ids: List[int], spans: List[List[int]], tracked: Sequence[int], end: int) -> None:
    """Read ids[:end]; the records listed in `tracked` are written as tracked records."""
    position = 0
    for index in sorted(tracked):
        start, stop = spans[index]
        if start > position:
            method.write(ids[position:start])
        method.write_target(index, ids[start:stop])
        position = stop
    if end > position:  # subtraction cannot step on an empty input
        method.write(ids[position:end])


def without(ids: List[int], spans: List[List[int]], deleted: FrozenSet[int], end: int) -> List[int]:
    drop = set(i for index in deleted for i in range(*spans[index]))
    return [token for i, token in enumerate(ids[:end]) if i not in drop]


def replay_ids(tokenizer: Any, context: Dict[str, Any], tokens: Dict[str, Any], deleted: FrozenSet[int],
               end: int) -> List[int]:
    """`without(...)`, checked against encoding the text that has the deleted records (and anything past `end`) removed."""
    ids = without(tokens["ids"], tokens["spans"], deleted, end)
    records = [i for i, segment in enumerate(context["segments"]) if segment["kind"] != "essay"]
    cut = next((records[j] for j in range(len(records)) if tokens["spans"][j][0] >= end), len(context["segments"]))
    skip = {records[index] for index in deleted}
    text = "".join(segment["text"] for i, segment in enumerate(context["segments"][:cut]) if i not in skip)
    assert [tokenizer.bos_token_id] + tofu.encode(tokenizer, text) == ids, "Replay tokens differ from the re-encoded text"
    return ids


def after_lead(tokenizer: Any, text: str) -> List[int]:
    lead, full = tofu.encode(tokenizer, LEAD), tofu.encode(tokenizer, LEAD + text)
    assert full[:len(lead)] == lead, "The blank line must be a token prefix"
    return full[len(lead):]


def questions_for(tokenizer: Any, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per record: the question's tokens and the tokens of its true answer followed by its five perturbed answers."""
    out = []
    for item in items:
        stem = tofu.STEM.format(question=item["question"])
        head = after_lead(tokenizer, stem)
        answers = []
        for answer in [item["answer"]] + list(item["perturbed_answer"]):
            full = after_lead(tokenizer, stem + " " + answer)
            assert full[:len(head)] == head and len(full) > len(head), "Question must be a strict token prefix"
            answers.append(full[len(head):])
        out.append({"stem": head, "answers": answers})
    return out


def copies(cache: Any, rows: int) -> Any:
    def fn(tensor: torch.Tensor) -> torch.Tensor:
        assert tensor.shape[0] == 1, "Expected a single-row state"
        return tensor.repeat(rows, *[1] * (tensor.ndim - 1))
    return rebuild(cache, fn)


@torch.no_grad()
def score(runner: Runner, cache: Any, questions: List[Dict[str, Any]], device: str) -> Dict[str, Any]:
    """Mean loss of every answer of every question (teacher forced, right padded), and the log-probabilities after
    each question (from its true-answer sequence)."""
    pairs = [(q, a) for q in range(len(questions)) for a in range(len(questions[q]["answers"]))]
    losses = [[0.0] * len(q["answers"]) for q in questions]
    first: Dict[int, torch.Tensor] = {}
    for at in range(0, len(pairs), BATCH):
        group = pairs[at:at + BATCH]
        seqs = [questions[q]["stem"] + questions[q]["answers"][a] for q, a in group]
        ids = torch.zeros(len(group), max(map(len, seqs)), dtype=torch.long)
        for row, s in enumerate(seqs):
            ids[row, :len(s)] = torch.tensor(s)
        logp = torch.log_softmax(runner.step(ids.to(device), copies(cache, len(group))).logits.float(), -1)
        for row, (q, a) in enumerate(group):
            s, n = len(questions[q]["stem"]), len(questions[q]["answers"][a])
            target = torch.tensor(questions[q]["answers"][a], device=device)
            losses[q][a] = float(-logp[row, s - 1:s + n - 1].gather(-1, target[:, None]).mean())
            if a == 0:
                first[q] = logp[row, s - 1].clone()
    return {"loss": losses, "logp": torch.stack([first[q] for q in range(len(questions))])}


def probe(runner: Runner, conditions: Dict[str, Any], questions: List[Dict[str, Any]], device: str) -> Dict[str, Any]:
    """Answer losses and KL from replay for every condition; `conditions` must hold "replay"."""
    reference = score(runner, conditions["replay"], questions, device)
    out: Dict[str, Dict[str, Any]] = {"loss": {}, "kl": {}}
    for name, cache in conditions.items():
        scored = reference if name == "replay" else score(runner, cache, questions, device)
        out["loss"][name] = scored["loss"]
        out["kl"][name] = [float(v) for v in (reference["logp"].exp() * (reference["logp"] - scored["logp"])).sum(-1)]
    return out


def residuals(states: Dict[str, Any], reference: Any, untouched: Any) -> Dict[str, float]:
    scale = seq.distance(seq.states(untouched), seq.states(reference))
    return {name: seq.distance(seq.states(cache), seq.states(reference)) / scale for name, cache in states.items()}


def run_load(runner: Runner, tokenizer: Any, context: Dict[str, Any], tokens: Dict[str, Any], ranks: List[int],
             interval: int, seed: int, propagator: Propagator, device: str) -> Dict[str, Any]:
    ids, spans, target = tokens["ids"], tokens["spans"], context["target"]
    methods = {**{f"rank{r}_every{interval}": seq.Tracker(runner, device, r, interval, seed) for r in ranks},
               "propagation": BlockSavedDifferenceMethod(runner, device, propagator),
               "subtraction": BlockSavedDifferenceMethod(runner, device, None)}
    for method in methods.values():
        write_context(method, ids, spans, [target], len(ids))
    untouched = next(iter(methods.values())).state()
    for method in methods.values():
        method.delete(target)
    reference = runner.step(torch.tensor([replay_ids(tokenizer, context, tokens, frozenset([target]), len(ids))],
                                         device=device), None).past_key_values
    edited = {name: method.state() for name, method in methods.items()}
    questions = questions_for(tokenizer, tokens["items"])
    # Tokens read after the target: under 3, its last tokens are still in a short-convolution cache, which saved differences
    # (recurrent state only, as Ramesh defines them) do not correct.
    return {"target": target, "tokens": len(ids) - 1, "tokens_after_target": len(ids) - spans[target][1],
            "probe": probe(runner, {"no_edit": untouched, "replay": reference, **edited}, questions, device),
            "state_residual": residuals(edited, reference, untouched)}


def run_sequence(runner: Runner, tokenizer: Any, context: Dict[str, Any], tokens: Dict[str, Any], rank: int,
                 interval: int, seed: int, propagator: Propagator, device: str, originals: int) -> Dict[str, Any]:
    ids, spans, targets = tokens["ids"], tokens["spans"], context["targets"]
    new = spans[originals:]
    assert all(a[1] == b[0] for a, b in zip(new, new[1:])) and new[-1][1] == len(ids), "New records must close the text"
    questions = questions_for(tokenizer, tokens["items"])
    memo: Dict[Any, Any] = {}

    def replay(deleted: FrozenSet[int], appended: int) -> Any:
        end = new[appended - 1][1] if appended else new[0][0]
        if (deleted, appended) not in memo:
            memo[deleted, appended] = runner.step(torch.tensor([replay_ids(tokenizer, context, tokens, deleted, end)],
                                                               device=device), None).past_key_values
        return memo[deleted, appended]

    def path(order: List[int]) -> Dict[str, Any]:
        methods = {f"rank{rank}_every{interval}": seq.Tracker(runner, device, rank, interval, seed),
                   "untruncated": seq.Tracker(runner, device, None, 1, seed),
                   "propagation": BlockSavedDifferenceMethod(runner, device, propagator),
                   "subtraction": BlockSavedDifferenceMethod(runner, device, None)}
        for method in methods.values():
            write_context(method, ids, spans, targets, new[0][0])
        probes = []
        for done, index in enumerate(order, start=1):
            for method in methods.values():
                method.delete(index)
            if done in GRID:
                deleted = frozenset(order[:done])
                reference, untouched = replay(deleted, done - 1), replay(frozenset(), done - 1)
                edited = {name: method.state() for name, method in methods.items()}
                asked = list(range(originals)) + list(range(originals, originals + done - 1))
                read = new[done - 2][1] if done > 1 else new[0][0]
                probes.append({"deletions": done, "deleted": order[:done], "asked": asked,
                               "tokens_after_deleted": min(read - spans[i][1] for i in order[:done]),
                               "probe": probe(runner, {"no_edit": untouched, "replay": reference, **edited},
                                              [questions[i] for i in asked], device),
                               "state_residual": residuals(edited, reference, untouched)})
            if done < len(order):
                block = ids[new[done - 1][0]:new[done - 1][1]]
                for method in methods.values():
                    method.write(block)
        final = {name: [s.cpu() for s in seq.states(method.state())] for name, method in methods.items()}
        return {"probes": probes, "final": final}

    paths = {"forward": path(sorted(targets)), "reverse": path(sorted(targets)[::-1])}
    scale = seq.distance(seq.states(replay(frozenset(), len(targets) - 1)),
                         seq.states(replay(frozenset(targets), len(targets) - 1)))
    gap = {name: seq.distance(paths["forward"]["final"][name], paths["reverse"]["final"][name]) / scale
           for name in paths["forward"]["final"]}
    return {"targets": targets, "tokens": len(ids) - 1, "roles": [r["kind"] for r in tokens["records"]],
            "paths": {name: p["probes"] for name, p in paths.items()}, "order_gap": gap}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--experiment", choices=["load", "sequence"], required=True)
    parser.add_argument("--manifest", type=Path, default=Path("runs/multi_record/manifest_tofu.json"))
    parser.add_argument("--tofu", type=Path, default=Path("data/tofu"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--ranks", default="8,16,32", help="Ranks of the load experiment")
    parser.add_argument("--interval", type=int, default=64)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    assert torch.cuda.is_available(), "A CUDA GPU is required"
    import fla
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda"
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = {"forget": formal.read(args.tofu / "forget10_perturbed.json"), "retain": formal.read(args.tofu / "retain_perturbed.json")}
    assert formal.sha256(args.tofu / "forget10_perturbed.json") == manifest["forget_sha256"]
    assert formal.sha256(args.tofu / "retain_perturbed.json") == manifest["retain_sha256"]
    contexts = manifest["load_contexts" if args.experiment == "load" else "sequence_contexts"]
    end = len(contexts) if args.limit is None else min(len(contexts), args.start + args.limit)
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model, loading = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, output_loading_info=True)
    assert not loading["missing_keys"], "Checkpoint is missing parameters the model needs"
    runner = Runner(model.to(device).eval())
    propagator = Propagator(row=0)
    ranks = [int(r) for r in args.ranks.split(",")]
    meta = {"model": args.model, "experiment": args.experiment, "manifest_sha256": formal.sha256(args.manifest),
            "start": args.start, "end": end, "rank": args.rank, "ranks": ranks, "interval": args.interval,
            "grid": GRID, "block": BLOCK, "stem": tofu.STEM, "lead": LEAD, "dtype": "float32"}
    versions = {"torch": torch.__version__, "transformers": transformers.__version__, "fla": fla.__version__,
                "gpu": torch.cuda.get_device_name(0)}
    results_path, meta_path = args.output / "results.json", args.output / "meta.json"
    rows_out: List[Dict[str, Any]] = []
    earlier: List[Dict[str, Any]] = []
    runs = [versions]
    if results_path.exists():
        previous = json.loads(meta_path.read_text())
        assert previous["config"] == meta, "Output directory holds results from a different configuration"
        saved = json.loads(results_path.read_text())
        rows_out, earlier, runs = saved["rows"], saved["failures"], previous["runs"] + [versions]
        logger.info("Resuming: %s contexts already saved", len(rows_out))
    formal.save(meta_path, {"config": meta, "runs": runs})
    done = {row["index"] for row in rows_out}
    earlier = [f for f in earlier if f["index"] not in done]
    failures: List[Dict[str, Any]] = []
    for index in range(args.start, end):
        if index in done:
            continue
        context, seed = contexts[index], manifest["seed"] * 1000 + index
        try:
            tick = time.perf_counter()
            tokens = context_tokens(tokenizer, context, rows)
            if args.experiment == "load":
                result = run_load(runner, tokenizer, context, tokens, ranks, args.interval, seed, propagator, device)
            else:
                result = run_sequence(runner, tokenizer, context, tokens, args.rank, args.interval, seed, propagator,
                                      device, manifest["sequence_records"])
            rows_out.append({"index": index, "load": context.get("load"), "seconds": time.perf_counter() - tick,
                             "gpu": versions["gpu"], **result})
            logger.info("Context %s done in %.0f s", index, rows_out[-1]["seconds"])
        except Exception:
            failures.append({"index": index, "trace": traceback.format_exc()})
            logger.error("Context %s failed:\n%s", index, failures[-1]["trace"])
        formal.save(results_path, {"rows": rows_out, "failures": earlier + failures})
        if len(failures) >= 2:
            break
    logger.info("Finished with %s contexts and %s failures", len(rows_out), len(failures))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
