"""Two retractions on KVEraser's needle data: does the kept number survive when two same-key sentences are retracted?

KVEraser's items (arXiv 2606.17034) hold one sentence to erase and one to keep, with the same key. Its data
has no item with two erased spans, so a second sentence to retract is added here: the same needle sentence
with a new seven-digit number, placed at a sentence boundary about halfway between the item's own two
sentences. Everything else is the item as published and is read as in `run_kveraser_retraction.py`.

Both sentences are tracked separately and retracted at the end of the context, one after the other, in both
orders (the pair design of Ramesh, arXiv 2609.06872). After each retraction the state is compared with a
fresh run over the surviving text. Methods and their composition rule are those of
`run_sequential_deletion.py`. Inference only; a rerun resumes.
"""
import argparse
import copy
import json
import logging
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, FrozenSet, List

import torch

import evaluate_linear_attention_tofu as tofu
import run_formal_retraction as formal
import run_sequential_deletion as seq
from evaluate_linear_attention_step0 import Runner
from propagation import Propagator
from pilot_kveraser_recall import BODY, STEM, greedy, number_batch
from run_kveraser_retraction import NEEDLE, NUMBER

logger = logging.getLogger(__name__)


def build_sample(tokenizer: Any, sample: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    """Token pieces of one item with a second sentence to retract inserted between its two needle sentences."""
    text = BODY.search(sample["cached_prompt"]).group(1)
    offset = BODY.search(sample["cached_prompt"]).start(1)
    start, end = sample["erase_span_start"] - offset, sample["erase_span_end"] - offset
    assert text[start:end] == sample["erase_span_text"], "Record span does not line up with the text body"
    first = [number for number in sample["original_answers"] if number not in sample["erased_answers"]]
    assert len(first) == 1 and len(sample["erased_answers"]) == 1, "Expected one deleted and one kept number"
    key, kept, rest = sample["query"], sample["erased_answers"][0], text[end:]
    at = rest.index(NEEDLE.format(key=key, number=kept))
    # Sentence boundaries before the kept sentence; the one nearest the midpoint takes the new sentence.
    cuts = [index + 2 for index in range(at) if rest[index:index + 2] == ". "] or [0]
    cut = min(cuts, key=lambda index: abs(index - at // 2))
    second = first[0]
    while second in text:
        second = str(rng.randrange(1_000_000, 10_000_000))
    encode = lambda piece: tofu.encode(tokenizer, piece)
    return {"prefix": [tokenizer.bos_token_id] + encode(text[:start]),
            "targets": [encode(text[start:end]), encode(NEEDLE.format(key=key, number=second) + " ")],
            "between": [encode(rest[:cut]), encode(rest[cut:])], "numbers": [first[0], second], "kept": kept,
            "stem": STEM.format(key=key)}


@torch.no_grad()
def run_sample(runner: Runner, tokenizer: Any, metrics: Any, methods: Dict[str, Any], sample: Dict[str, Any],
               device: str) -> Dict[str, Any]:
    ignore = sys.modules["data.utils"].IGNORE_INDEX
    memo: Dict[FrozenSet[int], Any] = {}

    def replay(deleted: FrozenSet[int]) -> Any:
        if deleted not in memo:
            tokens = list(sample["prefix"])
            for index, target in enumerate(sample["targets"]):
                tokens += ([] if index in deleted else target) + sample["between"][index]
            memo[deleted] = runner.step(torch.tensor([tokens], device=device), None).past_key_values
        return memo[deleted]

    def probe(cache: Any) -> Dict[str, Any]:
        model = tofu.StatefulModel(runner, cache, device)
        loss = lambda number: metrics.evaluate_probability(model, number_batch(tokenizer, sample["stem"], number, 1, ignore))[0]["avg_loss"]
        text = greedy(runner, tokenizer, cache, sample["stem"], 1, device)[0]
        return {"loss_kept": loss(sample["kept"]), "loss_retracted": [loss(number) for number in sample["numbers"]],
                "first_number": (NUMBER.findall(text) or [""])[0], "text": text}

    for method in methods.values():
        method.write(sample["prefix"])
        for index, target in enumerate(sample["targets"]):
            method.write_target(index, target)
            method.write(sample["between"][index])
    untouched = replay(frozenset())
    paths = {}
    for name, order in (("first_then_inserted", [0, 1]), ("inserted_then_first", [1, 0])):
        # Retraction never changes a cache in place, so a shallow copy with its own lists is a separate path.
        branch = {key: copy.copy(method) for key, method in methods.items()}
        for method in branch.values():
            if hasattr(method, "tracked"):
                method.tracked = list(method.tracked)
            else:
                method.saved_differences = dict(method.saved_differences)
        stages = []
        for done, index in enumerate(order, start=1):
            reference = replay(frozenset(order[:done]))
            scale = seq.distance(seq.states(untouched), seq.states(reference))
            entry = {"retracted": sorted(order[:done]), "reference": probe(reference), "methods": {}}
            for key, method in branch.items():
                method.delete(index)
                entry["methods"][key] = {**probe(method.state()),
                                         "state_residual": seq.distance(seq.states(method.state()), seq.states(reference)) / scale}
            stages.append(entry)
        paths[name] = stages
    return {"numbers": sample["numbers"], "kept": sample["kept"], "no_edit": probe(untouched), "paths": paths,
            "tokens": len(sample["prefix"]) + sum(map(len, sample["targets"] + sample["between"]))}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--open-unlearning", type=Path, default=Path("third_party/open-unlearning"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--interval", type=int, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261011)
    args = parser.parse_args()
    assert torch.cuda.is_available(), "A CUDA GPU is required"
    import fla
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda"
    samples = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()][:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = tofu.load_open_unlearning(args.open_unlearning)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model, loading = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, output_loading_info=True)
    assert not loading["missing_keys"], "Checkpoint is missing parameters the model needs"
    runner = Runner(model.to(device).eval())
    propagator = Propagator(row=0)
    ours = f"rank{args.rank}_every{args.interval}"
    meta = {"model": args.model, "data": str(args.data), "data_sha256": formal.sha256(args.data), "samples": len(samples),
            "rank": args.rank, "interval": args.interval, "methods": [ours, "untruncated", "propagation", "subtraction"],
            "stem": STEM, "seed": args.seed, "dtype": "float32", "fla": fla.__version__}
    results_path, meta_path = args.output / "results.json", args.output / "meta.json"
    rows: List[Dict[str, Any]] = []
    earlier: List[str] = []
    if results_path.exists():
        assert json.loads(meta_path.read_text()) == meta, "Output directory holds results from a different configuration"
        saved = json.loads(results_path.read_text())
        rows, earlier = saved["rows"], saved["failures"]
        logger.info("Resuming: %s samples already saved", len(rows))
    formal.save(meta_path, meta)
    done = {row["id"] for row in rows}
    failures: List[str] = []
    for index, raw in enumerate(samples):
        if raw["id"] in done:
            continue
        try:
            tick = time.perf_counter()
            seed = args.seed * 1000 + index
            methods = {ours: seq.Tracker(runner, device, args.rank, args.interval, seed),
                       "untruncated": seq.Tracker(runner, device, None, 1, seed),
                       "propagation": seq.SavedDifferenceMethod(runner, device, propagator),
                       "subtraction": seq.SavedDifferenceMethod(runner, device, None)}
            row = run_sample(runner, tokenizer, metrics, methods, build_sample(tokenizer, raw, random.Random(seed)), device)
            rows.append({"id": raw["id"], "context": raw["context_tokens"], **row})
            logger.info("Sample %s done in %.0f s (%s tokens)", index, time.perf_counter() - tick, row["tokens"])
        except Exception:
            failures.append(traceback.format_exc())
            logger.error("Sample %s failed:\n%s", index, failures[-1])
        formal.save(results_path, {"rows": rows, "failures": earlier + failures})
        if len(failures) >= 2:
            break
    logger.info("Finished with %s rows and %s failures", len(rows), len(failures))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
