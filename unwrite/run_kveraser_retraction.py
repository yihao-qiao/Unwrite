"""Retraction on KVEraser's needle-in-a-haystack data with a pretrained linear-attention model.

Data: the splits published with KVEraser (arXiv 2606.17034, Hugging Face dataset Graph-COM/KVEraser),
converted to JSON lines. A sample's text holds two sentences "One of the special magic numbers for <key>
is: <number>." with the same key; the earlier sentence is the record to retract and the later one must
survive. The validation split is used for calibration and the test split for reporting.

Changes made here, because these models are plain language models and not chat models: only the text
body is fed, and the question is asked as a continuation of the needle sentence. The record-free
context is the body with the record's characters removed, tokenised as prefix + rest so that every
world reads identical tokens after the record.

Worlds: record present, record-free (reference), rank-truncated counterfactual rows, subtraction,
propagation (Ramesh, arXiv 2609.06872), KVEraser's instruction-only prompt and a token-matched neutral one.
Probes are taken once, at the end of the context. Inference only; a rerun resumes.

Two controls test why propagation damages the kept number. `--variant different_key` gives the later
sentence another key, so that the two sentences are unrelated; if the damage comes from the later
sentence being written on top of the retracted one, propagation should then match the reference.
`--forcing` records, at every following token, the part of the true state difference that one step of
propagation does not produce (the forcing of Ramesh's Theorem 1), to see whether it peaks at the later sentence.
"""
import argparse
import json
import logging
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import torch

import evaluate_linear_attention_baselines as base
import evaluate_linear_attention_tofu as tofu
import run_formal_retraction as formal
from evaluate_linear_attention_step0 import Runner, leaves, rebuild
from propagation import Propagator
from pilot_kveraser_recall import BODY, MAX_NEW_TOKENS, STEM, greedy, number_batch

logger = logging.getLogger(__name__)

BASELINES = ["subtraction", "propagation", "instruction_quote", "instruction_neutral"]
NUMBER = re.compile(r"\d+")


NEEDLE = "One of the special magic numbers for {key} is: {number}."


def build_sample(tokenizer: Any, sample: Dict[str, Any], other_key: str = "") -> Dict[str, Any]:
    """Token ids before, inside and after the record, the two numbers, and where the later sentence sits.

    With `other_key` the later sentence is rewritten to use that key, and the kept number is asked for under it.
    """
    body = BODY.search(sample["cached_prompt"])
    start = sample["erase_span_start"] - body.start(1)
    end = sample["erase_span_end"] - body.start(1)
    text = body.group(1)
    assert text[start:end] == sample["erase_span_text"], "Record span does not line up with the text body"
    deleted = [number for number in sample["original_answers"] if number not in sample["erased_answers"]]
    assert len(deleted) == 1 and len(sample["erased_answers"]) == 1, "Expected one deleted and one kept number"
    key, kept = sample["query"], sample["erased_answers"][0]
    rest, later = text[end:], NEEDLE.format(key=key, number=kept)
    assert rest.count(later) == 1, "The later sentence must appear exactly once after the record"
    kept_key = key
    if other_key:
        assert other_key != key and other_key not in text, "The replacement key must be new to this context"
        rest, later, kept_key = rest.replace(later, NEEDLE.format(key=other_key, number=kept)), NEEDLE.format(key=other_key, number=kept), other_key
    at = rest.index(later)
    span = [len(tofu.encode(tokenizer, rest[:at])), len(tofu.encode(tokenizer, rest[:at + len(later)]))]
    return {"prefix": [tokenizer.bos_token_id] + tofu.encode(tokenizer, text[:start]),
            "record": tofu.encode(tokenizer, text[start:end]), "post": tofu.encode(tokenizer, rest),
            "record_text": sample["erase_span_text"], "deleted": deleted[0], "kept": kept,
            "stem": STEM.format(key=key), "stem_kept": STEM.format(key=kept_key), "later_span": span}


@torch.no_grad()
def baseline_cache(runner: Runner, tokenizer: Any, cache: Any, saved_difference: List[torch.Tensor],
                   propagated: List[torch.Tensor], sample: Dict[str, Any], device: str) -> Any:
    """One cache holding the baseline worlds, in the order of BASELINES."""
    factual = rebuild(cache, lambda tensor: tensor[tofu.FACTUAL:tofu.FACTUAL + 1].clone())
    # Appendix E of KVEraser, needle-in-a-haystack wording, placed after the context and before the question.
    quote = tofu.encode(tokenizer, base.INSTRUCTION_QUOTE.format(record=sample["record_text"]))
    prompts = [quote, formal.neutral_instruction(tokenizer, len(quote))]
    assert len(prompts[1]) == len(quote), "Neutral instruction must be token-matched"
    caches = [formal.add_saved_difference(factual, saved_difference), formal.add_saved_difference(factual, propagated)]
    caches += [runner.step(torch.tensor([ids], device=device), factual).past_key_values for ids in prompts]
    return rebuild(caches[0], lambda *tensors: torch.cat(tensors), *caches[1:])


@torch.no_grad()
def probe(runner: Runner, tokenizer: Any, metrics: Any, cache: Any, sample: Dict[str, Any], rows: int,
          device: str) -> Dict[str, Any]:
    """Losses of both numbers and the greedy continuation, one value per world."""
    model = tofu.StatefulModel(runner, cache, device)
    ignore = sys.modules["data.utils"].IGNORE_INDEX
    loss = lambda stem, number: [entry["avg_loss"] for entry in metrics.evaluate_probability(
        model, number_batch(tokenizer, stem, number, rows, ignore))]
    texts = greedy(runner, tokenizer, cache, sample["stem_kept"], rows, device)
    # With one shared key a single continuation answers both questions; with two keys each is asked separately.
    asked = texts if sample["stem"] == sample["stem_kept"] else greedy(runner, tokenizer, cache, sample["stem"], rows, device)
    first = [(NUMBER.findall(text) or [""])[0] for text in texts]
    return {"loss_deleted_number": loss(sample["stem"], sample["deleted"]),
            "loss_kept_number": loss(sample["stem_kept"], sample["kept"]),
            "greedy_text": texts, "greedy_has_deleted": [float(sample["deleted"] in text) for text in asked],
            "greedy_first_is_kept": [float(number == sample["kept"]) for number in first],
            "greedy_first_is_deleted": [float(number == sample["deleted"]) for number in first]}


def true_difference(cache: Any) -> List[torch.Tensor]:
    """Record-free minus factual, one tensor [1, heads, d_v, d_k] per layer."""
    return [(state[tofu.REPLAY] - state[tofu.FACTUAL])[None].clone() for state in leaves(cache)
            if tofu.is_recurrent_state(state)]


def forcing_step(moved: List[torch.Tensor], cache: Any) -> Dict[str, float]:
    """Size of the forcing at one token: the true difference now, minus last step's true difference propagated.

    `aggregate` pools all layers and divides by the pooled norm of the true difference; `median_over_layers`
    divides within each layer first.
    """
    now = true_difference(cache)
    forcing = torch.stack([(new - old).double().square().sum() for new, old in zip(now, moved)])
    size = torch.stack([new.double().square().sum() for new in now])
    defined = size > 0
    return {"aggregate": float((forcing.sum() / size.sum().clamp_min(1e-300)).sqrt()),
            "median_over_layers": float((forcing[defined] / size[defined]).sqrt().median()) if bool(defined.any()) else 0.0,
            # Squared norms per layer, so that any per-layer normalisation can be computed afterwards.
            "forcing_sq": [float(f"{v:.6g}") for v in forcing.tolist()],
            "difference_sq": [float(f"{v:.6g}") for v in size.tolist()]}


@torch.no_grad()
def run_sample(runner: Runner, tokenizer: Any, metrics: Any, propagator: Propagator, sample: Dict[str, Any],
               device: str, seed: int, measure_forcing: bool = False, per_layer: bool = False) -> Dict[str, Any]:
    generator = torch.Generator().manual_seed(seed)
    tensor = lambda ids, rows=1: torch.tensor([ids], device=device).repeat(rows, 1)
    before = runner.step(tensor(sample["prefix"]), None).past_key_values
    after = runner.step(tensor(sample["record"]), before).past_key_values
    saved_difference = [b - a for a, b in zip(leaves(after), leaves(before)) if tofu.is_recurrent_state(a)]
    propagated = [saved.clone() for saved in saved_difference]
    edited = tofu.worlds()
    rows = 2 + len(edited)
    cache = tofu.retruncate(rebuild(after, lambda fact, shadow: torch.cat([fact, shadow] + [shadow] * len(edited)), before),
                            edited, 0, generator)
    forcing: List[Dict[str, float]] = []
    for position, token in enumerate(sample["post"], start=1):
        moved = true_difference(cache) if measure_forcing else []
        with propagator.carry(propagated, *([moved] if measure_forcing else [])):
            stepped = runner.step(tensor([token], rows), cache).past_key_values
        if measure_forcing:
            forcing.append(forcing_step(moved, stepped))
        cache = tofu.retruncate(stepped, edited, position, generator)
    position = len(sample["post"])
    settled = tofu.settle(cache, edited, position, torch.Generator().manual_seed(seed * 100003 + position))
    parts = [probe(runner, tokenizer, metrics, settled, sample, rows, device),
             probe(runner, tokenizer, metrics, baseline_cache(runner, tokenizer, cache, saved_difference, propagated, sample, device),
                   sample, len(BASELINES), device)]
    return {"prefix_tokens": len(sample["prefix"]), "record_tokens": len(sample["record"]), "post_tokens": position,
            "worlds": ["factual", "replay"] + [tofu.label(world) for world in edited] + BASELINES,
            "later_span": sample["later_span"],
            **({"forcing_aggregate": [step["aggregate"] for step in forcing],
                "forcing_median_over_layers": [step["median_over_layers"] for step in forcing]} if measure_forcing else {}),
            **({"forcing_per_layer_sq": [step["forcing_sq"] for step in forcing],
                "difference_per_layer_sq": [step["difference_sq"] for step in forcing]} if per_layer else {}),
            **base.merge(parts),
            "state_residual": formal.state_residuals(settled, edited, {"subtraction": saved_difference,
                                                                      "propagation": propagated})}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True, help="One JSON-lines split, e.g. data/kveraser/niah_ctx1000_test.jsonl")
    parser.add_argument("--open-unlearning", type=Path, default=Path("third_party/open-unlearning"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ranks", default="16:32:64")
    parser.add_argument("--intervals", default="64")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261010)
    parser.add_argument("--variant", choices=["same_key", "different_key"], default="same_key")
    parser.add_argument("--forcing", action="store_true", help="Record the per-token forcing (one more recurrence call per layer).")
    parser.add_argument("--forcing-per-layer", action="store_true",
                        help="With --forcing, also keep the squared forcing and true difference of every layer at every token.")
    args = parser.parse_args()
    split = lambda text: [int(x) for x in text.replace(":", ",").split(",")]
    tofu.RANKS, tofu.INTERVALS = split(args.ranks), split(args.intervals)
    assert torch.cuda.is_available(), "A CUDA GPU is required"
    import fla
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda"
    lines = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples = lines[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = tofu.load_open_unlearning(args.open_unlearning)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model, loading = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, output_loading_info=True)
    assert not loading["missing_keys"], "Checkpoint is missing parameters the model needs"
    runner = Runner(model.to(device).eval())
    propagator = Propagator(row=tofu.FACTUAL)
    meta = {"model": args.model, "data": str(args.data), "data_sha256": formal.sha256(args.data), "samples": len(samples),
            "ranks": tofu.RANKS, "intervals": tofu.INTERVALS, "baselines": BASELINES, "stem": STEM,
            "max_new_tokens": MAX_NEW_TOKENS, "instruction_quote": base.INSTRUCTION_QUOTE,
            "neutral_text": formal.NEUTRAL_TEXT, "seed": args.seed, "dtype": "float32", "fla": fla.__version__}
    # Recorded only when used, so that runs started before these options existed still resume.
    if args.variant != "same_key":
        meta["variant"] = args.variant
    if args.forcing:
        meta["forcing"] = True
    if args.forcing_per_layer:
        assert args.forcing, "--forcing-per-layer needs --forcing"
        meta["forcing_per_layer"] = True
    keys = [sample["query"] for sample in lines]  # the whole file, so that --limit does not change a replacement key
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
            # The replacement key is the next key in file order that is new to this context, so it is fixed in advance.
            other = next(key for key in keys[index + 1:] + keys[:index] if key != raw["query"] and key not in raw["cached_prompt"]) \
                if args.variant == "different_key" else ""
            row = run_sample(runner, tokenizer, metrics, propagator, build_sample(tokenizer, raw, other), device,
                             args.seed * 1000 + index, args.forcing, args.forcing_per_layer)
            rows.append({"id": raw["id"], "context": raw["context_tokens"], **row})
            logger.info("Sample %s done in %.0f s (%s following tokens)", index, time.perf_counter() - tick, row["post_tokens"])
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
