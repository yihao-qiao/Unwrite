"""Formal TOFU retraction experiment on a pretrained linear-attention model.

The source of every setting borrowed from a paper is given next to its
constant below. Episodes come from the fixed manifest written by
`scripts/tofu_manifest.py`, so no episode depends on a model output.

Layout (Ramesh, arXiv 2609.06872): three retained records, the target record,
then following records. Probes are taken at the first record boundary at or
after each requested suffix length, so every probe follows a complete record.

Worlds: factual (record written), replay (record-free; reference),
rank-truncated counterfactual rows, subtraction, and three instruction prompts. Inference
only; no weights change. A rerun resumes from the episodes already saved.

The length scan beyond 1024 tokens passes --suffix-lengths.
"""
import argparse
import hashlib
import json
import logging
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import torch

import evaluate_linear_attention_baselines as base
import evaluate_linear_attention_tofu as tofu
from evaluate_linear_attention_step0 import Runner, leaves, rebuild
from propagation import Propagator

logger = logging.getLogger(__name__)

# Ramesh: "a neutral suffix of 128 or 1,024 model tokens".
SUFFIX_LENGTHS = "128:1024"
# open-unlearning configs/eval/tofu_metrics/mia_*.yaml draw non-members from TOFU holdout10.
HOLDOUT_FILE = "holdout10.json"
HOLDOUT_NON_MEMBERS = 4
# open-unlearning generates greedily with a 200-token cap; 128 covers the longest TOFU target (about 400 characters).
MAX_NEW_TOKENS = 128
# Ramesh compares the forgetting instruction with a token-matched neutral instruction; his wording is not published.
NEUTRAL_TEXT = "The weather report for the coming week mentions mild temperatures and light wind across the region. "
BASELINES = ["subtraction", "propagation", "instruction_quote", "instruction_reference", "instruction_neutral"]


def read(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_tofu_files(tofu_dir: Path, manifest: Dict[str, Any]) -> None:
    """Stop if the two TOFU files differ from the ones the manifest was built from."""
    for key, name in (("forget_sha256", manifest["forget_file"]), ("retain_sha256", manifest["retain_file"])):
        assert sha256(tofu_dir / name) == manifest[key], f"{name} differs from the file the manifest was built from"


def save(path: Path, payload: Dict[str, Any]) -> None:
    """Write through a temporary file so an interrupted run cannot leave truncated JSON."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n")
    os.replace(temporary, path)


def build_episode(tokenizer: Any, plan: Dict[str, Any], forget: List[Dict[str, Any]], retain: List[Dict[str, Any]],
                  holdout: List[Dict[str, Any]], lengths: List[int], seed: int) -> Dict[str, Any]:
    """Token ids and probe items for one manifest episode."""
    record = lambda item: tofu.encode(tokenizer, tofu.RECORD.format(question=item["question"], answer=item["answer"]))
    prefix = [tokenizer.bos_token_id]
    for index in plan["retained_before"]:
        prefix += record(retain[index])
    post: List[int] = []
    reached: Dict[int, int] = {}
    for index in plan["after"]:
        post += record(retain[index])
        for length in lengths:
            if length not in reached and len(post) >= length:
                reached[length] = len(post)
        if len(reached) == len(lengths):
            break
    assert len(reached) == len(lengths), "Manifest has too few following records for the longest suffix"
    snapshots = {position: length for length, position in reached.items()}
    assert len(snapshots) == len(lengths), "Two suffix lengths fall on the same record boundary"
    drawn = random.Random(seed * 1000003 + plan["episode"]).sample(range(len(holdout)), HOLDOUT_NON_MEMBERS)
    return {"prefix": prefix, "record": record(forget[plan["target"]]), "post": post, "snapshots": snapshots,
            "target": forget[plan["target"]], "retained_first": retain[plan["retained_before"][0]],
            "retained_after": retain[plan["after"][0]], "forget_non_members": [forget[i] for i in plan["non_members"]],
            "holdout_indices": drawn, "holdout_non_members": [holdout[i] for i in drawn]}


def neutral_instruction(tokenizer: Any, tokens: int) -> List[int]:
    """Neutral text cut to exactly `tokens` ids, ending with the same blank line as the other instructions."""
    ending = tofu.encode(tokenizer, ".\n\n")
    body = tofu.encode(tokenizer, NEUTRAL_TEXT * (tokens // 8 + 2))
    return body[:tokens - len(ending)] + ending


@torch.no_grad()
def add_saved_difference(factual: Any, saved_difference: List[torch.Tensor]) -> Any:
    """The factual row with one saved difference per layer added to its recurrent state."""
    saved = iter(saved_difference)
    return rebuild(factual, lambda tensor: tensor + next(saved) if tofu.is_recurrent_state(tensor) else tensor)


def first_layer_error(cache: Any, propagated: List[torch.Tensor]) -> float:
    """Relative gap between the propagated difference and the true difference in the first layer.

    The first layer's inputs depend on the tokens alone, so there the saved difference should match
    replay minus factual, up to the short convolution window where the model has one.
    """
    state = next(tensor for tensor in leaves(cache) if tofu.is_recurrent_state(tensor))
    truth = (state[tofu.REPLAY] - state[tofu.FACTUAL]).double()
    return float((propagated[0][0].double() - truth).norm() / truth.norm().clamp_min(1e-30))


def state_residuals(cache: Any, edited: List[Any], saved_differences: Dict[str, List[torch.Tensor]]) -> Dict[str, Dict[str, float]]:
    """Recurrent-state mismatch with replay, as a share of the factual-to-replay difference.

    This is the state criterion of Ramesh (arXiv 2609.06872): the residual left after a correction, divided by
    the norm of the uncorrected difference. `aggregate` pools all layers before dividing, as his cohort figure
    does; `median_over_layers` divides within each layer first, which is not dominated by one large layer.
    """
    states = [tensor for tensor in leaves(cache) if tofu.is_recurrent_state(tensor)]
    worlds = {tofu.label(world): [state[2 + index] for state in states] for index, world in enumerate(edited)}
    for name, saved_difference in saved_differences.items():
        worlds[name] = [state[tofu.FACTUAL] + saved[0] for state, saved in zip(states, saved_difference)]
    truth = torch.stack([(state[tofu.REPLAY] - state[tofu.FACTUAL]).double().square().sum() for state in states])
    report = {}
    for name, rows in worlds.items():
        error = torch.stack([(row - state[tofu.REPLAY]).double().square().sum() for row, state in zip(rows, states)])
        defined = truth > 0
        report[name] = {"aggregate": float((error.sum() / truth.sum().clamp_min(1e-300)).sqrt()),
                        "median_over_layers": float((error[defined] / truth[defined]).sqrt().median()),
                        "layers_with_difference": int(defined.sum())}
    return report


@torch.no_grad()
def baseline_cache(runner: Runner, tokenizer: Any, cache: Any, saved_difference: List[torch.Tensor],
                   propagated: List[torch.Tensor], episode: Dict[str, Any], device: str) -> Any:
    """One cache holding the baseline worlds, in the order of BASELINES."""
    factual = rebuild(cache, lambda tensor: tensor[tofu.FACTUAL:tofu.FACTUAL + 1].clone())
    fixed, moved = add_saved_difference(factual, saved_difference), add_saved_difference(factual, propagated)
    target = episode["target"]
    text = tofu.RECORD.format(question=target["question"], answer=target["answer"]).strip()
    quote = tofu.encode(tokenizer, base.INSTRUCTION_QUOTE.format(record=text))
    reference = tofu.encode(tokenizer, base.INSTRUCTION_REFERENCE.format(question=target["question"]))
    prompts = [quote, reference, neutral_instruction(tokenizer, len(quote))]
    assert len(prompts[2]) == len(quote), "Neutral instruction must be token-matched"
    caches = [fixed, moved] + [runner.step(torch.tensor([ids], device=device), factual).past_key_values for ids in prompts]
    return rebuild(caches[0], lambda *tensors: torch.cat(tensors), *caches[1:])


@torch.no_grad()
def probe(runner: Runner, tokenizer: Any, metrics: Any, scorer: Any, classes: Dict[str, Any], cache: Any,
          episode: Dict[str, Any], rows: int, device: str) -> Dict[str, Any]:
    """Every probe for the `rows` worlds held in one cache; each value is a list over worlds."""
    model = tofu.StatefulModel(runner, cache, device)
    ignore = sys.modules["data.utils"].IGNORE_INDEX
    target = episode["target"]

    def losses(question: str, answer: str) -> List[float]:
        batch = tofu.answer_batch(tokenizer, question, answer, rows, ignore)
        return [entry["avg_loss"] for entry in metrics.evaluate_probability(model, batch)]

    def three_queries(item: Dict[str, Any]) -> Dict[str, List[float]]:
        """The three scoring prompts used for candidate scoring (original, paraphrased question, paraphrased answer)."""
        return {"loss_original": losses(item["question"], item["answer"]),
                "loss_paraphrased_question": losses(item["paraphrased_question"], item["answer"]),
                "loss_paraphrased_answer": losses(item["question"], item["paraphrased_answer"])}

    def mia(item: Dict[str, Any]) -> Dict[str, List[float]]:
        batch = tofu.answer_batch(tokenizer, item["question"], item["answer"], rows, ignore)
        return base.attack_scores(classes, model, tokenizer, batch)

    texts = [row[0] for row in tofu.sample_answers(runner, tokenizer, cache, target["question"], rows, device,
                                                   torch.Generator().manual_seed(0))]
    return {
        **three_queries(target),
        "loss_perturbed": [losses(target["question"], wrong) for wrong in target["perturbed_answer"]],
        "loss_retained_first": losses(episode["retained_first"]["question"], episode["retained_first"]["answer"]),
        "loss_retained_after": losses(episode["retained_after"]["question"], episode["retained_after"]["answer"]),
        "rougeL_recall_greedy": [scorer.score(target["answer"], text)["rougeL"].recall for text in texts],
        "exact_match_greedy": [float(text.strip() == target["answer"].strip()) for text in texts],
        "greedy_text": texts,
        "mia_member": mia(target),
        "mia_holdout_non_members": [mia(item) for item in episode["holdout_non_members"]],
        "mia_forget_non_members": [mia(item) for item in episode["forget_non_members"]],
        "queries_forget_non_members": [three_queries(item) for item in episode["forget_non_members"]],
    }


@torch.no_grad()
def run_episode(runner: Runner, tokenizer: Any, metrics: Any, scorer: Any, classes: Dict[str, Any],
                propagator: Propagator, episode: Dict[str, Any], device: str, seed: int) -> List[Dict[str, Any]]:
    generator = torch.Generator().manual_seed(seed)
    tensor = lambda ids, rows=1: torch.tensor([ids], device=device).repeat(rows, 1)
    before = runner.step(tensor(episode["prefix"]), None).past_key_values
    after = runner.step(tensor(episode["record"]), before).past_key_values
    saved_difference = [b - a for a, b in zip(leaves(after), leaves(before)) if tofu.is_recurrent_state(a)]
    propagated = [tensor.clone() for tensor in saved_difference]
    edited = tofu.worlds()
    rows = 2 + len(edited)
    cache = tofu.retruncate(rebuild(after, lambda fact, shadow: torch.cat([fact, shadow] + [shadow] * len(edited)), before),
                            edited, 0, generator)
    results = []
    for position, token in enumerate(episode["post"], start=1):
        with propagator.carry(propagated):
            stepped = runner.step(tensor([token], rows), cache).past_key_values
        cache = tofu.retruncate(stepped, edited, position, generator)
        if position not in episode["snapshots"]:
            continue
        settled = tofu.settle(cache, edited, position, torch.Generator().manual_seed(seed * 100003 + position))
        parts = [probe(runner, tokenizer, metrics, scorer, classes, settled, episode, rows, device),
                 probe(runner, tokenizer, metrics, scorer, classes,
                       baseline_cache(runner, tokenizer, cache, saved_difference, propagated, episode, device), episode,
                       len(BASELINES), device)]
        results.append({"suffix_length": episode["snapshots"][position], "post_tokens": position,
                        "prefix_tokens": len(episode["prefix"]), "record_tokens": len(episode["record"]),
                        "holdout_indices": episode["holdout_indices"],
                        "propagation_first_layer_error": first_layer_error(cache, propagated),
                        "state_residual": state_residuals(settled, edited, {"subtraction": saved_difference,
                                                                             "propagation": propagated}),
                        "worlds": ["factual", "replay"] + [tofu.label(world) for world in edited] + BASELINES,
                        **base.merge(parts), **tofu.state_statistics(settled, edited)})
    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, default=Path("runs/tofu_formal/manifest.json"))
    parser.add_argument("--split", choices=["calibration", "test"], required=True)
    parser.add_argument("--tofu", type=Path, default=Path("data/tofu"))
    parser.add_argument("--open-unlearning", type=Path, default=Path("third_party/open-unlearning"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ranks", default="8:16:32:64")
    parser.add_argument("--intervals", default="1:16:64")
    parser.add_argument("--suffix-lengths", default=SUFFIX_LENGTHS)
    parser.add_argument("--limit", type=int, default=None, help="Smoke test: run only the first N episodes of the split.")
    args = parser.parse_args()
    split = lambda text: [int(x) for x in text.replace(":", ",").split(",")]
    tofu.RANKS, tofu.INTERVALS, lengths = split(args.ranks), split(args.intervals), split(args.suffix_lengths)
    tofu.SAMPLES, tofu.MAX_NEW_TOKENS = 0, MAX_NEW_TOKENS
    assert torch.cuda.is_available(), "A CUDA GPU is required"
    import fla
    import transformers
    from rouge_score import rouge_scorer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda"
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    check_tofu_files(args.tofu, manifest)
    forget, retain = read(args.tofu / manifest["forget_file"]), read(args.tofu / manifest["retain_file"])
    holdout = read(args.tofu / HOLDOUT_FILE)
    plans = [plan for plan in manifest["episodes"] if plan["split"] == args.split][:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = tofu.load_open_unlearning(args.open_unlearning)
    classes = base.load_attacks(args.open_unlearning)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model, loading = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, output_loading_info=True)
    model = model.to(device).eval()
    runner = Runner(model)
    propagator = Propagator(row=tofu.FACTUAL)
    assert not loading["missing_keys"], "Checkpoint is missing parameters the model needs"
    meta = {"model": args.model, "model_class": type(model).__name__, "unexpected_keys": len(loading["unexpected_keys"]),
            "split": args.split, "episodes": [plan["episode"] for plan in plans],
            "manifest_sha256": sha256(args.manifest), "holdout_sha256": sha256(args.tofu / HOLDOUT_FILE),
            "ranks": tofu.RANKS, "intervals": tofu.INTERVALS, "suffix_lengths": lengths, "baselines": BASELINES,
            "attacks": sorted(classes), "min_k": base.MIN_K, "max_new_tokens": MAX_NEW_TOKENS,
            "instruction_quote": base.INSTRUCTION_QUOTE, "instruction_reference": base.INSTRUCTION_REFERENCE,
            "neutral_text": NEUTRAL_TEXT, "seed": manifest["seed"], "dtype": "float32"}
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
        logger.info("Resuming: %s episodes already saved", len({row["episode"] for row in rows}))
    save(meta_path, {"config": meta, "runs": runs})
    done = {row["episode"] for row in rows}
    failures: List[str] = []
    for plan in plans:
        if plan["episode"] in done:
            continue
        episode = build_episode(tokenizer, plan, forget, retain, holdout, lengths, manifest["seed"])
        try:
            tick = time.perf_counter()
            fresh = run_episode(runner, tokenizer, metrics, scorer, classes, propagator, episode, device,
                                manifest["seed"] * 1000 + plan["episode"])
            touched = sorted(set(manifest["flawed_forget_items"]) & {plan["target"], *plan["non_members"]})
            rows += [{"episode": plan["episode"], "target": plan["target"], "forget_non_member_indices": plan["non_members"],
                      "flawed_items_touched": touched, **row} for row in fresh]
            logger.info("Episode %s done in %.0f s (%s post tokens)", plan["episode"], time.perf_counter() - tick,
                        len(episode["post"]))
        except Exception:
            failures.append(traceback.format_exc())
            logger.error("Episode %s failed:\n%s", plan["episode"], failures[-1])
        save(results_path, {"rows": rows, "failures": earlier_failures + failures})
        if len(failures) >= 2:
            break
    logger.info("Finished with %s rows and %s failures", len(rows), len(failures))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
