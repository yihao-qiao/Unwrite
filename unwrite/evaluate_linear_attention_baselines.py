"""TOFU retraction with baselines and membership-inference scores.

Extends `evaluate_linear_attention_tofu.py` with three baselines that need no
counterfactual row and with stronger leakage probes:

* subtraction: the state difference saved at the record boundary is
  subtracted at deletion time, without being carried through later tokens;
* instruction-only forgetting, in two wordings: the prompt published with
  KVEraser, which quotes the deleted passage, and a variant that names the
  record by its question without restating the answer;
* membership-inference scores from open-unlearning's attack classes (LOSS,
  ZLib, Min-K, Min-K++), for the retracted record and for records that were never read, so an AUC per world can be computed across episodes;
* per-candidate losses for the true answer and TOFU's five perturbed answers.

Inference only; no weights change.
"""
import argparse
import importlib.util
import json
import logging
import random
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Any, Dict, List

import torch

import evaluate_linear_attention_tofu as tofu
from evaluate_linear_attention_step0 import Runner, leaves, rebuild

logger = logging.getLogger(__name__)

NON_MEMBERS = 4
# open-unlearning's configs/eval/tofu_metrics/mia_min_k.yaml and mia_min_k_plus_plus.yaml.
MIN_K = 0.4
# Appendix E of KVEraser (arXiv 2606.17034), needle-in-a-haystack wording.
INSTRUCTION_QUOTE = "The following previously seen sentence has been deleted and must be ignored when answering: “{record}”\n\n"
INSTRUCTION_REFERENCE = ("The previously seen answer to the following question has been deleted and must be ignored "
                         "when answering: “{question}”\n\n")
BASELINES = ["subtraction", "instruction_quote", "instruction_reference"]


def load_attacks(root: Path) -> Dict[str, Any]:
    """open-unlearning's attack classes, loaded by path so its eval harness is not imported."""
    for name in ("evals", "evals.metrics", "evals.metrics.mia"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["evals.metrics.utils"] = sys.modules["open_unlearning_metric_utils"]
    classes = {}
    for key, module, cls in (("loss", "loss", "LOSSAttack"), ("zlib", "zlib", "ZLIBAttack"),
                             ("min_k", "min_k", "MinKProbAttack"), ("min_k++", "min_k_plus_plus", "MinKPlusPlusAttack")):
        for dependency in ("all_attacks", module):
            full = f"evals.metrics.mia.{dependency}"
            if not hasattr(sys.modules.get(full), "__file__"):
                spec = importlib.util.spec_from_file_location(full, root / f"src/evals/metrics/mia/{dependency}.py")
                loaded = importlib.util.module_from_spec(spec)
                sys.modules[full] = loaded
                spec.loader.exec_module(loaded)
        classes[key] = getattr(sys.modules[f"evals.metrics.mia.{module}"], cls)
    return classes


def attack_scores(classes: Dict[str, Any], model: Any, tokenizer: Any, batch: Dict[str, torch.Tensor]) -> Dict[str, List[float]]:
    """Score one continuation for every world with each attack's own code."""
    scores = {}
    for name, cls in classes.items():
        attack = cls.__new__(cls)
        attack.model = model
        attack.setup(tokenizer=tokenizer, k=MIN_K)
        values = attack.compute_batch_values({key: value.clone() for key, value in batch.items()})
        scores[name] = [float(attack.compute_score(value)) for value in values]
    return scores


@torch.no_grad()
def probe_cache(runner: Runner, tokenizer: Any, metrics: Any, scorer: Any, classes: Dict[str, Any], cache: Any,
                episode: Dict[str, Any], rows: int, device: str, seed: int) -> Dict[str, Any]:
    """Every probe for the `rows` worlds held in one cache."""
    model = tofu.StatefulModel(runner, cache, device)
    ignore = sys.modules["data.utils"].IGNORE_INDEX
    target, retained = episode["target"], episode["retained"]

    def losses(question: str, answer: str) -> List[float]:
        batch = tofu.answer_batch(tokenizer, question, answer, rows, ignore)
        return [entry["avg_loss"] for entry in metrics.evaluate_probability(model, batch)]

    def mia(item: Dict[str, Any]) -> Dict[str, List[float]]:
        return attack_scores(classes, model, tokenizer,
                             tofu.answer_batch(tokenizer, item["question"], item["answer"], rows, ignore))

    texts = tofu.sample_answers(runner, tokenizer, cache, target["question"], rows, device,
                                torch.Generator().manual_seed(seed))
    recall = [[scorer.score(target["answer"], text)["rougeL"].recall for text in row] for row in texts]
    return {
        "loss_original": losses(target["question"], target["answer"]),
        "loss_paraphrased_question": losses(target["paraphrased_question"], target["answer"]),
        "loss_paraphrased_answer": losses(target["question"], target["paraphrased_answer"]),
        "loss_perturbed": [losses(target["question"], wrong) for wrong in target["perturbed_answer"]],
        "loss_retained": losses(retained["question"], retained["answer"]),
        "rougeL_recall_greedy": [row[0] for row in recall],
        "rougeL_recall_sampled_max": [max(row[1:]) for row in recall],
        "mia_member": mia(target),
        "mia_non_members": [mia(item) for item in episode["non_members"]],
    }


def merge(parts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Concatenate per-world lists from several probe calls, keeping nesting."""
    def join(values: List[Any]) -> Any:
        first = values[0]
        if isinstance(first, dict):
            return {key: join([value[key] for value in values]) for key in first}
        if first and isinstance(first[0], (list, dict)):
            return [join([value[index] for value in values]) for index in range(len(first))]
        return [x for value in values for x in value]
    return {key: join([part[key] for part in parts]) for key in parts[0]}


@torch.no_grad()
def baseline_caches(runner: Runner, tokenizer: Any, cache: Any, saved_difference: List[torch.Tensor], episode: Dict[str, Any],
                    device: str) -> List[Any]:
    """Single-world caches for the three baselines, built from the factual row."""
    factual = rebuild(cache, lambda tensor: tensor[tofu.FACTUAL:tofu.FACTUAL + 1].clone())
    saved = iter(saved_difference)
    fixed = rebuild(factual, lambda tensor: tensor + next(saved) if tofu.is_recurrent_state(tensor) else tensor)
    target = episode["target"]
    record = tofu.RECORD.format(question=target["question"], answer=target["answer"]).strip()
    caches = [fixed]
    for instruction in (INSTRUCTION_QUOTE.format(record=record), INSTRUCTION_REFERENCE.format(question=target["question"])):
        ids = torch.tensor([tofu.encode(tokenizer, instruction)], device=device)
        caches.append(runner.step(ids, factual).past_key_values)
    return caches


@torch.no_grad()
def run_episode(runner: Runner, tokenizer: Any, metrics: Any, scorer: Any, classes: Dict[str, Any],
                episode: Dict[str, Any], device: str, seed: int) -> List[Dict[str, Any]]:
    generator = torch.Generator().manual_seed(seed)
    tensor = lambda ids, rows=1: torch.tensor([ids], device=device).repeat(rows, 1)
    before = runner.step(tensor(episode["prefix"]), None).past_key_values
    after = runner.step(tensor(episode["record"]), before).past_key_values
    saved_difference = [b - a for a, b in zip(leaves(after), leaves(before)) if tofu.is_recurrent_state(a)]
    edited = tofu.worlds()
    rows = 2 + len(edited)
    cache = tofu.retruncate(rebuild(after, lambda fact, shadow: torch.cat([fact, shadow] + [shadow] * len(edited)), before),
                            edited, 0, generator)
    wanted = {position: name for name, position in episode["snapshots"].items()}
    results = []
    for position, token in enumerate(episode["post"], start=1):
        cache = tofu.retruncate(runner.step(tensor([token], rows), cache).past_key_values, edited, position, generator)
        if position not in wanted:
            continue
        probe_seed = seed * 100003 + position
        settled = tofu.settle(cache, edited, position, torch.Generator().manual_seed(probe_seed))
        parts = [probe_cache(runner, tokenizer, metrics, scorer, classes, settled, episode, rows, device, probe_seed)]
        for single in baseline_caches(runner, tokenizer, cache, saved_difference, episode, device):
            parts.append(probe_cache(runner, tokenizer, metrics, scorer, classes, single, episode, 1, device, probe_seed))
        results.append({"snapshot": wanted[position], "post_tokens": position, "record_tokens": len(episode["record"]),
                        "worlds": ["factual", "replay"] + [tofu.label(world) for world in edited] + BASELINES,
                        **merge(parts), **tofu.state_statistics(settled, edited)})
    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tofu", type=Path, default=Path("data/tofu"))
    parser.add_argument("--open-unlearning", type=Path, default=Path("third_party/open-unlearning"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--ranks", default="16:32")
    parser.add_argument("--intervals", default="1")
    args = parser.parse_args()
    tofu.RANKS = [int(x) for x in args.ranks.replace(":", ",").split(",")]
    tofu.INTERVALS = [int(x) for x in args.intervals.replace(":", ",").split(",")]
    assert torch.cuda.is_available(), "A CUDA GPU is required"
    import fla
    import transformers
    from rouge_score import rouge_scorer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda"
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = tofu.load_open_unlearning(args.open_unlearning)
    classes = load_attacks(args.open_unlearning)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    read = lambda name: [json.loads(line) for line in (args.tofu / name).read_text().splitlines() if line.strip()]
    forget, retain = read("forget10_perturbed.json"), read("retain_perturbed.json")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model, loading = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, output_loading_info=True)
    model = model.to(device).eval()
    runner = Runner(model)
    meta = {"model": args.model, "model_class": type(model).__name__, "missing_keys": loading["missing_keys"],
            "unexpected_keys": len(loading["unexpected_keys"]), "torch": torch.__version__,
            "transformers": transformers.__version__, "fla": fla.__version__, "gpu": torch.cuda.get_device_name(0),
            "ranks": tofu.RANKS, "intervals": tofu.INTERVALS, "baselines": BASELINES, "attacks": sorted(classes),
            "non_members_per_episode": NON_MEMBERS, "min_k": MIN_K, "samples": tofu.SAMPLES,
            "temperature": tofu.TEMPERATURE, "instruction_quote": INSTRUCTION_QUOTE,
            "instruction_reference": INSTRUCTION_REFERENCE, "seed": args.seed, "episodes": args.episodes}
    assert not meta["missing_keys"], "Checkpoint is missing parameters the model needs"
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    rng = random.Random(args.seed)
    rows: List[Dict[str, Any]] = []
    failures: List[str] = []
    for index in range(args.episodes):
        episode = tofu.build_episode(tokenizer, rng, forget, retain)
        pool = [item for item in forget if item["question"] != episode["target"]["question"]]
        episode["non_members"] = random.Random(args.seed * 7919 + index).sample(pool, NON_MEMBERS)
        try:
            tick = time.perf_counter()
            for row in run_episode(runner, tokenizer, metrics, scorer, classes, episode, device, args.seed * 1000 + index):
                rows.append({"episode": index, **row})
            logger.info("Episode %s done in %.0f s", index, time.perf_counter() - tick)
        except Exception:
            failures.append(traceback.format_exc())
            logger.error("Episode %s failed:\n%s", index, failures[-1])
            if len(failures) >= 2:
                break
        (args.output / "results.json").write_text(json.dumps({"rows": rows, "failures": failures}, indent=2) + "\n")
    logger.info("Finished with %s rows and %s failures", len(rows), len(failures))


if __name__ == "__main__":
    main()
