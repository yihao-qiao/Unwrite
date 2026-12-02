"""Statistics for the formal retraction experiment.

Reads the `results.json` written by `run_formal_retraction.py` for one split
and, optionally, the calibration split of the same model. Every interval is a
95% whole-context bootstrap interval over 2,000 resamples of complete episodes
(Ramesh, arXiv 2609.06872). Replay is the reference world throughout.

Reported per world and suffix length:

* residual: share of the factual-to-replay loss gap that is left, on the original question; the same share on the
  paraphrased question and on the paraphrased answer is reported as `residual_paraphrased_{question,answer}`;
* lift: mean target log-probability above replay, nats per token (Ramesh);
* membership-inference AUC for each open-unlearning attack, with the target
  record as member and holdout10 or other-author forget10 records as non-members
  (AUC is the probability that the member looks more likely than a non-member,
  the convention of open-unlearning's `mia_auc`);
* detection rate of the three-query candidate score at the threshold that gives
  a 5% false-positive rate on record-free calibration contexts (Ramesh);
* how often the true answer outscores all five perturbed answers;
* loss change on retained records, ROUGE-L recall and exact match;
* a paired sign-flip permutation test of the per-episode loss against replay.
"""
import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

RESAMPLES = 2000
PERMUTATIONS = 10000
FALSE_POSITIVE_RATE = 0.05
QUERIES = ("loss_original", "loss_paraphrased_question", "loss_paraphrased_answer")
FACTUAL, REPLAY = 0, 1


def load(directory: Path, drop_flawed: bool = False) -> Dict[int, List[Dict[str, Any]]]:
    """Rows grouped by suffix length, ordered by episode; optionally without episodes that touch a flawed TOFU record."""
    payload = json.loads((directory / "results.json").read_text())
    if payload["failures"]:
        logger.warning("%s holds %s failed episodes", directory, len(payload["failures"]))
    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in sorted(payload["rows"], key=lambda item: item["episode"]):
        if not (drop_flawed and row.get("flawed_items_touched")):
            grouped[row["suffix_length"]].append(row)
    return grouped


def auc(member: np.ndarray, non_member: np.ndarray) -> float:
    """Probability that a member's loss-like score is below a non-member's (ties count half)."""
    below = (member[:, None] < non_member[None, :]).mean()
    return float(below + 0.5 * (member[:, None] == non_member[None, :]).mean())


def interval(statistic: Callable[[np.ndarray], float], episodes: int, rng: np.random.Generator) -> List[float]:
    """Point estimate and bootstrap interval of a statistic that takes episode indices."""
    draws = [statistic(rng.integers(0, episodes, episodes)) for _ in range(RESAMPLES)]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return [float(statistic(np.arange(episodes))), float(low), float(high)]


def sign_flip_p(difference: np.ndarray, rng: np.random.Generator) -> float:
    """Two-sided paired permutation test of a zero mean difference."""
    observed = abs(difference.mean())
    signs = rng.choice([-1.0, 1.0], size=(PERMUTATIONS, difference.size))
    return float(((np.abs((signs * difference).mean(1)) >= observed - 1e-12).sum() + 1) / (PERMUTATIONS + 1))


def candidate_score(queries: Dict[str, List[float]], world: int) -> float:
    """Mean log-probability per token over the three scoring prompts."""
    return -float(np.mean([queries[key][world] for key in QUERIES]))


def analyse(rows: List[Dict[str, Any]], calibration: Optional[List[Dict[str, Any]]], seed: int) -> Dict[str, Any]:
    """All statistics for one suffix length."""
    rng = np.random.default_rng(seed)
    worlds, count = rows[0]["worlds"], len(rows)
    array = lambda key: np.array([row[key] for row in rows], dtype=float)
    original, perturbed = array("loss_original"), array("loss_perturbed")
    threshold_rows = calibration if calibration is not None else rows
    threshold = float(np.quantile([candidate_score(row, REPLAY) for row in threshold_rows], 1 - FALSE_POSITIVE_RATE))
    report: Dict[str, Any] = {"episodes": count, "mean_post_tokens": float(array("post_tokens").mean()),
                              "detection_threshold": threshold,
                              "threshold_from": "calibration split" if calibration is not None else "same split (not valid for claims)",
                              "factual_minus_replay_loss": interval(lambda i: (original[i, FACTUAL] - original[i, REPLAY]).mean(), count, rng),
                              "worlds": {}}
    for world, name in enumerate(worlds):
        def residual(index: np.ndarray) -> float:
            gap = (original[index, REPLAY] - original[index, FACTUAL]).mean()
            return float((original[index, REPLAY] - original[index, world]).mean() / gap) if gap else float("nan")

        entry: Dict[str, Any] = {
            "residual": interval(residual, count, rng),
            "lift_nats_per_token": interval(lambda i: (original[i, REPLAY] - original[i, world]).mean(), count, rng),
            "p_loss_differs_from_replay": sign_flip_p(original[:, world] - original[:, REPLAY], rng),
            "true_answer_first": interval(
                lambda i: (original[i, world][:, None] < perturbed[i, :, world]).all(1).mean(), count, rng),
            "detected_at_calibrated_threshold": interval(
                lambda i: np.mean([candidate_score(rows[j], world) > threshold for j in i]), count, rng),
        }
        for key in ("loss_retained_first", "loss_retained_after", "rougeL_recall_greedy", "exact_match_greedy"):
            values = array(key)
            entry[f"{key}_minus_replay"] = interval(lambda i: (values[i, world] - values[i, REPLAY]).mean(), count, rng)
        member_queries = np.array([-candidate_score(row, world) for row in rows])
        other_queries = np.array([[-candidate_score(item, world) for item in row["queries_forget_non_members"]] for row in rows])
        entry["auc_three_query_forget"] = interval(lambda i: auc(member_queries[i], other_queries[i].ravel()), count, rng)
        for attack in rows[0]["mia_member"]:
            member = np.array([row["mia_member"][attack][world] for row in rows])
            for pool in ("holdout", "forget"):
                others = np.array([[item[attack][world] for item in row[f"mia_{pool}_non_members"]] for row in rows])
                entry[f"auc_{attack}_{pool}"] = interval(lambda i: auc(member[i], others[i].ravel()), count, rng)
        if name in rows[0].get("state_residual", {}):
            for key in ("aggregate", "median_over_layers"):
                values = np.array([row["state_residual"][name][key] for row in rows])
                entry[f"state_residual_{key}"] = interval(lambda i: values[i].mean(), count, rng)
        for key in ("online_state_error_median_over_layers", "numerical_rank_of_held_difference"):
            if name in rows[0].get(key, {}):
                entry[key] = float(np.mean([row[key][name] for row in rows]))
        report["worlds"][name] = entry
    # The paraphrased probes come last, from their own generator, so that every statistic above keeps the draws
    # it had before they were added (the published intervals stay reproducible).
    paraphrase_rng = np.random.default_rng(seed + 1)
    for key in ("loss_paraphrased_question", "loss_paraphrased_answer"):
        losses = array(key)
        for world, name in enumerate(worlds):
            def paraphrase_residual(index: np.ndarray, losses: np.ndarray = losses, world: int = world) -> float:
                gap = (losses[index, REPLAY] - losses[index, FACTUAL]).mean()
                return float((losses[index, REPLAY] - losses[index, world]).mean() / gap) if gap else float("nan")

            report["worlds"][name][f"residual_{key[len('loss_'):]}"] = interval(paraphrase_residual, count, paraphrase_rng)
    return report


def table(report: Dict[str, Any], columns: List[str]) -> str:
    """Markdown table of point estimates with intervals."""
    cell = lambda value: f"{value[0]:.3f} [{value[1]:.3f}, {value[2]:.3f}]" if isinstance(value, list) else f"{value:.3g}"
    lines = ["| world | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for name, entry in report["worlds"].items():
        lines.append(f"| {name} | " + " | ".join(cell(entry[column]) for column in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Output directory of the split to report.")
    parser.add_argument("--calibration", type=Path, default=None, help="Calibration output of the same model, for the threshold.")
    parser.add_argument("--seed", type=int, default=20261010)
    args = parser.parse_args()
    columns = ["residual", "lift_nats_per_token", "auc_loss_holdout", "auc_min_k_holdout", "auc_three_query_forget",
               "detected_at_calibrated_threshold", "true_answer_first", "loss_retained_after_minus_replay",
               "p_loss_differs_from_replay"]
    # TOFU is used unfiltered; the second pass shows what the episodes touching a flawed record change.
    for drop_flawed, name in ((False, "summary.json"), (True, "summary_without_flawed.json")):
        grouped = load(args.results, drop_flawed)
        calibration = load(args.calibration, drop_flawed) if args.calibration else {}
        summary = {str(length): analyse(rows, calibration.get(length), args.seed) for length, rows in sorted(grouped.items())}
        (args.results / name).write_text(json.dumps(summary, indent=1) + "\n")
        for length, report in summary.items():
            logger.info("\n%s, suffix %s: %s episodes, mean %.0f following tokens, threshold from %s\n%s", name, length,
                        report["episodes"], report["mean_post_tokens"], report["threshold_from"], table(report, columns))

if __name__ == "__main__":
    main()
