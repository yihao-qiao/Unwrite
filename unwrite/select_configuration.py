"""Apply the selection rule of the paper (appendix, selection on calibration contexts) to the calibration runs.

Reads only calibration results. For every model: the smallest rank whose answer residual has a 95%
whole-context bootstrap upper bound of at most the tolerance at every suffix length (truncation interval 1);
then the largest interval whose residual is not significantly worse than at interval 1 (the paired 95%
interval of the difference has a lower bound of at most 0).
One configuration is used for all models: the largest of the ranks and the smallest of the intervals.
The detection threshold of each model and suffix length is the 95th percentile of the three-query score of
the target in the record-free world (Ramesh, arXiv 2609.06872).
"""
import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

logger = logging.getLogger(__name__)

TOLERANCE = 0.02
RESAMPLES = 2000
FALSE_POSITIVE_RATE = 0.05
QUERIES = ("loss_original", "loss_paraphrased_question", "loss_paraphrased_answer")
FACTUAL, REPLAY = 0, 1


def label(rank: int, interval: int) -> str:
    return f"rank{rank}" if interval == 1 else f"rank{rank}_every{interval}"


def residual(loss: np.ndarray, world: int, index: np.ndarray) -> float:
    """Share of the factual-to-replay loss gap that the world leaves, on the given episodes."""
    return float((loss[index, REPLAY] - loss[index, world]).mean() / (loss[index, REPLAY] - loss[index, FACTUAL]).mean())


def model_choice(rows: List[Dict[str, Any]], ranks: List[int], intervals: List[int], seed: int) -> Dict[str, Any]:
    """Rank, interval and thresholds for one model, with the numbers the rule looked at."""
    rng = np.random.default_rng(seed)
    lengths = sorted({row["suffix_length"] for row in rows})
    by_length = {length: [row for row in rows if row["suffix_length"] == length] for length in lengths}
    worlds = rows[0]["worlds"]
    report: Dict[str, Any] = {"episodes": {str(length): len(group) for length, group in by_length.items()},
                              "residual_upper_bound": {}, "interval_difference": {}, "thresholds": {}}
    draws = {length: [rng.integers(0, len(group), len(group)) for _ in range(RESAMPLES)] for length, group in by_length.items()}
    loss = {length: np.array([row["loss_original"] for row in group], dtype=float) for length, group in by_length.items()}

    def upper(world: str, length: int) -> float:
        return float(np.percentile([residual(loss[length], worlds.index(world), index) for index in draws[length]], 97.5))

    rank = None
    for candidate in ranks:
        bounds = {str(length): upper(label(candidate, 1), length) for length in lengths}
        report["residual_upper_bound"][str(candidate)] = bounds
        if rank is None and max(bounds.values()) <= TOLERANCE:
            rank = candidate
    assert rank is not None, "No candidate rank meets the tolerance; the rule does not cover this case"
    interval = 1
    for candidate in intervals:
        if candidate == 1:
            continue
        spans = {}
        for length in lengths:
            a, b = worlds.index(label(rank, candidate)), worlds.index(label(rank, 1))
            difference = [residual(loss[length], a, index) - residual(loss[length], b, index) for index in draws[length]]
            spans[str(length)] = [float(np.percentile(difference, 2.5)), float(np.percentile(difference, 97.5))]
        report["interval_difference"][str(candidate)] = spans
        # Excluded only when the whole interval lies above zero, i.e. the residual is reliably larger.
        if all(low <= 0 for low, _ in spans.values()):
            interval = max(interval, candidate)
    for length, group in by_length.items():
        scores = [-float(np.mean([row[key][REPLAY] for key in QUERIES])) for row in group]
        report["thresholds"][str(length)] = float(np.quantile(scores, 1 - FALSE_POSITIVE_RATE))
    report["rank"], report["interval"] = rank, interval
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Calibration output directories, one per model.")
    parser.add_argument("--output", type=Path, default=Path("runs/tofu_formal/selection.json"))
    parser.add_argument("--episodes", type=int, default=40, help="Episodes a calibration run must contain.")
    parser.add_argument("--seed", type=int, default=20261010)
    args = parser.parse_args()
    models = {}
    for run in args.runs:
        payload = json.loads((run / "results.json").read_text())
        config = json.loads((run / "meta.json").read_text())["config"]
        assert config["split"] == "calibration", f"{run} is not a calibration run"
        assert not payload["failures"], f"{run} has failed episodes"
        done = {row["episode"] for row in payload["rows"]}
        assert len(done) == args.episodes, f"{run} holds {len(done)} of {args.episodes} episodes; the rule needs the full split"
        models[run.name] = model_choice(payload["rows"], sorted(config["ranks"]), sorted(config["intervals"]), args.seed)
        logger.info("%s: rank %s, interval %s", run.name, models[run.name]["rank"], models[run.name]["interval"])
    selection = {"tolerance": TOLERANCE, "false_positive_rate": FALSE_POSITIVE_RATE, "resamples": RESAMPLES, "seed": args.seed,
                 "rank": max(model["rank"] for model in models.values()),
                 "interval": min(model["interval"] for model in models.values()), "models": models}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selection, indent=1) + "\n")
    logger.info("Selected for all models: rank %s, truncate every %s tokens. Written to %s",
                selection["rank"], selection["interval"], args.output)


if __name__ == "__main__":
    main()
