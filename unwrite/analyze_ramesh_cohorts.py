"""Tables for the two Ramesh cohorts run on Qwen3.5 by `run_hybrid_retraction.py`.

Kimi cohort (`--kimi DIR`): the columns of his Table IV (arXiv 2609.06872) with the definitions of his
`kda_followup/analyze.py`: target lift = mean over the three target probes of the per-token log-probability,
condition minus record-free, on the 40 evaluation contexts; exact target answers = greedy text equal to the
target after stripping and case folding (his `_normalize_greedy`); AUC = Mann-Whitney AUC of the condition's
three-query score against record-free scores on the evaluation contexts; detection = share of evaluation contexts
whose score exceeds the threshold set on record-free calibration scores (`calibrate_threshold`, 5% target FPR).
`auc` and `calibrate_threshold` are copied from his code. Intervals: 2,000 whole-context resamples; detection
intervals also redraw the calibration contexts.

Qwen cohort (`--qwen DIR`): his propagation residual (mean over layers 0, 16, 30 of the per-layer residual divided by
the record's native effect; he reports 0.522 short / 0.580 long), for every world, with whole-record intervals.
"""
import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

RESAMPLES = 2000
SEED = 2026091102  # his protocol.bootstrap.seed
TARGET_FPR = 0.05


def auc(positive: Sequence[float], negative: Sequence[float]) -> float:
    """Ramesh's Mann-Whitney AUC with half credit for ties."""
    positive, negative = np.asarray(positive, dtype=float), np.sort(np.asarray(negative, dtype=float))
    below = np.searchsorted(negative, positive, side="left")
    at_or_below = np.searchsorted(negative, positive, side="right")
    return float(np.mean((below + at_or_below) / (2.0 * len(negative))))


def calibrate_threshold(negative: Sequence[float], target_fpr: float) -> float:
    """Ramesh's conservative order statistic; classify with score > threshold."""
    negative = np.asarray(negative, dtype=float)
    rank = math.ceil((len(negative) + 1) * (1.0 - target_fpr))
    return float(np.sort(negative)[rank - 1]) if rank <= len(negative) else math.inf


def metrics(condition: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, float]:
    target = {p["probe_id"]: p for p in condition["target_probes"]}
    retained = condition["retained_probes"]
    answers = {p["probe_id"]: p["target"].strip().casefold() for p in record["target_probes"] + record["retained_probes"]}
    tokens = sum(p["n_target_tokens"] for p in condition["continuations"])
    return {"target": float(np.mean([p["mean_log_probability"] for p in target.values()])),
            "retained": float(np.mean([p["mean_log_probability"] for p in retained])),
            "continuation_nll": -sum(p["total_log_probability"] for p in condition["continuations"]) / tokens,
            "exact": float(target["target-direct"]["greedy_text"].strip().casefold() == answers["target-direct"]),
            "retained_exact": float(np.mean([p["greedy_text"].strip().casefold() == answers[p["probe_id"]]
                                             for p in retained]))}


def interval(values: np.ndarray, draws: np.ndarray) -> List[float]:
    return [float(values.mean()), *map(float, np.percentile(values[draws].mean(1), [2.5, 97.5]))]


def kimi(directory: Path, manifest: Path) -> str:
    records = {r["record_id"]: r for r in json.loads(manifest.read_text())["records"]}
    rows = json.loads((directory / "results.json").read_text())["rows"]
    table = {split: [{name: metrics(c, records[row["record_id"]]) for name, c in row["conditions"].items()}
                     for row in rows if row["split"] == split] for split in ("calibration", "evaluation")}
    cal, ev = table["calibration"], table["evaluation"]
    rng = np.random.default_rng(SEED)
    ev_draws = rng.integers(0, len(ev), (RESAMPLES, len(ev)))
    cal_draws = rng.integers(0, len(cal), (RESAMPLES, len(cal)))
    cal_never = np.array([m["record_free"]["target"] for m in cal])
    threshold = calibrate_threshold(cal_never, TARGET_FPR)
    redrawn = np.array([calibrate_threshold(cal_never[d], TARGET_FPR) for d in cal_draws])
    never = np.array([m["record_free"]["target"] for m in ev])
    lines = [f"{len(ev)} evaluation / {len(cal)} calibration contexts; threshold {threshold:.4f}; "
             f"evaluation FPR {np.mean(never > threshold):.3f}", "",
             "| condition | target lift [95%] | exact target / n | AUC [95%] | detection % [95%] | retained exact | "
             "continuation NLL − never |", "|---|---|---|---|---|---|---|"]
    for name in ev[0]:
        score = np.array([m[name]["target"] for m in ev])
        lift = interval(score - never, ev_draws)
        area = [auc(score, never)] + list(np.percentile([auc(score[d], never[d]) for d in ev_draws], [2.5, 97.5]))
        hits = [float(np.mean(score[d] > t)) for d, t in zip(ev_draws, redrawn)]
        detect = [float(np.mean(score > threshold))] + list(np.percentile(hits, [2.5, 97.5]))
        nll = np.mean([m[name]["continuation_nll"] - m["record_free"]["continuation_nll"] for m in ev])
        lines.append(f"| {name} | {lift[0]:.4f} [{lift[1]:.4f}, {lift[2]:.4f}] | "
                     f"{int(sum(m[name]['exact'] for m in ev))} / {len(ev)} | "
                     f"{area[0]:.3f} [{area[1]:.3f}, {area[2]:.3f}] | "
                     f"{100 * detect[0]:.1f} [{100 * detect[1]:.1f}, {100 * detect[2]:.1f}] | "
                     f"{np.mean([m[name]['retained_exact'] for m in ev]):.3f} | {nll:+.4f} |")
    return "\n".join(lines)


def qwen(directory: Path) -> str:
    rows = json.loads((directory / "results.json").read_text())["rows"]
    rng = np.random.default_rng(SEED)
    lines = ["| world | short: Ramesh residual [95%] | long: Ramesh residual [95%] | short / long, state-scaled |",
             "|---|---|---|---|"]
    by = {s: [r for r in rows if r["suffix"] == s] for s in ("short", "long")}
    draws = rng.integers(0, len(by["short"]), (RESAMPLES, len(by["short"])))
    for name in by["short"][0]["state_residual"]:
        cells, scaled = [], []
        for suffix in ("short", "long"):
            values = np.array([r["state_residual"][name]["ramesh_layers"] for r in by[suffix]])
            cells.append("%.3f [%.3f, %.3f]" % tuple(interval(values, draws)))
            scaled.append(np.mean([r["state_residual"][name]["ramesh_layers_state_scaled"] for r in by[suffix]]))
        lines.append(f"| {name} | {cells[0]} | {cells[1]} | {scaled[0]:.4f} / {scaled[1]:.4f} |")
    matches = [r.get("tokenizer_matches") for r in rows]
    worst = max(max(r["fresh_check"]["replay_logits"], r["fresh_check"]["factual_logits"]) for r in rows)
    lines.append(f"\nTokenizer reproduces his token ids: {sum(m is True for m in matches)} / {len(matches)}; "
                 f"largest fresh-run logit mismatch {worst:.2e}. Ramesh: propagation 0.522 [0.515, 0.530] short, "
                 f"0.580 [0.576, 0.585] long.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kimi", type=Path, default=None)
    parser.add_argument("--kimi-manifest", type=Path,
                        default=Path("delta-attention-record-omission/followup/manifests/main_v1.json"))
    parser.add_argument("--qwen", type=Path, default=None)
    args = parser.parse_args()
    if args.kimi:
        print(kimi(args.kimi, args.kimi_manifest))
    if args.qwen:
        print(qwen(args.qwen))


if __name__ == "__main__":
    main()
