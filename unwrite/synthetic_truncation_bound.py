"""The truncation bound on one gated delta-rule head, where its Lipschitz constants are known exactly.

One Gated DeltaNet head in the row-vector convention of the paper, M_t = M_{t-1} A_t + b_t with A_t = a_t (I - beta_t k_t
k_t^T), b_t = beta_t v_t k_t^T and unit keys, stands for one layer of a deep model. Its inputs after the record are those
the layers below would produce: in the record-free run they are random, and in the run that read the record they are
the same keys and values moved by a fixed rank-2 map of size `sigma`, which stands for the change the record caused in
the hidden states below and creates the forcing. A prefix of P tokens, a record of R tokens and N later tokens are read.

* Unwrite's counterfactual row starts at the state before the record and takes the record-free inputs, as it does in
  the model without truncation (in a deep model its inputs would come from truncated lower layers); it is set to
  M^+ + P_r(row - M^+) (exact SVD) when the record ends and every k tokens, and a deletion at
  time t truncates once more. Its steps are those of the record-free run, so L_t = ||A^-_t||_2 = a_t exactly.
* Propagation subtracts the saved difference Delta_tau carried by the record-present transitions.

For each deletion time the script records the error of both methods, ||M^w_t - M^-_t||_F, the right-hand side of the
bound, sum_j eps_j prod_{u>j} L_u, and the state difference ||M^+_t - M^-_t||_F; medians over seeds.

Usage: .venv/bin/python unwrite/synthetic_truncation_bound.py
Writes results/synthetic_bound/results.json and figures/data/synthetic_bound_{time,forcing}.csv.
"""
import csv
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "synthetic_bound" / "results.json"
OUT_DATA = ROOT / "figures" / "data"
CONFIG = {"dim": 64, "prefix": 64, "record": 32, "later": 1024, "alpha": [0.999, 0.9999], "beta": [0.02, 0.2],
          "map_rank": 2, "seeds": 20, "ranks": [8, 16, 32], "interval": 64, "sigma": 0.05,
          "sigmas": [0.0, 0.02, 0.05, 0.1, 0.2], "sigma_rank": 16, "grid": 16}


def truncate(difference: np.ndarray, rank: int):
    """Best rank-`rank` approximation in Frobenius norm and the norm of what it discards."""
    u, s, vt = np.linalg.svd(difference, full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ vt[:rank], float(np.sqrt(np.sum(s[rank:] ** 2)))


def run(seed: int, rank: int, interval: int, sigma: float, cfg: Dict) -> Dict[str, List[float]]:
    rng = np.random.default_rng(seed)
    d, p, rec, n = cfg["dim"], cfg["prefix"], cfg["record"], cfg["later"]
    total = p + rec + n
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
    keys = unit(rng.standard_normal((total, d)))
    values = rng.standard_normal((total, d)) / np.sqrt(d)
    alpha = rng.uniform(*cfg["alpha"], total)
    beta = rng.uniform(*cfg["beta"], total)
    change = rng.standard_normal((d, cfg["map_rank"])) @ rng.standard_normal((cfg["map_rank"], d)) / np.sqrt(d * cfg["map_rank"])
    keys_plus, values_plus = keys.copy(), values.copy()
    keys_plus[p + rec:] = unit(keys[p + rec:] + sigma * keys[p + rec:] @ change.T)
    values_plus[p + rec:] = values[p + rec:] + sigma * values[p + rec:] @ change.T

    def step(state: np.ndarray, t: int, plus: bool) -> np.ndarray:
        k, v = (keys_plus[t], values_plus[t]) if plus else (keys[t], values[t])
        return alpha[t] * (state - beta[t] * np.outer(state @ k, k)) + beta[t] * np.outer(v, k)

    def carry(saved_difference: np.ndarray, t: int) -> np.ndarray:  # the record-present transition, without the write
        k = keys_plus[t]
        return alpha[t] * (saved_difference - beta[t] * np.outer(saved_difference @ k, k))

    before = np.zeros((d, d))
    for t in range(p):
        before = step(before, t, False)
    present = before.copy()
    for t in range(p, p + rec):
        present = step(present, t, True)
    never, row = before.copy(), before.copy()
    saved_difference = present - never
    low, bound = truncate(row - present, rank)
    row = present + low
    out = {"times": [], "unwrite": [], "bound": [], "propagation": [], "gap": []}

    def record_deletion(i: int) -> None:
        low_t, eps_t = truncate(row - present, rank)  # the deletion is one more truncation
        out["times"].append(i)
        out["unwrite"].append(float(np.linalg.norm(present + low_t - never)))
        out["bound"].append(bound + eps_t)
        out["propagation"].append(float(np.linalg.norm(present - saved_difference - never)))
        out["gap"].append(float(np.linalg.norm(present - never)))

    record_deletion(0)
    for i, t in enumerate(range(p + rec, total), start=1):
        present, never, row, saved_difference = step(present, t, True), step(never, t, False), step(row, t, False), carry(saved_difference, t)
        bound *= alpha[t]  # L_t = ||alpha_t (I - beta_t k_t k_t^T)||_2 = alpha_t for unit k_t and 0 < beta_t <= 1
        if i % interval == 0:
            low, eps = truncate(row - present, rank)
            row = present + low
            bound += eps
        if i % cfg["grid"] == 0:
            record_deletion(i)
    return out


def median(runs: List[Dict[str, List[float]]], key: str, index: int) -> float:
    return float(np.median([x[key][index] for x in runs]))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = CONFIG
    seeds = range(cfg["seeds"])
    over_time = {r: [run(s, r, cfg["interval"], cfg["sigma"], cfg) for s in seeds] for r in cfg["ranks"]}
    times = over_time[cfg["ranks"][0]][0]["times"]
    base = over_time[cfg["ranks"][0]]
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    with (OUT_DATA / "synthetic_bound_time.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["t"] + [f"r{r}_{k}" for r in cfg["ranks"] for k in ("unwrite", "bound")] + ["propagation", "gap"])
        for j, t in enumerate(times):
            cells = [median(over_time[r], k, j) for r in cfg["ranks"] for k in ("unwrite", "bound")]
            writer.writerow([t] + [f"{v:.6g}" for v in cells + [median(base, "propagation", j), median(base, "gap", j)]])
    by_sigma = {}
    for sigma in cfg["sigmas"]:
        res = [run(s, cfg["sigma_rank"], cfg["interval"], sigma, cfg) for s in seeds]
        by_sigma[sigma] = {k: median(res, k, -1) for k in ("unwrite", "bound", "propagation", "gap")}
        by_sigma[sigma]["ratio_max"] = float(max(a / b for x in res for a, b in zip(x["unwrite"], x["bound"]) if b > 0))
    with (OUT_DATA / "synthetic_bound_forcing.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sigma", "unwrite", "bound", "propagation", "gap"])
        writer.writerows([[s] + [f"{v[k]:.6g}" for k in ("unwrite", "bound", "propagation", "gap")] for s, v in by_sigma.items()])
    worst = max(a / b for r in cfg["ranks"] for x in over_time[r] for a, b in zip(x["unwrite"], x["bound"]) if b > 0)
    summary = {"config": cfg, "max_unwrite_over_bound": max(worst, max(v["ratio_max"] for v in by_sigma.values())),
               "final": {r: {k: median(over_time[r], k, -1) for k in ("unwrite", "bound")} for r in cfg["ranks"]},
               "propagation_final": median(base, "propagation", -1), "gap": [median(base, "gap", 0), median(base, "gap", -1)],
               "by_sigma": by_sigma}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=1) + "\n")
    logger.info("largest Unwrite error / bound over every run and deletion time: %.3f", summary["max_unwrite_over_bound"])
    logger.info("sigma=%.2f, k=%d: gap %.3g at the record end, %.3g after %d tokens; propagation error %.3g", cfg["sigma"],
                cfg["interval"], summary["gap"][0], summary["gap"][1], times[-1], summary["propagation_final"])
    for r in cfg["ranks"]:
        logger.info("  r=%d: Unwrite error %.3g, bound %.3g (at 0 tokens %.3g / %.3g)", r, summary["final"][r]["unwrite"],
                    summary["final"][r]["bound"], median(over_time[r], "unwrite", 0), median(over_time[r], "bound", 0))
    for s, v in by_sigma.items():
        logger.info("sigma=%.2f (r=%d): Unwrite %.3g, bound %.3g, propagation %.3g, gap %.3g", s, cfg["sigma_rank"],
                    v["unwrite"], v["bound"], v["propagation"], v["gap"])


if __name__ == "__main__":
    main()
