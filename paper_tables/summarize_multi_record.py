"""Summaries of the multi-record runs (unwrite/run_multi_record.py).

Per model, from <prefix>_{load,seq}_<model>_s*/results.json under `--results` (all shards pooled):

* load, per K and condition: non-target break rate (Lee et al.: of the non-target records whose true answer TOFU
  ranks first, below all five perturbed answers in loss, with the record present, the share no longer first after the
  deletion), target residual (sum over contexts of replay minus method, over the sum of replay minus record present,
  on the target's true-answer loss), target first (share of targets whose true answer still ranks first), mean KL
  from replay after the question (target; non-targets), mean non-target loss change against replay, mean state
  residual;
* sequence, per number of deletions and condition: the same quantities, pooled over both orders; targets are the
  needles deleted so far, non-targets the other needles asked (retained, targets not yet deleted, new needles), with
  the new needles also reported alone; and the order gap after the 30th deletion.

Intervals: 2,000 percentile-bootstrap resamples of whole contexts, seed 0 (`make_tables_needle_qwen.boot`).
Writes <prefix>_record_summary.json under `--results` and logs the tables.

Usage: python paper_tables/summarize_multi_record.py --results results [prefix]   (default "multi")
"""
import json
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_tables_needle_qwen import boot  # noqa: E402
from paths import RESULTS  # noqa: E402

logger = logging.getLogger(__name__)
SAVED_DIFFERENCE_METHODS = ("propagation", "subtraction")
WINDOW = 3  # a deleted needle with fewer later tokens still sits in GDN's short-convolution cache, which saved differences skip
MODELS = ["gla340m", "gdn340m", "gdn1300m"]
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "multi"


def rows_of(pattern: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in sorted(RESULTS.glob(pattern)):
        payload = json.loads(path.read_text())
        assert not payload["failures"], f"{path} records failures"
        rows += payload["rows"]
    indices = [row["index"] for row in rows]
    assert len(indices) == len(set(indices)), f"{pattern}: a context appears in two shards"
    return rows


def units(probe: Dict[str, Any], targets: List[int], others: List[int], name: str) -> Dict[str, Any]:
    """Per-context sums for one condition of one probe; `targets` and `others` index the probe's questions, and
    loss[cond][i] lists the true answer's loss and then the five perturbed answers'."""
    loss, kl = probe["loss"], probe["kl"]
    right = lambda cond, i: loss[cond][i][0] < min(loss[cond][i][1:])  # noqa: E731
    before = [i for i in others if right("no_edit", i)]
    return {"num": sum(loss["replay"][i][0] - loss[name][i][0] for i in targets),
            "den": sum(loss["replay"][i][0] - loss["no_edit"][i][0] for i in targets),
            "leak": sum(right(name, i) for i in targets), "targets": len(targets),
            "broken": sum(not right(name, i) for i in before), "before": len(before),
            "kl_target": sum(kl[name][i] for i in targets), "kl_other": sum(kl[name][i] for i in others),
            "loss_other": sum(loss[name][i][0] - loss["replay"][i][0] for i in others), "others": len(others)}


def summarize(per_context: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pooled statistics with whole-context intervals from a list of per-context unit sums."""
    arr = {key: np.array([u[key] for u in per_context], dtype=float) for key in per_context[0]}
    ratio: Callable[[str, str], Callable[[np.ndarray], float]] = (
        lambda a, b: lambda index: float(arr[a][index].sum() / max(arr[b][index].sum(), 1e-12)))
    return {"residual": boot(ratio("num", "den"), len(per_context)),
            "break": boot(ratio("broken", "before"), len(per_context)),
            "leak": boot(ratio("leak", "targets"), len(per_context)),
            "kl_target": boot(ratio("kl_target", "targets"), len(per_context)),
            "kl_other": boot(ratio("kl_other", "others"), len(per_context)),
            "loss_other": boot(ratio("loss_other", "others"), len(per_context)),
            "before": int(arr["before"].sum()), "others": int(arr["others"].sum())}


def load_summary(model: str) -> Dict[str, Any]:
    rows = rows_of(f"{PREFIX}_load_{model}*/results.json")
    out: Dict[str, Any] = {}
    for load in sorted({row["load"] for row in rows}):
        group = [row for row in rows if row["load"] == load]
        conditions = [c for c in group[0]["probe"]["loss"] if c != "no_edit"]
        out[load] = {"contexts": len(group)}
        for name in conditions:
            per = [units(row["probe"], [row["target"]], [i for i in range(load) if i != row["target"]], name)
                   for row in group]
            out[load][name] = summarize(per)
            if name in SAVED_DIFFERENCE_METHODS:
                clean = [u for u, row in zip(per, group) if row["tokens_after_target"] >= WINDOW]
                out[load][name]["clean"] = {k: summarize(clean)[k] for k in ("break", "residual")}
            if name in group[0]["state_residual"]:
                out[load][name]["state"] = float(np.mean([row["state_residual"][name] for row in group]))
    return out


def sequence_summary(model: str) -> Dict[str, Any]:
    rows = rows_of(f"{PREFIX}_seq_{model}*/results.json")
    out: Dict[str, Any] = {"contexts": len(rows)}
    first = rows[0]["paths"]["forward"]
    for step, probe in enumerate(first):
        k = probe["deletions"]
        conditions = [c for c in probe["probe"]["loss"] if c != "no_edit"]
        out[k] = {}
        for name in conditions:
            per, new, clean = [], [], []
            for row in rows:
                both = [units_of(row, path[step], name) for path in row["paths"].values()]
                per.append({key: sum(b[0][key] for b in both) for key in both[0][0]})
                new.append({key: sum(b[1][key] for b in both) for key in both[0][1]})
                kept = [b[0] for b, path in zip(both, row["paths"].values()) if path[step]["tokens_after_deleted"] >= WINDOW]
                if kept:
                    clean.append({key: sum(b[key] for b in kept) for key in kept[0]})
            out[k][name] = summarize(per)
            if name in SAVED_DIFFERENCE_METHODS:
                out[k][name]["clean"] = {key: summarize(clean)[key] for key in ("break", "residual")}
            out[k][name]["break_new"] = summarize(new)["break"] if k > 1 else None
            if name in probe["state_residual"]:
                out[k][name]["state"] = float(np.mean([p[step]["state_residual"][name] for row in rows
                                                       for p in row["paths"].values()]))
    out["order_gap"] = {name: float(np.mean([row["order_gap"][name] for row in rows])) for name in rows[0]["order_gap"]}
    return out


def units_of(row: Dict[str, Any], probe: Dict[str, Any], name: str):
    """Unit sums over all non-targets and over the new needles alone, for one probe of one path."""
    asked, deleted = probe["asked"], set(probe["deleted"])
    targets = [j for j, i in enumerate(asked) if i in deleted]
    others = [j for j, i in enumerate(asked) if i not in deleted]
    new = [j for j, i in enumerate(asked) if row["roles"][i] == "new"]
    return units(probe["probe"], targets, others, name), units(probe["probe"], targets, new, name)


def fmt(value) -> str:
    return f"{value[0]:7.3f} [{value[1]:7.3f}, {value[2]:7.3f}]"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    summary: Dict[str, Any] = {}
    for model in MODELS:
        summary[model] = {}
        if list(RESULTS.glob(f"{PREFIX}_load_{model}*/results.json")):
            summary[model]["load"] = load = load_summary(model)
            logger.info("\n== %s load", model)
            for k, block in load.items():
                logger.info(" K=%s (%d contexts)", k, block["contexts"])
                for name, s in block.items():
                    if name == "contexts":
                        continue
                    logger.info("   %-16s break %s (of %d)  residual %s  first %.2f  kl_other %.4f  loss_other %+.4f  state %s",
                                name, fmt(s["break"]), s["before"], fmt(s["residual"]), s["leak"][0],
                                s["kl_other"][0], s["loss_other"][0], f"{s.get('state', float('nan')):.3f}")
        if list(RESULTS.glob(f"{PREFIX}_seq_{model}*/results.json")):
            summary[model]["sequence"] = sq = sequence_summary(model)
            logger.info("\n== %s sequence (%d contexts); order gap %s", model, sq["contexts"],
                        {k: round(v, 4) for k, v in sq["order_gap"].items()})
            for k, block in sq.items():
                if k in ("contexts", "order_gap"):
                    continue
                logger.info(" after %s deletions", k)
                for name, s in block.items():
                    logger.info("   %-16s residual %s  break %s  break(new) %s  first %.2f  kl_other %.4f  state %s",
                                name, fmt(s["residual"]), fmt(s["break"]),
                                fmt(s["break_new"]) if s["break_new"] else "      -", s["leak"][0], s["kl_other"][0],
                                f"{s.get('state', float('nan')):.3f}")
    (RESULTS / f"{PREFIX}_record_summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
