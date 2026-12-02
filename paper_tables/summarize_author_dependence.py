"""Summary of the same-author control of the multi-record experiments.

Per model, from <prefix>_<model>_s*/results.json under `--results` (all shards pooled) and the manifest that names, per context,
which later records are about the target's author (`same_records`). Only essays with results for all six N are used,
so every N covers the same targets (the design is paired). Intervals: 2,000 bootstrap resamples of essays, seed 0
(`make_tables_needle_qwen.boot`); differences are computed within an essay before resampling.

Per N and condition ("no_edit" = record present, against replay, shows how much the records depend on the target):
* per record, same-author and other-author separately: KL(replay || condition) of the next token after the question
  and the true-answer loss minus replay's (nats/token); break rate (Lee et al.);
* KL summed over the 16 later records, and its parts: record 1 (right after the target) and records 2-16;
* the target's residual sum(replay - condition) / sum(replay - record present), with numerator and denominator.
Paired tests, per condition:
* KL sum at N=16 minus N=0;
* position-matched: a later record's KL when it is about the target's author (N=16) minus when it is not (N=0), for
  record 1 and for records 2-16 (the same slots in the same essay; only the record's author differs);
* propagation minus Unwrite r=32 in the KL sum at each N, and that gap at N=16 minus N=0.
Writes <prefix>_summary.json under `--results` and logs the tables.

Usage: python paper_tables/summarize_author_dependence.py --results results [prefix] [manifest]
       (defaults: "author", runs/multi_record/manifest_author.json)
"""
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_tables_needle_qwen import boot  # noqa: E402
from paths import RESULTS, RUNS  # noqa: E402

logger = logging.getLogger(__name__)
MODELS = ["gla340m", "gdn340m", "gdn1300m"]
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "author"
MANIFEST = Path(sys.argv[2]) if len(sys.argv) > 2 else RUNS / "multi_record" / "manifest_author.json"
OURS, PROPAGATION = "rank32_every64", "propagation"


def rows_of(model: str, sha: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in sorted(RESULTS.glob(f"{PREFIX}_{model}_s*/results.json")):
        meta = json.loads((path.parent / "meta.json").read_text())
        assert meta["config"]["manifest_sha256"] == sha, f"{path} was run on another manifest"
        payload = json.loads(path.read_text())
        assert not payload["failures"], f"{path} records failures"
        rows += payload["rows"]
    indices = [row["index"] for row in rows]
    assert len(indices) == len(set(indices)), f"{model}: a context appears in two shards"
    return rows


def measures(row: Dict[str, Any], context: Dict[str, Any], name: str) -> Dict[str, Any]:
    """Per-context quantities of one condition; `kl` and `dl` are per record (index 0 is the target)."""
    loss, kl = row["probe"]["loss"], row["probe"]["kl"]
    target, count = context["target"], context["load"]
    assert row["target"] == target == 0 and len(loss[name]) == count
    same = set(context["same_records"])
    right = lambda cond, i: loss[cond][i][0] < min(loss[cond][i][1:])  # noqa: E731
    out: Dict[str, Any] = {"kl": [kl[name][i] for i in range(count)],
                           "dl": [loss[name][i][0] - loss["replay"][i][0] for i in range(count)],
                           "num": loss["replay"][target][0] - loss[name][target][0],
                           "den": loss["replay"][target][0] - loss["no_edit"][target][0]}
    for group, members in (("same", [i for i in range(1, count) if i in same]),
                           ("other", [i for i in range(1, count) if i not in same])):
        before = [i for i in members if right("no_edit", i)]
        out[f"members_{group}"] = members
        out[f"broken_{group}"], out[f"before_{group}"] = sum(not right(name, i) for i in before), len(before)
    return out


def cell(per: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Statistics of one (N, condition) cell over essays (aligned lists)."""
    n = len(per)
    kl, dl = np.array([p["kl"] for p in per]), np.array([p["dl"] for p in per])
    num, den = np.array([p["num"] for p in per]), np.array([p["den"] for p in per])
    out: Dict[str, Any] = {"kl_sum": boot(lambda ix: float(kl[ix, 1:].sum(1).mean()), n),
                           "kl_rec1": boot(lambda ix: float(kl[ix, 1].mean()), n),
                           "kl_rest": boot(lambda ix: float(kl[ix, 2:].sum(1).mean()), n),
                           "dl_sum": boot(lambda ix: float(dl[ix, 1:].sum(1).mean()), n),
                           "residual": boot(lambda ix: float(num[ix].sum() / den[ix].sum()), n),
                           "num_mean": float(num.mean()), "den_mean": float(den.mean())}
    for group in ("same", "other"):
        mask = np.zeros_like(kl, dtype=bool)
        for e, p in enumerate(per):
            mask[e, p[f"members_{group}"]] = True
        if not mask.any():
            continue
        out[f"kl_{group}"] = boot(lambda ix: float((kl[ix] * mask[ix]).sum() / mask[ix].sum()), n)
        out[f"dl_{group}"] = boot(lambda ix: float((dl[ix] * mask[ix]).sum() / mask[ix].sum()), n)
        broken = np.array([p[f"broken_{group}"] for p in per], dtype=float)
        before = np.array([p[f"before_{group}"] for p in per], dtype=float)
        out[f"break_{group}"] = boot(lambda ix: float(broken[ix].sum() / max(before[ix].sum(), 1)), n)
    return out


def paired(table: Dict[int, Dict[str, List[Dict[str, Any]]]], names: List[str]) -> Dict[str, Any]:
    """Within-essay differences between N levels and between conditions."""
    lo, hi = min(table), max(table)
    n = len(table[lo][names[0]])
    arr: Callable[[int, str, str], np.ndarray] = lambda k, name, key: np.array([p[key] for p in table[k][name]])  # noqa: E731
    out: Dict[str, Any] = {}
    for name in names:
        a, b = arr(hi, name, "kl"), arr(lo, name, "kl")
        out[name] = {"kl_sum_N16_minus_N0": boot(lambda ix: float((a[ix, 1:].sum(1) - b[ix, 1:].sum(1)).mean()), n),
                     "rec1_same_minus_other": boot(lambda ix: float((a[ix, 1] - b[ix, 1]).mean()), n),
                     "rest_same_minus_other": boot(lambda ix: float((a[ix, 2:] - b[ix, 2:]).mean()), n)}
    if PROPAGATION in names and OURS in names:
        gaps = {k: arr(k, PROPAGATION, "kl")[:, 1:].sum(1) - arr(k, OURS, "kl")[:, 1:].sum(1) for k in table}
        out["propagation_minus_ours"] = {k: boot(lambda ix, g=g: float(g[ix].mean()), n) for k, g in sorted(gaps.items())}
        out["gap_N16_minus_N0"] = boot(lambda ix: float((gaps[hi][ix] - gaps[lo][ix]).mean()), n)
    return out


def fmt(value) -> str:
    return "        -" if value is None else f"{value[0]:8.4f} [{value[1]:8.4f}, {value[2]:8.4f}]"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    manifest = json.loads(MANIFEST.read_text())
    contexts, levels = manifest["load_contexts"], manifest["same"]
    summary: Dict[str, Any] = {}
    for model in MODELS:
        rows = rows_of(model, sha)
        if not rows:
            continue
        by_essay: Dict[int, Dict[int, Dict[str, Any]]] = {}
        for row in rows:
            context = contexts[row["index"]]
            by_essay.setdefault(context["essay"], {})[context["same"]] = row
        essays = sorted(e for e, got in by_essay.items() if sorted(got) == sorted(levels))
        names = [c for c in rows[0]["probe"]["loss"] if c != "replay"]
        table = {k: {name: [measures(by_essay[e][k], contexts[by_essay[e][k]["index"]], name) for e in essays]
                     for name in names} for k in levels}
        summary[model] = {"rows": len(rows), "complete_essays": len(essays), "cells": {}, "paired": paired(table, names)}
        logger.info("\n== %s: %d rows, %d essays with all six N", model, len(rows), len(essays))
        for k in levels:
            logger.info(" N=%d", k)
            summary[model]["cells"][k] = {}
            for name in names:
                s = summary[model]["cells"][k][name] = cell(table[k][name])
                logger.info("   %-16s KL same %s other %s | KL rec1 %s rest %s sum %s | dL same %s other %s | "
                            "break same %s other %s | residual %s (num %.4f den %.4f)", name,
                            fmt(s.get("kl_same")), fmt(s.get("kl_other")), fmt(s["kl_rec1"]), fmt(s["kl_rest"]),
                            fmt(s["kl_sum"]), fmt(s.get("dl_same")), fmt(s.get("dl_other")), fmt(s.get("break_same")),
                            fmt(s.get("break_other")), fmt(s["residual"]) if name != "no_edit" else "-",
                            s["num_mean"], s["den_mean"])
        p = summary[model]["paired"]
        logger.info(" paired (within essay):")
        for name in names:
            logger.info("   %-16s KL sum N16-N0 %s | rec1 same-other %s | rest same-other %s", name,
                        fmt(p[name]["kl_sum_N16_minus_N0"]), fmt(p[name]["rec1_same_minus_other"]),
                        fmt(p[name]["rest_same_minus_other"]))
        if "propagation_minus_ours" in p:
            logger.info("   propagation - Unwrite r=32, KL sum: %s; at N16 minus at N0 %s",
                        {k: round(v[0], 4) for k, v in p["propagation_minus_ours"].items()}, fmt(p["gap_N16_minus_N0"]))
    out = RESULTS / f"{PREFIX}_summary.json"
    out.write_text(json.dumps(summary, indent=1) + "\n")
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
