"""Write the small CSV files behind the pgfplots figures of the paper.

Reads finished experiment outputs under `--results` only (no model runs) and writes, into `--figure-data`
(``paths.py``):

* ``rank_answer.csv`` / ``rank_state.csv`` / ``rank_propagation.csv`` (fig:rank):
  TOFU test split, answer residual (%) and state residual against the number
  of directions per head ``r`` (truncation every 64 tokens), with the 95%
  whole-context bootstrap interval already stored in ``summary.json``, and the
  propagation state residual as a reference level.
* ``length.csv`` / ``length_ci.csv`` (fig:length): GDN 1.3B length scan.
  ``length.csv`` is shared with another script; it is only written when it does
  not exist yet, otherwise it is checked against ``summary.json``.
* ``forcing_<model>.csv`` / ``forcing_ratio.csv`` (fig:forcing): KVEraser 1K
  needle data, per-token forcing aligned at the start of the later sentence,
  normalised per item by its mean forcing outside that sentence.
* ``forcing_layers_<model>_<condition>.csv`` (fig:forcing, heatmaps): each layer's
  part of that forcing, layer x token, same key and different key.

The later sentence's position comes from ``needle_span.later_span``: the stored start
is one token late (see that module).

Usage::

    python paper_tables/make_figure_data.py --results results
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from needle_span import key_spans, later_span
from paths import FIGURE_DATA, RESULTS

logger = logging.getLogger(__name__)

OUT = FIGURE_DATA
TOFU_DIR = RESULTS
LENGTH_DIR = RESULTS / "formal_length_gdn1300m"

MODELS: Tuple[Tuple[str, str, str], ...] = (
    ("gla", "gla340m", "GLA 340M"),
    ("gdn340", "gdn340m", "GDN 340M"),
    ("gdn1300", "gdn1300m", "GDN 1.3B"),
)
RANKS: Tuple[int, ...] = (8, 16, 32, 64)
SUFFIXES: Tuple[str, ...] = ("128", "1024")
LENGTHS: Tuple[str, ...] = ("1024", "2048", "4096", "8192", "16384")
LENGTH_HEADER: List[str] = ["length", "gap", "r16", "r32", "r64", "propagation", "state_r32", "state_propagation"]
FORCING_BEFORE, FORCING_AFTER = 16, 40  # plotted tokens before / after the later-sentence start (as the heatmaps)


def _load(path: Path) -> Dict:
    """Read one JSON file."""
    try:
        with path.open() as handle:
            return json.load(handle)
    except FileNotFoundError:
        logger.error("Missing result file: %s", path)
        raise


def _write(name: str, header: Sequence[str], rows: Sequence[Sequence[object]]) -> Path:
    """Write one CSV into the figure data folder."""
    path = OUT / name
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    logger.info("wrote %s (%d rows)", path, len(rows))
    return path


def _fmt(value: float, digits: int = 4) -> str:
    """Compact fixed-point text for a CSV cell (NaN becomes 'nan', which pgfplots skips)."""
    return "nan" if not np.isfinite(value) else f"{value:.{digits}f}"


# --------------------------------------------------------------------------- fig:rank
def rank_tables() -> None:
    """Answer and state residual against r, TOFU test split, three models, two suffix lengths."""
    summaries = {key: _load(TOFU_DIR / f"formal_test_{folder}" / "summary.json") for key, folder, _ in MODELS}
    columns = [f"{key}_{suffix}" for key, _, _ in MODELS for suffix in SUFFIXES]
    header = ["r"] + [f"{c}{tail}" for c in columns for tail in ("", "_lo", "_hi")]
    for metric, scale, name in (("residual", 100.0, "rank_answer.csv"), ("state_residual_aggregate", 1.0, "rank_state.csv")):
        rows = []
        for rank in RANKS:
            row: List[str] = [str(rank)]
            for key, _, _ in MODELS:
                for suffix in SUFFIXES:
                    point, low, high = summaries[key][suffix]["worlds"][f"rank{rank}_every64"][metric]
                    row += [_fmt(point * scale), _fmt(low * scale), _fmt(high * scale)]
            rows.append(row)
        _write(name, header, rows)
    for key, _, label in MODELS:
        for suffix in SUFFIXES:
            worlds = summaries[key][suffix]["worlds"]
            answer = [f"{worlds[f'rank{r}_every64']['residual'][0] * 100:.2f}" for r in RANKS]
            state = [f"{worlds[f'rank{r}_every64']['state_residual_aggregate'][0]:.3f}" for r in RANKS]
            propagation = worlds["propagation"]
            logger.info("%-8s suffix %-4s n=%d answer%% r8..64 %s | state %s | propagation answer %.2f%% state %.3f",
                        label, suffix, summaries[key][suffix]["episodes"], answer, state,
                        propagation["residual"][0] * 100, propagation["state_residual_aggregate"][0])
    # Propagation is independent of r: two rows spanning the x range give a horizontal level.
    propagation_rows = []
    for x in (6.0, 85.0):
        propagation_rows.append([str(x)] + [_fmt(summaries[key][suffix]["worlds"]["propagation"]["state_residual_aggregate"][0])
                                          for key, _, _ in MODELS for suffix in SUFFIXES])
    _write("rank_propagation.csv", ["r"] + columns, propagation_rows)
    difference_rank(summaries)


def difference_rank(summaries: Dict[str, Dict]) -> None:
    """Directions per head the best truncation of the true state difference needs (logged, for the caption).

    `rank_for_1pct_tail` is the smallest rank whose discarded tail has at most 1e-4 of the energy (1% relative
    Frobenius error); `rank_for_10pct_tail` allows 1e-2 of the energy (10% relative error, 99% of the energy).
    Both are averaged over all heads of all layers per context, then over contexts.
    """
    for key, folder, label in MODELS:
        rows = _load(TOFU_DIR / f"formal_test_{folder}" / "results.json")["rows"]
        for suffix in SUFFIXES:
            chosen = [row for row in rows if str(row["suffix_length"]) == suffix]
            tight = np.mean([row["rank_for_1pct_tail"]["mean"] for row in chosen])
            loose = np.mean([row["rank_for_10pct_tail"]["mean"] for row in chosen])
            logger.info("%-8s suffix %-4s directions for 1%% Frobenius error (99.99%% energy) %.1f, "
                        "for 10%% error (99%% energy) %.1f  [n=%d]", label, suffix, tight, loose, len(chosen))


# --------------------------------------------------------------------------- fig:length
def length_tables() -> None:
    """GDN 1.3B length scan: residuals (%), state residuals and the record-present gap (nats)."""
    summary = _load(LENGTH_DIR / "summary.json")
    rows, ci_rows = [], []
    for length in LENGTHS:
        part = summary[length]
        worlds = part["worlds"]
        res = lambda world: [v * 100 for v in worlds[world]["residual"]]
        state = lambda world: worlds[world]["state_residual_aggregate"]
        gap = [-v for v in part["factual_minus_replay_loss"]]  # record present minus replay, positive
        values = {"gap": gap, "r16": res("rank16_every64"), "r32": res("rank32_every64"), "r64": res("rank64_every64"),
                  "propagation": res("propagation"), "state_r32": state("rank32_every64"),
                  "state_propagation": state("propagation")}
        rows.append([length] + [_fmt(values[name][0]) for name in LENGTH_HEADER[1:]])
        # Bootstrap interval of the gap is [-high, -low] after the sign flip.
        values["gap"] = [gap[0], gap[2], gap[1]]
        ci_rows.append([length] + [_fmt(values[name][i]) for name in LENGTH_HEADER[1:] for i in (1, 2)])
        logger.info("length %5s n=%d gap %.2f | r16 %.1f%% r32 %.1f%% r64 %.2f%% propagation %.1f%% | state r32 %.3f propagation %.3f",
                    length, part["episodes"], gap[0], values["r16"][0], values["r32"][0], values["r64"][0],
                    values["propagation"][0], values["state_r32"][0], values["state_propagation"][0])
    _write("length_ci.csv", ["length"] + [f"{n}_{t}" for n in LENGTH_HEADER[1:] for t in ("lo", "hi")], ci_rows)
    shared = OUT / "length.csv"
    if not shared.exists():
        _write("length.csv", LENGTH_HEADER, rows)
        return
    with shared.open() as handle:
        existing = list(csv.reader(handle))
    if existing[0] != LENGTH_HEADER:
        logger.warning("length.csv exists with header %s; left untouched", existing[0])
        return
    worst = max(abs(float(a) - float(b)) for old, new in zip(existing[1:], rows) for a, b in zip(old, new))
    logger.info("length.csv already exists (largest difference from summary.json: %.3g); left untouched", worst)


# --------------------------------------------------------------------------- fig:forcing
def _aligned(rows: List[Dict], condition: str) -> Tuple[np.ndarray, np.ndarray]:
    """Forcing per item aligned at the later-sentence start and normalised by its mean outside the sentence.

    Returns the aligned matrix (items x offsets, NaN where an item has no token) and the per-item
    ratio of mean forcing inside the later sentence to mean forcing outside it.
    """
    width = FORCING_BEFORE + FORCING_AFTER + 1
    aligned = np.full((len(rows), width), np.nan)
    ratios = np.empty(len(rows))
    for i, row in enumerate(rows):
        forcing = np.asarray(row["forcing_aggregate"], dtype=float)
        if len(forcing) != row["post_tokens"]:
            raise ValueError(f"forcing length {len(forcing)} != post_tokens {row['post_tokens']}")
        start, end = later_span(row, condition)
        inside = np.zeros(len(forcing), dtype=bool)
        inside[start:end] = True
        outside_mean = forcing[~inside].mean()
        ratios[i] = forcing[inside].mean() / outside_mean
        lo, hi = max(0, start - FORCING_BEFORE), min(len(forcing), start + FORCING_AFTER + 1)
        aligned[i, lo - start + FORCING_BEFORE: hi - start + FORCING_BEFORE] = forcing[lo:hi] / outside_mean
    return aligned, ratios


LAYER_DIR = RESULTS
LAYER_BEFORE, LAYER_AFTER = 16, 40  # heatmap window around the later-sentence start


def forcing_layer_tables() -> None:
    """Each layer's part of the forcing around the later sentence (layer x token heatmap), same and different key.

    For every item, layer l and token t: sqrt(forcing_l(t)^2 / sum over layers of difference_l(t)^2), divided by the
    item's mean pooled forcing outside the later sentence. Over layers the squares add up to the square of the item's
    curve in fig:forcing. Cells are medians over items. The pooled forcing rebuilt from the per-layer squares must equal
    the run's own `forcing_aggregate`. Also logs, from the pooled curve, the mean over the key's tokens and over the
    other tokens of the sentence (medians over items), and the share of the squared forcing inside the sentence that
    comes from the upper half of the layers.
    """
    offsets = np.arange(-LAYER_BEFORE, LAYER_AFTER + 1)
    for key, folder, _ in MODELS:
        for condition in ("samekey", "diffkey"):
            rows = _load(LAYER_DIR / f"kv_layers_{condition}_ctx1000_{folder}" / "results.json")["rows"]
            keys = key_spans(condition)
            windows, on_key, off_key, upper = [], [], [], []
            for row in rows:
                f = np.asarray(row["forcing_per_layer_sq"], dtype=float)  # tokens x layers
                s = np.asarray(row["difference_per_layer_sq"], dtype=float).sum(1)
                pooled = np.sqrt(f.sum(1) / np.maximum(s, 1e-300))
                check = np.abs(pooled - np.asarray(row["forcing_aggregate"])) / np.maximum(np.abs(pooled), 1e-12)
                if check.max() > 1e-3:
                    raise ValueError(f"{folder}/{condition}: per-layer squares do not rebuild the aggregate ({check.max():.2e})")
                start, end = later_span(row, condition)
                inside = np.zeros(len(f), dtype=bool)
                inside[start:end] = True
                scale = pooled[~inside].mean()
                part = np.sqrt(f / np.maximum(s, 1e-300)[:, None]) / scale
                window = np.full((len(offsets), f.shape[1]), np.nan)
                lo, hi = max(0, start - LAYER_BEFORE), min(len(f), start + LAYER_AFTER + 1)
                window[lo - start + LAYER_BEFORE: hi - start + LAYER_BEFORE] = part[lo:hi]
                windows.append(window)
                k0, k1 = keys[row["id"]]
                sentence = pooled[start:end] / scale
                on_key.append(sentence[k0:k1].mean())
                off_key.append(np.concatenate([sentence[:k0], sentence[k1:]]).mean())
                upper.append(f[inside, f.shape[1] // 2:].sum() / f[inside].sum())
            cells = np.nanmedian(np.stack(windows), 0)
            # Layer outer, offset inner: the order pgfplots' `matrix plot*` reads with `mesh/cols` = number of offsets.
            out = [[int(o), layer, _fmt(cells[i, layer], 4)] for layer in range(cells.shape[1]) for i, o in enumerate(offsets)]
            _write(f"forcing_layers_{key}_{condition}.csv", ["offset", "layer", "part"], out)
            logger.info("%s %s: %d items, %d layers; layer-0 max %.1e, max cell %.2f (99th pct %.2f); "
                        "pooled forcing/outside on the key %.2f, rest of the sentence %.2f; upper-half share inside %.3f",
                        folder, condition, len(rows), cells.shape[1], float(np.nanmax(cells[:, 0])), float(np.nanmax(cells)),
                        float(np.nanpercentile(cells, 99)), float(np.median(on_key)), float(np.median(off_key)),
                        float(np.median(upper)))


def forcing_tables() -> None:
    """Median and interquartile range of the aligned forcing, same-key and different-key, per model."""
    offsets = np.arange(-FORCING_BEFORE, FORCING_AFTER + 1)
    ratio_rows = []
    for key, folder, label in MODELS:
        columns: Dict[str, np.ndarray] = {}
        summary: List[str] = [key]
        spans: List[int] = []
        for condition, short in (("samekey", "same"), ("diffkey", "diff")):
            rows = _load(TOFU_DIR / f"kv_ctrl_{condition}_ctx1000_{folder}" / "results.json")["rows"]
            if not all("forcing_aggregate" in row and "later_span" in row for row in rows):
                raise KeyError(f"{condition}/{folder}: rows without forcing_aggregate or later_span")
            aligned, ratios = _aligned(rows, condition)
            columns[f"{short}_med"] = np.nanmedian(aligned, axis=0)
            columns[f"{short}_q25"] = np.nanpercentile(aligned, 25, axis=0)
            columns[f"{short}_q75"] = np.nanpercentile(aligned, 75, axis=0)
            columns[f"{short}_n"] = np.sum(~np.isnan(aligned), axis=0).astype(float)
            q25, med, q75 = np.percentile(ratios, [25, 50, 75])
            summary += [_fmt(med, 2), _fmt(q25, 2), _fmt(q75, 2)]
            spans += [later_span(row, condition)[1] - later_span(row, condition)[0] for row in rows]
            logger.info("%-8s %-7s n=%d inside/outside forcing ratio: median %.2f (IQR %.2f-%.2f); peak of median profile %.1f",
                        label, condition, len(rows), med, q25, q75, np.nanmax(columns[f"{short}_med"]))
        summary.append(str(int(np.median(spans))))
        ratio_rows.append(summary)
        names = ["same_med", "same_q25", "same_q75", "diff_med", "diff_q25", "diff_q75"]
        rows_out = [[str(o)] + [_fmt(columns[n][j], 3) for n in names] + [str(int(min(columns["same_n"][j], columns["diff_n"][j])))]
                    for j, o in enumerate(offsets)]
        _write(f"forcing_{key}.csv", ["offset"] + names + ["n"], rows_out)
        logger.info("%-8s items per offset: %d-%d; later-sentence length median %d tokens (range %d-%d)",
                    label, int(columns["same_n"].min()), int(columns["same_n"].max()), int(np.median(spans)), min(spans), max(spans))
    _write("forcing_ratio.csv", ["model", "same_med", "same_q25", "same_q75", "diff_med", "diff_q25", "diff_q75", "span_len"],
           ratio_rows)


def main() -> None:
    """Write every figure table."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    rank_tables()
    length_tables()
    forcing_tables()
    forcing_layer_tables()


if __name__ == "__main__":
    main()
