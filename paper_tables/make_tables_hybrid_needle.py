r"""LaTeX tables for KVEraser's needle data on the hybrid Qwen3.5 models (hybrid-model section and the appendix).

Reads, under `--results` (``paths.py``), the shards written by ``unwrite/run_hybrid_needle.py``
(``hybrid_needle_{base,instruct}_ctx<N>_s<first>`` on Qwen3.5-4B-Base and Qwen3.5-4B,
``hybrid9b_needle_base_ctx<N>_s<first>`` on Qwen3.5-9B-Base) and writes to `--out`

* ``tab_hybrid_needle.tex``           Qwen3.5-4B-Base, the needle stem as the question (main text);
* ``tab_hybrid_needle_instruct.tex``  Qwen3.5-4B with KVEraser's chat prompts, scored by its strict exact match
  (appendix);
* ``tab_hybrid_needle_editors.tex``   the same with a trained KVEraser editor (appendix, see below);
* ``tab_qwen9b_needle.tex``           Qwen3.5-9B-Base, asked as the 4B base model, at 1K and 4K (appendix, bold only).

``tab_hybrid_needle_editors.tex`` (appendix) gives the chat model with a trained KVEraser editor on the attention
layers, read from ``kveval_e1/eval_niah_ctx*`` (``unwrite/run_hybrid_kveraser_eval.py --eraser e1``, editor E1 alone)
and ``kvunw_e2_r32_*/eval_niah_ctx*`` (``unwrite/run_hybrid_kveraser_unwrite.py``, editor E2 with the recurrent state
of Unwrite at r = 32 or of replay). Their conditions are attached to the items of the instruct run by id, after
checking that the record-present and replay rows of both runs agree, so that the residual of panel (c) has the
denominator of the chat-model table.

A context length enters a table only when all 100 items are present across its shards; missing lengths are
logged and left out. Metrics and intervals are those of ``make_tables_needle_qwen.py`` (2,000 bootstrap resamples
of whole items, seed 0): first generated number is the retained needle's, KVEraser's strict exact match, retained-
needle loss minus replay, and the share of the record's effect left on the target needle. The paired difference
between Unwrite and masking + propagation is logged for the text.

Marks follow ``nice_table.render``: a column is left unmarked when its closest entries differ by less than their 95%
intervals. The percentage columns print no interval; their item-bootstrap intervals (the draws of the retained-needle
loss) are attached unprinted with ``hidden``, as are the intervals of the loss columns beyond 1K. Rows of tracked
attention sit under an italic reference row in every panel. On the base model the instruction is
``base_prompts.INSTRUCTION_QUOTE``, the "Instruction-only" row of ``tab_needle``; the chat model gets KVEraser's own
forget prompt ("Instruction-only").

Usage: ``python paper_tables/make_tables_hybrid_needle.py --results results --out tables``
"""
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

import make_tables_needle_qwen as needle
from paths import RESULTS
from nice_table import BEST_NOTE, BOLD, COLOUR, Row, begin, bold, end, hidden, num, render

logger = logging.getLogger(__name__)

RUNS = RUNS_9B = RESULTS
PREFIX, PREFIX_9B = "hybrid_needle", "hybrid9b_needle"  # shard directories are <prefix>_<variant>_ctx<length>_s<first>
CONTEXTS = (1000, 2000, 4000, 8000, 16000, 32000)
CONTEXTS_9B = (1000, 4000)
ITEMS = 100
UW = needle.UW
CONDITIONS: List[Tuple[str, str]] = [
    ("factual", "Record present"), ("replay", "Replay"), ("instruction", "Instruction-only"),
    ("propagation", "Propagation"), ("attention_masking", "Attention masking"),
    # masking + propagation as a \quad sub-row under attention masking, as in every hybrid table
    ("masking_and_propagation", r"\quad + propagation"), ("delete_and_shift", "Delete-and-shift"),
    ("approx_rank16", rf"{UW} ($r{{=}}16$)"), ("approx_rank32", rf"{UW} ($r{{=}}32$)"),
    # the rank only, as a \\quad sub-row under the reference row of each panel, which names the method
    ("exact_rank8", needle.tracked_rank(8)), ("exact_rank32", needle.tracked_rank(32))]
# The base model's instruction is the quoted prompt of tab:needle (base_prompts.INSTRUCTION_QUOTE); the chat model's
# is KVEraser's own forget prompt (run_hybrid_needle.py).
INSTRUCTION = {"base": "Instruction-only", "instruct": "Instruction-only"}
REFERENCE = {"replay", "factual"}
TRACKED = ("exact_rank8", "exact_rank32")  # storage grows with the text: under the reference row of each panel
# tracked attention is a reference, and the instruction leaves the record in place: not ranked
UNRANKED = REFERENCE | {"instruction", *TRACKED}
REFERENCE_ROW = needle.TRACKED_REFERENCE  # names the method; its rows give the rank only
# Trained KVEraser editors on the chat model, in a table of their own. E1 is trained with the
# record-present recurrent state and used alone; E2 is trained with the recurrent state of replay and paired with that
# of Unwrite (r = 32) or of replay.
EDITOR_E1 = RESULTS / "kveval_e1"
EDITOR_E2 = RESULTS
EDITORS: List[Tuple[str, str]] = [("kveraser_e1", "KVEraser"),
                                  ("kveraser_e2_unwrite_rank32", rf"{UW} ($r{{=}}32$) + KVEraser"),
                                  ("kveraser_e2_replay", "Replay + KVEraser")]
EDITOR_KEYS = tuple(key for key, _ in EDITORS)
METRICS = ("loss_kept", "loss_deleted", "first_is_kept", "strict_exact_match", "has_deleted")
# Table 22 has two length columns, the 1K one widened by its intervals: fixed equal widths, at least the widest 1K entry
# (50.9pt) and enough for the section rows (41.9pt), measured at \small in XCharter.
SPEC_9B = r"@{}l w{r}{52pt} w{r}{52pt}@{}"


def load(variant: str, context: int, runs: Path = RUNS, prefix: str = PREFIX) -> List[Dict[str, Any]]:
    """All items of one variant and length, from its shards; empty if any item is missing."""
    rows: List[Dict[str, Any]] = []
    for shard in sorted(runs.glob(f"{prefix}_{variant}_ctx{context}_s*")):
        rows += needle.rows_of(shard / "results.json")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{prefix} {variant} {context}: duplicate items across shards")
    if len(rows) != ITEMS:
        logger.warning("%s %s %d: %d of %d items, left out", prefix, variant, context, len(rows), ITEMS)
        return []
    if any(row["worlds"] != rows[0]["worlds"] for row in rows):
        raise ValueError(f"{prefix} {variant} {context}: shards list the conditions in different orders")
    return rows


def editor_rows(context: int) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """{id: {condition: metrics}} of the two editor runs at one length; empty if either misses an item."""
    paths = {"e1": [EDITOR_E1 / f"eval_niah_ctx{context}"],
             "e2": sorted(EDITOR_E2.glob(f"kvunw_e2_r32_*/eval_niah_ctx{context}"))}
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for run, dirs in paths.items():
        found: Dict[str, Dict[str, Any]] = {}
        for path in dirs:
            meta = json.loads((path / "meta.json").read_text())["config"]
            assert meta["eraser"] == run and meta["task"] == "niah", path
            for row in needle.rows_of(path / "results.json"):
                if row["id"] in found:
                    raise ValueError(f"editor {run} {context}: item {row['id']} in two shards")
                found[row["id"]] = row["conditions"]
        if len(found) != ITEMS:
            logger.warning("editor %s %d: %d of %d items, block left out", run, context, len(found), ITEMS)
            return {}
        for key, conditions in found.items():
            out.setdefault(key, {}).update({f"{run}:{name}": c for name, c in conditions.items()})
    return out


def attach_editors(rows: List[Dict[str, Any]], context: int) -> List[Dict[str, Any]]:
    """The instruct rows with the editor conditions appended to their worlds, matched by item id. The record-present
    and replay rows of both editor runs must give the strict match of this run and its losses to 1e-3 nats."""
    editors = editor_rows(context)
    if not editors:
        return rows
    if set(editors) != {row["id"] for row in rows}:
        raise ValueError(f"editor runs at {context}: other items than the instruct run")
    out = []
    for row in rows:
        world, found = {name: i for i, name in enumerate(row["worlds"])}, editors[row["id"]]
        for run in ("e1", "e2"):
            for mine, theirs in (("factual", "record_present"), ("replay", "replay")):
                c = found[f"{run}:{theirs}"]
                i = world[mine]
                if c["strict_exact_match"] != row["strict_exact_match"][i] or max(
                        abs(c[m] - row[m][i]) for m in ("loss_kept", "loss_deleted")) > 1e-3:
                    raise ValueError(f"{row['id']} at {context}: {run} {theirs} differs from the instruct run")
        names = {"kveraser_e1": "e1:kveraser_e1", "kveraser_e2_unwrite_rank32": "e2:kveraser_e2_unwrite_rank32",
                 "kveraser_e2_replay": "e2:kveraser_e2_replay"}
        extra = {**row, "worlds": row["worlds"] + list(names)}
        for m in METRICS:
            extra[m] = list(row[m]) + [float(found[source][m]) for source in names.values()]
        out.append(extra)
    return out


def stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    world = {name: i for i, name in enumerate(rows[0]["worlds"])}
    arr = lambda key: np.array([row[key] for row in rows], dtype=float)  # noqa: E731
    kept, deleted = arr("loss_kept"), arr("loss_deleted")
    first, strict, has = arr("first_is_kept"), arr("strict_exact_match"), arr("has_deleted")
    replay, factual = world["replay"], world["factual"]
    residual = lambda i: needle.ratio_left(deleted[:, replay], deleted[:, factual], deleted[:, i])  # noqa: E731
    out: Dict[str, Any] = {"n": len(rows), "post": float(np.mean([row["post_tokens"] for row in rows]))}
    for key, _ in CONDITIONS + EDITORS:
        if key not in world:  # a run without this condition: the row is left out of its table
            continue
        i = world[key]
        out[key] = {"first": 100 * first[:, i].mean(), "strict": 100 * strict[:, i].mean(),
                    # item-bootstrap intervals of the two shares, used for marking only (not printed)
                    "first_ci": needle.boot_mean(100 * first[:, i]), "strict_ci": needle.boot_mean(100 * strict[:, i]),
                    "has_deleted": 100 * has[:, i].mean(),
                    "kept": needle.boot_mean(kept[:, i] - kept[:, replay]),
                    "residual": needle.boot(residual(i), len(rows))}
    a, m = world["approx_rank32"], world["masking_and_propagation"]
    out["paired"] = {"kept": needle.boot_mean(kept[:, a] - kept[:, m]),
                     "residual": needle.boot(lambda index: residual(a)(index) - residual(m)(index), len(rows)),
                     "first": needle.boot_mean(100 * (first[:, a] - first[:, m])),
                     "strict": needle.boot_mean(100 * (strict[:, a] - strict[:, m]))}
    return out


def label(context: int) -> str:
    return f"{context // 1000}K"


def panel(rows: List[Row], keys: List[str], targets: Sequence[float], styles: Sequence[str], n: int) -> List[str]:
    """Rendered rows of one panel, the tracked-attention rows (last in CONDITIONS) under the reference row. All rows
    are rendered together so that the padding of each column is shared."""
    lines = render(rows, targets, styles)
    k = sum(key in TRACKED for key in keys)
    assert all(key in TRACKED for key in keys[len(keys) - k:]), "tracked-attention rows must come last"
    return lines[:len(lines) - k] + ([r"\midrule", REFERENCE_ROW % n] if k else []) + lines[len(lines) - k:]


def unmarked(lines: List[str], width: int) -> List[int]:
    """Indices of the value columns of a rendered panel that carry no mark."""
    cells = [line.rsplit(r" \\", 1)[0].split(" & ")[1:] for line in lines if " & " in line]
    return [j for j in range(width) if not any(any(m in row[j] for m in (r"\best{", r"\second{", r"\bfseries"))
                                                 for row in cells)]


def listing(items: List[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def legend(panels: Dict[str, List[str]], style: str, width: int, lengths: List[str]) -> str:
    """Caption sentences on the marks, from what the rendered panels actually mark: the marking rule of the panels
    that carry marks, then the panels and columns left unmarked by the interval rule (as tab_tofu words it)."""
    blank = {p: unmarked(lines, width) for p, lines in panels.items()}
    marked = [p for p, cols in blank.items() if len(cols) < width]
    if not marked:
        return ("No entry is marked, since in every column the entries closest to replay differ by less than their "
                "intervals.")
    seconds = [p for p in marked if style == COLOUR and p != "(c)" and any(r"\second{" in x for x in panels[p])]
    rest = [p for p in marked if p not in seconds]
    text = (BEST_NOTE[:-1] + f" of {listing(seconds)}." + (f" Bold: closest in {listing(rest)}." if rest else "")
            if seconds else "Bold: closest to replay.")
    whole = [p for p, cols in blank.items() if len(cols) == width]
    part = [("the " + listing([lengths[j] for j in cols]) + (" column" if len(cols) == 1 else " columns") + f" of {p}")
            for p, cols in blank.items() if 0 < len(cols) < width]
    items = whole + part
    if items:
        singular = len(items) == 1 and (bool(whole) or " column " in items[0])
        subject = listing(items)
        text += (f" {subject[0].upper() + subject[1:]} {'is' if singular else 'are'} not marked, since the entries "
                 "closest to replay differ by less than their intervals.")
    return text


def table(variant: str, columns: List[Tuple[int, Dict[str, Any]]], score: str, name: str, caption: str,
          tag: str, style: str, runs: Path = RUNS, prefix: str = PREFIX, spec: str = "") -> None:
    """`style` COLOUR: bold/underlined best/second in (a) and (b), as in a main-result table; BOLD: bold only, as in
    an appendix table. Rows are the CONDITIONS present at every length; `spec` overrides the column specification."""
    width, n = len(columns), len(columns) + 1
    names = {**dict(CONDITIONS), "instruction": INSTRUCTION[variant]}

    def block(keys: List[str], value: Callable[[Dict[str, Any], str, bool], Any]) -> List[Row]:
        return [Row(names[key], tuple(value(s, key, j == 0) for j, (_, s) in enumerate(columns)), key not in UNRANKED)
                for key in keys]

    def residual(s: Dict[str, Any], key: str, _: bool) -> Any:
        point, low, high = (100 * v for v in s[key]["residual"])
        return hidden(num(point, 1), (low, high))

    keys = [key for key, _ in CONDITIONS if all(key in s for _, s in columns)]
    a_keys, b_keys = keys, [k for k in keys if k != "replay"]
    c_keys = [k for k in keys if k not in ("replay", "factual")]  # instruction kept: it can rank high in (a)-(b)
    head = block(a_keys, lambda s, key, _: hidden(num(s[key][score], 1), s[key][score + "_ci"][1:]))
    loss = block(b_keys, lambda s, key, wide: needle.ci_fixed(s[key]["kept"], 2) if wide
                 else hidden(num(s[key]["kept"][0], 2), s[key]["kept"][1:]))
    left = block(c_keys, residual)
    a = panel(head, a_keys, [s["replay"][score] for _, s in columns], [style] * width, n)
    b = panel(loss, b_keys, [0.0] * width, [style] * width, n)
    c = panel(left, c_keys, [0.0] * width, [BOLD] * width, n)
    lengths = [label(context) for context, _ in columns]
    title = {"first": r"First generated number is the retained needle's (\%)", "strict": r"Strict exact match (\%)"}[score]
    marks = legend({"(a)": a, "(b)": b, "(c)": c}, style, width, lengths)
    # [tp]: the table is nearly a page tall, above \topfraction; with [t] alone it waits for \clearpage and holds
    # back every later table.
    lines = [r"\begin{table}[tp]", r"\centering", r"\small", rf"\caption{{{caption} {marks}}}", rf"\label{{{tag}}}",
             *begin(spec or "@{}l" + "r" * width + "@{}", 2),
             rf" & \multicolumn{{{width}}}{{c}}{{{bold('Context length')}}} \\", rf"\cmidrule(l){{2-{n}}}",
             r"\textbf{Method} & " + " & ".join(bold(x) for x in lengths) + r" \\", r"\midrule",
             rf"\multicolumn{{{n}}}{{@{{}}l}}{{\textit{{(a) {title} \dirreplay}}}} \\", *a,
             r"\midrule", rf"\multicolumn{{{n}}}{{@{{}}l}}{{\textit{{(b) Retained-needle loss increase over replay "
             r"(nats/token) \dirzero}} \\", *b,
             r"\midrule", rf"\multicolumn{{{n}}}{{@{{}}l}}{{\textit{{(c) Target-needle residual (\%) \dirzero}}}} \\",
             *c,
             *end(), r"\end{table}"]
    lines.insert(0, f"% Generated by paper_tables/make_tables_hybrid_needle.py from {prefix}_{variant}_ctx*. "
                    "Do not edit by hand.")
    needle.write(name, lines)


def log(variant: str, columns: List[Tuple[int, Dict[str, Any]]]) -> None:
    for context, s in columns:
        p = s["paired"]
        logger.info("%s %s (mean %.0f tokens after the record): Unwrite r=32 minus masking + propagation: kept %+.3f "
                    "[%+.3f, %+.3f], residual %+.2f [%+.2f, %+.2f] points, first-kept %+.0f [%+.0f, %+.0f], strict %+.0f "
                    "[%+.0f, %+.0f]", variant, label(context), s["post"], *p["kept"], *(100 * v for v in p["residual"]),
                    *p["first"], *p["strict"])
        for key, name in CONDITIONS + EDITORS:
            if key not in s:
                continue
            c = s[key]
            logger.info("   %-22s first %5.1f [%5.1f, %5.1f] strict %5.1f [%5.1f, %5.1f] has-deleted %5.1f kept %+.3f "
                        "residual %6.1f%%", key, c["first"], *c["first_ci"][1:], c["strict"], *c["strict_ci"][1:],
                        c["has_deleted"], c["kept"][0], 100 * c["residual"][0])


INTERVAL_B = r"(b)~At 1K, the half-width of the 95\% interval in parentheses, omitted where it rounds to zero."


def log_editors(columns: List[Tuple[int, Dict[str, Any]]]) -> None:
    """The editor rows: ranges over the lengths of the strict match and the target-needle residual."""
    if not all("kveraser_e1" in s for _, s in columns):
        return
    for key, _ in EDITORS:
        strict = [s[key]["strict"] for _, s in columns]
        left = [100 * s[key]["residual"][0] for _, s in columns]
        logger.info("editor %-28s strict %.0f to %.0f%%, target-needle residual %.1f to %.1f%%", key, min(strict),
                    max(strict), min(left), max(left))
    gap = max(abs(100 * (s["kveraser_e2_unwrite_rank32"][m][0] - s["kveraser_e2_replay"][m][0]))
              if m == "residual" else abs(s["kveraser_e2_unwrite_rank32"][m] - s["kveraser_e2_replay"][m])
              for _, s in columns for m in ("residual", "strict", "first"))
    logger.info("editor E2: Unwrite r=32 against replay, largest difference %.2f points", gap)
    assert gap < 0.1, "E2 with the recurrent state of Unwrite and of replay differ by 0.1 points or more"


def table_editors(columns: List[Tuple[int, Dict[str, Any]]]) -> None:
    """The editor rows in the three panels of tab_hybrid_needle_instruct. No row is ranked, so nothing is marked."""
    width, n = len(columns), len(columns) + 1

    def block(value: Callable[[Dict[str, Any], str, bool], Any]) -> List[Row]:
        return [Row(name, tuple(value(s, key, j == 0) for j, (_, s) in enumerate(columns)), False)
                for key, name in EDITORS]

    def residual(s: Dict[str, Any], key: str, _: bool) -> Any:
        point, low, high = (100 * v for v in s[key]["residual"])
        return hidden(num(point, 1), (low, high))

    a = render(block(lambda s, key, _: hidden(num(s[key]["strict"], 1), s[key]["strict_ci"][1:])),
               [s["replay"]["strict"] for _, s in columns], [BOLD] * width)
    b = render(block(lambda s, key, wide: needle.ci_fixed(s[key]["kept"], 2) if wide
                     else hidden(num(s[key]["kept"][0], 2), s[key]["kept"][1:])), [0.0] * width, [BOLD] * width)
    c = render(block(residual), [0.0] * width, [BOLD] * width)
    lengths = [label(context) for context, _ in columns]
    caption = (r"KVEraser needle data on Qwen3.5-4B with a trained KVEraser editor on the attention layers, asked and "
               r"scored as in \cref{tab:hybrid-needle-instruct}. " + INTERVAL_B + r" The editor is trained for this "
               r"model (\cref{app:kveraser-editors}), and the rows are not ranked.")
    lines = [r"\begin{table}[htp]", r"\centering", r"\small", rf"\caption{{{caption}}}",
             r"\label{tab:hybrid-needle-editors}", *begin("@{}l" + "r" * width + "@{}", 2),
             rf" & \multicolumn{{{width}}}{{c}}{{{bold('Context length')}}} \\", rf"\cmidrule(l){{2-{n}}}",
             r"\textbf{Method} & " + " & ".join(bold(x) for x in lengths) + r" \\", r"\midrule",
             rf"\multicolumn{{{n}}}{{@{{}}l}}{{\textit{{(a) Strict exact match (\%) \dirreplay}}}} \\", *a,
             r"\midrule", rf"\multicolumn{{{n}}}{{@{{}}l}}{{\textit{{(b) Retained-needle loss increase over replay "
             r"(nats/token) \dirzero}} \\", *b,
             r"\midrule", rf"\multicolumn{{{n}}}{{@{{}}l}}{{\textit{{(c) Target-needle residual (\%) \dirzero}}}} \\",
             *c, *end(), r"\end{table}"]
    lines.insert(0, "% Generated by paper_tables/make_tables_hybrid_needle.py from kveval_e1/eval_niah_ctx*, "
                    "kvunw_e2_r32_*/eval_niah_ctx* and hybrid_needle_instruct_ctx*. Do not edit by hand.")
    needle.write("tab_hybrid_needle_editors.tex", lines)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for variant in ("base", "instruct"):
        columns = [(c, stats(rows)) for c in CONTEXTS if (rows := load(variant, c))]
        log(variant, columns)
        if variant == "base":
            table(variant, columns, "first", "tab_hybrid_needle.tex",
                  r"KVEraser needle data on Qwen3.5-4B-Base, asked as in \cref{tab:needle}. " + INTERVAL_B +
                  r" Instruction-only, which leaves the record in place, is not ranked.", "tab:hybrid-needle",
                  COLOUR)
        else:
            table(variant, columns, "strict", "tab_hybrid_needle_instruct.tex",
                  r"KVEraser needle data on Qwen3.5-4B with KVEraser's chat prompts. (a)~Strict exact match of "
                  r"KVEraser. " + INTERVAL_B + r" Instruction-only, which leaves the record in place, is not ranked.",
                  "tab:hybrid-needle-instruct", BOLD)
            editors = [(c, stats(attach_editors(load(variant, c), c))) for c in CONTEXTS]
            log_editors(editors)
            table_editors(editors)
    # Qwen3.5-9B-Base (appendix): the base-model probe at 1K and 4K, bold only.
    columns = [(c, stats(rows)) for c in CONTEXTS_9B if (rows := load("base", c, RUNS_9B, PREFIX_9B))]
    log("9B base", columns)
    table("base", columns, "first", "tab_qwen9b_needle.tex",
          r"KVEraser needle data on Qwen3.5-9B-Base, asked and scored as in \cref{tab:hybrid-needle}. " + INTERVAL_B +
          r" Instruction-only, which leaves the record in place, is not ranked. Tracked attention uses $r{=}8$ and "
          r"$32$, the ranks of the needle protocol; the rank selected for this model, $r{=}16$, was not run on the "
          r"needle data.", "tab:qwen9b-needle", BOLD, RUNS_9B, PREFIX_9B, SPEC_9B)


if __name__ == "__main__":
    main()
