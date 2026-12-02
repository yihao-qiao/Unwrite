r"""Write the model and TOFU tables of the paper from saved result files.

Reads (never writes), under `--results` (``paths.py``):

* ``formal_test_{gla340m,gdn340m,gdn1300m}/summary.json`` and ``summary_without_flawed.json``, written by
  ``unwrite/analyze_formal_retraction.py`` (test split, 40 contexts per model), and their ``results.json``;
* ``formal_length_gdn1300m/summary.json`` (length scan, GDN 1.3B, 100 contexts);
* ``wtrunc2_cal_{gla340m,gdn340m,gdn1300m}/results.json`` (plain vs readout-weighted truncation, calibration split),
  for which the residual effect is recomputed exactly as ``analyze_formal_retraction.py`` computes it,
  ``wtrunc_upper_cal_*/results.json`` (only the upper half of the recurrent layers weighted, the lower half truncated
  plainly; the second block of tab_weighted) and ``wtrunc_probe_cal_*/results.json`` (every layer weighted with the
  second moment of the queries of the probe question and its answer, an oracle; the third block);

and, in the package, ``runs/tofu_formal/selection.json`` (``unwrite/select_configuration.py``) and
``paper_tables/model_configs/*_config.json``: copies of each checkpoint's Hugging Face ``config.json`` from
``https://huggingface.co/<repo>/raw/<revision>/config.json`` with the repositories and revisions in ``CHECKPOINTS``.

Writes ``tab_{models,tofu,tofu_full_*,tofu_paraphrase,interval,length,weighted,selection}.tex`` to `--out` and
``length.csv`` to `--figure-data`, and logs every table it writes. Values the paper quotes are checked against the
recomputed ones; a mismatch is logged as a warning and never changes what is written.

The appendix tables give each membership-inference AUC as Delta AUC, its relative difference from the AUC of replay in
percent, as MUSE (Shi et al., arXiv 2407.06460) gives its PrivLeak. The AUCs are recomputed from
``formal_test_*/results.json`` with the functions of ``unwrite/analyze_formal_retraction.py`` and checked against
its summary; the interval of each difference is paired (2,000 resamples of whole contexts, seed 0, the AUC of the
method and that of replay computed on the same resample).

Style (after MemFold, arXiv 2609.36435; macros in ``paper_tables/macros.tex``): NiceTabular preceded by \tablestyle,
bold header labels, reference rows first and Unwrite rows last, rows shaded by ``nice_table.shade``. Marks follow
``nice_table.render``: the main table (tab_tofu) and its paraphrase repeat (tab_tofu_paraphrase) mark the closest and
second closest to replay with \best/\second, the appendix tables bold the closest; a column is left unmarked when its
closest entries differ by less than their 95% intervals, which are attached to every ranked cell from the summaries
(printed or not, ``nice_table.hidden``).

Usage: ``python paper_tables/make_tables_tofu.py --results results --out tables``
"""
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from nice_table import BOLD, COLOUR, PLAIN, Cell, Row, fmt, hidden, num, render, shade
from paths import CODE, FIGURE_DATA, RESULTS, RUNS, TABLES

sys.path.insert(0, str(CODE))
from analyze_formal_retraction import auc, candidate_score  # noqa: E402  (the AUCs of summary.json)

logger = logging.getLogger(__name__)

CONFIGS = Path(__file__).resolve().parent / "model_configs"
FORMAL = LATE = UPPER = RESULTS
LENGTH_CSV = FIGURE_DATA / "length.csv"

MODELS = (("gla340m", "GLA 340M"), ("gdn340m", "GDN 340M"), ("gdn1300m", "GDN 1.3B"))
SUFFIXES = ("128", "1024")
# Rows of tab_models only; the TOFU tables use MODELS. The chat model Qwen3.5-4B (revision 851bf6e8..., used in the
# instruct experiments) has no row of its own.
CHECKPOINTS = (("gla340m", "GLA 340M", "m-a-p/340M-20B-GLA-pure-baseline", "c59b1ec11520f15c69c8db04b596bd1ec9ed32ae", "340M"),
               ("gdn340m", "GDN 340M", "m-a-p/340M-20B-GatedDeltaNet-pure-baseline", "14661a98768e1f5d5493ff7b18f2d6809717a4c8",
                "340M"),
               ("gdn1300m", "GDN 1.3B", "m-a-p/1.3B-100B-GatedDeltaNet-pure", "930ed6ae4ac629c86cb9855bb3dcb0a0974a29aa", "1.3B"),
               ("qwen35_4b", "Qwen3.5-4B-Base", "Qwen/Qwen3.5-4B-Base", "57370f0ea82c3cca33558a95212e032c344e5fd5", "4B"),
               ("qwen35_9b", "Qwen3.5-9B-Base", "Qwen/Qwen3.5-9B-Base", "68c46c4b3498877f3ef123c856ecfde50c39f404", "9B"))
UNWRITE = r"\UnwriteTab{} ($r{=}%d$)"
REFERENCES = ("factual", "replay")
MAIN_WORLDS = (("factual", "Record present"), ("replay", "Replay"), ("instruction_quote", "Instruction-only (quote)"),
               ("instruction_neutral", "Instruction-only (neutral)"), ("subtraction", "Subtraction"),
               ("propagation", "Propagation")) + tuple(
    (f"rank{rank}_every64", UNWRITE % rank) for rank in (16, 32, 64))
# The appendix tables set the three instructions as \quad sub-rows of a row "Instruction", so that no label wraps.
INSTRUCTION = "Instruction-only"
FULL_WORLDS = MAIN_WORLDS[:2] + (("instruction_quote", r"\quad Quote"), ("instruction_reference", r"\quad Question only"),
                                 ("instruction_neutral", r"\quad Neutral")) + MAIN_WORLDS[4:]
assert [w for w, _ in MAIN_WORLDS[2:4]] == ["instruction_quote", "instruction_neutral"]
STATE_WORLDS = tuple(world for world in MAIN_WORLDS if world[0] in ("subtraction", "propagation")
                     or world[0].startswith("rank"))
SUFFIX_NOTE = "128 and 1024: tokens after the record."
RULE_NOTE = "a column is not marked where its closest entries differ by less than their 95\\% intervals."

# Rounded values the paper quotes, checked against the files.
EXPECTED_TOFU = {("gla340m", "rank32_every64"): (0.9, 1.1), ("gdn340m", "rank32_every64"): (0.8, 0.9),
                 ("gdn1300m", "rank32_every64"): (0.8, 0.7), ("gla340m", "propagation"): (0.2, -0.6),
                 ("gdn340m", "propagation"): (0.2, 0.1), ("gdn1300m", "propagation"): (0.1, -0.3),
                 ("gla340m", "subtraction"): (-19.9, -110.9)}
EXPECTED_STATE_1024 = {("gla340m", "rank32_every64"): 0.160, ("gdn340m", "rank32_every64"): 0.215,
                       ("gdn1300m", "rank32_every64"): 0.321, ("gla340m", "propagation"): 0.419,
                       ("gdn340m", "propagation"): 0.318, ("gdn1300m", "propagation"): 0.451}
EXPECTED_LENGTH = {"gap": (1.39, 1.30, 1.13, 0.81, 0.38), "rank16_every64": (3.4, 3.1, 3.2, 4.1, 7.0),
                   "rank32_every64": (0.7, 0.6, 0.6, 0.9, 1.6), "rank64_every64": (0.1, 0.1, 0.1, 0.2, 0.3),
                   "propagation": (-0.1, -0.2, -0.3, -0.5, -1.5),
                   "state_rank32_every64": (0.33, 0.35, 0.38, 0.41, 0.44),
                   "state_propagation": (0.46, 0.49, 0.55, 0.60, 0.66)}
EXPECTED_WEIGHTED = {"gla340m": ((13.4, 40.6, 3.8, 10.5, 0.8, 1.9), (11.8, 27.4, 4.7, 9.9, 1.0, 2.6)),
                     "gdn340m": ((22.7, 36.9, 4.5, 6.4, 0.7, 0.7), (15.3, 28.0, 4.0, 6.6, 0.7, 1.1)),
                     "gdn1300m": ((40.8, 49.2, 7.6, 11.0, 0.9, 0.9), (30.3, 41.3, 4.9, 7.4, 0.8, 1.0))}
EXPECTED_UPPER = {"gla340m": ((13.4, 40.7, 3.8, 10.6, 0.8, 2.0), (11.8, 27.4, 4.7, 9.9, 1.0, 2.6)),
                  "gdn340m": ((22.7, 34.3, 4.5, 6.1, 0.7, 0.7), (15.3, 26.7, 4.0, 6.5, 0.7, 1.1)),
                  "gdn1300m": ((40.8, 44.3, 7.6, 8.5, 0.9, 0.9), (30.3, 35.4, 4.9, 6.0, 0.8, 0.9))}
EXPECTED_PROBE = {"gla340m": ((13.4, 38.2, 3.8, 10.0, 0.8, 1.9), (11.8, 24.7, 4.7, 9.3, 1.0, 2.5)),
                  "gdn340m": ((22.7, 31.0, 4.5, 5.0, 0.7, 0.6), (15.3, 22.5, 4.0, 5.2, 0.7, 0.9)),
                  "gdn1300m": ((40.8, 43.3, 7.6, 8.2, 0.9, 0.7), (30.3, 35.4, 4.9, 5.7, 0.8, 0.8))}


def head(text: str) -> str:
    """Bold header label, math included."""
    return "{\\bfseries\\boldmath " + text + "}"


def stack(*lines: str) -> str:
    """A bold header cell set on several lines, bottom-aligned."""
    return r"\begin{tabular}[b]{@{}c@{}}" + r"\\ ".join(head(line) for line in lines) + r"\end{tabular}"


def span(width: int, text: str, align: str = "c") -> str:
    return f"\\multicolumn{{{width}}}{{{align}}}{{{text}}}"


def section(width: int, title: str) -> str:
    """Italic section row, shaded by `nice_table.shade`."""
    return span(width, f"\\textit{{{title}}}", "@{}l") + r" \\"


def check(name: str, value: float, expected: float, digits: int) -> None:
    if fmt(value, digits) != fmt(expected, digits):
        logger.warning("MISMATCH %s: files give %s (%.6g), report gives %s", name, fmt(value, digits), value,
                       fmt(expected, digits))


def cell(entry: Dict[str, Any], key: str, scale: float, digits: int, printed: bool = False) -> Cell:
    """Point estimate of `key` with the half-width of its 95% interval attached for marking; the half-width is printed
    in parentheses only if `printed` and it does not round to zero. "--" where the metric is undefined."""
    if key not in entry:
        return Cell("--")
    point, low, high = (scale * v for v in entry[key])
    if printed and float(fmt((high - low) / 2, digits)) != 0:
        return num(point, digits, (low, high))
    return hidden(num(point, digits), (low, high))


def aligned(blocks: Sequence[Sequence[Row]]) -> List[List[Row]]:
    """The rows of several blocks of one table with their printed half-widths set to a common width per column.

    `nice_table.render` pads a cell without a half-width by an invisible copy of the first one printed, which lines up
    the points only if all half-widths have as many digits. Here a shorter half-width gets invisible digits before its
    parenthesis and a cell without one an invisible copy of the widest, over all blocks, so that every point of a
    right-aligned column ends at the same place. The suffixes no longer start with " (", so `render` adds no padding
    of its own; marks are unaffected, since they use `Cell.half`.
    """
    rows = [row for block in blocks for row in block]
    widest = []
    for j in range(len(rows[0].cells)):
        shown = [row.cells[j].suffix for row in rows if row.cells[j].suffix.startswith(" (")]
        widest.append(max(shown, key=len) if shown else "")

    def pad(c: Cell, wide: str) -> Cell:
        if not wide:
            return c
        if c.suffix.startswith(" ("):
            extra = len(wide) - len(c.suffix)
            return Cell(c.text, c.value, (rf"\phantom{{{'0' * extra}}}" if extra else "{}") + c.suffix, c.half)
        return Cell(c.text, c.value, rf"\phantom{{{wide}}}" + c.suffix, c.half)

    return [[Row(row.label, tuple(pad(c, wide) for c, wide in zip(row.cells, widest)), row.ranked) for row in block]
            for block in blocks]


def write_table(name: str, label: str, caption: str, spec: str, header_rows: int, body: List[str], sources: str,
                before: str = "", size: str = r"\small", placement: str = "t") -> None:
    """One table float, caption above, in the MemFold style; rows shaded by `nice_table.shade` (no header band)."""
    band = "1" if header_rows == 1 else f"1-{header_rows}"
    tabular = [rf"\begin{{NiceTabular}}{{{spec}}}", r"\CodeBefore", rf"\rowcolor{{tableheader}}{{{band}}}", r"\Body",
               r"\toprule", *body, r"\bottomrule", r"\end{NiceTabular}"]
    lines = [f"% Generated by paper_tables/make_tables_tofu.py from {sources}. Do not edit by hand.",
             rf"\begin{{table}}[{placement}]", r"\centering", size, before,
             rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\tablestyle", *tabular, r"\end{table}"]
    text = shade("\n".join(line for line in lines if line) + "\n")
    (TABLES / name).write_text(text)
    logger.info("\n=== %s (%s)\n%s", name, label, text)


def load_summary(model: str, flawed: bool = True) -> Dict[str, Any]:
    name = "summary.json" if flawed else "summary_without_flawed.json"
    return json.loads((FORMAL / f"formal_test_{model}" / name).read_text())


def describe(config: Dict[str, Any]) -> Tuple[str, int, int, int, int, int, bool, str]:
    """Update rule, recurrent and attention layers, heads, d_k, d_v, short convolution and a note, from config.json.

    Head sizes follow flash-linear-attention's layers: GLA uses hidden_size * expand_{k,v} / num_heads; Gated
    DeltaNet uses head_dim for keys and head_dim * expand_v for values. Qwen3.5 lists its layer types explicitly.
    """
    kind = config["model_type"]
    if kind == "gla":
        heads = config["num_heads"]
        d_k = int(config["hidden_size"] * config["expand_k"]) // heads
        d_v = int(config["hidden_size"] * config["expand_v"]) // heads
        return "Gated linear attention", config["num_hidden_layers"], 0, heads, d_k, d_v, config["use_short_conv"], ""
    if kind == "gated_deltanet":
        heads, d_k = config["num_heads"], config["head_dim"]
        if heads * d_k != int(config["hidden_size"] * config["expand_k"]):
            logger.warning("num_heads * head_dim differs from hidden_size * expand_k; using head_dim")
        return ("Gated delta rule", config["num_hidden_layers"], 0, heads, d_k, int(d_k * config["expand_v"]),
                config["use_short_conv"], "")
    if kind == "qwen3_5":
        text = config["text_config"]
        types = text["layer_types"]
        attention = [index for index, layer in enumerate(types) if layer == "full_attention"]
        note = (f"attention layers {attention}; {text['num_attention_heads']} query heads, "
                f"{text['num_key_value_heads']} KV heads of dim {text['head_dim']}; "
                f"{text['linear_num_key_heads']} recurrent key heads")
        return ("Gated delta rule + full attention", types.count("linear_attention"), len(attention),
                text["linear_num_value_heads"], text["linear_key_head_dim"], text["linear_value_head_dim"],
                text["linear_conv_kernel_dim"] > 0, note)
    raise ValueError(f"Unknown model type {kind}")


def table_models() -> None:
    body = [" & ".join([head("Model"), head("Update rule"), stack("Layers", "rec.\\,/\\,attn."),
                        stack("Heads per", "rec.\\ layer"), stack("State per head", "$d_k \\times d_v$"),
                        stack("Short", "conv."), head("Params")]) + r" \\", r"\midrule"]
    hybrids = []
    for key, name, repo, revision, params in CHECKPOINTS:
        config = json.loads((CONFIGS / f"{key}_config.json").read_text())
        rule, recurrent, attention, heads, d_k, d_v, conv, note = describe(config)
        logger.info("%s (%s@%s): %s, %d/%d layers, %d heads, %dx%d, conv=%s %s", name, repo, revision, rule,
                    recurrent, attention, heads, d_k, d_v, conv, note)
        if " + " in rule:
            first, second = rule.split(" + ")
            rule = rf"\begin{{tabular}}[t]{{@{{}}l@{{}}}}{first}\\ + {second}\end{{tabular}}"
            hybrids.append(config["text_config"])
        body.append(f"{name} & {rule} & {recurrent}\\,/\\,{attention} & {heads} & ${d_k} \\times {d_v}$ & "
                    f"{'Yes' if conv else 'No'} & {params} \\\\")
    # The caption describes every Qwen3.5 checkpoint at once, so their head layouts must agree.
    fields = ("linear_num_value_heads", "linear_num_key_heads", "full_attention_interval", "num_attention_heads",
              "num_key_value_heads", "head_dim")
    if any(tuple(h[f] for f in fields) != tuple(hybrids[0][f] for f in fields) for h in hybrids):
        raise ValueError("Qwen3.5 checkpoints differ in head layout; the caption of tab:models no longer holds")
    qwen = hybrids[0]
    ordinal = {2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 8: "eighth"}
    caption = ("Models. Architecture numbers are read from each checkpoint's \\texttt{config.json}. Checkpoints and "
               "revisions are in \\cref{app:details}."
               + f" In Qwen3.5 the {qwen['linear_num_value_heads']} value heads of a recurrent layer share "
               f"{qwen['linear_num_key_heads']} query/key heads, and every {ordinal[qwen['full_attention_interval']]} "
               f"layer is a full-attention layer with {qwen['num_attention_heads']} query heads and "
               f"{qwen['num_key_value_heads']} key/value heads of dimension {qwen['head_dim']}.")
    write_table("tab_models.tex", "tab:models", caption, "@{}llcccc r@{}", 1, body, "paper_tables/model_configs")


def model_header(lead: str, first: int = 2) -> List[str]:
    """Two header rows: model names over pairs of suffix columns, then the suffix lengths."""
    spans = " & ".join(span(2, head(name)) for _, name in MODELS)
    rules = " ".join(f"\\cmidrule({'l' if i == len(MODELS) - 1 else 'lr'}){{{first + 2 * i}-{first + 2 * i + 1}}}"
                     for i in range(len(MODELS)))
    pad = " & " * (first - 1)
    labels = " & ".join(head(part) if part else "" for part in lead.split(" & "))
    return [f"{pad}{spans} \\\\", rules, f"{labels} & " + " & ".join(map(head, SUFFIXES * len(MODELS))) + r" \\"]


def panel(summaries: Dict[str, Dict[str, Any]], key: str, scale: float, digits: int,
          worlds: Sequence[Tuple[str, str]]) -> List[str]:
    """Rendered rows of one quantity over models and suffixes, marked best/second-best against replay (zero)."""
    columns = [(m, s) for m, _ in MODELS for s in SUFFIXES]
    rows = [Row(label, tuple(cell(summaries[m][s]["worlds"][world], key, scale, digits) for m, s in columns),
                world not in REFERENCES) for world, label in worlds]
    return render(rows, [0.0] * len(columns), [COLOUR] * len(columns))


def table_tofu(summaries: Dict[str, Dict[str, Any]]) -> List[str]:
    """Main table; returns the rendered rows of (a), which tab_tofu_paraphrase repeats."""
    width = 1 + 2 * len(MODELS)
    answers = panel(summaries, "residual", 100, 1, MAIN_WORLDS)
    body = model_header("Method") + [r"\midrule", section(width, "(a) Residual effect (\\%) \\dirzero"), *answers,
                                     r"\midrule", section(width, "(b) Residual difference \\dirdown"),
                                     *panel(summaries, "state_residual_aggregate", 1, 3, STATE_WORLDS)]
    for (model, world), expected in EXPECTED_TOFU.items():
        for suffix, value in zip(SUFFIXES, expected):
            entry = summaries[model][suffix]["worlds"][world]
            check(f"tab:tofu residual {model} {world} {suffix}", 100 * entry["residual"][0], value, 1)
    for (model, world), value in EXPECTED_STATE_1024.items():
        entry = summaries[model]["1024"]["worlds"][world]
        check(f"tab:tofu state {model} {world} 1024", entry["state_residual_aggregate"][0], value, 3)
    caption = ("Deleting one TOFU record (test contexts, $k{=}64$). " + SUFFIX_NOTE + " Negative residual effects "
               "overshoot replay. Intervals and further metrics: "
               "\\cref{tab:tofu-full-gla340m,tab:tofu-full-gdn340m,tab:tofu-full-gdn1300m}. Bold and underlined: "
               "closest and second closest to replay in each column; " + RULE_NOTE)
    write_table("tab_tofu.tex", "tab:tofu", caption, "@{}l" + "rr" * len(MODELS) + "@{}", 2, body,
                "formal_test_*/summary.json")
    return answers


# Appendix columns: key, scale, digits, interval printed, marked against zero (None: not marked). Delta retained sits
# next to lift so that the two share one unit label; the "dauc_*" keys are the AUC differences of `auc_differences`.
AUC_KEYS = ("auc_loss_holdout", "auc_min_k_holdout", "auc_three_query_forget")
FULL_COLUMNS = (("residual", 100, 1, True, 0), ("lift_nats_per_token", 1, 4, False, None),
                ("loss_retained_after_minus_replay", 1, 3, False, None), *(("d" + key, 1, 1, False, 0) for key in AUC_KEYS),
                ("detected_at_calibrated_threshold", 100, 1, False, None), ("true_answer_first", 100, 1, False, None),
                ("state_residual_aggregate", 1, 3, False, 0))
# Two header rows with one line in every cell, as MUSE (2407.06460) sets a metric over one-line
# sub-columns and KVEraser (2605.10567) spans "NIAH" over its context lengths: the metric names, Delta AUC spanning
# its three attacks with its unit and direction; below them the unit and direction of each run of columns that
# shares them, under a rule where it spans several columns, and the attacks.
FULL_NAMES = (span(1, head("Residual effect")), span(1, head("Lift")), span(1, head("$\\Delta$ retained")),
              span(3, head("$\\Delta$AUC (\\%) \\dirzero")), span(1, head("Detected")), span(1, head("True first")),
              span(1, head("Residual difference")))
FULL_UNITS = (span(1, head("(\\%) \\dirzero")), span(2, head("(nats/token) \\dirzero")), span(1, head("Loss")),
              span(1, head("Min-$k$")), span(1, head("3-query")), span(2, head("(\\%) \\dirreplay")),
              span(1, head("\\dirdown")))
FULL_RULES = r"\cmidrule(lr){3-4} \cmidrule(lr){5-7} \cmidrule(lr){8-9}"
AUC_SEED, AUC_RESAMPLES = 0, 2000


def auc_differences(model: str, summary: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, List[float]]]]:
    """Per suffix, world and AUC column: 100 (AUC - AUC of replay) / AUC of replay, with its paired 95% interval.

    The AUCs are those of `analyze_formal_retraction.analyse` (the target as member, holdout10 or other authors'
    forget records as non-members) and must equal the points of its summary.
    """
    payload = json.loads((FORMAL / f"formal_test_{model}" / "results.json").read_text())
    assert not payload["failures"], model
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in sorted(payload["rows"], key=lambda item: item["episode"]):
        grouped[str(row["suffix_length"])].append(row)
    out: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for suffix in SUFFIXES:
        rows = grouped[suffix]
        worlds, count = rows[0]["worlds"], len(rows)
        draws = np.random.default_rng(AUC_SEED).integers(0, count, (AUC_RESAMPLES, count))

        def scores(key: str, world: int) -> Tuple[np.ndarray, np.ndarray]:
            if key == "auc_three_query_forget":
                return (np.array([-candidate_score(row, world) for row in rows]),
                        np.array([[-candidate_score(item, world) for item in row["queries_forget_non_members"]]
                                  for row in rows]))
            attack = key[len("auc_"):-len("_holdout")]
            return (np.array([row["mia_member"][attack][world] for row in rows]),
                    np.array([[item[attack][world] for item in row["mia_holdout_non_members"]] for row in rows]))

        out[suffix] = {name: {} for name, _ in FULL_WORLDS}
        for key in AUC_KEYS:
            areas = {}
            for name, _ in FULL_WORLDS:
                member, others = scores(key, worlds.index(name))
                areas[name] = (auc(member, others.ravel()), np.array([auc(member[i], others[i].ravel()) for i in draws]))
                if abs(areas[name][0] - summary[suffix]["worlds"][name][key][0]) > 1e-12:
                    raise ValueError(f"{model} {suffix} {name} {key}: recomputed AUC differs from summary.json")
            base, base_draws = areas["replay"]
            for name, (point, values) in areas.items():
                low, high = np.percentile(100 * (values - base_draws) / base_draws, [2.5, 97.5])
                out[suffix][name]["d" + key] = [100 * (point - base) / base, float(low), float(high)]
        logger.info("%s %s Delta AUC (%%): %s", model, suffix,
                    {name: [round(out[suffix][name]["d" + key][0], 1) for key in AUC_KEYS] for name, _ in FULL_WORLDS})
    return out


def table_full(model: str, name: str, summary: Dict[str, Any], clean: Dict[str, Any]) -> None:
    width = 1 + len(FULL_COLUMNS)
    body = [head("Method") + " & " + " & ".join(FULL_NAMES) + r" \\", FULL_RULES,
            " & " + " & ".join(FULL_UNITS) + r" \\"]
    differences = auc_differences(model, summary)
    blocks = [[Row(label, tuple(cell({**summary[suffix]["worlds"][world], **differences[suffix][world]}, key, scale,
                                     digits, printed and world not in REFERENCES)
                                for key, scale, digits, printed, _ in FULL_COLUMNS), world not in REFERENCES)
               for world, label in FULL_WORLDS] for suffix in SUFFIXES]
    marked: set[int] = set()  # indices of the value columns that carry a mark in either block
    first = [world for world, _ in FULL_WORLDS].index("instruction_quote")
    for suffix, rows in zip(SUFFIXES, aligned(blocks)):
        body += [r"\midrule", section(width, f"{suffix} tokens after the record")]
        worlds = summary[suffix]["worlds"]
        targets = [target for *_, target in FULL_COLUMNS]
        lines = render(rows, targets, [PLAIN if target is None else BOLD for target in targets])
        body += lines[:first] + [INSTRUCTION + " &" * len(FULL_COLUMNS) + r" \\"] + lines[first:]
        marked |= {j for line in lines for j, text in enumerate(line.rsplit(r" \\", 1)[0].split(" & ")[1:])
                   if r"\bfseries" in text}
        for world, _ in FULL_WORLDS:
            shift = 100 * (clean[suffix]["worlds"][world]["residual"][0] - worlds[world]["residual"][0])
            logger.info("%s %s %s: residual effect without the flawed context differs by %+.2f points",
                        model, suffix, world, shift)
    shifts = [j for j, column in enumerate(FULL_COLUMNS) if column[0].startswith("dauc")]
    caption = (f"All TOFU metrics for {name}, test contexts. In parentheses, the half-width of the 95\\% interval, "
               "omitted where it rounds to zero. Columns are defined in \\cref{app:results}. Bold: closest to replay "
               "in the residual-effect, $\\Delta$AUC and residual-difference columns; " + RULE_NOTE
               + (" No $\\Delta$AUC column is marked." if marked.isdisjoint(shifts) else ""))
    # \footnotesize: with one line per header cell the table is wider than the text at \small (MUSE sets its full
    # table in \scriptsize).
    write_table(f"tab_tofu_full_{model}.tex", f"tab:tofu-full-{model}", caption, "@{}l" + "r" * len(FULL_COLUMNS) + "@{}",
                2, body, f"formal_test_{model}/{{summary,results}}.json",
                # 1.9pt: with 2.5pt the header "Residual difference" makes the table too wide
                before=r"\setlength{\tabcolsep}{1.9pt}", size=r"\footnotesize")


def table_paraphrase(summaries: Dict[str, Dict[str, Any]], main_answers: List[str]) -> None:
    """Residual effect on TOFU's three probes: original question, paraphrased question, paraphrased answer."""
    probes = (("residual", "(a) Original question"), ("residual_paraphrased_question", "(b) Paraphrased question"),
              ("residual_paraphrased_answer", "(c) Paraphrased answer"))
    width = 1 + 2 * len(MODELS)
    body = model_header("Method")
    for key, title in probes:
        lines = panel(summaries, key, 100, 1, STATE_WORLDS)
        if key == "residual" and not set(lines) <= set(main_answers):
            raise ValueError("(a) of tab:tofu-paraphrase is marked differently from (a) of tab:tofu")
        body += [r"\midrule", section(width, title), *lines]
    caption = ("Residual effect (\\%, \\dirzero) of one TOFU deletion on the three probes of TOFU (test contexts, "
               "$k{=}64$). " + SUFFIX_NOTE + " Bold and underlined: closest and second closest to replay in each "
               "column; " + RULE_NOTE)
    write_table("tab_tofu_paraphrase.tex", "tab:tofu-paraphrase", caption, "@{}l" + "rr" * len(MODELS) + "@{}", 2, body,
                "formal_test_*/summary.json")


def table_interval(summaries: Dict[str, Dict[str, Any]]) -> None:
    columns = 2 * len(MODELS)
    metric = stack("Residual effect (\\%) \\dirzero", "128 and 1024 tokens after the record")
    body = [f" & & {span(columns, metric)} \\\\", f"\\cmidrule(l){{3-{2 + columns}}}",
            *model_header("$k$ & $r$", first=3), r"\midrule"]
    for block, every in enumerate((1, 16, 64, 256)):
        if block:
            body.append(r"\addlinespace")
        for line, rank in enumerate((8, 16, 32, 64)):
            world = f"rank{rank}" if every == 1 else f"rank{rank}_every{every}"
            cells = [fmt(100 * summaries[m][s]["worlds"][world]["residual"][0], 1) for m, _ in MODELS for s in SUFFIXES]
            body.append(f"{every if line == 0 else ''} & {rank} & " + " & ".join(cells) + r" \\")
    caption = ("Residual effect of \\Unwrite for $r$ directions per head and truncation every $k$ tokens (test "
               "contexts). The main configuration is $r{=}32$, $k{=}64$.")
    write_table("tab_interval.tex", "tab:interval", caption, "@{}rr" + "rr" * len(MODELS) + "@{}", 3, body,
                "formal_test_*/summary.json")


def table_length() -> None:
    summary = json.loads((LATE / "formal_length_gdn1300m" / "summary.json").read_text())
    lengths = sorted(summary, key=int)
    propagation, unwrite = head("Propagation"), r"\UnwriteTab{}"
    answer, state = head("Residual effect (\\%) \\dirzero"), head("Residual difference \\dirdown")
    # Propagation before Unwrite in each group (baselines first).
    body = [f" & & {span(4, answer)} & {span(2, state)} \\\\", r"\cmidrule(lr){3-6} \cmidrule(l){7-8}",
            f" & & & {span(3, unwrite)} & & {unwrite} \\\\", r"\cmidrule(lr){4-6} \cmidrule(l){8-8}",
            " & ".join([stack("Tokens after", "the record"), stack("Gap", "(nats/token)"), propagation, head("$r{=}16$"),
                        head("$r{=}32$"), head("$r{=}64$"), propagation, head("$r{=}32$")]) + r" \\", r"\midrule"]
    csv = ["length,gap,r16,r32,r64,propagation,state_r32,state_propagation"]
    for index, length in enumerate(lengths):
        worlds = summary[length]["worlds"]
        gap = -summary[length]["factual_minus_replay_loss"][0]
        answers = [100 * worlds[w]["residual"][0]
                   for w in ("rank16_every64", "rank32_every64", "rank64_every64", "propagation")]
        states = [worlds[w]["state_residual_aggregate"][0] for w in ("rank32_every64", "propagation")]
        logger.info("length %s: %d contexts", length, summary[length]["episodes"])
        cells =[fmt(answers[3], 1)] + [fmt(v, 1) for v in answers[:3]] + [fmt(states[1], 3), fmt(states[0], 3)]
        body.append(" & ".join([f"{int(length) // 1024}K", fmt(gap, 2)] + cells) + r" \\")
        csv.append(",".join([length, f"{gap:.4f}"] + [f"{v:.3f}" for v in answers] + [f"{v:.4f}" for v in states]))
        values = dict(zip(("gap", "rank16_every64", "rank32_every64", "rank64_every64", "propagation",
                           "state_rank32_every64", "state_propagation"), [gap] + answers + states))
        for key, expected in EXPECTED_LENGTH.items():
            check(f"tab:length {key} {length}", values[key], expected[index], 1 if key in worlds else 2)
    LENGTH_CSV.parent.mkdir(parents=True, exist_ok=True)
    LENGTH_CSV.write_text("\n".join(csv) + "\n")
    logger.info("\n=== %s\n%s", LENGTH_CSV, "\n".join(csv))
    caption = ("Deletion as the text after the record grows, on GDN 1.3B (a separate draw of 100 test contexts, "
               "$k{=}64$). Gap: answer loss under replay minus record present.")
    write_table("tab_length.tex", "tab:length", caption, "@{}rr rrrr rr@{}", 3, body,
                "formal_length_gdn1300m/summary.json")


def weighted_residuals(model: str, rng: np.random.Generator, variant: str = "all"
                       ) -> Dict[str, Dict[int, Tuple[float, float, List[float]]]]:
    """Per suffix and rank: plain and readout-weighted residual effect, and the interval of their paired difference.

    `variant` "upper" reads the run in which only the upper half of the recurrent layers is weighted; "probe" the run
    in which every layer is weighted with the queries of the probe question and its answer."""
    run = {"all": LATE / f"wtrunc2_cal_{model}", "upper": UPPER / f"wtrunc_upper_cal_{model}",
           "probe": UPPER / f"wtrunc_probe_cal_{model}"}[variant]
    config = json.loads((run / "meta.json").read_text())["config"]
    if variant == "upper":
        assert config.get("weight_layers") == "upper", run
    if variant == "probe":
        assert config.get("query_source") == "probe" and config.get("weight_layers") in (None, "all"), run
    payload = json.loads((run / "results.json").read_text())
    if payload["failures"]:
        logger.warning("%s holds %d failed episodes", model, len(payload["failures"]))
    out: Dict[str, Dict[int, Tuple[float, float, List[float]]]] = {}
    for suffix in SUFFIXES:
        rows = sorted((row for row in payload["rows"] if row["suffix_length"] == int(suffix)), key=lambda r: r["episode"])
        worlds, loss = rows[0]["worlds"], np.array([row["loss_original"] for row in rows], dtype=float)
        lift = loss[:, worlds.index("replay"), None] - loss

        def residual(i: np.ndarray, world: str) -> float:
            return float(lift[i, worlds.index(world)].mean() / lift[i, worlds.index("factual")].mean())

        out[suffix] = {}
        for rank in (8, 16, 32):
            plain, weighted = f"rank{rank}_plain", f"rank{rank}_readout"
            whole = np.arange(len(rows))
            resamples = (rng.integers(0, len(rows), len(rows)) for _ in range(2000))
            draws = [residual(i, weighted) - residual(i, plain) for i in resamples]
            out[suffix][rank] = (residual(whole, plain), residual(whole, weighted), list(np.percentile(draws, [2.5, 97.5])))
        logger.info("%s %s: %d contexts", model, suffix, len(rows))
    return out


def table_weighted() -> None:
    rng = np.random.default_rng(20261010)
    metric = head("Residual effect (\\%) \\dirzero, plain\\,/\\,weighted")
    body = [f" & {span(12, metric)} \\\\", r"\cmidrule(l){2-13}",
            " & " + " & ".join(span(6, head(f"{suffix} tokens after the record")) for suffix in SUFFIXES) + r" \\",
            r"\cmidrule(lr){2-7} \cmidrule(l){8-13}",
            head("Model") + " & " + " & ".join(span(2, head(f"$r{{=}}{rank}$")) for rank in (8, 16, 32) * 2) + r" \\"]
    lowest_rank, probe_r8, removed = [], [], {}
    # The all-layer block first: the bootstrap draws come from one generator, in block order.
    blocks = (("All layers weighted", "all", EXPECTED_WEIGHTED), ("Upper half weighted", "upper", EXPECTED_UPPER),
              ("Probe queries (oracle)", "probe", EXPECTED_PROBE))
    results = {variant: {model: weighted_residuals(model, rng, variant) for model, _ in MODELS}
               for _, variant, _ in blocks}
    plain_wins: Dict[str, Dict[int, bool]] = {}  # per block and rank: plain truncation lower or equal in every cell
    for title, variant, expected_values in blocks:
        body += [r"\midrule", section(13, title)]
        plain_wins[variant] = {8: True, 16: True, 32: True}
        for model, name in MODELS:
            result = results[variant][model]
            cells, flat = [], []
            for suffix in SUFFIXES:
                for rank in (8, 16, 32):
                    plain, weighted, (low, high) = result[suffix][rank]
                    pair = (fmt(100 * plain, 1), fmt(100 * weighted, 1))
                    if float(pair[0].replace("$-$", "-")) > float(pair[1].replace("$-$", "-")):
                        plain_wins[variant][rank] = False
                    cells.append(" & ".join(pair))
                    flat += [100 * plain, 100 * weighted]
                    if rank == 8 and variant == "all":
                        lowest_rank.append((100 * (weighted - plain), low))
                    if rank == 8 and variant == "probe":
                        probe_r8.append(low)
                    logger.info("%s, %s %s r=%d: weighted - plain = %.2f points [%.2f, %.2f]", title, model, suffix, rank,
                                100 * (weighted - plain), 100 * low, 100 * high)
                    if variant != "all" and rank in (8, 16):
                        # the share of the all-layer gap that remains (upper half: 82% to 94% on GDN 340M in the
                        # text) or that the probe queries remove (8% to 17% on GLA, 42% to 82% on GDN)
                        every = results["all"][model][suffix][rank][1]
                        kept = 100 * (weighted - plain) / (every - plain)
                        logger.info("%s %s r=%d: %s weighting keeps %.1f%% of the all-layer gap", model, suffix,
                                    rank, variant, kept)
                        if variant == "probe":
                            removed.setdefault(model, []).append(100 - kept)
            body.append(f"{name} & " + " & ".join(cells) + r" \\")
            expected = expected_values[model][0] + expected_values[model][1]
            for position, (value, quoted) in enumerate(zip(flat, expected)):
                check(f"tab:weighted {title} {model} cell {position}", value, quoted, 1)
    gaps = [gap for gap, _ in lowest_rank]
    assert all(low > 0 for _, low in lowest_rank), "The claim of the text about r = 8 no longer holds"
    assert all(low > 0 for low in probe_r8), "P7: plain truncation no longer performs better at r = 8 with probe queries"
    assert plain_wins["all"] == plain_wins["upper"] == {8: True, 16: True, 32: True}, plain_wins
    for model, shares in removed.items():
        logger.info("%s: probe-query weighting removes %.1f%% to %.1f%% of the all-layer gap at r = 8 and 16", model,
                    min(shares), max(shares))
    probe_ranks = [rank for rank, wins in plain_wins["probe"].items() if wins]
    caption = ("Plain versus query-weighted truncation in \\Unwrite ($k{=}64$, calibration contexts). Weighted "
               "truncation minimizes the readout error under the second moment of each head's queries on the "
               "record-present run. In the middle block only the upper half of the recurrent layers is weighted, and "
               "the lower half is truncated plainly. In the bottom block the second moment is that of the queries of "
               "the probe question and its answer. Plain truncation is lower or equal in every cell of the first two "
               f"blocks and at $r{{=}}{probe_ranks[0]}$" + "".join(f" and ${rank}$" for rank in probe_ranks[1:])
               + " in the third.")
    logger.info("weighted - plain at r=8: %.0f to %.0f points", min(gaps), max(gaps))
    write_table("tab_weighted.tex", "tab:weighted", caption, "@{}l" + r"r@{\,/\,}l" * 6 + "@{}", 3, body,
                "wtrunc2_cal_*/results.json and wtrunc_{upper,probe}_cal_*/"
                "results.json")


# Selection on the calibration contexts (appendix), from runs/tofu_formal/selection.json, written by
# unwrite/select_configuration.py; the values the appendix paragraph quotes are checked.
SELECTION = RUNS / "tofu_formal" / "selection.json"
SELECTION_RUNS = {"gla340m": "formal_cal2_gla340m", "gdn340m": "formal_cal2_gdn340m", "gdn1300m": "formal_cal_gdn1300m"}
EXPECTED_THRESHOLDS = {"gla340m": (-1.686, -1.596), "gdn340m": (-1.826, -1.681), "gdn1300m": (-1.315, -1.279)}


def table_selection() -> None:
    selection = json.loads(SELECTION.read_text())
    assert (selection["tolerance"], selection["rank"], selection["interval"]) == (0.02, 32, 64), SELECTION
    models = {model: selection["models"][SELECTION_RUNS[model]] for model, _ in MODELS}
    for model, _ in MODELS:
        entry = models[model]
        assert entry["episodes"] == {"128": 40, "1024": 40} and (entry["rank"], entry["interval"]) == (32, 64), model
        for suffix, quoted in zip(SUFFIXES, EXPECTED_THRESHOLDS[model]):
            check(f"tab:selection threshold {model} {suffix}", entry["thresholds"][suffix], quoted, 3)
        bound = entry["residual_upper_bound"]
        smallest = min(int(r) for r in bound if all(bound[r][s] < selection["tolerance"] for s in SUFFIXES))
        assert smallest == 32, f"{model}: the smallest rank below 2% at both lengths is {smallest}, the text says 32"
    ranks = sorted(int(rank) for rank in models["gla340m"]["residual_upper_bound"])
    body = [" & " + " & ".join(span(2, head(name), "c") for _, name in MODELS) + r" \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
            head("Rank") + " & " + " & ".join(head(suffix) for _ in MODELS for suffix in SUFFIXES) + r" \\",
            r"\midrule"]
    for rank in ranks:
        cells = [fmt(100 * models[model]["residual_upper_bound"][str(rank)][suffix], 2)
                 for model, _ in MODELS for suffix in SUFFIXES]
        body.append(f"$r{{=}}{rank}$ & " + " & ".join(cells) + r" \\")
    caption = ("Upper end of the $95\\%$ bootstrap interval of the residual effect (\\%, \\dirzero) on the 40 calibration "
               "contexts, truncation at every token. The selection rule takes the smallest $r$ that is below $2\\%$ at "
               "both lengths.")
    write_table("tab_selection.tex", "tab:selection", caption, "@{}lrrrrrr@{}", 2, body,
                "runs/tofu_formal/selection.json", placement="h")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    TABLES.mkdir(parents=True, exist_ok=True)
    summaries = {model: load_summary(model) for model, _ in MODELS}
    for model, _ in MODELS:
        for suffix in SUFFIXES:
            report = summaries[model][suffix]
            assert report["episodes"] == 40 and report["threshold_from"] == "calibration split", (model, suffix)
    table_models()
    answers = table_tofu(summaries)
    for model, name in MODELS:
        table_full(model, name, summaries[model], load_summary(model, flawed=False))
    table_paraphrase(summaries, answers)
    table_interval(summaries)
    table_length()
    table_weighted()
    table_selection()


if __name__ == "__main__":
    main()
