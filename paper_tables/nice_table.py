"""LaTeX helpers for tables in the MemFold style (arXiv 2609.36435) used by the paper.

Each table is a `NiceTabular` preceded by `\\tablestyle`, with booktabs rules and bold header labels. Row shading:
no header band, italic section rows in light grey `tablesection` (F5F5F5, as arXiv 2605.06083 and VT-Bench), and the
rows of the paper's own method in `ourrow` (FILL_OWN_ROWS); `shade` applies this to a finished table. In a primary
metric column the entry closest to the reference gets `\\best{}` (bold) and the next distinct distance `\\second{}`
(underlined), as Jiecheng Lu's tables mark the best and second-best results (ARM, CATS, ICTSP, SAMoVAR, FEM); in other
columns that compare methods the closest entry is bold. Ranking uses the displayed (rounded) values, so entries that
print the same share a mark. The macros are defined in `paper_tables/macros.tex`.
"""
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

BEST_NOTE = r"Bold and underlined: closest and second closest to replay in each column."
COLOUR, BOLD, PLAIN = "colour", "bold", ""


@dataclass(frozen=True)
class Cell:
    """One entry: the displayed point estimate, the value it shows (None if it shows none), trailing text."""
    text: str
    value: Optional[float] = None
    suffix: str = ""
    half: Optional[float] = None  # half-width of the 95% interval in displayed units, shown or not; used for marking


@dataclass(frozen=True)
class Row:
    label: str
    cells: Tuple[Cell, ...]
    ranked: bool = True  # False for reference rows, which are shown but never marked


def fmt(value: float, digits: int) -> str:
    """Number with a math minus; a value that rounds to zero is printed without a sign."""
    text = f"{value:.{digits}f}"
    if text.startswith("-") and float(text) == 0:
        text = text[1:]
    return "$-$" + text[1:] if text.startswith("-") else text


def num(value: float, digits: int, interval: Optional[Tuple[float, float]] = None, suffix: str = "") -> Cell:
    """Rounded value, optionally followed by the half-width of its interval in parentheses (as ROME and MEMIT
    report 95% confidence intervals), and further text."""
    tail = f" ({fmt((interval[1] - interval[0]) / 2, digits)})" if interval else ""
    half = (interval[1] - interval[0]) / 2 if interval else None
    return Cell(fmt(value, digits), float(f"{value:.{digits}f}"), tail + suffix, half)


def hidden(cell: Cell, interval: Tuple[float, float]) -> Cell:
    """The same cell with the half-width of an interval that is used for marking but not printed (for example the
    bootstrap interval of a percentage over 100 items)."""
    return Cell(cell.text, cell.value, cell.suffix, (interval[1] - interval[0]) / 2)


def ci(value: Tuple[float, float, float], digits: int, scale: float = 1.0) -> Cell:
    """Point estimate with the half-width of its interval, from (point, low, high).

    An interval that rounds to zero width (replay against itself) is left out, and a point that then rounds to
    zero is printed at the column's precision (0.00), as every other entry of the column.
    """
    point, low, high = (scale * v for v in value)
    if float(fmt((high - low) / 2, digits).replace("$-$", "-")) == 0:
        cell = Cell(fmt(0.0, digits), 0.0) if float(f"{point:.{digits}f}") == 0 else num(point, digits)
        return Cell(cell.text, cell.value, cell.suffix, (high - low) / 2)
    return num(point, digits, (low, high))


def bold(text: str) -> str:
    return rf"\textbf{{{text}}}"


def begin(spec: str, header_rows: int) -> List[str]:
    """Opening lines of a styled table body, up to and including the top rule."""
    return [r"\tablestyle", rf"\begin{{NiceTabular}}{{{spec}}}", r"\CodeBefore",
            rf"  \rowcolor{{tableheader}}{{1-{header_rows}}}", r"\Body", r"\toprule"]


# The method's own rows are tinted with `ourrow` (E8E8FF, the ourscolor of 2605.06083). Own rows are also marked by
# the bold name and their place last.
FILL_OWN_ROWS = True


def shade(text: str) -> str:
    """Rewrite the `\\CodeBefore` block of every NiceTabular in `text`: drop the header band, fill the italic section
    rows (lines that start with `\\multicolumn` and hold `\\textit{`) with `tablesection` and the rows of the
    paper's own method (lines that start with `\\UnwriteTab`, and `\\quad` sub-rows right below them) with `ourrow`. Rows are counted from the first row after
    `\\Body`, as nicematrix numbers them; a table with nothing to fill gets no `\\CodeBefore` at all."""
    import re
    lines, out, i = text.split("\n"), [], 0
    while i < len(lines):
        if lines[i].strip() != r"\CodeBefore":
            out.append(lines[i])
            i += 1
            continue
        j = i + 1
        while lines[j].strip() != r"\Body":
            j += 1
        k = j + 1
        while not lines[k].lstrip().startswith(r"\end{NiceTabular}"):
            k += 1
        section, own, n = [], [], 0
        for line in lines[j + 1:k]:
            row = line.strip()
            if not re.search(r"\\\\(\[[^\]]*\])?\s*$", row):
                continue
            n += 1
            if row.startswith(r"\multicolumn") and r"\textit{" in row:
                section.append(n)
            elif row.startswith(r"\UnwriteTab") or (row.startswith(r"\quad") and own and own[-1] == n - 1):
                own.append(n)  # a \quad sub-row right below the method's row is one of its variants
        fills = [rf"  \rowcolor{{{colour}}}{{{','.join(map(str, rows))}}}"
                 for colour, rows in (("tablesection", section), ("ourrow", own if FILL_OWN_ROWS else [])) if rows]
        out += [r"\CodeBefore", *fills, r"\Body"] if fills else []
        i = j + 1
    return "\n".join(out)


def end() -> List[str]:
    return [r"\bottomrule", r"\end{NiceTabular}"]


def render(rows: Sequence[Row], targets: Sequence[Optional[float]], styles: Sequence[str]) -> List[str]:
    """Body lines of a block of rows; each column is marked by its style against its target value.

    Rules: a column is left unmarked when the closest entry and the next
    distinct one differ by less than the larger of their interval half-widths (`Cell.half`, printed or hidden); when
    two or more ranked rows tie for the closest value, they are all marked and no second-best is marked. In a column
    where some entries print a half-width, the others get an invisible one of the same form, so that right-aligned
    values line up.
    """
    marks = [[PLAIN] * len(targets) for _ in rows]
    for j, (target, style) in enumerate(zip(targets, styles)):
        if style == PLAIN or target is None:
            continue
        distance = {i: round(abs(row.cells[j].value - target), 9) for i, row in enumerate(rows)
                    if row.ranked and row.cells[j].value is not None}
        levels = sorted(set(distance.values()))
        if len(levels) > 1:
            halves = [rows[i].cells[j].half for i, d in distance.items() if d in levels[:2] and rows[i].cells[j].half]
            if halves and levels[1] - levels[0] < max(halves):
                continue
        tied = sum(d == levels[0] for d in distance.values()) > 1
        for i, d in distance.items():
            if d == levels[0]:
                marks[i][j] = "best" if style == COLOUR else BOLD
            elif style == COLOUR and not tied and len(levels) > 1 and d == levels[1]:
                marks[i][j] = "second"
    pads = []
    for j in range(len(targets)):
        shown = [row.cells[j].suffix for row in rows if row.cells[j].suffix.startswith(" (")]
        pads.append(r"\phantom{" + shown[0].split(")")[0] + ")}" if shown else "")
    wrap = {PLAIN: "{}", "best": r"\best{{{}}}", "second": r"\second{{{}}}", BOLD: r"{{\bfseries\boldmath {}}}"}
    return [f"{row.label} & " + " & ".join(wrap[m].format(c.text) + (c.suffix if c.suffix.startswith(" (") else pads[j] + c.suffix)
                                          for j, (c, m) in enumerate(zip(row.cells, mark))) + r" \\"
            for row, mark in zip(rows, marks)]
