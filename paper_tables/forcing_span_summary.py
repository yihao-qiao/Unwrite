r"""Shares of the forcing term in the span of the written keys, quoted in Section 3 and Appendix "Mechanism Checks".

Reads (never writes) the runs of ``unwrite/forcing_span.py`` under `--results` (``paths.py``):

* ``fspan_{same_key,different_key}_ctx1000_{gla340m,gdn340m,gdn1300m}/results.json`` (100 needle items each).

For each model and variant (the later sentence repeats the record's key string, or has another one) it logs, pooled
over items and layers (energy-weighted), inside the later sentence and at the other tokens after the record:
  in span   |F P|^2 / |F|^2      decay   |D|^2 / |F|^2
the same share over the upper half of the layers, the median over items of the per-item share inside the sentence,
and the pooled check |(F - D)(I - P)|^2 / |F|^2 over all items, tokens and layers, with its largest value in one layer
(zero by Lemma 3.1 up to rounding). The ranges the text quotes are then checked.

Usage: ``python paper_tables/forcing_span_summary.py --results results``
"""
import json
import logging
from statistics import median
from typing import Dict, List, Tuple

from paths import RESULTS

logger = logging.getLogger(__name__)

RUNS = RESULTS
MODELS = ("gla340m", "gdn340m", "gdn1300m")
VARIANTS = ("same_key", "different_key")
ITEMS = 100
# Quoted ranges, in percent at one decimal: Appendix "Row space of the forcing term." (inside the later sentence, at
# the other tokens after the record, decay term) and Section 3 ("96% to 99%", the two spans together, no decimals).
QUOTED = {"inside": (96.7, 98.7), "outside": (96.4, 97.4), "decay": (1.8, 4.3)}
QUOTED_SECTION3 = (96, 99)
OFF_SPAN = (1e-12, 1e-10)  # "about 10^{-11} of the energy on every model"


def shares(rows: List[dict], where: str, layers: slice = slice(None)) -> Dict[str, float]:
    total = {q: sum(sum(row["sums"][where][q][layers]) for row in rows) for q in ("f", "span", "decay")}
    return {"span": total["span"] / total["f"], "decay": total["decay"] / total["f"]}


def summarize(model: str, variant: str) -> Dict[str, float]:
    path = RUNS / f"fspan_{variant}_ctx1000_{model}" / "results.json"
    payload = json.loads(path.read_text())
    rows = payload["rows"]
    assert len(rows) == ITEMS and not payload["failures"], path
    n_layers = len(rows[0]["sums"]["inside"]["f"])
    upper = slice(n_layers // 2, None)
    inside, outside = shares(rows, "inside"), shares(rows, "outside")
    inside_up = shares(rows, "inside", upper)
    per_item = median(sum(r["sums"]["inside"]["span"]) / sum(r["sums"]["inside"]["f"]) for r in rows)
    # pooled share of the forcing energy outside span{k+, k-} once the decay term is removed (Lemma 3.1: zero)
    off = sum(sum(r["sums"][w]["off"]) for r in rows for w in ("inside", "outside"))
    energy = sum(sum(r["sums"][w]["f"]) for r in rows for w in ("inside", "outside"))
    layer_f = [sum(r["sums"][w]["f"][layer] for r in rows for w in ("inside", "outside")) for layer in range(n_layers)]
    layer_off = [sum(r["sums"][w]["off"][layer] for r in rows for w in ("inside", "outside")) / f
                 for layer, f in enumerate(layer_f) if f > 0]  # a layer without forcing (the first one) is skipped
    logger.info("%-9s %-13s n=%3d  inside: span %.3f decay %.3f | outside: span %.3f decay %.3f | inside, upper "
                "layers: span %.3f | median item inside span %.3f | off span pooled %.1e, worst layer %.1e", model,
                variant, len(rows), inside["span"], inside["decay"], outside["span"], outside["decay"],
                inside_up["span"], per_item, off / energy, max(layer_off))
    return {"inside": inside["span"], "outside": outside["span"], "decay_inside": inside["decay"],
            "decay_outside": outside["decay"], "off": off / energy}


def bounds(values: List[float], digits: int) -> Tuple[float, float]:
    return round(100 * min(values), digits), round(100 * max(values), digits)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    results = [summarize(model, variant) for model in MODELS for variant in VARIANTS]
    found = {"inside": bounds([r["inside"] for r in results], 1),
             "outside": bounds([r["outside"] for r in results], 1),
             "decay": bounds([r[k] for r in results for k in ("decay_inside", "decay_outside")], 1)}
    section3 = bounds([r[k] for r in results for k in ("inside", "outside")], 0)
    logger.info("ranges (%%): %s; Section 3: %s; off span %.1e to %.1e", found, section3,
                min(r["off"] for r in results), max(r["off"] for r in results))
    if found != QUOTED or section3 != QUOTED_SECTION3:
        raise ValueError(f"the files give {found} and {section3}, the text {QUOTED} and {QUOTED_SECTION3}")
    assert all(OFF_SPAN[0] < r["off"] < OFF_SPAN[1] for r in results), "the off-span share is no longer about 1e-11"


if __name__ == "__main__":
    main()
