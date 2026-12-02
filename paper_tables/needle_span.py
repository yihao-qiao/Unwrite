"""Where the later sentence and its key sit among the tokens read after the record (needle data).

The needle runs store ``later_span`` as the token counts of the text before the later sentence and of the
text up to its end, each encoded on its own. The text before the sentence ends with a space, which the Llama
tokenizer shared by GLA 340M, GDN 340M and GDN 1.3B encodes alone as "▁"; in the encoding of the whole text
that space joins the first word ("▁One"). The stored start is therefore one token late and the stored end is
exact. ``unwrite/check_later_span.py`` confirms this from the tokenizer's character offsets for all 100
items of the 1K data, same key and different key, and writes the true sentence and key spans to
``later_span_ctx1000.json`` under `--results` (key from token 7 of the sentence, 3 to 8 tokens long).
"""

import json
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from paths import RESULTS

SPAN_FILE = RESULTS / "later_span_ctx1000.json"
LATER_START_SHIFT = 1  # stored start minus true start


@lru_cache(maxsize=None)
def _checked(condition: str) -> Dict[str, Dict[str, List[int]]]:
    with SPAN_FILE.open() as handle:
        return {row["id"]: row for row in json.load(handle)[condition]}


def later_span(row: Dict[str, Any], condition: Optional[str] = None) -> Tuple[int, int]:
    """True [start, end) of the later sentence among the tokens after the record.

    With `condition` ("samekey" or "diffkey", 1K data) the stored span must be the one the check script rebuilt.
    """
    start, end = row["later_span"]
    if condition is not None:
        checked = _checked(condition)[str(row["id"])]
        if list(row["later_span"]) != checked["stored"]:
            raise ValueError(f"item {row['id']} ({condition}): stored span {row['later_span']} != checked {checked['stored']}")
        return tuple(checked["true"])
    return start - LATER_START_SHIFT, end


def key_spans(condition: str) -> Dict[str, Tuple[int, int]]:
    """Item id -> [start, end) of the key, counted from the true start of the later sentence (1K data)."""
    with SPAN_FILE.open() as handle:
        rows = json.load(handle)[condition]
    out = {}
    for row in rows:
        if row["stored"][0] - row["true"][0] != LATER_START_SHIFT or row["stored"][1] != row["true"][1]:
            raise ValueError(f"item {row['id']}: stored span {row['stored']} is not the true span {row['true']} shifted by one")
        out[row["id"]] = (row["key"][0] - row["true"][0], row["key"][1] - row["true"][0])
    return out
