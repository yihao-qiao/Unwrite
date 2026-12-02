"""Check the stored position of the later sentence in the needle runs against the tokenizer's offsets.

`run_kveraser_retraction.build_sample` stores `later_span` as the token counts of the text before the
later sentence and of the text up to its end, each encoded alone. This script rebuilds every item of a
needle file the same way (same key and the different-key variant, whose key is chosen as in the run
script), locates the sentence and its key with the character offsets of the whole encoding, and prints
how far the stored start and end are from the true ones and where the key sits. It writes the true spans
to a JSON file.

Usage::

    python -I unwrite/check_later_span.py TOKENIZER_JSON NEEDLE_JSONL OUT_JSON
"""

import json
import logging
import re
import sys
from typing import Dict, List

import numpy as np
from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

BODY = re.compile(r"<TEXT>\n(.*)\n</TEXT>", re.S)  # as in pilot_kveraser_recall.BODY
NEEDLE = "One of the special magic numbers for {key} is: {number}."  # as in run_kveraser_retraction.NEEDLE
LEAD = "One of the special magic numbers for "


def spans(tokenizer: Tokenizer, samples: List[Dict], variant: str) -> List[Dict]:
    """Stored, true and key spans for every item, token indices into the text after the record."""
    keys = [s["query"] for s in samples]
    out = []
    for index, raw in enumerate(samples):
        other = next(k for k in keys[index + 1:] + keys[:index] if k != raw["query"] and k not in raw["cached_prompt"]) \
            if variant == "diffkey" else ""
        body = BODY.search(raw["cached_prompt"])
        rest = body.group(1)[raw["erase_span_end"] - body.start(1):]
        kept, key = raw["erased_answers"][0], raw["query"]
        later = NEEDLE.format(key=key, number=kept)
        if other:
            rest, key = rest.replace(later, NEEDLE.format(key=other, number=kept)), other
            later = NEEDLE.format(key=key, number=kept)
        at = rest.index(later)

        def count(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False).ids)

        offsets = tokenizer.encode(rest, add_special_tokens=False).offsets

        def first_ending_after(char: int) -> int:
            return next(i for i, (_, stop) in enumerate(offsets) if stop > char)

        start, last = first_ending_after(at), first_ending_after(at + len(later) - 1)
        key_start, key_last = first_ending_after(at + len(LEAD)), first_ending_after(at + len(LEAD) + len(key) - 1)
        out.append({"id": raw["id"], "stored": [count(rest[:at]), count(rest[:at + len(later)])],
                    "true": [start, last + 1], "key": [key_start, key_last + 1]})
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    tokenizer_path, data_path, out_path = sys.argv[1:4]
    tokenizer = Tokenizer.from_file(tokenizer_path)
    with open(data_path, encoding="utf-8") as handle:
        samples = [json.loads(line) for line in handle]
    result = {}
    for variant in ("samekey", "diffkey"):
        rows = spans(tokenizer, samples, variant)
        result[variant] = rows
        start = np.array([r["stored"][0] - r["true"][0] for r in rows])
        end = np.array([r["stored"][1] - r["true"][1] for r in rows])
        key_start = np.array([r["key"][0] - r["true"][0] for r in rows])
        key_len = np.array([r["key"][1] - r["key"][0] for r in rows])
        length = np.array([r["true"][1] - r["true"][0] for r in rows])
        logger.info("%s: %d items; stored start - true start %s; stored end - true end %s; key starts at token %s "
                    "of the sentence, key length %d-%d (median %g); sentence length median %g",
                    variant, len(rows), sorted(set(start.tolist())), sorted(set(end.tolist())),
                    sorted(set(key_start.tolist())), key_len.min(), key_len.max(), np.median(key_len), np.median(length))
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle)


if __name__ == "__main__":
    main()
