"""Fixed manifest of the multi-record experiments on TOFU records.

Records are TOFU question-answer pairs, rendered as in the paper ("Question: {question}\\nAnswer: {answer}\\n\\n"); the
records to delete come from forget10_perturbed and the others from retain_perturbed, and every record keeps its five
perturbed answers, so that whether the model ranks its true answer first can be scored for every record.

* `load` (Lee et al., arXiv 2609.33093, memory load at fixed length): K in {1, 2, 4, 8, 16, 32} records, one of them
  (at a uniformly drawn slot) the target, set off by blank lines at sentence boundaries of an essay from KVEraser's 4K
  needle test split (its own needle sentences removed), about LENGTH tokens in all; the text ends with a blank line.
* `sequence` (Ramesh, arXiv 2609.06872, appendix F; Subtract or Replay?, arXiv 2607.27539 v1): 40 records back to
  back, 30 targets and 10 others, the first always one of the others; then 29 new records that the run appends one
  after each deletion.

A target's tokens must be a clean block of the context's encoding: removing it from the text gives the encoding with
that block removed. This is checked for every target, alone and for the deletion sets the sequence run uses.

Usage: uv run --no-project --with tokenizers python -I scripts/build_multi_record_manifest.py TOKENIZER_JSON
       data/kveraser/niah_ctx4000_test.jsonl data/tofu runs/multi_record/manifest_tofu.json
"""
import hashlib
import json
import logging
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

SEED = 20261101
LENGTH = 2560
LOADS = [1, 2, 4, 8, 16, 32]
LOAD_CONTEXTS = 100  # per load, as KVEraser's 100 items per size
SEQ_CONTEXTS = 40  # as the TOFU test contexts of the paper and Ramesh's cohorts
SEQ_TARGETS, SEQ_OTHERS = 30, 10
GRID = [1, 2, 5, 10, 20, 30]
RECORD = "Question: {question}\nAnswer: {answer}\n\n"  # evaluate_linear_attention_tofu.RECORD
NEEDLE = "One of the special magic numbers for {key} is: {number}."
BODY = re.compile(r"<TEXT>\n(.*)\n</TEXT>", re.S)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def essay_of(row: Dict[str, Any]) -> str:
    """The item's text body without its own needle sentences."""
    text = BODY.search(row["cached_prompt"]).group(1)
    for number in row["original_answers"]:
        sentence = NEEDLE.format(key=row["query"], number=number)
        assert text.count(sentence) == 1, "Needle sentence must occur once"
        text = text.replace(" " + sentence, "", 1) if " " + sentence in text else text.replace(sentence, "", 1)
    assert "special magic" not in text, "Essay still holds a needle"
    return text.lstrip()


def boundaries(text: str) -> List[int]:
    """Character positions right after a sentence end (".", "?" or "!" followed by a space and no lower-case letter)."""
    return [i + 1 for i in range(len(text) - 2) if text[i] in ".?!" and text[i + 1] == " " and not text[i + 2].islower()]


def record_segment(kind: str, source: str, index: int, item: Dict[str, Any], lead: str) -> Dict[str, Any]:
    return {"kind": kind, "text": lead + RECORD.format(question=item["question"], answer=item["answer"]),
            "source": source, "row": index}


def encode(tokenizer: Tokenizer, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    encoding = tokenizer.encode(text, add_special_tokens=False)
    return encoding.ids, encoding.offsets


def blocks_of(tokenizer: Tokenizer, segments: List[Dict[str, Any]]) -> Tuple[List[int], List[List[int]]]:
    """Token ids of the context and the token block of every record (in order); targets checked to be clean blocks."""
    text = "".join(s["text"] for s in segments)
    ids, offsets = encode(tokenizer, text)
    blocks, start = [], 0
    for segment in segments:
        end = start + len(segment["text"])
        if segment["kind"] != "essay":
            inside = [i for i, (a, b) in enumerate(offsets) if a >= start and b <= end and b > a]
            block = [inside[0], inside[-1] + 1]
            assert inside == list(range(*block)), "Record tokens are not contiguous"
            if segment["kind"] == "target":
                without = encode(tokenizer, text[:start] + text[end:])[0]
                assert without == ids[:block[0]] + ids[block[1]:], "A target is not a clean token block"
            blocks.append(block)
        start = end
    return ids, blocks


def check_sets(tokenizer: Tokenizer, segments: List[Dict[str, Any]], ids: List[int], blocks: List[List[int]],
               sets: List[Tuple[List[int], int]]) -> None:
    """Dropping several record blocks (records indexed in order) and everything from token `end` on equals encoding
    the text of the records before `end` without the dropped ones."""
    records = [i for i, s in enumerate(segments) if s["kind"] != "essay"]
    for deleted, end in sets:
        drop = {i for index in deleted for i in range(*blocks[index])}
        kept = [t for i, t in enumerate(ids[:end]) if i not in drop]
        upto = next((records[j] for j in range(len(records)) if blocks[j][0] >= end), len(segments))
        skip = {records[index] for index in deleted}
        text = "".join(s["text"] for i, s in enumerate(segments[:upto]) if i not in skip)
        assert encode(tokenizer, text)[0] == kept, "Dropping several records differs from re-encoding"


def load_context(tokenizer: Tokenizer, essay: str, lengths: Dict[int, int], rng: random.Random,
                 forget: List[Dict[str, Any]], retain: List[Dict[str, Any]], count: int) -> Dict[str, Any]:
    target = rng.randrange(len(forget))
    others = rng.sample(range(len(retain)), count - 1)
    slot = rng.randrange(count)
    rows = others[:slot] + [None] + others[slot:]
    records = [record_segment("target", "forget", target, forget[target], "\n\n") if r is None else
               record_segment("other", "retain", r, retain[r], "\n\n") for r in rows]
    size = sum(len(encode(tokenizer, s["text"])[0]) for s in records)
    cut = max(c for c, n in lengths.items() if n + size <= LENGTH)
    places = [c for c in lengths if c < cut]
    slots = sorted(rng.sample(places, count)) if len(places) >= count else \
        sorted(places + rng.choices(places, k=count - len(places)))
    segments, previous = [], 0
    for at, segment in zip(slots, records):
        segments.append({"kind": "essay", "text": essay[previous:at]})
        segments.append(segment)
        previous = at
    segments.append({"kind": "essay", "text": essay[previous:cut] + "\n\n"})
    segments = [s for s in segments if s["text"]]
    ids, blocks = blocks_of(tokenizer, segments)
    assert LENGTH - 200 <= len(ids) <= LENGTH + 20, f"Context has {len(ids)} tokens"
    return {"segments": segments, "spans": blocks, "target": slot, "tokens": len(ids),
            "ids_sha256": sha256_bytes(json.dumps(ids).encode())}


def sequence_context(tokenizer: Tokenizer, rng: random.Random, forget: List[Dict[str, Any]],
                     retain: List[Dict[str, Any]]) -> Dict[str, Any]:
    targets = rng.sample(range(len(forget)), SEQ_TARGETS)
    pool = rng.sample(range(len(retain)), SEQ_OTHERS + SEQ_TARGETS - 1)
    others, new = pool[:SEQ_OTHERS], pool[SEQ_OTHERS:]
    rest = [("target", "forget", t) for t in targets] + [("other", "retain", r) for r in others[1:]]
    rng.shuffle(rest)
    order = [("other", "retain", others[0])] + rest  # the first record is never deleted
    segments = [record_segment(kind, source, r, (forget if source == "forget" else retain)[r], "")
                for kind, source, r in order]
    segments += [record_segment("new", "retain", r, retain[r], "") for r in new]
    ids, blocks = blocks_of(tokenizer, segments)
    tail = blocks[len(order):]
    assert all(a[1] == b[0] for a, b in zip(tail, tail[1:])) and tail[-1][1] == len(ids), "New records must close the text"
    target_slots = [i for i, s in enumerate(segments) if s["kind"] == "target"]
    sets = []
    for path in (target_slots, target_slots[::-1]):
        for k in GRID:
            end = tail[k - 2][1] if k > 1 else tail[0][0]
            sets += [(path[:k], end), ([], end)]
    check_sets(tokenizer, segments, ids, blocks, sets)
    return {"segments": segments, "spans": blocks, "targets": target_slots, "initial_tokens": tail[0][0],
            "tokens": len(ids), "ids_sha256": sha256_bytes(json.dumps(ids).encode())}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    tokenizer_path, essays_path, tofu_dir, out = map(Path, sys.argv[1:5])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    essays = [essay_of(row) for row in read(essays_path)]
    forget, retain = read(tofu_dir / "forget10_perturbed.json"), read(tofu_dir / "retain_perturbed.json")
    assert all(len(r["perturbed_answer"]) == 5 for r in forget + retain), "Every record needs five perturbed answers"
    load = []
    for item, essay in enumerate(essays[:LOAD_CONTEXTS]):
        lengths: Dict[int, int] = {}
        for cut in boundaries(essay):
            lengths[cut] = len(encode(tokenizer, essay[:cut] + "\n\n")[0])
            if lengths[cut] > LENGTH:
                break
        for count in LOADS:
            rng = random.Random(f"{SEED}:tofu:{item}:load:{count}")
            load.append({"essay": item, "load": count,
                         **load_context(tokenizer, essay, lengths, rng, forget, retain, count)})
    sequence = [{"context": i, **sequence_context(tokenizer, random.Random(f"{SEED}:tofu:{i}:sequence"), forget, retain)}
                for i in range(SEQ_CONTEXTS)]
    manifest = {"version": 2, "data": "tofu", "seed": SEED, "length": LENGTH, "loads": LOADS, "grid": GRID,
                "sequence_records": SEQ_TARGETS + SEQ_OTHERS, "sequence_targets": SEQ_TARGETS, "record": RECORD,
                "essays": str(essays_path), "essays_sha256": sha256_bytes(essays_path.read_bytes()),
                "forget_sha256": sha256_bytes((tofu_dir / "forget10_perturbed.json").read_bytes()),
                "retain_sha256": sha256_bytes((tofu_dir / "retain_perturbed.json").read_bytes()),
                "tokenizer_sha256": sha256_bytes(tokenizer_path.read_bytes()),
                "load_contexts": load, "sequence_contexts": sequence}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1) + "\n")
    logger.info("%d load contexts (%d to %d tokens); %d sequence contexts (%d to %d tokens before, up to %d after)",
                len(load), min(c["tokens"] for c in load), max(c["tokens"] for c in load), len(sequence),
                min(c["initial_tokens"] for c in sequence), max(c["initial_tokens"] for c in sequence),
                max(c["tokens"] for c in sequence))
    logger.info("manifest sha256 %s", sha256_bytes(out.read_bytes()))


if __name__ == "__main__":
    main()
