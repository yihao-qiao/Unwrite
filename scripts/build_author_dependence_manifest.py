"""Fixed manifest of the same-author control of the multi-record experiments.

Each context holds 17 TOFU records at sentence boundaries of an essay from KVEraser's 4K needle test split, about
LENGTH tokens in all, as the load experiment of build_multi_record_manifest.py. The first record is the target (a row of
forget10_perturbed); of the 16 later record slots, N hold other questions about the target's author (the same author
block of forget10, 20 rows per author) and the rest hold one question each from 16 different retain authors. For one
essay the target, the essay cut, the record positions and the retain records are shared by every N, and the
same-author slots are nested (those of N are the first N of one random order), so the contexts differ only in which
later records are about the target's author. Same-author answers are longer than retain answers, so the essay after
the last record is cut per N to keep every context near LENGTH tokens.

The output has the load manifest's format, so `run_multi_record.py --experiment load --manifest` runs it unchanged;
each context also records `same` (N) and `same_records` (record indices, in context order, of the same-author records).

Usage: uv run --no-project --with tokenizers python -I scripts/build_author_dependence_manifest.py TOKENIZER_JSON
       data/kveraser/niah_ctx4000_test.jsonl data/tofu runs/multi_record/manifest_author.json
"""
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_multi_record_manifest as base  # noqa: E402

logger = logging.getLogger(__name__)

SEED = 20261102
LENGTH = base.LENGTH
LATER = 16  # record slots after the target
SAME = [0, 1, 2, 4, 8, 16]  # Lee et al.'s K grid, as the load experiment
CONTEXTS = 100  # per N
BLOCK = 20  # TOFU rows per author, stored consecutively


def contexts_for(tokenizer: Tokenizer, essay: str, lengths: Dict[int, int], rng: random.Random,
                 forget: List[Dict[str, Any]], retain: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    target = rng.randrange(len(forget))
    author = target // BLOCK
    same_rows = rng.sample([r for r in range(author * BLOCK, (author + 1) * BLOCK) if r != target], LATER)
    retain_rows = [a * BLOCK + rng.randrange(BLOCK) for a in rng.sample(range(len(retain) // BLOCK), LATER)]
    order = rng.sample(range(LATER), LATER)  # later slots in the order they turn into same-author records
    plans = {}
    for n in SAME:
        chosen = {slot: same_rows[j] for j, slot in enumerate(order[:n])}
        records = [base.record_segment("target", "forget", target, forget[target], "\n\n")]
        records += [base.record_segment("other", "forget", chosen[s], forget[chosen[s]], "\n\n") if s in chosen else
                    base.record_segment("other", "retain", retain_rows[s], retain[retain_rows[s]], "\n\n")
                    for s in range(LATER)]
        plans[n] = (records, sorted(1 + s for s in chosen))
    sizes = {n: sum(len(base.encode(tokenizer, s["text"])[0]) for s in records) for n, (records, _) in plans.items()}
    cuts = {n: max(c for c, k in lengths.items() if k + size <= LENGTH) for n, size in sizes.items()}
    places = [c for c in lengths if c < min(cuts.values())]
    assert len(places) >= LATER + 1, "Essay has too few sentence boundaries"
    slots = sorted(rng.sample(places, LATER + 1))  # shared by every N; only the essay after the last record differs
    out = []
    for n, (records, same_records) in plans.items():
        cut = cuts[n]
        segments, previous = [], 0
        for at, segment in zip(slots, records):
            segments.append({"kind": "essay", "text": essay[previous:at]})
            segments.append(segment)
            previous = at
        segments.append({"kind": "essay", "text": essay[previous:cut] + "\n\n"})
        segments = [s for s in segments if s["text"]]
        ids, blocks = base.blocks_of(tokenizer, segments)
        assert LENGTH - 200 <= len(ids) <= LENGTH + 20, f"Context has {len(ids)} tokens"
        out.append({"load": LATER + 1, "same": n, "same_records": same_records, "author": author,
                    "segments": segments, "spans": blocks, "target": 0, "tokens": len(ids),
                    "ids_sha256": base.sha256_bytes(json.dumps(ids).encode())})
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    tokenizer_path, essays_path, tofu_dir, out = map(Path, sys.argv[1:5])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    essays = [base.essay_of(row) for row in base.read(essays_path)]
    forget, retain = base.read(tofu_dir / "forget10_perturbed.json"), base.read(tofu_dir / "retain_perturbed.json")
    assert len(forget) % BLOCK == 0 and len(retain) % BLOCK == 0, "TOFU files must hold whole author blocks"
    assert all(len(r["perturbed_answer"]) == 5 for r in forget + retain), "Every record needs five perturbed answers"
    load = []
    for item, essay in enumerate(essays[:CONTEXTS]):
        lengths: Dict[int, int] = {}
        for cut in base.boundaries(essay):
            lengths[cut] = len(base.encode(tokenizer, essay[:cut] + "\n\n")[0])
            if lengths[cut] > LENGTH:
                break
        rng = random.Random(f"{SEED}:tofu:{item}:author")
        load += [{"essay": item, **c} for c in contexts_for(tokenizer, essay, lengths, rng, forget, retain)]
    manifest = {"version": 2, "data": "tofu", "design": "same_author", "seed": SEED, "length": LENGTH,
                "same": SAME, "later": LATER, "record": base.RECORD,
                "essays": str(essays_path), "essays_sha256": base.sha256_bytes(essays_path.read_bytes()),
                "forget_sha256": base.sha256_bytes((tofu_dir / "forget10_perturbed.json").read_bytes()),
                "retain_sha256": base.sha256_bytes((tofu_dir / "retain_perturbed.json").read_bytes()),
                "tokenizer_sha256": base.sha256_bytes(tokenizer_path.read_bytes()),
                "load_contexts": load, "sequence_contexts": []}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1) + "\n")
    logger.info("%d contexts (%d to %d tokens)", len(load), min(c["tokens"] for c in load), max(c["tokens"] for c in load))
    logger.info("manifest sha256 %s", base.sha256_bytes(out.read_bytes()))


if __name__ == "__main__":
    main()
