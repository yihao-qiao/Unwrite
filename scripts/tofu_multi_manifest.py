"""Fix the episodes of the sequential-deletion experiment before any run.

Ramesh (arXiv 2609.06872, maintenance follow-up) takes pairs of targets in one context, deletes one, adds a
new record, deletes the other, and repeats the path in the opposite order. This manifest fixes, for each
episode, the targets written into one context (from different TOFU authors, never shared between episodes),
the retained records before, between and after them. A run uses the first D targets and deletes them in the
listed order and in the reverse order. No model output is consulted.
"""
import argparse
import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict

from tofu_manifest import AUTHOR_BLOCK, FORGET_FILE, RETAIN_FILE, RETAINED_BEFORE, read

logger = logging.getLogger(__name__)

SEED = 20261012
CALIBRATION = 40
TEST = 40
TARGETS = 4
RECORDS_AFTER = 120
VERSION = 1


def build(tofu: Path, seed: int = SEED) -> Dict[str, Any]:
    """Draw every episode from one seeded generator; no target appears in two episodes."""
    forget, retain = read(tofu / FORGET_FILE), read(tofu / RETAIN_FILE)
    rng = random.Random(seed)
    flawed = [index for index, item in enumerate(forget) if "\n" in item["question"] + item["answer"]]
    unused = set(range(len(forget)))
    episodes = []
    for number in range(CALIBRATION + TEST):
        targets = []
        while len(targets) < TARGETS:
            authors = {target // AUTHOR_BLOCK for target in targets}
            targets.append(rng.choice(sorted(index for index in unused if index // AUTHOR_BLOCK not in authors)))
            unused.discard(targets[-1])
        order = rng.sample(range(len(retain)), RETAINED_BEFORE + TARGETS + RECORDS_AFTER)
        episodes.append({"episode": number, "split": "calibration" if number < CALIBRATION else "test",
                         "targets": targets, "retained_before": order[:RETAINED_BEFORE],
                         "between": order[RETAINED_BEFORE:RETAINED_BEFORE + TARGETS],
                         "after": order[RETAINED_BEFORE + TARGETS:]})
    digest = lambda name: hashlib.sha256((tofu / name).read_bytes()).hexdigest()
    return {"version": VERSION, "flawed_forget_items": flawed, "seed": seed, "calibration": CALIBRATION, "test": TEST,
            "targets": TARGETS, "forget_file": FORGET_FILE, "forget_sha256": digest(FORGET_FILE),
            "retain_file": RETAIN_FILE, "retain_sha256": digest(RETAIN_FILE),
            "note": "Each target is followed by one record from `between`; records from `after` are taken in order.",
            "episodes": episodes}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tofu", type=Path, default=Path("data/tofu"))
    parser.add_argument("--output", type=Path, default=Path("runs/tofu_multi/manifest.json"))
    args = parser.parse_args()
    text = json.dumps(build(args.tofu), indent=1) + "\n"
    if args.output.exists():
        assert args.output.read_text(encoding="utf-8") == text, "Manifest already exists and differs; refusing to overwrite"
        logger.info("Existing manifest is identical")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    logger.info("Manifest %s sha256 %s", args.output, hashlib.sha256(text.encode()).hexdigest()[:16])


if __name__ == "__main__":
    main()
