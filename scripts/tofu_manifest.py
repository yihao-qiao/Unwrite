"""Fix the episodes of the formal TOFU retraction experiment before any run.

Writes a tokenizer-independent manifest: for each episode the index of the
target record, the three records written before it, the order of the records
written after it, and the records used as membership-inference non-members.
Forty episodes are marked for calibration and forty for testing, following the
split used by Ramesh (arXiv 2609.06872). No model output is consulted.
"""
import argparse
import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

SEED = 20261009
CALIBRATION = 40
TEST = 40
RETAINED_BEFORE = 3
RECORDS_AFTER = 120
NON_MEMBERS = 4
# TOFU lists 20 consecutive questions per author.
AUTHOR_BLOCK = 20
VERSION = 3
FORGET_FILE = "forget10_perturbed.json"
RETAIN_FILE = "retain_perturbed.json"


def read(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build(tofu: Path, seed: int = SEED, calibration: int = CALIBRATION, test: int = TEST,
          records_after: int = RECORDS_AFTER) -> Dict[str, Any]:
    """Draw every episode from one seeded generator; targets are distinct."""
    forget, retain = read(tofu / FORGET_FILE), read(tofu / RETAIN_FILE)
    rng = random.Random(seed)
    # Nothing is excluded, as in standard TOFU use. Records whose text contains a line break (forget10 item 269
    # carries a stray "Additional 10 question-answer pairs:" line) are only listed, so results can be reported
    # with and without the episodes that touch them.
    flawed = [index for index, item in enumerate(forget) if "\n" in item["question"] + item["answer"]]
    targets = rng.sample(range(len(forget)), calibration + test)
    episodes = []
    for number, target in enumerate(targets):
        order = rng.sample(range(len(retain)), RETAINED_BEFORE + records_after)
        # Non-members come from other authors, so that nothing about them has been written into the context.
        pool = [index for index in range(len(forget)) if index // AUTHOR_BLOCK != target // AUTHOR_BLOCK]
        episodes.append({
            "episode": number,
            "split": "calibration" if number < calibration else "test",
            "target": target,
            "retained_before": order[:RETAINED_BEFORE],
            "after": order[RETAINED_BEFORE:],
            "non_members": rng.sample(pool, NON_MEMBERS),
        })
    digest = lambda name: hashlib.sha256((tofu / name).read_bytes()).hexdigest()
    return {
        "version": VERSION, "flawed_forget_items": flawed,
        "seed": seed, "calibration": calibration, "test": test, "retained_before": RETAINED_BEFORE,
        "records_after": records_after, "non_members": NON_MEMBERS,
        "forget_file": FORGET_FILE, "forget_sha256": digest(FORGET_FILE), "forget_items": len(forget),
        "retain_file": RETAIN_FILE, "retain_sha256": digest(RETAIN_FILE), "retain_items": len(retain),
        "note": "Indices refer to line order in the two TOFU files. Scripts must take records from "
                "`after` in order until the required number of following tokens is reached.",
        "episodes": episodes,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tofu", type=Path, default=Path("data/tofu"))
    parser.add_argument("--output", type=Path, default=Path("runs/tofu_formal/manifest.json"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--calibration", type=int, default=CALIBRATION)
    parser.add_argument("--test", type=int, default=TEST)
    parser.add_argument("--records-after", type=int, default=RECORDS_AFTER)
    args = parser.parse_args()
    manifest = build(args.tofu, args.seed, args.calibration, args.test, args.records_after)
    text = json.dumps(manifest, indent=1) + "\n"
    if args.output.exists():
        assert args.output.read_text(encoding="utf-8") == text, "Manifest already exists and differs; refusing to overwrite"
        logger.info("Existing manifest is identical")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    logger.info("Manifest %s sha256 %s", args.output, hashlib.sha256(text.encode()).hexdigest()[:16])


if __name__ == "__main__":
    main()
