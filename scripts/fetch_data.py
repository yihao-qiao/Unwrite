"""Download the evaluation data into data/ at pinned revisions.

TOFU: the three JSON files used by scripts/tofu_manifest.py (locuslab/TOFU).
KVEraser NIAH: the test splits released with KVEraser (Graph-COM/KVEraser), converted from
parquet to JSON lines, one record per line, as read by unwrite/run_kveraser_retraction.py.

Usage:
    python scripts/fetch_data.py                       # everything into data/
    python scripts/fetch_data.py --contexts 1000 2000  # only some NIAH context sizes
Requires huggingface_hub and pyarrow.
"""
import argparse
import json
import logging
import shutil
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)

TOFU_REPO = "locuslab/TOFU"
TOFU_REVISION = "324592d84ae4f482ac7249b9285c2ecdb53e3a68"
TOFU_FILES = ("forget10_perturbed.json", "holdout10.json", "retain_perturbed.json")

KVERASER_REPO = "Graph-COM/KVEraser"
KVERASER_REVISION = "54c2dc02304290e706a029443665c6b26af4ad7c"  # commit "Publish KVEraser NIAH dataset"
KVERASER_CONTEXTS = (1000, 2000, 4000, 8000, 16000)


def fetch_tofu(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name in TOFU_FILES:
        path = hf_hub_download(TOFU_REPO, name, repo_type="dataset", revision=TOFU_REVISION)
        shutil.copyfile(path, out / name)
        logger.info("TOFU %s", name)


def fetch_kveraser(out: Path, contexts: list[int]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ctx in contexts:
        remote = f"niah/ctx{ctx}_t32/test-00000-of-00001.parquet"
        path = hf_hub_download(KVERASER_REPO, remote, repo_type="dataset", revision=KVERASER_REVISION)
        rows = pq.read_table(path).to_pylist()
        target = out / f"niah_ctx{ctx}_test.jsonl"
        with target.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        logger.info("KVEraser NIAH ctx%d: %d rows", ctx, len(rows))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--contexts", type=int, nargs="+", default=list(KVERASER_CONTEXTS))
    args = parser.parse_args()
    fetch_tofu(args.data / "tofu")
    fetch_kveraser(args.data / "kveraser", args.contexts)


if __name__ == "__main__":
    main()
