"""Download KVEraser's training data (pre-training and fine-tuning shards with their manifest) at the pinned revision.

The files land in `<out>/qwen3_8b/v1/`; `unwrite/train_hybrid_kveraser.py --data-root <out>` checks every shard's size,
SHA-256 and row count against `qwen3_8b/v1/manifest.json` before training.

Usage: python scripts/fetch_kveraser_train.py --out data/kveraser_train
Requires huggingface_hub.
"""
import argparse
import logging
from pathlib import Path

from huggingface_hub import snapshot_download

logger = logging.getLogger(__name__)

REPO = "Graph-COM/KVEraser"
REVISION = "7bb2c5b2f11c8d030a6911bb86ab14996837e043"
PATTERNS = ["qwen3_8b/v1/manifest.json", "qwen3_8b/v1/pretrain/*", "qwen3_8b/v1/finetune/*"]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/kveraser_train"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=PATTERNS,
                             local_dir=str(args.out))
    logger.info("%s: %d parquet files", path, len(list(Path(path).rglob("*.parquet"))))


if __name__ == "__main__":
    main()
