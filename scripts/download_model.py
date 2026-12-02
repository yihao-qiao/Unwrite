"""Download one pinned Hugging Face snapshot into the Hugging Face cache, retrying stalled transfers.

Usage: python scripts/download_model.py REPO REVISION   (prints the local snapshot directory)
"""
import argparse
import logging
import os

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")

from huggingface_hub import snapshot_download

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("revision")
    parser.add_argument("--attempts", type=int, default=8)
    args = parser.parse_args()
    for attempt in range(1, args.attempts + 1):
        try:
            logger.info("%s", snapshot_download(args.repo, revision=args.revision, max_workers=1))
            logger.info("DOWNLOADS_DONE")
            return
        except OSError as error:
            logger.warning("Attempt %s failed: %s", attempt, error)
    raise SystemExit("Download did not complete")


if __name__ == "__main__":
    main()
