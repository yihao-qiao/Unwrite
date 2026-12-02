"""Fetch KVEraser's evaluation NIAH splits (with the instruction-only query) and check them against our test splits.

The flat `niah/ctx{N}_t32` configurations that `fetch_data.py` reads hold the same items but not the `variants`
column, which carries the instruction-only query (`prompt_forget_query_suffix`) that KVEraser's baseline uses.
This script reads `qwen3_8b/v1/eval/niah/ctx{N}` at a pinned revision, writes one JSON line per item to
`data/kveraser/eval_niah_ctx{N}.jsonl`, records each parquet file's SHA-256, and checks that every item present
in our existing `niah_ctx{N}_test.jsonl` has the same id, prompt, erase span and answers.

Usage: python scripts/fetch_kveraser_eval.py --data data
Requires huggingface_hub and pyarrow.
"""
import argparse
import hashlib
import json
import logging
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)

REPO = "Graph-COM/KVEraser"
REVISION = "7bb2c5b2f11c8d030a6911bb86ab14996837e043"  # holds the eval/niah splits
CONTEXTS = (1000, 2000, 4000, 8000, 16000, 32000)
SAME = ("cached_prompt", "erase_span_text", "erase_span_start", "erase_span_end", "original_answers", "erased_answers",
        "query", "query_suffix", "edited_cached_prompt")


def flat(row: dict) -> dict:
    """The eval rows nest some fields; lift the ones the flat splits carry to the top level, keep the rest."""
    out = dict(row)
    for group in ("erase_span", "targets", "variants"):
        if isinstance(row.get(group), dict):
            for key, value in row[group].items():
                out.setdefault(key, value)
    span = row.get("erase_span") or {}
    if isinstance(span, dict) and "cached_prompt_char_span" in span and "erase_span_start" not in out:
        out["erase_span_start"], out["erase_span_end"] = span["cached_prompt_char_span"]
        out["erase_span_text"] = span.get("text")
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    out = args.data / "kveraser"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"repo": REPO, "revision": REVISION, "files": {}}
    for ctx in CONTEXTS:
        remote = f"qwen3_8b/v1/eval/niah/ctx{ctx}/test-00000-of-00001.parquet"
        path = Path(hf_hub_download(REPO, remote, repo_type="dataset", revision=REVISION))
        rows = [flat(row) for row in pq.read_table(path).to_pylist()]
        target = out / f"eval_niah_ctx{ctx}.jsonl"
        target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        manifest["files"][remote] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": len(rows),
                                     "written": str(target)}
        assert all(row.get("prompt_forget_query_suffix") for row in rows), f"ctx{ctx}: rows without the forget query"
        ours = out / f"niah_ctx{ctx}_test.jsonl"
        if ours.exists():
            mine = {json.loads(line)["id"]: json.loads(line) for line in ours.read_text(encoding="utf-8").splitlines()}
            theirs = {row["id"]: row for row in rows}
            assert set(mine) == set(theirs), f"ctx{ctx}: item ids differ from {ours}"
            compared = [key for key in SAME if all(key in mine[i] and key in theirs[i] for i in mine)]
            assert {"cached_prompt", "erase_span_text", "erased_answers"} <= set(compared), f"ctx{ctx}: {compared}"
            for key in compared:
                bad = [i for i in mine if mine[i][key] != theirs[i][key]]
                assert not bad, f"ctx{ctx}: field {key} differs for items {bad[:5]}"
            logger.info("ctx%d: %d rows, identical to %s on %s", ctx, len(rows), ours.name, ", ".join(compared))
        else:
            logger.info("ctx%d: %d rows (no earlier split to compare)", ctx, len(rows))
    (out / "eval_niah_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
