"""The E2 eraser with fixed-storage Unwrite on Qwen3.5-4B (instruct): the combined row of the KVEraser needle data.

Inference only, float32, adapter weights from `train_hybrid_kveraser.py`. The combination is evaluated on the needle
data, so this runner reads only `eval_niah_ctx*.jsonl`.

Per item:

1. The frozen model reads the part before the record in chunks of `--chunk` tokens, and the E2 eraser rereads the
   record after that state (`hybrid_kveraser.steer`), exactly as `run_hybrid_kveraser_eval.run_item` does. The
   eraser's entries depend only on the prefix and the record.
2. The frozen model reads the item in the worlds of `run_hybrid_needle` with its block rollout
   (`hybrid_chunked.rollout`): record present, replay and fixed-storage Unwrite (`approx`) at `--ranks`, truncated
   every `--interval` tokens, with the per-item seed of `run_hybrid_needle` (`--seed * 1000 + index`).
3. At the end of the item every condition is asked one row at a time and scored by
   `run_hybrid_kveraser_eval.score` (KVEraser's greedy reply and strict match, plus the losses and scores of
   `run_hybrid_needle.probe`):

   * `record_present`, `replay`, `approx_rank{r}`: the rollout rows;
   * `kveraser_e2_replay`: the record-present row with the eraser's entries in the record's slots and the recurrent
     and convolution state of replay (the reference row of the E2 evaluation);
   * `kveraser_e2_unwrite_rank{r}`: the `approx_rank{r}` row with the eraser's entries in the record's slots, which
     are attended to again. Its attention entries are those of the record-present run elsewhere (fixed storage) and
     its recurrent state is Unwrite's: attention layers by KVEraser, recurrent layers by Unwrite.

Item by item, `record_present`, `replay` and `kveraser_e2_replay` equal the rows of `run_hybrid_kveraser_eval.py
--eraser e2`, and `approx_rank{r}` the row of `run_hybrid_needle.py --variant instruct` up to the truncation's random
draws: the range finder draws its noise for all truncated rows at once, so a run that keeps other truncated rows sees
other draws. Checked on small random models by `check_hybrid_kveraser_unwrite.py`.
"""
import argparse
import json
import logging
import re
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

import hybrid_chunked as hc
import hybrid_kveraser as hk
import hybrid_state as hs
import run_hybrid_kveraser_eval as ev
import run_hybrid_retraction as hr
from train_hybrid_kveraser import load_adapter

logger = logging.getLogger(__name__)



def conditions_of(ranks: List[int]) -> List[str]:
    return (["record_present", "replay"] + [f"approx_rank{r}" for r in ranks] + ["kveraser_e2_replay"]
            + [f"kveraser_e2_unwrite_rank{r}" for r in ranks])


def build_states(settled: hs.HybridState, steering: List[Any], start: int, ranks: List[int]) -> Dict[str, Any]:
    """Name -> function giving that condition's one-row state (built when asked, so one extra row at a time)."""
    row = lambda i: hc.take(settled, [i])  # noqa: E731
    approx = {r: 2 + i for i, r in enumerate(ranks)}
    states: Dict[str, Any] = {"record_present": lambda: row(hr.FACTUAL), "replay": lambda: row(hr.REPLAY)}
    for r, i in approx.items():
        states[f"approx_rank{r}"] = lambda i=i: row(i)
    states["kveraser_e2_replay"] = lambda: hk.edited(row(hr.FACTUAL), steering, start, recurrent=row(hr.REPLAY))
    for r, i in approx.items():
        states[f"kveraser_e2_unwrite_rank{r}"] = lambda i=i: hk.edited(row(i), steering, start)
    return states


def run_item(runner: hs.HybridRunner, peft_model: Any, tokenizer: Any, raw: Dict[str, Any], index: int,
             ranks: List[int], interval: int, seed: int, chunk: int, stop: set, rollout: Any,
             clock: Dict[str, float]) -> Dict[str, Any]:
    """`rollout(episode, edited, interval, seed, visit)` is `hybrid_chunked.rollout` with its propagator bound."""
    sample = ev.split_item(tokenizer, raw)
    start = len(sample["prefix"])
    with torch.no_grad():
        tick = time.perf_counter()
        with hk.adapter(peft_model, False):
            prefix = ev.read_chunks(runner, sample["prefix"], None, chunk)
        # copies, so that the eraser's cache over the prefix is freed before the rollout (2 GiB at 32K)
        steering = [(k.clone(), v.clone()) for k, v in hk.steer(runner, peft_model, prefix, sample["record"])]
        prefix = None
        clock["steer"] = time.perf_counter() - tick
        tick = time.perf_counter()
        episode = {"prefix": sample["prefix"], "record": sample["record"], "post": sample["post"],
                   "snapshots": {len(sample["post"]): len(sample["post"])}}
        kept: Dict[str, Any] = {}
        with hk.adapter(peft_model, False):
            rollout(episode, [("approx", r) for r in ranks], interval, seed * 1000 + index,
                    lambda **seen: kept.update(seen))
        clock["rollout"] = time.perf_counter() - tick
        assert kept["record"] == slice(start, start + len(sample["record"])), "Record slots differ from the split"
        tick = time.perf_counter()
        states = build_states(kept["settled"], steering, start, ranks)
        conditions = {}
        with hk.adapter(peft_model, False):
            for name in conditions_of(ranks):
                conditions[name] = ev.score(runner, tokenizer, states[name](), sample, raw, stop)
        clock["answer"] = time.perf_counter() - tick
    return {"prefix_tokens": start, "record_tokens": len(sample["record"]), "post_tokens": len(sample["post"]),
            "same_split": sample["same_split"], "conditions": conditions}


def evaluate_file(runner: hs.HybridRunner, peft_model: Any, tokenizer: Any, data: Path, output: Path,
                  shared: Dict[str, Any], versions: Dict[str, Any], rollout: Any, start: int,
                  limit: Optional[int]) -> int:
    """One data file into its own directory, resuming from saved items; returns the number of failures."""
    task = ev.task_of(data)
    context = int(re.search(r"ctx(\d+)", data.name).group(1))
    lines = data.read_text(encoding="utf-8").splitlines()
    stop_at = len(lines) if limit is None else min(len(lines), start + limit)
    items = [(index, json.loads(lines[index])) for index in range(start, stop_at)]
    config = {**shared, "task": task, "data": str(data), "data_sha256": hr.sha256(data),
              "items": [index for index, _ in items]}
    output.mkdir(parents=True, exist_ok=True)
    results_path, meta_path = output / "results.json", output / "meta.json"
    rows: List[Dict[str, Any]] = []
    earlier: List[str] = []
    runs = [versions]
    if results_path.exists():
        previous = json.loads(meta_path.read_text())
        assert previous["config"] == config, f"{output} holds results from a different configuration"
        saved = json.loads(results_path.read_text())
        rows, earlier, runs = saved["rows"], saved["failures"], previous["runs"] + [versions]
    hr.save(meta_path, {"config": config, "runs": runs})
    done = {row["id"] for row in rows}
    failures: List[str] = []
    for index, raw in items:
        if raw["id"] in done:
            continue
        try:
            clock: Dict[str, float] = {}
            tick = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            row = run_item(runner, peft_model, tokenizer, raw, index, shared["ranks"], shared["interval"],
                           shared["seed"], shared["chunk"], set(shared["stop_tokens"]), rollout, clock)
            seconds = time.perf_counter() - tick
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
            rows.append({"id": raw["id"], "index": index, "context": context, "seconds": seconds, "peak_gib": peak,
                         "clock": clock, **row})
            logger.info("item %s (%d tokens) done in %.1f s %s, peak %.1f GiB; em %s", raw["id"],
                        row["prefix_tokens"] + row["record_tokens"] + row["post_tokens"], seconds,
                        {k: round(v, 1) for k, v in clock.items()}, peak,
                        {name: c["em"] for name, c in row["conditions"].items()})
        except Exception:
            failures.append(traceback.format_exc())
            logger.error("item %s failed:\n%s", raw["id"], failures[-1])
        hr.save(results_path, {"rows": rows, "failures": earlier + failures})
        if len(failures) >= 2:
            break
    logger.info("%s: %s rows, %s failures", data.name, len(rows), len(failures))
    return len(failures)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local Qwen3.5-4B (instruct) snapshot")
    parser.add_argument("--adapter", type=Path, required=True, help="E2 directory with adapter_model.safetensors")
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="data/kveraser/eval_niah_ctx{N}.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="Root; each data file gets <root>/<file stem>")
    parser.add_argument("--ranks", default="32", help="Ranks of fixed-storage Unwrite, comma separated")
    parser.add_argument("--interval", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261101, help="run_hybrid_needle's default")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    ranks = [int(x) for x in args.ranks.split(",")]
    for path in args.data:
        ev.task_of(path)  # fail on a file other than the needle data before loading the model
    trained = json.loads((args.adapter.parent / "run_config.json").read_text())
    if trained.get("stage") != "finetune" or trained.get("variant") != "e2":
        raise ValueError(f"{args.adapter} is stage {trained.get('stage')}, eraser {trained.get('variant')}; need E2")
    if not (args.adapter.parent / "metrics.json").exists():
        raise ValueError(f"{args.adapter.parent} has not finished training")
    model, tokenizer = hr.load_model(args.model, torch.float32, args.device, "torch")
    runner = hs.HybridRunner(model)
    peft_model = hk.attach(model, trainable=False)
    expected = 4 * len(runner.attention_ids) + 3 * (len(runner.attention_ids) + len(runner.linear_ids))
    if len(hk.lora_modules(peft_model)) != expected:
        raise ValueError(f"{len(hk.lora_modules(peft_model))} LoRA modules, expected {expected}")
    weights = args.adapter / "adapter_model.safetensors"
    load_adapter(peft_model, weights)
    peft_model.eval()
    propagator = hc.BlockPropagator(model, runner.linear_ids, row=hr.FACTUAL)
    attention = hc.BorrowedAttention()
    rollout = lambda *a: hc.rollout(runner, propagator, attention, *a)  # noqa: E731
    import peft
    import transformers
    shared = {"model": args.model, "adapter": str(args.adapter), "adapter_sha256": hr.sha256(weights), "eraser": "e2",
              "ranks": ranks, "interval": args.interval, "seed": args.seed, "rollout": "block", "kernels": "torch",
              "chunk": args.chunk, "dtype": "float32", "answer_tokens": ev.ANSWER_TOKENS,
              "stop_tokens": sorted(ev.stop_tokens(model, tokenizer)), "conditions": conditions_of(ranks)}
    versions = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else args.device}
    logger.info("E2 + Unwrite ranks %s, %d LoRA modules, stop tokens %s", ranks, expected, shared["stop_tokens"])
    failed = 0
    for path in args.data:
        failed += evaluate_file(runner, peft_model, tokenizer, path, args.output / path.stem, shared, versions,
                                rollout, args.start, args.limit)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
