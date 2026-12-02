"""Evaluate a trained KVEraser eraser on Qwen3.5-4B (instruct) on KVEraser's needle data. Inference only, float32,
adapter weights from `train_hybrid_kveraser.py`.

Per item the frozen model reads the context in two calls as in training (`hybrid_kveraser.read`): the part before the
record, kept as the prefix state, then the record and the rest (long texts in chunks of `--chunk` tokens, which
changes only the kernels' batch shapes). The run that skips the record continues from the saved prefix state. The
eraser rereads the record after the prefix state (`steer`), and its entries replace the record's attention entries
(`edited`), with positions and length unchanged. Conditions:

* `record_present`, `replay`: read as above; they reproduce the rows of `run_hybrid_needle.py`;
* `kveraser_e1`: recurrent and convolution state as read (KVEraser alone, the E1 eraser);
* `kveraser_e2_replay`: recurrent and convolution state of the run that skipped the record (the E2 eraser's
  reference row, which separates the eraser's error from Unwrite's truncation error).

E2 paired with fixed-storage Unwrite needs the Unwrite rollout and is built in the rollout runner, not here.

Tokens. Needle items are split exactly as in `run_hybrid_needle.build` (prefix, record and rest encoded separately),
so that rows pair item by item with those of `run_hybrid_needle.py`; each row records whether this equals KVEraser's split
of the whole-prompt encoding (`hybrid_kveraser.token_span`).

Scoring follows KVEraser's `evaluate.py` and `kveraser/metrics.py` (github.com/Graph-COM/KVEraser at f6209d4, read,
not run): greedy decoding of `tokens_to_generate` (32) tokens, stopping at the generation config's end tokens, decoded
without special tokens; rows also get the losses and scores of `run_hybrid_needle.probe`.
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

import hybrid_kveraser as hk
import hybrid_state as hs
import kveraser_metrics as km
import run_hybrid_needle as rn
import run_hybrid_retraction as hr
from train_hybrid_kveraser import load_adapter

logger = logging.getLogger(__name__)

ANSWER_TOKENS = 32  # KVEraser's DatasetSpec default; no evaluation set overrides it


def task_of(path: Path) -> str:
    name = path.name
    if not re.fullmatch(r"eval_niah_ctx\d+\.jsonl", name):
        raise ValueError(f"Not a needle evaluation file: {name}")
    return "niah"


def split_item(tokenizer: Any, raw: Dict[str, Any]) -> Dict[str, Any]:
    """Prefix, record and rest token ids, the questions, and whether the split equals KVEraser's."""
    prompt = raw["cached_prompt"]
    start_char, end_char = (int(v) for v in raw["erase_span"]["cached_prompt_char_span"])
    assert prompt[start_char:end_char] == raw["erase_span"]["text"], "Erase span does not match the prompt"
    enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    start, end = hk.token_span(enc["offset_mapping"], start_char, end_char)
    ids = list(enc["input_ids"])
    sample = rn.build(tokenizer, raw, "instruct")
    sample["same_split"] = (sample["prefix"] == ids[:start] and sample["record"] == ids[start:end]
                            and sample["post"] == ids[end:])
    return sample


def read_chunks(runner: hs.HybridRunner, ids: List[int], state: Optional[hs.HybridState], chunk: int
                ) -> Optional[hs.HybridState]:
    for first in range(0, len(ids), chunk):
        state = hk.step(runner, ids[first:first + chunk], state, keep=1).past_key_values
    return state


def fingerprint(state: hs.HybridState) -> float:
    return float(sum(t.double().sum() for t in state.state["recurrent"] + state.state["conv"] + state.state["keys"]))


def generate(runner: hs.HybridRunner, tokenizer: Any, state: hs.HybridState, query: List[int], stop: set) -> Dict[str, Any]:
    """KVEraser's `prime_query` + `decode_with_count`: greedy, stop at an end token, decode without special tokens."""
    out = runner.step(torch.tensor([query], device=runner.model.device), state)
    tokens: List[int] = []
    for _ in range(ANSWER_TOKENS):
        token = int(out.logits[0, -1].argmax())
        tokens.append(token)
        if token in stop:
            break
        out = runner.step(torch.tensor([[token]], device=runner.model.device), out.past_key_values)
    return {"generated_text": tokenizer.decode(tokens, skip_special_tokens=True), "generated_tokens": len(tokens)}


def score(runner: hs.HybridRunner, tokenizer: Any, state: hs.HybridState, sample: Dict[str, Any],
          raw: Dict[str, Any], stop: set) -> Dict[str, Any]:
    out = rn.probe(runner, tokenizer, state, sample, "query", "instruct")
    out = {key: value[0] for key, value in out.items()}
    reply = generate(runner, tokenizer, state, sample["query"], stop)
    out.update(reply, **km.score_prediction(reply["generated_text"], raw))
    return out


def run_item(runner: hs.HybridRunner, peft_model: Any, tokenizer: Any, raw: Dict[str, Any], eraser: str,
             chunk: int, stop: set, clock: Dict[str, float]) -> Dict[str, Any]:
    sample = split_item(tokenizer, raw)
    start = len(sample["prefix"])
    with torch.no_grad():
        tick = time.perf_counter()
        with hk.adapter(peft_model, False):
            prefix = read_chunks(runner, sample["prefix"], None, chunk)
            before = fingerprint(prefix)
            full = read_chunks(runner, sample["record"] + sample["post"], prefix, chunk)
            skipped = read_chunks(runner, sample["post"], prefix, chunk)
            assert fingerprint(prefix) == before, "Reading from the prefix state changed it"
        clock["read"] = time.perf_counter() - tick
        tick = time.perf_counter()
        steering = hk.steer(runner, peft_model, prefix, sample["record"])
        states = {"record_present": full, "replay": skipped}
        if eraser == "e1":
            states["kveraser_e1"] = hk.edited(full, steering, start)
        else:
            states["kveraser_e2_replay"] = hk.edited(full, steering, start, recurrent=skipped)
        clock["steer"] = time.perf_counter() - tick
        tick = time.perf_counter()
        with hk.adapter(peft_model, False):
            conditions = {name: score(runner, tokenizer, state, sample, raw, stop) for name, state in states.items()}
        clock["answer"] = time.perf_counter() - tick
    return {"prefix_tokens": start, "record_tokens": len(sample["record"]), "post_tokens": len(sample["post"]),
            "same_split": sample["same_split"], "conditions": conditions}


def stop_tokens(model: Any, tokenizer: Any) -> set:
    """KVEraser's `_stop_token_ids`: the generation config's end tokens, else the tokenizer's."""
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is None:
        eos = tokenizer.eos_token_id
    if eos is None:
        return set()
    return {int(eos)} if isinstance(eos, int) else {int(v) for v in eos}


def evaluate_file(runner: hs.HybridRunner, peft_model: Any, tokenizer: Any, data: Path, output: Path,
                  shared: Dict[str, Any], versions: Dict[str, Any], start: int, limit: Optional[int]) -> int:
    """Evaluate one data file into its own directory, resuming from saved items; returns the number of failures."""
    task = task_of(data)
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
            row = run_item(runner, peft_model, tokenizer, raw, shared["eraser"], shared["chunk"],
                           set(shared["stop_tokens"]), clock)
            seconds = time.perf_counter() - tick
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
            rows.append({"id": raw["id"], "index": index, "seconds": seconds, "peak_gib": peak, "clock": clock, **row})
            logger.info("%s item %s (%d tokens, record %d) done in %.1f s %s, peak %.1f GiB, same split %s; em %s",
                        task, raw["id"], row["prefix_tokens"] + row["record_tokens"] + row["post_tokens"],
                        row["record_tokens"], seconds, {k: round(v, 1) for k, v in clock.items()}, peak,
                        row["same_split"], {name: c["em"] for name, c in row["conditions"].items()})
        except Exception:
            failures.append(traceback.format_exc())
            logger.error("%s item %s failed:\n%s", task, raw["id"], failures[-1])
        hr.save(results_path, {"rows": rows, "failures": earlier + failures})
        if len(failures) >= 2:
            break
    logger.info("%s: %s rows, %s failures", data.name, len(rows), len(failures))
    return len(failures)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local Qwen3.5-4B (instruct) snapshot")
    parser.add_argument("--adapter", type=Path, required=True, help="Directory with adapter_model.safetensors")
    parser.add_argument("--eraser", choices=["e1", "e2"], required=True)
    parser.add_argument("--data", type=Path, nargs="+", required=True,
                        help="data/kveraser/eval_niah_ctxN.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="Root; each data file gets <root>/<file stem>")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    tasks = [task_of(path) for path in args.data]  # fail on an unknown file before loading the model
    trained = json.loads((args.adapter.parent / "run_config.json").read_text())
    if trained.get("stage") != "finetune" or trained.get("variant") != args.eraser:
        raise ValueError(f"{args.adapter} is stage {trained.get('stage')}, eraser {trained.get('variant')}")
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
    import peft
    import transformers
    shared = {"model": args.model, "adapter": str(args.adapter), "adapter_sha256": hr.sha256(weights),
              "eraser": args.eraser, "chunk": args.chunk, "dtype": "float32", "answer_tokens": ANSWER_TOKENS,
              "stop_tokens": sorted(stop_tokens(model, tokenizer))}
    versions = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else args.device}
    logger.info("eraser %s, %d LoRA modules, stop tokens %s, tasks %s", args.eraser, expected, shared["stop_tokens"], tasks)
    failed = 0
    for path in args.data:
        failed += evaluate_file(runner, peft_model, tokenizer, path, args.output / path.stem, shared, versions,
                                args.start, args.limit)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
