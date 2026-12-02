"""KVEraser needle data on Qwen3.5-4B, base and instruct: Unwrite against the baselines of Ramesh and KVEraser.

Two variants:

* `base` (Qwen3.5-4B-Base, the hybrid of the paper): the essay body as plain text and the needle stem as the
  question, as in the recurrent runs (`run_kveraser_retraction.py`); the answer is the continuation's first line;
* `instruct` (Qwen3.5-4B): KVEraser's chat prompts exactly as published (`cached_prompt`, then `query_suffix`), the
  reply decoded for up to 32 tokens and scored as KVEraser scores it (its digit runs must equal the answers kept).

Every item is read once; the earlier needle is the record, so the worlds kept during reading are those of the hybrid
experiment (`run_hybrid_retraction.rollout`): record present, replay (the record-free run), Unwrite with fixed
storage (`approx`) and with tracked attention (`exact`) at the given ranks. At the end, the baselines are built from
the record-present row: attention masking, propagation, masking + propagation (Ramesh), delete-and-shift
(KVEraser: the record's attention entries removed and the later keys rotated to their shifted positions, recurrent
state untouched) and instruction-only (KVEraser's forget query for `instruct`, the appendix-E sentence for `base`).

Per condition: loss of the kept and the deleted number after the question, the greedy answer, whether its first
number is the kept one, KVEraser's strict exact match, and whether the deleted number appears. Inference only; the
items of one output directory are a contiguous shard (`--start`, `--limit`), and a rerun resumes from saved items.

`--rollout block` reads the tokens after the record in blocks that end at the truncation points
(`hybrid_chunked.rollout`, checked against the one-token rollout by `check_hybrid_chunked.py`); `--rollout token`
is the one-token `run_hybrid_retraction.rollout` (the default). The paper's runs use `--rollout block`.

`--probe-rows n` asks the questions of the final conditions n rows at a time instead of all at once, to bound memory
at 16K and 32K tokens; rows never interact, so only the batch shape of the kernels changes (checked by
`check_hybrid_needle.py`). It is recorded per run in `meta.json`, not in the configuration, so a shard resumes with
or without it.
"""
import argparse
import json
import logging
import re
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import torch

import evaluate_linear_attention_baselines as base_prompts
import hybrid_chunked as hc
import hybrid_state as hs
import run_hybrid_retraction as hr
from evaluate_linear_attention_step0 import rebuild
from pilot_kveraser_recall import BODY, STEM

logger = logging.getLogger(__name__)

NEEDLE = "One of the special magic numbers for {key} is: {number}."
NUMBER = re.compile(r"\d+")
KEY = re.compile(r"special magic numbers for (\S+) is: <NUMBER>")  # the eval rows carry the key only here
ANSWER_TOKENS = {"base": 12, "instruct": 32}  # recurrent runs / KVEraser's tokens_to_generate
CONDITIONS = ["attention_masking", "propagation", "masking_and_propagation", "delete_and_shift"]


def encode(tokenizer: Any, text: str) -> List[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def tail(tokenizer: Any, head: str, number: str) -> List[int]:
    """Tokens of `number` as they come after `head` when both are encoded together (as `number_batch` does)."""
    start, full = encode(tokenizer, head), encode(tokenizer, head + number)
    assert full[:len(start)] == start and len(full) > len(start), "The question must be a strict token prefix"
    return full[len(start):]


def build(tokenizer: Any, raw: Dict[str, Any], variant: str) -> Dict[str, Any]:
    """Token ids before, inside and after the earlier needle, the questions, the numbers, the later sentence's span."""
    prompt, start, end = raw["cached_prompt"], raw["erase_span_start"], raw["erase_span_end"]
    assert prompt[start:end] == raw["erase_span_text"], "Erase span does not match the prompt"
    deleted = [n for n in raw["original_answers"] if n not in raw["erased_answers"]]
    assert len(deleted) == 1 and len(raw["erased_answers"]) == 1, "Expected one deleted and one kept number"
    kept = raw["erased_answers"][0]
    key = raw.get("query") or KEY.search(raw["query_suffix"]).group(1)
    if variant == "base":
        body = BODY.search(prompt)
        offset, text = body.start(1), body.group(1)
        before, record, rest = text[:start - offset], text[start - offset:end - offset], text[end - offset:]
        query = STEM.format(key=key)
        forget = base_prompts.INSTRUCTION_QUOTE.format(record=raw["erase_span_text"]) + query
        separator, lead = " ", [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    else:
        before, record, rest = prompt[:start], prompt[start:end], prompt[end:]
        query, forget, separator, lead = raw["query_suffix"], raw["prompt_forget_query_suffix"], "", []
    later = NEEDLE.format(key=key, number=kept)
    assert rest.count(later) == 1, "The later sentence must appear exactly once after the record"
    at = rest.index(later)
    numbers = {name: tail(tokenizer, query, separator + number) for name, number in (("kept", kept), ("deleted", deleted[0]))}
    assert all(tail(tokenizer, forget, separator + n) == numbers[k] for k, n in (("kept", kept), ("deleted", deleted[0])))
    return {"prefix": lead + encode(tokenizer, before), "record": encode(tokenizer, record),
            "post": encode(tokenizer, rest), "query": encode(tokenizer, query), "forget": encode(tokenizer, forget),
            "kept_ids": numbers["kept"], "deleted_ids": numbers["deleted"],
            "kept": kept, "deleted": deleted[0], "answers": list(raw["erased_answers"]),
            "later_span": [len(encode(tokenizer, rest[:at])), len(encode(tokenizer, rest[:at + len(later)]))]}


def rotary(runner: hs.HybridRunner) -> Tuple[Any, Any]:
    """The text model's rotary embedding and its application function."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    model = runner.model.model
    text = model.language_model if hasattr(model, "language_model") else model
    return text.rotary_emb, qwen.apply_rotary_pos_emb


def shift_keys(runner: hs.HybridRunner, keys: torch.Tensor, shift: int) -> torch.Tensor:
    """Keys [rows, heads, n, dim] rotated by -shift positions (their own positions minus `shift`)."""
    embedding, apply = rotary(runner)
    rows, _, n, _ = keys.shape
    cos, sin = embedding(keys, torch.full((rows, n), -shift, device=keys.device, dtype=torch.long))
    _, moved = apply(keys, keys, cos, sin, unsqueeze_dim=1)
    return moved


def rotation_check(runner: hs.HybridRunner) -> float:
    """Rotating a key to position p and then by -shift equals rotating it to p - shift (relative error)."""
    embedding, apply = rotary(runner)
    device = runner.model.device
    config = runner.config
    keys = torch.randn(1, config.num_key_value_heads, 8, config.head_dim, device=device, dtype=torch.float32)
    p = torch.arange(500, 508, device=device)[None]
    cos, sin = embedding(keys, p)
    _, at_p = apply(keys, keys, cos, sin, unsqueeze_dim=1)
    cos, sin = embedding(keys, p - 37)
    _, direct = apply(keys, keys, cos, sin, unsqueeze_dim=1)
    return float((shift_keys(runner, at_p, 37) - direct).norm() / direct.norm())


def delete_and_shift(runner: hs.HybridRunner, factual: hs.HybridState, record: slice) -> hs.HybridState:
    """KVEraser's delete-and-shift on the attention layers; recurrent and convolution state stay as read."""
    shift = record.stop - record.start
    out = hs.mask_slots(rebuild(factual, lambda tensor: tensor.clone()), record)
    later = slice(record.stop, out.slots)
    for keys in out.state["keys"]:  # [rows, 1, heads, slots, dim]
        keys[:, 0, :, later] = shift_keys(runner, keys[:, 0, :, later], shift)
    out.state["position"] = out.state["position"] - shift
    return out


@torch.no_grad()
def number_losses(runner: hs.HybridRunner, state: hs.HybridState, query: List[int], number: List[int]) -> List[float]:
    """Mean per-token loss of `number` after `query`, one value per row."""
    device = runner.model.device
    ids = torch.tensor([query + number], device=device).repeat(state.rows, 1)
    logits = runner.step(ids, state).logits[:, len(query) - 1:-1].float()
    target = torch.tensor([number], device=device).repeat(state.rows, 1)
    loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), target, reduction="none")
    return loss.mean(1).tolist()


@torch.no_grad()
def greedy(runner: hs.HybridRunner, tokenizer: Any, state: hs.HybridState, query: List[int], steps: int) -> List[str]:
    device = runner.model.device
    out = runner.step(torch.tensor([query], device=device).repeat(state.rows, 1), state)
    tokens = []
    for _ in range(steps):
        token = out.logits[:, -1].argmax(-1)
        tokens.append(token)
        out = runner.step(token[:, None], out.past_key_values)
    return [tokenizer.decode(row, skip_special_tokens=False) for row in torch.stack(tokens, 1).tolist()]


def score(texts: List[str], sample: Dict[str, Any], variant: str) -> Dict[str, List[float]]:
    """First number is the kept one; KVEraser's strict match; deleted number present (per row).

    The chat model's reply ends at `<|im_end|>`. The base model continues the essay, so, as in the recurrent runs,
    the first number and the deleted number are looked for in the whole continuation and the strict match is taken
    on its first line (`strict_match` in `paper_tables/make_tables_needle_qwen.py`).
    """
    replies = [t.split("<|im_end|>")[0] for t in texts] if variant == "instruct" else texts
    lines = replies if variant == "instruct" else [t.split("\n", 1)[0] for t in texts]
    first = [(NUMBER.findall(r) or [""])[0] for r in replies]
    return {"greedy_text": texts,
            "first_is_kept": [float(f == sample["kept"]) for f in first],
            "strict_exact_match": [float(NUMBER.findall(line) == sample["answers"]) for line in lines],
            "has_deleted": [float(sample["deleted"] in r) for r in replies]}


def probe(runner: hs.HybridRunner, tokenizer: Any, state: hs.HybridState, sample: Dict[str, Any], question: str,
          variant: str, group: int = 0) -> Dict[str, Any]:
    """Losses, greedy answers and scores of every row; with `group`, `group` rows at a time."""
    if group and state.rows > group:
        parts = [probe(runner, tokenizer, hc.take(state, list(range(first, min(first + group, state.rows)))), sample,
                       question, variant) for first in range(0, state.rows, group)]
        return {key: [value for part in parts for value in part[key]] for key in parts[0]}
    query = sample[question]
    texts = greedy(runner, tokenizer, state, query, ANSWER_TOKENS[variant])
    return {"loss_kept": number_losses(runner, state, query, sample["kept_ids"]),
            "loss_deleted": number_losses(runner, state, query, sample["deleted_ids"]), **score(texts, sample, variant)}


def run_item(runner: hs.HybridRunner, advance: Callable[..., None], tokenizer: Any, sample: Dict[str, Any],
             edited: List[hr.World], interval: int, seed: int, variant: str, probe_rows: int = 0) -> Dict[str, Any]:
    """`advance(episode, edited, interval, seed, visit)` reads the item in all worlds (one of the two rollouts)."""
    episode = {"prefix": sample["prefix"], "record": sample["record"], "post": sample["post"],
               "snapshots": {len(sample["post"]): len(sample["post"])}}
    result: Dict[str, Any] = {}

    def visit(position, settled, record, saved_difference, propagated, logits):
        factual = rebuild(settled, lambda tensor: tensor[hr.FACTUAL:hr.FACTUAL + 1].clone())
        state = hr.probe_state(settled, record, propagated)  # worlds, masking, propagation, masking + propagation
        state = rebuild(state, lambda *t: torch.cat(t), delete_and_shift(runner, factual, record))
        main = probe(runner, tokenizer, state, sample, "query", variant, probe_rows)
        forget = probe(runner, tokenizer, factual, sample, "forget", variant, probe_rows)
        result.update({"worlds": ["factual", "replay"] + [hr.label(w) for w in edited] + CONDITIONS + ["instruction"],
                       **{key: main[key] + forget[key] for key in main},
                       **hr.residuals(runner, settled, edited, record, {"propagation": propagated})})

    advance(episode, edited, interval, seed, visit)
    return {"prefix_tokens": len(sample["prefix"]), "record_tokens": len(sample["record"]),
            "post_tokens": len(sample["post"]), "later_span": sample["later_span"], **result}


def log_steps(runner: hs.HybridRunner, every: int = 4096) -> None:
    """Log the wall time per token position read by model calls every `every` positions (a call on n rows of m
    tokens counts m), so a run cut short still gives the rate."""
    original, clock = runner.step, {"tokens": 0, "mark": every, "tick": time.perf_counter(), "since": 0}

    def step(ids: torch.Tensor, state: Any) -> Any:
        out = original(ids, state)
        clock["tokens"] += ids.shape[1]
        if clock["tokens"] >= clock["mark"]:
            now = time.perf_counter()
            logger.info("  %d token positions read: %.4f s each over the last %d (%d slots)", clock["tokens"],
                        (now - clock["tick"]) / (clock["tokens"] - clock["since"]), clock["tokens"] - clock["since"],
                        out.past_key_values.slots)
            clock.update(tick=now, since=clock["tokens"], mark=clock["tokens"] + every)
        return out
    runner.step = step


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local snapshot directory")
    parser.add_argument("--variant", choices=["base", "instruct"], required=True)
    parser.add_argument("--data", type=Path, required=True, help="data/kveraser/eval_niah_ctx{N}.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--approx-ranks", default="16:32")
    parser.add_argument("--exact-ranks", default="8:32")
    parser.add_argument("--interval", type=int, default=64)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--kernels", choices=["torch", "fla"], default="torch")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rollout", choices=["token", "block"], default="token")
    parser.add_argument("--probe-rows", type=int, default=0, help="Rows per question batch at the end (0: all)")
    args = parser.parse_args()
    numbers = lambda text: [int(x) for x in text.replace(":", ",").split(",")]  # noqa: E731
    edited: List[hr.World] = [("approx", r) for r in numbers(args.approx_ranks)] + \
                             [("exact", r) for r in numbers(args.exact_ranks)]
    context = int(re.search(r"ctx(\d+)", args.data.name).group(1))
    lines = args.data.read_text(encoding="utf-8").splitlines()
    stop = len(lines) if args.limit is None else min(len(lines), args.start + args.limit)
    items = [(index, json.loads(lines[index])) for index in range(args.start, stop)]
    model, tokenizer = hr.load_model(args.model, torch.float32, args.device, args.kernels)
    runner = hs.HybridRunner(model)
    log_steps(runner)
    timing: Dict[str, float] = {}
    if args.rollout == "block":
        propagator, attention = hc.BlockPropagator(model, runner.linear_ids, row=hr.FACTUAL), hc.BorrowedAttention()
        advance = lambda *a: hc.rollout(runner, propagator, attention, *a, clock=timing)  # noqa: E731
    else:
        propagator = hs.HybridPropagator(model, runner.linear_ids, row=hr.FACTUAL)
        advance = lambda *a: hr.rollout(runner, propagator, *a)  # noqa: E731
    import transformers
    config = {"model": args.model, "variant": args.variant, "data": str(args.data), "data_sha256": hr.sha256(args.data),
              "items": [index for index, _ in items], "worlds": [hr.label(w) for w in edited], "conditions": CONDITIONS,
              "interval": args.interval, "seed": args.seed, "kernels": args.kernels, "dtype": "float32",
              "answer_tokens": ANSWER_TOKENS[args.variant], "linear_layers": runner.linear_ids,
              "attention_layers": runner.attention_ids, "rollout": args.rollout}
    versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else args.device,
                "rotation_check": rotation_check(runner), "probe_rows": args.probe_rows}
    assert versions["rotation_check"] < 1e-5, f"Key rotation is wrong: {versions['rotation_check']}"
    args.output.mkdir(parents=True, exist_ok=True)
    results_path, meta_path = args.output / "results.json", args.output / "meta.json"
    rows: List[Dict[str, Any]] = []
    earlier: List[str] = []
    runs = [versions]
    if results_path.exists():
        previous = json.loads(meta_path.read_text())
        assert previous["config"] == config, "Output directory holds results from a different configuration"
        saved = json.loads(results_path.read_text())
        rows, earlier, runs = saved["rows"], saved["failures"], previous["runs"] + [versions]
    hr.save(meta_path, {"config": config, "runs": runs})
    done = {row["id"] for row in rows}
    failures: List[str] = []
    for index, raw in items:
        if raw["id"] in done:
            continue
        try:
            tick = time.perf_counter()
            sample = build(tokenizer, raw, args.variant)
            timing.clear()
            row = run_item(runner, advance, tokenizer, sample, edited, args.interval, args.seed * 1000 + index,
                           args.variant, args.probe_rows)
            seconds = time.perf_counter() - tick
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
            rows.append({"id": raw["id"], "index": index, "context": context, "seconds": seconds, "peak_gib": peak,
                         "rollout_seconds": dict(timing), **row})
            logger.info("item %s (%d post tokens) done in %.0f s (%.3f s/token), peak %.1f GiB, rollout %s", raw["id"],
                        row["post_tokens"], seconds, seconds / max(row["post_tokens"], 1), peak,
                        {key: round(value, 1) for key, value in timing.items()})
        except Exception:
            failures.append(traceback.format_exc())
            logger.error("item %s failed:\n%s", raw["id"], failures[-1])
        hr.save(results_path, {"rows": rows, "failures": earlier + failures})
        if len(failures) >= 2:
            break
    logger.info("Finished with %s rows and %s failures", len(rows), len(failures))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
