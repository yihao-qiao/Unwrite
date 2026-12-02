"""Measured cost of deleting a record with Unwrite, against checkpoint + replay and replay from the start.

On one GPU and one sequence, this script measures

* storage: a checkpoint (one row of recurrent and convolution state), the rank-r factors and shadow convolution
  cache that Unwrite keeps per record, and the working memory of one tracked row while reading;
* read-time cost: milliseconds per token for reading with m tracked records at rank r and truncation interval k,
  against the plain model reading in the same chunks and in one call, with the truncation's share measured apart;
* turn boundaries: forking a shadow row when a record arrives, and rebuilding m dense shadow rows from their factors;
* deletion: the latency of Unwrite's addition, of checkpoint + replay over the n tokens read after the record (the
  checkpoint copy included), and of replay from the start, for each n; an end-to-end time (deletion, one query,
  12 greedy tokens) as in KVEraser;
* peak GPU memory above what is already allocated before each measured run.

Timing follows KVEraser (arXiv 2606.17034): `torch.cuda.synchronize` around `time.perf_counter`, three warm-up runs,
the shared reading of the prefix excluded; each timing is repeated and the median reported (Tail-Replay, ReplaySSM).
Storage is counted from the tensors. Every call goes to the model's backbone, so no method pays for full-sequence
logits. flash-linear-attention runs its fused recurrent kernel for chunks of at most 64 tokens and its chunked
kernel above that; each read entry records which one ran, and overheads compare reads with the same chunk length.

Unwrite keeps, between truncations, a dense shadow row per tracked record; at every truncation the row's difference
from the record-present row (row 0) is cut to rank r with the randomised range finder of the accuracy runs and kept
as factors U [a, r] and B [r, b]; the row is rewritten as row 0 plus UB. Here the noise is drawn on the GPU and all
layers are cut in one batched call, which changes the random draws but not the algorithm; on one snapshot the script
checks that, with the accuracy runs' CPU generator, its factors reproduce `evaluate_linear_attention_tofu.truncate_rows`.
Deletion adds UB to row 0 and swaps in the shadow convolution cache.
"""
import argparse
import gc
import json
import logging
import os
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

import evaluate_linear_attention_tofu as tofu
from evaluate_linear_attention_step0 import leaves, rebuild
from pilot_kveraser_recall import BODY

logger = logging.getLogger(__name__)

WARMUP = 3
REPEATS = 5
SHORT_REPEATS = 20  # for sub-millisecond operations
FUSED_LIMIT = 64  # flash-linear-attention uses its fused recurrent kernel up to this many tokens
QUERY = "\n\nQuestion: What was the text above about?\nAnswer:"
ANSWER_TOKENS = 12
RECORD, SHADOW = 0, 1
DEVICE = "cuda"  # where noise is drawn for the timed runs; the CPU checks set it to "cpu"
Factors = List[Tuple[torch.Tensor, torch.Tensor]]


def split(text: str) -> List[int]:
    return [int(x) for x in text.replace(":", ",").split(",")]


# ----------------------------------------------------------------------------------------------- truncation
def factors(difference: torch.Tensor, rank: int, generator: torch.Generator,
            eigh_device: str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """Factors U [..., a, r] and B [..., r, b] of the truncation `tofu.truncate_rows` applies for one rank.

    With a CPU generator in the same state, U @ B equals truncate_rows(difference, [rank] * rows) up to float rounding.
    """
    matrix = difference.double()
    width = min(rank + tofu.OVERSAMPLE, min(matrix.shape[-2:]))
    noise = torch.randn(*matrix.shape[:-2], matrix.shape[-1], width, dtype=matrix.dtype, generator=generator,
                        device=generator.device).to(matrix.device)
    basis = tofu.orthonormal(matrix @ noise)
    for _ in range(tofu.POWER_ITERATIONS):
        basis = tofu.orthonormal(matrix @ (matrix.transpose(-1, -2) @ basis))
    small = basis.transpose(-1, -2) @ matrix
    _, vectors = torch.linalg.eigh((small @ small.transpose(-1, -2)).to(eigh_device))
    top = vectors[..., -rank:].to(matrix.device)
    return (basis @ top).to(difference.dtype), (top.transpose(-1, -2) @ small).to(difference.dtype)


def recurrent(cache: Any) -> List[torch.Tensor]:
    return [tensor for tensor in leaves(cache) if tofu.is_recurrent_state(tensor)]


def convolution(cache: Any) -> List[torch.Tensor]:
    return [tensor for tensor in leaves(cache) if tensor.is_floating_point() and not tofu.is_recurrent_state(tensor)]


def truncate_shadows(cache: Any, rank: int, generator: torch.Generator, eigh_device: str) -> Factors:
    """Cut every shadow row (rows 1..) to row 0 plus a rank-r difference, in place, all layers in one call."""
    states = recurrent(cache)
    if len({tuple(t.shape) for t in states}) == 1:
        left, right = factors(torch.stack([t[SHADOW:] - t[RECORD:RECORD + 1] for t in states]), rank, generator,
                              eigh_device)
        kept = list(zip(left.unbind(0), right.unbind(0)))
    else:
        kept = [factors(t[SHADOW:] - t[RECORD:RECORD + 1], rank, generator, eigh_device) for t in states]
    for tensor, (u, b) in zip(states, kept):
        tensor[SHADOW:] = tensor[RECORD:RECORD + 1] + u @ b
    return kept


# ----------------------------------------------------------------------------------------------- accounting
def nbytes(tensors: Sequence[torch.Tensor]) -> int:
    return int(sum(t.numel() * t.element_size() for t in tensors))


def key_dimension(config: Any, shape: Tuple[int, int, int]) -> int:
    """Key size of one head, from the model config (flash-linear-attention's layer definitions)."""
    if getattr(config, "model_type", "") == "gated_deltanet":
        return int(config.head_dim)
    if getattr(config, "model_type", "") == "gla":
        return int(config.hidden_size * config.expand_k) // int(config.num_heads)
    return min(shape[1:])


def storage(cache: Any, ranks: Sequence[int], config: Any) -> Dict[str, Any]:
    """Bytes per row of a one-row cache, and of the per-record objects at each rank (shapes from the cache)."""
    states, convs = recurrent(cache), convolution(cache)
    shapes = [tuple(t.shape[1:]) for t in states]  # [heads, a, b] per layer
    size = states[0].element_size()
    per_rank = {str(r): sum(h * r * (a + b) for h, a, b in shapes) * size for r in ranks}
    keys = [key_dimension(config, s) for s in shapes]
    conv_row = nbytes([t[:1] for t in convs])
    return {"layers": len(states), "state_shape_per_layer": [list(s) for s in shapes], "key_dimension": keys,
            "dtype_bytes": size, "recurrent_bytes_per_row": nbytes([t[:1] for t in states]),
            "convolution_bytes_per_row": conv_row,
            "checkpoint_bytes": nbytes([t[:1] for t in states]) + conv_row,
            "factor_bytes_per_record": per_rank,
            "record_bytes_per_record": {r: b + conv_row for r, b in per_rank.items()},
            # Ramesh's propagation stores each later transition: gate, strength and key per head (delta
            # rule), or the per-channel gate (GLA), per layer and token.
            "transition_log_bytes_per_token": sum(h * (k + 2 if getattr(config, "model_type", "") == "gated_deltanet"
                                                      else k) for (h, _, _), k in zip(shapes, keys)) * size,
            "text_bytes_per_token": 4}


# ----------------------------------------------------------------------------------------------- timing
def timed(run: Callable[[], Any], prepare: Optional[Callable[[], None]] = None, repeats: int = REPEATS) -> Dict[str, Any]:
    """Median, minimum and maximum wall-clock seconds over `repeats` runs after WARMUP runs; GC off while timing."""
    seconds = []
    for index in range(WARMUP + repeats):
        if prepare is not None:
            prepare()
        gc.collect()
        gc.disable()
        try:
            torch.cuda.synchronize()
            tick = time.perf_counter()
            run()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - tick
        finally:
            gc.enable()
        if index >= WARMUP:
            seconds.append(elapsed)
    return {"median": statistics.median(seconds), "min": min(seconds), "max": max(seconds), "runs": seconds}


def peak(run: Callable[[], Any]) -> Dict[str, int]:
    """Peak allocation during `run`, and the part of it above what was allocated before."""
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    run()
    torch.cuda.synchronize()
    top = torch.cuda.max_memory_allocated()
    return {"peak_bytes": int(top), "baseline_bytes": int(base), "working_bytes": int(top - base)}


class Model:
    """The backbone of a flash-linear-attention causal LM, called without full-sequence logits."""

    def __init__(self, lm: torch.nn.Module, device: str) -> None:
        self.lm, self.backbone, self.device = lm, lm.model, device

    @torch.no_grad()
    def read(self, ids: Sequence[int], cache: Any, rows: int = 1) -> Tuple[Any, torch.Tensor]:
        batch = torch.tensor([list(ids)], device=self.device).repeat(rows, 1)
        out = self.backbone(input_ids=batch, past_key_values=cache, use_cache=True)
        return out.past_key_values, out.last_hidden_state[:, -1]

    @torch.no_grad()
    def answer(self, ids: Sequence[int], cache: Any) -> List[int]:
        """One query, then ANSWER_TOKENS greedy tokens from row 0."""
        cache, hidden = self.read(ids, cache)
        tokens = [int(self.lm.lm_head(hidden[:1]).argmax(-1))]
        while len(tokens) < ANSWER_TOKENS:
            cache, hidden = self.read(tokens[-1:], cache)
            tokens.append(int(self.lm.lm_head(hidden[:1]).argmax(-1)))
        return tokens


def choose_eigh_device(batch: int, size: int) -> Dict[str, float]:
    """Time batched symmetric eigendecomposition on GPU and CPU; keep the faster."""
    sample = torch.randn(batch, size, size, dtype=torch.float64)
    sample = sample @ sample.transpose(-1, -2)
    timings = {}
    for device in ("cuda", "cpu"):
        moved = sample.to(device)
        torch.linalg.eigh(moved[:4])
        if device == "cuda":
            torch.cuda.synchronize()
        tick = time.perf_counter()
        torch.linalg.eigh(moved)
        if device == "cuda":
            torch.cuda.synchronize()
        timings[device] = time.perf_counter() - tick
    return timings


def clone(cache: Any) -> Any:
    return rebuild(cache, lambda t: t.clone())


def stack(record: Any, shadow: Any, copies: int) -> Any:
    """Row 0 the record-present cache, rows 1..copies the shadow cache."""
    return rebuild(record, lambda r, s: torch.cat([r] + [s] * copies), shadow)


@torch.no_grad()
def track(model: Model, ids: Sequence[int], cache: Any, rows: int, rank: int, interval: int, generator: torch.Generator,
          eigh_device: str, clock: Optional[Dict[str, float]] = None) -> Tuple[Any, Factors]:
    """Read `ids` in chunks of `interval` tokens, truncating the shadow rows after every chunk.

    With `clock`, the time spent in truncation is accumulated there (synchronising around it, so not for timed runs).
    """
    kept: Factors = []
    for start in range(0, len(ids), interval):
        cache, _ = model.read(ids[start:start + interval], cache, rows)
        if rows > 1:
            if clock is not None:
                torch.cuda.synchronize()
                tick = time.perf_counter()
            kept = truncate_shadows(cache, rank, generator, eigh_device)
            if clock is not None:
                torch.cuda.synchronize()
                clock["truncation_seconds"] = clock.get("truncation_seconds", 0.0) + time.perf_counter() - tick
    return cache, kept


def plain(model: Model, ids: Sequence[int], cache: Any, interval: Optional[int]) -> Any:
    """The model alone, in chunks of `interval` tokens or (None) in one call."""
    step = interval or len(ids)
    for start in range(0, len(ids), step):
        cache, _ = model.read(ids[start:start + step], cache)
    return cache


def kernel(chunk: int) -> str:
    return "fused_recurrent" if chunk <= FUSED_LIMIT else "chunk"


# ----------------------------------------------------------------------------------------------- experiments
def read_cost(model: Model, record: Any, shadow: Any, ids: Sequence[int], tracked: Sequence[int], ranks: Sequence[int],
              intervals: Sequence[int], main_rank: int, main_interval: int, eigh_device: str,
              save: Callable[[List[Dict[str, Any]]], None]) -> List[Dict[str, Any]]:
    """Milliseconds per token and peak memory while reading `ids` with m tracked records.

    Row 0 has read the record and every shadow row has not, so the truncated differences are real ones. Every rank
    is read at the main interval, and the main rank at every interval.
    """
    results: List[Dict[str, Any]] = []
    configs = [(0, None, None)] + [(0, None, k) for k in sorted(set(intervals) | {main_interval})]
    configs += [(m, r, main_interval) for m in tracked if m > 0 for r in ranks]
    configs += [(1, main_rank, k) for k in intervals if k != main_interval]
    # flash-linear-attention runs chunks of at most 64 tokens on its fused recurrent kernel, so the tracked count
    # is also swept at the largest interval, whose chunks run on the chunked kernel as a one-call read does.
    largest = max(intervals)
    if largest != main_interval:
        configs += [(m, main_rank, largest) for m in tracked if m > 1]
    for m, r, k in configs:
        generator = torch.Generator(device=DEVICE).manual_seed(0)
        start: Dict[str, Any] = {}

        def prepare() -> None:
            start["cache"] = clone(record) if m == 0 else stack(record, shadow, m)

        if m == 0:
            run = lambda: plain(model, ids, start["cache"], k)  # noqa: E731
        else:
            run = lambda: track(model, ids, start["cache"], 1 + m, r, k, generator, eigh_device)  # noqa: E731
        timing = timed(run, prepare)
        prepare()
        clock: Dict[str, float] = {}
        if m == 0:
            memory = peak(run)
        else:
            memory = peak(lambda: track(model, ids, start["cache"], 1 + m, r, k, generator, eigh_device, clock))
        start.clear()
        entry = {"tracked": m, "rank": r, "interval": k, "tokens": len(ids), "kernel": kernel(k or len(ids)),
                 "ms_per_token": 1000 * timing["median"] / len(ids), "seconds": timing, "memory": memory,
                 "truncation_ms_per_token_untimed_pass": 1000 * clock.get("truncation_seconds", 0.0) / len(ids)}
        results.append(entry)
        save(results)
        logger.info("read m=%s r=%s k=%s (%s): %.3f ms/token (truncation %.3f), working memory %.3f GiB", m, r, k,
                    entry["kernel"], entry["ms_per_token"], entry["truncation_ms_per_token_untimed_pass"],
                    memory["working_bytes"] / 2 ** 30)
    return results


def boundary_cost(model: Model, record: Any, shadow: Any, ids: Sequence[int], tracked: Sequence[int], rank: int,
                  interval: int, eigh_device: str) -> Dict[str, Any]:
    """Costs at the start and end of a turn: fork a shadow row, rebuild m dense rows from stored factors."""
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    cache, kept = track(model, ids, stack(record, shadow, 1), 2, rank, interval, generator, eigh_device)
    one = rebuild(cache, lambda t: t[RECORD:RECORD + 1].clone())
    result: Dict[str, Any] = {"fork_one_shadow_row": timed(lambda: clone(one), repeats=SHORT_REPEATS), "rebuild": {}}
    for m in [m for m in tracked if m > 0]:
        def rebuild_rows(m: int = m) -> Any:
            rows = rebuild(one, lambda t: t.repeat(1 + m, *[1] * (t.ndim - 1)))
            for tensor, (u, b) in zip(recurrent(rows), kept):
                # Each record has its own factors: one product per record, not one broadcast.
                tensor[SHADOW:] += u.expand(m, *u.shape[1:]) @ b.expand(m, *b.shape[1:])
            return rows
        result["rebuild"][str(m)] = timed(rebuild_rows, repeats=SHORT_REPEATS)
        logger.info("rebuild %d shadow rows from factors: %.3f ms", m, 1000 * result["rebuild"][str(m)]["median"])
    logger.info("fork one shadow row: %.3f ms", 1000 * result["fork_one_shadow_row"]["median"])
    return result


def equivalence_check(cache: Any, rank: int) -> Dict[str, float]:
    """Factors with the accuracy runs' CPU generator reproduce `tofu.truncate_rows`; the GPU draw is as good."""
    worst, ratio = 0.0, []
    for index, tensor in enumerate(recurrent(cache)):
        difference = tensor[SHADOW:] - tensor[RECORD:RECORD + 1]
        dense = tofu.truncate_rows(difference, [rank] * difference.shape[0], torch.Generator().manual_seed(index))
        u, b = factors(difference, rank, torch.Generator().manual_seed(index))
        worst = max(worst, float((u @ b - dense).abs().max() / dense.abs().max().clamp_min(1e-30)))
        u, b = factors(difference, rank, torch.Generator(device=DEVICE).manual_seed(index), DEVICE)
        ratio.append(float((difference - u @ b).norm() / (difference - dense).norm().clamp_min(1e-30)))
    return {"max_relative_difference_cpu_generator": worst,
            "truncation_error_ratio_gpu_draw_median": statistics.median(ratio), "truncation_error_ratio_gpu_draw_max": max(ratio)}


def deletion_cost(model: Model, ids: Dict[str, List[int]], lengths: Sequence[int], rank: int, interval: int,
                  eigh_device: str, save: Callable[[List[Dict[str, Any]]], None]) -> List[Dict[str, Any]]:
    """Deletion latency of Unwrite, checkpoint + replay and replay from the start, after reading n tokens."""
    checkpoint, _ = model.read(ids["prefix"], None)
    after, _ = model.read(ids["record"], clone(checkpoint))
    cache = stack(after, checkpoint, 1)
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    query = ids["query"]
    results: List[Dict[str, Any]] = []
    read_so_far = 0
    for index, n in enumerate(lengths):
        entry: Dict[str, Any] = {"n": n, "recomputed_tokens": {"unwrite": 0, "checkpoint_replay": n,
                                                               "replay_from_start": len(ids["prefix"]) + n}}
        span = ids["suffix"][read_so_far:n]
        if index == 0:
            # Read up to the last chunk, check the truncation on the real difference, then truncate as usual.
            cache, _ = track(model, span[:-interval], cache, 2, rank, interval, generator, eigh_device)
            cache, _ = model.read(span[-interval:], cache, 2)
            entry["equivalence"] = equivalence_check(cache, rank)
            kept = truncate_shadows(cache, rank, generator, eigh_device)
            logger.info("equivalence: %s", entry["equivalence"])
        else:
            cache, kept = track(model, span, cache, 2, rank, interval, generator, eigh_device)
        read_so_far = n
        states, convs = recurrent(cache), convolution(cache)
        saved = [t[RECORD].clone() for t in states + convs]

        def restore() -> None:
            for tensor, original in zip(states + convs, saved):
                tensor[RECORD] = original

        def unwrite() -> None:
            for tensor, (u, b) in zip(states, kept):
                tensor[RECORD] += (u @ b)[0]
            for tensor in convs:
                tensor[RECORD] = tensor[SHADOW]

        def from_checkpoint() -> Any:
            return model.read(ids["suffix"][:n], clone(checkpoint))[0]

        def from_start() -> Any:
            return model.read(ids["prefix"] + ids["suffix"][:n], None)[0]

        entry["unwrite"] = timed(unwrite, restore, repeats=SHORT_REPEATS)
        entry["checkpoint_replay"] = timed(from_checkpoint)
        entry["replay_from_start"] = timed(from_start)
        # How far the deletion lands from replay, pooled over layers and as the median of per-layer residuals.
        restore()
        unwrite()
        replayed = recurrent(from_checkpoint())
        gaps = [float((t[RECORD] - r[0]).double().pow(2).sum()) for t, r in zip(states, replayed)]
        effects = [float((s - r[0]).double().pow(2).sum()) for s, r in zip(saved[:len(states)], replayed)]
        entry["state_residual_vs_replay"] = (sum(gaps) / sum(effects)) ** 0.5 if sum(effects) else float("nan")
        entry["state_residual_vs_replay_median_over_layers"] = statistics.median(
            (g / e) ** 0.5 for g, e in zip(gaps, effects) if e)
        del replayed
        restore()
        # End to end, as in KVEraser: deletion, one query and the greedy answer.
        entry["end_to_end"] = {
            "unwrite": timed(lambda: (unwrite(), model.answer(query, rebuild(cache, lambda t: t[RECORD:RECORD + 1]))), restore),
            "checkpoint_replay": timed(lambda: model.answer(query, from_checkpoint())),
            "replay_from_start": timed(lambda: model.answer(query, from_start()))}
        restore()
        entry["memory"] = {"checkpoint_replay": peak(from_checkpoint), "replay_from_start": peak(from_start)}
        results.append(entry)
        save(results)
        logger.info("n=%d: unwrite %.3f ms, checkpoint+replay %.1f ms, from start %.1f ms; state residual %.3f "
                    "(median over layers %.3f)", n, 1000 * entry["unwrite"]["median"],
                    1000 * entry["checkpoint_replay"]["median"], 1000 * entry["replay_from_start"]["median"],
                    entry["state_residual_vs_replay"], entry["state_residual_vs_replay_median_over_layers"])
    return results


def token_stream(tokenizer: Any, data: Path, needed: int) -> List[int]:
    """BOS, then essay bodies of the KVEraser split, tokenised and concatenated until `needed` tokens."""
    ids: List[int] = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    for line in data.read_text().splitlines():
        body = BODY.search(json.loads(line)["cached_prompt"])
        assert body, "Unexpected prompt layout"
        ids += tofu.encode(tokenizer, body.group(1) + "\n\n")
        if len(ids) >= needed:
            return ids[:needed]
    raise ValueError(f"{data} holds fewer than {needed} tokens")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/kveraser/niah_ctx16000_test.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix-tokens", type=int, default=512)
    parser.add_argument("--record-tokens", type=int, default=64)
    parser.add_argument("--suffix-lengths", default="128:512:1024:2048:4096:8192:16384")
    parser.add_argument("--read-tokens", type=int, default=4096)
    parser.add_argument("--tracked", default="0:1:2:4:8:16")
    parser.add_argument("--ranks", default="16:32:64")
    parser.add_argument("--intervals", default="16:64:256")
    parser.add_argument("--main-rank", type=int, default=32)
    parser.add_argument("--main-interval", type=int, default=64)
    parser.add_argument("--eigh-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--parts", default="read:boundary:deletion",
                        help="Colon-separated parts to run: read, boundary, deletion.")
    args = parser.parse_args()
    parts = args.parts.split(":")
    assert parts and set(parts) <= {"read", "boundary", "deletion"}, f"Unknown part in {args.parts}"
    lengths, ranks, intervals, tracked = split(args.suffix_lengths), split(args.ranks), split(args.intervals), split(args.tracked)
    assert all(a < b for a, b in zip(lengths, lengths[1:])), "Suffix lengths must increase"
    assert all(n % args.main_interval == 0 for n in lengths), "Deletion points must fall on truncation boundaries"
    assert args.read_tokens % max(intervals + [args.main_interval]) == 0, "Read length must be a multiple of every interval"
    assert torch.cuda.is_available(), "A CUDA GPU is required"
    import fla
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    lm, loading = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, output_loading_info=True)
    assert not loading["missing_keys"], "Checkpoint is missing parameters the model needs"
    model = Model(lm.to(device).eval(), device)
    stream = token_stream(tokenizer, args.data, args.prefix_tokens + args.record_tokens + max(lengths + [args.read_tokens]))
    ids = {"prefix": stream[:args.prefix_tokens],
           "record": stream[args.prefix_tokens:args.prefix_tokens + args.record_tokens],
           "suffix": stream[args.prefix_tokens + args.record_tokens:],
           "query": tofu.encode(tokenizer, QUERY)}
    prefix, _ = model.read(ids["prefix"], None)
    record, _ = model.read(ids["record"], clone(prefix))
    shape = recurrent(prefix)[0].shape
    assert max(ranks + [args.main_rank]) <= min(shape[-2:]), "Rank exceeds the state size"
    eigh_timings = None
    if args.eigh_device == "auto":
        eigh_timings = choose_eigh_device(len(recurrent(prefix)) * shape[1], args.main_rank + tofu.OVERSAMPLE)
        eigh_device = min(eigh_timings, key=eigh_timings.get)
    else:
        eigh_device = args.eigh_device
    args.output.mkdir(parents=True, exist_ok=True)
    meta = {"config": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
            "warmup": WARMUP, "repeats": REPEATS, "short_repeats": SHORT_REPEATS, "dtype": "float32",
            "answer_tokens": ANSWER_TOKENS, "eigh_device": eigh_device, "eigh_timings": eigh_timings,
            "fused_kernel_up_to_tokens": FUSED_LIMIT, "checkpoint_replay_includes_restoring_the_checkpoint": True,
            "precision": {"allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                          "float32_matmul_precision": torch.get_float32_matmul_precision(),
                          "TRITON_F32_DEFAULT": os.environ.get("TRITON_F32_DEFAULT")},
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "fla": fla.__version__,
                         "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}}
    (args.output / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    report: Dict[str, Any] = {"storage": storage(prefix, ranks, lm.config)}
    logger.info("storage: %s", json.dumps(report["storage"]))

    def save(key: str) -> Callable[[Any], None]:
        def write(value: Any) -> None:
            report[key] = value
            (args.output / "results.json").write_text(json.dumps(report, indent=1) + "\n")
        return write

    read_ids = ids["suffix"][:args.read_tokens]
    if "read" in parts:
        read_cost(model, record, prefix, read_ids, tracked, ranks, intervals, args.main_rank, args.main_interval,
                  eigh_device, save("read"))
    if "boundary" in parts:
        save("boundary")(boundary_cost(model, record, prefix, read_ids[:16 * args.main_interval], tracked,
                                       args.main_rank, args.main_interval, eigh_device))
    if "deletion" in parts:
        deletion_cost(model, ids, lengths, args.main_rank, args.main_interval, eigh_device, save("deletion"))
    logger.info("wrote %s", args.output / "results.json")


if __name__ == "__main__":
    main()
