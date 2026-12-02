"""Block-wise rollout of the hybrid worlds: the computation of `run_hybrid_retraction.rollout`, many tokens per call.

`rollout` advances every world one token per model call, for two reasons: the fixed-storage rows (`approx`) attend,
at each token, to the record-present row's keys and values of all earlier tokens and to their own only at the
current token; and Ramesh's propagation was wrapped around the one-token kernel only. Here each call reads a
block of tokens that ends at the next truncation point (or snapshot), so truncation happens at the same positions
with the same random draws, and only the order of floating-point operations changes:

1. The rows that keep their own attention entries (record present, replay, `exact`) read the block as one batch.
   The saved difference is advanced through the block by the same kernel, started from the record-present state plus the
   saved difference; for fixed inputs one layer's update is affine in its initial state, so this equals the step-by-step
   propagation.
2. The `approx` rows read the same block. In every full-attention layer each of their tokens attends to the cache,
   to the record-present keys and values of the earlier tokens of the block (from step 1), and to its own key and
   value only at its own position; afterwards their entries for the block are replaced by the record-present ones.

`check_hybrid_chunked.py` compares this with `rollout` on small random models.
"""
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch

import evaluate_linear_attention_tofu as tofu
import hybrid_state as hs
import run_hybrid_retraction as hr
from evaluate_linear_attention_step0 import leaves, rebuild


def text_layers(model: torch.nn.Module) -> Any:
    return model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers


class BlockPropagator:
    """Ramesh's propagation on both the one-token and the multi-token Gated DeltaNet kernels.

    Same construction as `hybrid_state.HybridPropagator`, which wraps only the one-token kernel.
    """

    def __init__(self, model: torch.nn.Module, linear_ids: List[int], row: int) -> None:
        self.row, self.count = row, len(linear_ids)
        self.saved_differences: Optional[List[List[torch.Tensor]]] = None
        self.index = 0
        layers = text_layers(model)
        for layer_id in linear_ids:
            module = layers[layer_id].linear_attn
            module.recurrent_gated_delta_rule = self._wrap(module.recurrent_gated_delta_rule)
            module.chunk_gated_delta_rule = self._wrap(module.chunk_gated_delta_rule)

    def _wrap(self, original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **kwargs: Any) -> Any:
            output, state = original(query, key, value, **kwargs)
            if self.saved_differences is None:
                return output, state
            rows = slice(self.row, self.row + 1)
            single = {name: item[rows] if name in ("g", "beta") else item for name, item in kwargs.items()}
            for saved_differences in self.saved_differences:
                saved_difference = saved_differences[self.index]
                assert saved_difference.shape == state[rows].shape, "Saved difference does not match this layer's state"
                single["initial_state"] = kwargs["initial_state"][rows] + saved_difference
                _, moved = original(query[rows], key[rows], value[rows], **single)
                saved_differences[self.index] = moved - state[rows]
            self.index += 1
            return output, state
        return wrapped

    @contextmanager
    def carry(self, saved_differences: List[torch.Tensor]) -> Iterator[List[torch.Tensor]]:
        self.saved_differences, self.index = [saved_differences], 0
        try:
            yield saved_differences
            assert self.index == self.count, "Not every layer's saved difference was advanced exactly once"
        finally:
            self.saved_differences = None


class BorrowedAttention:
    """While `borrow` is active, SDPA attention gives each query of the block the borrowed keys and values of the
    earlier tokens of the block and its own key and value only at its own position."""

    def __init__(self) -> None:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        self.original = ALL_ATTENTION_FUNCTIONS["sdpa"]
        self.borrowed: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
        self.calls = 0
        ALL_ATTENTION_FUNCTIONS["sdpa"] = self._attend

    def _attend(self, module: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                attention_mask: Optional[torch.Tensor], **kwargs: Any) -> Any:
        if self.borrowed is None:
            return self.original(module, query, key, value, attention_mask, **kwargs)
        keys, values = self.borrowed[module.layer_idx]  # [1, kv heads, block, dim]
        rows, block, total = query.shape[0], query.shape[2], key.shape[2]
        cache, device = total - block, query.device
        assert keys.shape[2] == block, "Borrowed entries do not match the block"
        if attention_mask is None:
            attention_mask = torch.ones(block, total, dtype=torch.bool, device=device).tril(cache)[None, None]
        elif attention_mask.dtype != torch.bool:
            attention_mask = attention_mask == 0  # additive mask: 0 where attended
        attention_mask = attention_mask[..., :total].expand(rows, 1, block, total)
        own = torch.eye(block, dtype=torch.bool, device=device)
        earlier = torch.ones(block, block, dtype=torch.bool, device=device).tril(-1).expand(rows, 1, block, block)
        mask = torch.cat([attention_mask[..., :cache], attention_mask[..., cache:] & own, earlier], dim=-1)
        key = torch.cat([key, keys.expand(rows, -1, -1, -1)], dim=2)
        value = torch.cat([value, values.expand(rows, -1, -1, -1)], dim=2)
        self.calls += 1
        return self.original(module, query, key, value, mask, **kwargs)

    @contextmanager
    def borrow(self, borrowed: Dict[int, Tuple[torch.Tensor, torch.Tensor]]) -> Iterator[None]:
        self.borrowed = borrowed
        try:
            yield
        finally:
            self.borrowed = None


def take(state: hs.HybridState, rows: List[int]) -> hs.HybridState:
    index = torch.tensor(rows, device=state.state["mask"].device)
    return rebuild(state, lambda tensor: tensor[index])


def merge(first: hs.HybridState, second: hs.HybridState, order: List[int]) -> hs.HybridState:
    """Rows of `first` then `second`, put back in the original row order (`order` lists their original indices)."""
    inverse = torch.tensor(order, device=first.state["mask"].device).argsort()
    return rebuild(first, lambda a, b: torch.cat([a, b])[inverse], second)


def _tick(clock: Optional[Dict[str, float]], name: str, since: float, device: torch.device) -> float:
    """Add the time since `since` to `clock[name]` (after the GPU finishes) and return the current time."""
    if clock is None:
        return since
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    now = time.perf_counter()
    clock[name] = clock.get(name, 0.0) + now - since
    return now


def rollout(runner: hs.HybridRunner, propagator: BlockPropagator, attention: BorrowedAttention, episode: Dict[str, Any],
            edited: List[hr.World], interval: int, seed: int, visit: Callable[..., None],
            clock: Optional[Dict[str, float]] = None) -> None:
    """Drop-in for `run_hybrid_retraction.rollout`: same worlds, truncation points, random draws and `visit` calls.

    With `clock`, the seconds spent in the model calls of the two passes and in truncation are added to it.
    """
    device = runner.model.device
    tensor = lambda ids, rows=1: torch.tensor([ids], device=device).repeat(rows, 1)  # noqa: E731
    before = runner.step(tensor(episode["prefix"]), None).past_key_values
    after = runner.step(tensor(episode["record"]), before).past_key_values
    record = slice(len(episode["prefix"]), len(episode["prefix"]) + len(episode["record"]))
    saved_difference = [b - a for a, b in zip(leaves(after), leaves(before)) if tofu.is_recurrent_state(a)]
    propagated = [t.clone() for t in saved_difference]
    rows = [after, hs.splice(before, after, record, True)] + [hs.splice(before, after, record, kind == "exact")
                                                             for kind, _ in edited]
    approx = [2 + i for i, (kind, _) in enumerate(edited) if kind == "approx"]
    own = [i for i in range(len(rows)) if i not in approx]  # record present first: the propagator reads row 0
    truncated = [2 + i for i, (_, rank) in enumerate(edited) if rank is not None]
    ranks = [edited[row - 2][1] for row in truncated]
    generator = torch.Generator().manual_seed(seed)
    cache = hr.truncate(rebuild(rows[0], lambda *t: torch.cat(t), *rows[1:]), truncated, ranks, generator)
    post = episode["post"]
    stops = sorted(set(range(interval, len(post) + 1, interval)) | {p for p in episode["snapshots"] if p <= len(post)})
    start = 0
    for stop in stops:
        block = post[start:stop]
        since = _tick(clock, "other", time.perf_counter(), device)
        with propagator.carry(propagated):
            first = runner.step(tensor(block, len(own)), take(cache, own))
        stepped, logits = first.past_key_values, first.logits[:, -1]
        since = _tick(clock, "own_rows", since, device)
        if approx:
            new = slice(cache.slots, stepped.slots)
            borrowed = {layer_id: (keys[0:1, 0, :, new], values[0:1, 0, :, new]) for layer_id, keys, values in
                        zip(runner.attention_ids, stepped.state["keys"], stepped.state["values"])}
            with attention.borrow(borrowed):
                second = runner.step(tensor(block, len(approx)), take(cache, approx))
            theirs = second.past_key_values
            for name in ("keys", "values"):
                for mine, source in zip(theirs.state[name], stepped.state[name]):
                    mine[:, :, :, new] = source[0:1, :, :, new]
            stepped = merge(stepped, theirs, own + approx)
            inverse = torch.tensor(own + approx, device=device).argsort()
            logits = torch.cat([logits, second.logits[:, -1]])[inverse]
            since = _tick(clock, "approx_rows", since, device)
        due = stop % interval == 0
        cache = hr.truncate(stepped, truncated, ranks, generator) if due else stepped
        first = second = theirs = stepped = None  # only `cache` stays alive while `visit` probes (memory at 32K)
        since = _tick(clock, "truncation", since, device)
        if stop in episode["snapshots"]:
            settled = cache if due else hr.truncate(cache, truncated, ranks,
                                                    torch.Generator().manual_seed(seed * 100003 + stop))
            visit(position=stop, settled=settled, record=record, saved_difference=saved_difference, propagated=propagated,
                  logits=logits)
        start = stop
