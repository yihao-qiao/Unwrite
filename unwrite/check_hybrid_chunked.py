"""Checks that `hybrid_chunked.rollout` (blocks of tokens) computes what `run_hybrid_retraction.rollout` (one token
per call) computes, on small randomly initialised Qwen3.5 models (CPU, PyTorch kernels).

At every snapshot, every tensor of every world (recurrent and convolution states, attention keys and values, slot
mask, next position), the propagated difference and the last logits are compared:
1. without truncation (dense worlds), where only the order of floating-point operations differs;
2. with truncation at ranks below the head size, where the same random draws are used at the same positions;
3. (teeth) with the block attention switched off, so the fixed-storage rows see their own entries for the earlier
   tokens of each block: these rows must then differ by far more than the tolerance of 1.

The propagated difference is the difference of two runs whose states are much larger than the saved difference, so in float32
both rollouts carry cancellation noise of order eps * |state| / |saved difference| at every step. Propagation is linear in the
saved difference, so both rollouts carry the saved difference multiplied by SCALE (large enough to dominate the state) and are compared
after dividing it back out; the noise then drops to the order of eps.

Run: python unwrite/check_hybrid_chunked.py   (exits non-zero on the first failed check)
"""
import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_state as hs  # noqa: E402

logger = logging.getLogger(__name__)
LAYERS = (["linear_attention"] * 3 + ["full_attention"]) * 2
PREFIX, RECORD, POST, INTERVAL = 7, 5, 150, 32
SNAPSHOTS = {100: 100, 150: 150}


SCALE = 1e6


def scaled(cls: Any) -> Any:
    """The propagator class with the saved difference multiplied by SCALE before its first step (see the module docstring)."""
    class Scaled(cls):
        started = False

        @contextmanager
        def carry(self, saved_differences: List[torch.Tensor], *more: Any) -> Iterator[List[torch.Tensor]]:
            if not self.started:
                for index in range(len(saved_differences)):
                    saved_differences[index] = saved_differences[index] * SCALE
                self.started = True
            with super().carry(saved_differences, *more) as carried:
                yield carried
    return Scaled


class NoBorrow:
    calls = 0

    @contextmanager
    def borrow(self, borrowed: Any) -> Iterator[None]:
        yield


def relative(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.dtype == torch.bool or not a.is_floating_point():
        return float((a != b).any())
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def compare(name: str, value: float, limit: float, failures: List[str], above: bool = False) -> None:
    ok = value > limit if above else value <= limit
    logger.info("%-62s %.2e %s %.0e  %s", name, value, ">" if above else "<=", limit, "ok" if ok else "FAIL")
    if not ok:
        failures.append(name)


def record_snapshots(rollout: Any, *args: Any) -> Dict[int, Dict[str, Any]]:
    seen: Dict[int, Dict[str, Any]] = {}

    def visit(position, settled, record, saved_difference, propagated, logits):
        seen[position] = {"state": {key: ([t.clone() for t in value] if isinstance(value, list) else value.clone())
                                    for key, value in settled.state.items()},
                          "propagated": [t.clone() for t in propagated], "logits": logits.clone()}
    rollout(*args, visit)
    return seen


def worst(a: Dict[str, Any], b: Dict[str, Any], rows: List[int]) -> Dict[str, float]:
    """Largest relative difference per tensor kind, over layers, restricted to `rows`."""
    out = {}
    for key in a["state"]:
        pairs = zip(a["state"][key], b["state"][key]) if isinstance(a["state"][key], list) else \
            [(a["state"][key], b["state"][key])]
        out[key] = max(relative(x[rows], y[rows]) for x, y in pairs)
    return out


def run(edited: List[Any], failures: List[str], limit: float, label: str) -> None:
    import check_hybrid_needle as needle_check
    import hybrid_chunked as hc
    import run_hybrid_retraction as hr
    generator = torch.Generator().manual_seed(3)
    draw = lambda n: torch.randint(10, 97, (n,), generator=generator).tolist()  # noqa: E731
    episode = {"prefix": draw(PREFIX), "record": draw(RECORD), "post": draw(POST), "snapshots": SNAPSHOTS}
    token_model, block_model = needle_check.tiny_model(LAYERS), needle_check.tiny_model(LAYERS)
    for model in (token_model, block_model):
        assert model.config._attn_implementation == "sdpa", model.config._attn_implementation
    token_runner, block_runner = hs.HybridRunner(token_model), hs.HybridRunner(block_model)
    token_propagator = scaled(hs.HybridPropagator)(token_model, token_runner.linear_ids, row=hr.FACTUAL)
    block_propagator = scaled(hc.BlockPropagator)(block_model, block_runner.linear_ids, row=hr.FACTUAL)
    attention = run.attention
    reference = record_snapshots(hr.rollout, token_runner, token_propagator, episode, edited, INTERVAL, 11)
    calls = attention.calls
    blocked = record_snapshots(hc.rollout, block_runner, block_propagator, attention, episode, edited, INTERVAL, 11)
    compare(f"{label}: block attention was used", float(attention.calls > calls), 0, failures, above=True)
    rows = list(range(2 + len(edited)))
    for position in SNAPSHOTS:
        diff = worst(reference[position], blocked[position], rows)
        for key, value in diff.items():
            compare(f"{label}, t={position}: {key}", value, limit, failures)
        compare(f"{label}, t={position}: propagated difference (scaled by {SCALE:.0e})",
                max(relative(a, b) for a, b in zip(reference[position]["propagated"], blocked[position]["propagated"])),
                limit, failures)
        compare(f"{label}, t={position}: last logits",
                relative(reference[position]["logits"], blocked[position]["logits"]), limit, failures)
    approx = [2 + i for i, (kind, _) in enumerate(edited) if kind == "approx"]
    plain_model = needle_check.tiny_model(LAYERS)
    plain_runner = hs.HybridRunner(plain_model)
    plain = record_snapshots(hc.rollout, plain_runner, hc.BlockPropagator(plain_model, plain_runner.linear_ids, 0),
                             NoBorrow(), episode, edited, INTERVAL, 11)
    compare(f"{label} (teeth): fixed-storage rows without block attention",
            worst(reference[150], plain[150], approx)["recurrent"], 100 * limit, failures, above=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    hs.use_torch_kernels()
    import hybrid_chunked as hc
    run.attention = hc.BorrowedAttention()
    failures: List[str] = []
    with torch.no_grad():
        run([("approx", None), ("exact", None)], failures, 2e-6, "1. dense")
        run([("approx", 4), ("approx", 8), ("exact", 4), ("exact", 8)], failures, 5e-6, "2. truncated")
    logger.info("%s", "all checks passed" if not failures else f"FAILED: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
