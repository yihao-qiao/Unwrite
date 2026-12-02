"""How much of the forcing term lies in the span of the keys written at its token (the row-space check of the appendix).

Lemma 3.1 of the paper: in a delta-rule layer with scalar decay, F_t = (a+ - a-) M-_{t-1} + G_t with every row of G_t in
span{k+_t, k-_t}. In GLA the decay is per channel and only the write term lies along the keys. This script measures,
on the needle data of run_kveraser_retraction.py (same samples, same later-sentence span, same `--variant`), at every
token after the record and in every recurrent layer:

  f     |F_t|^2                                   the forcing term, pooled over heads
  span  |F_t P_t|^2                               its part in span{k+_t, k-_t} (P_t the projector on that span)
  decay |D_t|^2                                   the decay term, D_t = (a+ - a-) M- (GDN) or M- diag(a+ - a-) (GLA)
  off   |(F_t - D_t)(I - P_t)|^2                  zero by Lemma 3.1 up to rounding: a check of the measurement

F_t is computed exactly as the record-present run's step applied to the record-free state minus the record-free run's
own step, F_t = f+_t(M-_{t-1}) - f-_t(M-_{t-1}) = M-_{t-1}(A+_t - A-_t) + (b+_t - b-_t), with one more call of the
layer's recurrence. Row 0 of the batch is the record-present run and row 1 the record-free run. The states follow fla's
`state_v_first=True` layout [V, K], so rows lie in key space as in the paper.

Usage: python unwrite/forcing_span.py --model M --data D --output O [--variant different_key]
Local check of the decomposition with a pure-torch recurrence: python -I unwrite/forcing_span.py --self-check
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn.functional as F_

logger = logging.getLogger(__name__)

TARGETS = (("fla.layers.gla", "fused_recurrent_gla", "gla"),
           ("fla.layers.gated_deltanet", "fused_recurrent_gated_delta_rule", "gdn"))
BATCHED = ("q", "k", "v", "g", "gk", "gv", "beta")
QUANTITIES = ("f", "span", "decay", "off")


def decay_factor(kind: str, kwargs: Dict[str, Any]) -> torch.Tensor:
    """Per-row decay of one step: [B, HV] for GDN (scalar per head), [B, HV, K] for GLA (per key channel)."""
    if kind == "gla":
        return kwargs["gk"][:, 0].float().exp()
    g = kwargs["g"][:, 0].float()
    if kwargs.get("use_gate_in_kernel", False) and kwargs.get("A_log") is not None:
        if kwargs.get("dt_bias") is not None:
            g = g + kwargs["dt_bias"].float()
        g = -kwargs["A_log"].float().exp() * F_.softplus(g)
    return g.exp()


def decompose(kind: str, kwargs: Dict[str, Any], final: torch.Tensor, stepped: torch.Tensor) -> Dict[str, List[float]]:
    """Energies of one layer's forcing term at one token, pooled over heads.

    `final` is the record-free row's new state from the batched call, `stepped` the record-present row's inputs applied
    to the record-free row's old state. States are [1, HV, V, K].
    """
    assert kwargs.get("state_v_first", False), "Expected fla's [V, K] state layout"
    old_free = kwargs["initial_state"][1].double()
    forcing = (stepped[0] - final[0]).double()                      # [HV, V, K]
    heads = forcing.shape[0]
    keys = kwargs["k"][:, 0].double()                               # [B, H, K]
    if keys.shape[1] != heads:
        keys = keys.repeat_interleave(heads // keys.shape[1], dim=1)
    basis, sing, _ = torch.linalg.svd(torch.stack([keys[0], keys[1]], dim=-1), full_matrices=False)  # [HV, K, 2]
    keep = (sing > 1e-6 * sing[:, :1]).to(basis.dtype)             # drop the second direction when k+ and k- coincide
    basis = basis * keep[:, None, :]
    alpha = decay_factor(kind, kwargs).double()
    if kind == "gla":
        decay = old_free * (alpha[0] - alpha[1])[:, None, :]
    else:
        decay = (alpha[0] - alpha[1])[:, None, None] * old_free
    rest = forcing - decay
    energy = lambda x: float(x.square().sum())
    in_span = lambda x: energy(x @ basis)                           # rows in key space: project on the K dimension
    return {"f": energy(forcing), "span": in_span(forcing), "decay": energy(decay),
            "off": max(energy(rest) - in_span(rest), 0.0)}


class SpanProbe:
    """Patches the single-step recurrences; inside `measure` every call also yields the layer's forcing energies."""

    def __init__(self) -> None:
        self.layers: Optional[List[Dict[str, float]]] = None
        for module_name, function_name, kind in TARGETS:
            module = importlib.import_module(module_name)
            setattr(module, function_name, self._wrap(getattr(module, function_name), kind))

    def _wrap(self, original: Callable[..., Any], kind: str) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            output, state = original(*args, **kwargs)
            if self.layers is None:
                return output, state
            assert not args and state.shape[0] == 2, "Expected keyword arguments and two rows"
            single = {key: value[0:1] if key in BATCHED and value is not None else value for key, value in kwargs.items()}
            single["initial_state"] = kwargs["initial_state"][1:2].clone()
            _, stepped = original(**single)
            self.layers.append(decompose(kind, kwargs, state[1:2], stepped))
            return output, state
        return wrapped


def summarize_sample(steps: List[List[Dict[str, float]]], span: List[int]) -> Dict[str, Any]:
    """Per-layer sums inside and outside the later sentence, per-token pooled f and span, and the worst check ratio."""
    layers = len(steps[0])
    sums = {where: {q: [0.0] * layers for q in QUANTITIES} for where in ("inside", "outside")}
    worst = 0.0
    for index, step in enumerate(steps):
        where = "inside" if span[0] <= index < span[1] else "outside"
        for layer, values in enumerate(step):
            for q in QUANTITIES:
                sums[where][q][layer] += values[q]
            if values["f"] > 0:
                worst = max(worst, (values["off"] / values["f"]) ** 0.5)
    return {"sums": sums, "token_f": [sum(v["f"] for v in step) for step in steps],
            "token_span": [sum(v["span"] for v in step) for step in steps], "check_max_ratio": worst}


@torch.no_grad()
def run_sample(runner: Any, probe: SpanProbe, sample: Dict[str, Any], device: str) -> Dict[str, Any]:
    from evaluate_linear_attention_step0 import rebuild
    tensor = lambda ids, rows=1: torch.tensor([ids], device=device).repeat(rows, 1)
    before = runner.step(tensor(sample["prefix"]), None).past_key_values
    after = runner.step(tensor(sample["record"]), before).past_key_values
    cache = rebuild(after, lambda present, free: torch.cat([present, free]), before)   # rows: present, record-free
    steps: List[List[Dict[str, float]]] = []
    for token in sample["post"]:
        probe.layers = []
        cache = runner.step(tensor([token], 2), cache).past_key_values
        steps.append(probe.layers)
        probe.layers = None
    return {"post_tokens": len(sample["post"]), "later_span": sample["later_span"], **summarize_sample(steps, sample["later_span"])}


def self_check() -> None:
    """Check `decompose` against M-(A+ - A-) + (b+ - b-) with a pure-torch version of fla's [V, K] recurrences."""
    torch.manual_seed(0)

    def gdn(q, k, v, g, beta, A_log, dt_bias, initial_state, use_gate_in_kernel=True, **_):  # noqa: ANN001
        kn = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        alpha = decay_factor("gdn", {"g": g, "A_log": A_log, "dt_bias": dt_bias, "use_gate_in_kernel": use_gate_in_kernel})
        b = beta[:, 0].sigmoid()
        h = initial_state * alpha[..., None, None]
        vv = b[..., None] * (v[:, 0] - torch.einsum("bhvk,bhk->bhv", h, kn[:, 0]))
        return None, h + vv[..., :, None] * kn[:, 0][..., None, :]

    def gla(q, k, v, gk, initial_state, **_):  # noqa: ANN001
        h = initial_state * gk[:, 0].exp()[..., None, :]
        return None, h + v[:, 0][..., :, None] * k[:, 0][..., None, :]

    B, H, K, V = 2, 3, 8, 6
    for kind, fn in (("gdn", gdn), ("gla", gla)):
        kwargs = {"q": torch.randn(B, 1, H, K), "k": torch.randn(B, 1, H, K), "v": torch.randn(B, 1, H, V),
                  "initial_state": torch.randn(B, H, V, K), "state_v_first": True}
        if kind == "gdn":
            kwargs.update(g=torch.randn(B, 1, H), beta=torch.randn(B, 1, H), A_log=torch.randn(H) * 0.3,
                          dt_bias=torch.randn(H), use_gate_in_kernel=True)
        else:
            kwargs.update(gk=-torch.rand(B, 1, H, K))
        _, state = fn(**kwargs)
        single = {key: value[0:1] if key in BATCHED and value is not None else value for key, value in kwargs.items()}
        single["initial_state"] = kwargs["initial_state"][1:2].clone()
        _, stepped = fn(**single)
        out = decompose(kind, kwargs, state[1:2], stepped)
        # Direct formula: F = M-(A+ - A-) + (b+ - b-), applying each row's map to the record-free old state.
        free = kwargs["initial_state"][1:2]
        direct = fn(**{**single, "initial_state": free})[1][0] - fn(**{**{k_: (v_[1:2] if k_ in BATCHED and v_ is not None else v_) for k_, v_ in kwargs.items()}, "initial_state": free})[1][0]
        assert torch.allclose((stepped[0] - state[1]), direct, atol=1e-5), kind
        ratio = (out["off"] / out["f"]) ** 0.5
        print(f"{kind}: |F|^2 {out['f']:.4f}, in span {out['span'] / out['f']:.3f}, decay {out['decay'] / out['f']:.3f}, "
              f"off-span residual of F - D relative to |F|: {ratio:.2e}")
        assert ratio < 1e-5, f"{kind}: Lemma 3.1 check failed ({ratio})"
    print("self-check passed")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variant", choices=["same_key", "different_key"], default="same_key")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    assert args.model and args.data and args.output, "--model, --data and --output are required"
    assert torch.cuda.is_available(), "A CUDA GPU is required"
    import fla
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import run_formal_retraction as formal
    from evaluate_linear_attention_step0 import Runner
    from run_kveraser_retraction import build_sample
    device = "cuda"
    lines = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples = lines[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model, loading = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, output_loading_info=True)
    assert not loading["missing_keys"], "Checkpoint is missing parameters the model needs"
    runner = Runner(model.to(device).eval())
    probe = SpanProbe()
    meta = {"model": args.model, "data": str(args.data), "data_sha256": formal.sha256(args.data), "samples": len(samples),
            "variant": args.variant, "dtype": "float32", "fla": fla.__version__, "quantities": list(QUANTITIES)}
    results_path, meta_path = args.output / "results.json", args.output / "meta.json"
    rows: List[Dict[str, Any]] = []
    if results_path.exists():
        assert json.loads(meta_path.read_text()) == meta, "Output directory holds results from a different configuration"
        rows = json.loads(results_path.read_text())["rows"]
        logger.info("Resuming: %s samples already saved", len(rows))
    formal.save(meta_path, meta)
    done = {row["id"] for row in rows}
    keys = [sample["query"] for sample in lines]  # the whole file, so that --limit does not change a replacement key
    failures: List[str] = []
    for index, raw in enumerate(samples):
        if raw["id"] in done:
            continue
        try:
            tick = time.perf_counter()
            # Same replacement key as run_kveraser_retraction.py: the next sample's key that is new to this context.
            other = next(key for key in keys[index + 1:] + keys[:index] if key != raw["query"] and key not in raw["cached_prompt"]) \
                if args.variant == "different_key" else ""
            row = run_sample(runner, probe, build_sample(tokenizer, raw, other), device)
            rows.append({"id": raw["id"], **row})
            logger.info("Sample %s done in %.0f s (check ratio %.1e)", index, time.perf_counter() - tick, row["check_max_ratio"])
        except Exception:
            failures.append(traceback.format_exc())
            logger.error("Sample %s failed:\n%s", index, failures[-1])
        formal.save(results_path, {"rows": rows, "failures": failures})
    logger.info("Done: %s rows, %s failures", len(rows), len(failures))


if __name__ == "__main__":
    main()
