"""Checks of `hybrid_state` on a small randomly initialised Qwen3.5 model (CPU, no download, PyTorch kernels).

1. Stepping token by token through `HybridRunner` matches one prefill of the same tokens.
2. A spliced world (record slots masked, positions skipped) matches a fresh run that never read the record,
   while the same world without skipped positions does not.
3. Rows computed in one batch match the same rows computed one at a time.
4. `HybridPropagator` matches the linear part of the Gated DeltaNet update written out by hand,
   (I - beta k k^T) exp(g) R, using the factual run's own inputs.
5. A multi-token step on a spliced world (the path every probe takes) matches one prefill of the same tokens.

Run: python unwrite/check_hybrid_state.py   (exits non-zero on the first failed check)
"""
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_state as hs  # noqa: E402
from evaluate_linear_attention_step0 import leaves, rebuild  # noqa: E402

logger = logging.getLogger(__name__)
PREFIX, RECORD, SUFFIX = 9, 6, 11


def tiny_model() -> torch.nn.Module:
    hs.use_torch_kernels()
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    config = Qwen3_5TextConfig(
        vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=4, layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 1, 0], "mrope_interleaved": True},
        mtp_num_hidden_layers=0)
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(config).eval()
    # Random A_log reaches decay rates near exp(-10) per token, so a saved difference underflows within a few steps and the
    # propagation comparison would compare zeros. Rates near those of a trained model keep check 4 meaningful.
    for layer in model.model.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.A_log.data = torch.log(torch.empty_like(layer.linear_attn.A_log).uniform_(0.01, 0.1))
    return model


def relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def recurrent(state: hs.HybridState, row: int) -> List[torch.Tensor]:
    return [t[row] for t in state.state["recurrent"]]


def compare(name: str, value: float, limit: float, failures: List[str], above: bool = False) -> None:
    ok = value > limit if above else value <= limit
    logger.info("%-58s %.2e %s %.0e  %s", name, value, ">" if above else "<=", limit, "ok" if ok else "FAIL")
    if not ok:
        failures.append(name)


def stepwise(runner: hs.HybridRunner, ids: List[int], state: hs.HybridState = None) -> Tuple[hs.HybridState, torch.Tensor]:
    logits = None
    for token in ids:
        out = runner.step(torch.tensor([[token]] * (1 if state is None else state.rows)), state)
        state, logits = out.past_key_values, out.logits[:, -1]
    return state, logits


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    model = tiny_model()
    runner = hs.HybridRunner(model)
    generator = torch.Generator().manual_seed(1)
    prefix, record, suffix = (torch.randint(0, 97, (n,), generator=generator).tolist() for n in (PREFIX, RECORD, SUFFIX))
    failures: List[str] = []

    whole = runner.step(torch.tensor([prefix + record + suffix]), None)
    before = runner.step(torch.tensor([prefix]), None).past_key_values
    after = runner.step(torch.tensor([record]), before).past_key_values
    stepped, last = stepwise(runner, suffix, after)
    compare("1. stepwise vs prefill: last logits", relative(last[0], whole.logits[0, -1]), 1e-4, failures)
    compare("1. stepwise vs prefill: recurrent states",
            max(relative(a, b) for a, b in zip(recurrent(stepped, 0), recurrent(whole.past_key_values, 0))), 1e-4, failures)

    fresh = runner.step(torch.tensor([prefix + suffix]), None)
    window = slice(PREFIX, PREFIX + RECORD)
    replay, replay_last = stepwise(runner, suffix, hs.splice(before, after, window, skip_positions=True))
    compare("2. spliced world vs never-read run: last logits", relative(replay_last[0], fresh.logits[0, -1]), 1e-4, failures)
    compare("2. spliced world vs never-read run: recurrent states",
            max(relative(a, b) for a, b in zip(recurrent(replay, 0), recurrent(fresh.past_key_values, 0))), 1e-4, failures)
    kept = list(range(PREFIX)) + list(range(PREFIX + RECORD, replay.slots))
    compare("2. spliced world vs never-read run: values outside the record",
            max(relative(a[0, 0, :, kept], b[0, 0]) for a, b in
                zip(replay.state["values"], fresh.past_key_values.state["values"])), 1e-4, failures)
    _, shifted_last = stepwise(runner, suffix, hs.splice(before, after, window, skip_positions=False))
    compare("2. control: same world without skipped positions differs", relative(shifted_last[0], fresh.logits[0, -1]),
            1e-3, failures, above=True)

    probe = suffix[:5]
    many = runner.step(torch.tensor([probe]), replay)
    reference = runner.step(torch.tensor([prefix + suffix + probe]), None)
    compare("5. multi-token step on the spliced world vs one prefill: all logits",
            relative(many.logits[0], reference.logits[0, -len(probe):]), 1e-4, failures)

    rows = [after, hs.splice(before, after, window, True), hs.splice(before, after, window, False)]
    batch = rebuild(rows[0], lambda *t: torch.cat(t), *rows[1:])
    batched, batched_last = stepwise(runner, suffix, batch)
    alone = [stepwise(runner, suffix, state)[1][0] for state in rows]
    compare("3. batched rows vs rows alone: last logits",
            max(relative(batched_last[i], alone[i]) for i in range(3)), 1e-4, failures)

    # The capture wraps the propagator, so it sees each step's factual inputs once.
    propagator = hs.HybridPropagator(model, runner.linear_ids, row=0)
    captured: Dict[int, List[Dict[str, torch.Tensor]]] = {}
    layers = model.model.layers
    for layer_id in runner.linear_ids:
        module = layers[layer_id].linear_attn
        inner = module.recurrent_gated_delta_rule

        def capture(query, key, value, _id=layer_id, _inner=inner, **kwargs):
            captured.setdefault(_id, []).append({"k": key[0:1].clone(), "g": kwargs["g"][0:1].clone(),
                                                 "beta": kwargs["beta"][0:1].clone()})
            return _inner(query, key, value, **kwargs)
        module.recurrent_gated_delta_rule = capture
    saved_difference = [b - a for a, b in zip(leaves(after), leaves(before)) if a.ndim == 4]
    moved = [t.clone() for t in saved_difference]
    state = after
    for token in suffix:
        with propagator.carry(moved):
            state = runner.step(torch.tensor([[token]]), state).past_key_values
    by_hand = []
    for index, layer_id in enumerate(runner.linear_ids):
        carried = saved_difference[index][0].double()
        for inputs in captured[layer_id]:
            k = inputs["k"][0, 0].double()
            k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)  # transformers' l2norm
            g, beta = inputs["g"][0, 0].double().exp(), inputs["beta"][0, 0].double()
            heads = k.shape[0]
            projector = torch.eye(k.shape[-1], dtype=torch.float64).expand(heads, -1, -1) - \
                beta[:, None, None] * k[:, :, None] * k[:, None, :]
            carried = projector @ (g[:, None, None] * carried)
        by_hand.append(relative(moved[index][0], carried))
    compare("4. propagation vs hand-written linear update", max(by_hand), 1e-4, failures)

    if failures:
        raise SystemExit(f"Failed: {failures}")
    logger.info("All checks passed")


if __name__ == "__main__":
    main()
