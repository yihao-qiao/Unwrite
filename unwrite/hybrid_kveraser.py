"""KVEraser on a hybrid model, reimplemented from its published code (read, not run).

KVEraser (Li et al., arXiv 2606.17034 v3; github.com/Graph-COM/KVEraser at f6209d4, Apache-2.0) replaces the
attention entries of an erased span with the entries that a LoRA copy of the model computes when it rereads the span
after the preserved prefix, keeps every later entry, and trains the LoRA so that the frozen model then produces the
post-erasure answer. This module ports `KVEraser.erase_tokens`, `answer_loss` and the span mapping of
`kveraser/data.py` to Qwen3.5. Its Gated DeltaNet layers keep no per-token entries, so the prefix cannot be cut out
of the cache afterwards: the context is read in two calls, the state before the span is kept, and the eraser rereads
the span from it. Only the attention entries of the span are replaced. The recurrent and convolution state of the
edited cache are either the record-present ones (E1: KVEraser alone, as on a dense model) or those of the run that
skipped the span (E2: the attention side of a pairing with Unwrite, which handles the recurrent layers).

Checks: `check_hybrid_kveraser.py`.
"""
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

import hybrid_state as hs

# LoRA of KVEraser (kveraser/adapters.py): rank 16, alpha 32, no dropout, on these projections. On Qwen3.5 the
# names match the projections of the full-attention layers and every MLP, not the Gated DeltaNet projections; the
# vision tower and any multi-token-prediction layers of the checkpoint are excluded.
LORA_RANK, LORA_ALPHA = 16, 32
TARGET_PATTERN = (r"^(?!.*(visual|mtp)).*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                  r"|mlp\.(gate_proj|up_proj|down_proj))$")


def lora_config() -> Any:
    from peft import LoraConfig
    return LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=0.0, bias="none",
                      target_modules=TARGET_PATTERN)


def attach(model: torch.nn.Module, trainable: bool) -> Any:
    """Wrap the model with a fresh LoRA (adapter weights in float32); the base weights stay frozen."""
    from peft import get_peft_model
    model.requires_grad_(False)
    peft_model = get_peft_model(model, lora_config(), autocast_adapter_dtype=True)
    if not trainable:
        peft_model.requires_grad_(False)
    return peft_model


def lora_modules(peft_model: Any) -> List[str]:
    """Names of the modules that carry a LoRA (4 per attention layer and 3 per MLP on Qwen3.5)."""
    from peft.tuners.lora.layer import LoraLayer
    return [name for name, module in peft_model.named_modules() if isinstance(module, LoraLayer)]


@contextmanager
def adapter(peft_model: Any, enabled: bool) -> Iterator[None]:
    """Run with the LoRA on (the eraser) or off (the frozen generator).

    Inside `disable_adapter` peft also sets `requires_grad=False` on the LoRA; gradients still reach it because every
    `backward()` runs after the context has exited. Never call `backward()` inside it.
    """
    if enabled:
        yield
    else:
        with peft_model.disable_adapter():
            yield


def token_span(offsets: Sequence[Tuple[int, int]], start_char: int, end_char: int) -> Tuple[int, int]:
    """Tokens that overlap the character span [start_char, end_char), as `_span_to_token_range` of KVEraser."""
    hits = [i for i, (a, b) in enumerate(offsets) if not (int(b) <= start_char or int(a) >= end_char)]
    if not hits:
        raise ValueError("Erase span was not found in token offsets.")
    return hits[0], hits[-1] + 1


def encode(tokenizer: Any, sample: Dict[str, Any]) -> Dict[str, Any]:
    """Token ids of the context, the erased span, the question and the training target (answer + end token)."""
    enc = tokenizer(sample["cached_prompt"], add_special_tokens=False, return_offsets_mapping=True)
    start_char, end_char = (int(v) for v in sample["erase_span"]["cached_prompt_char_span"])
    if sample["cached_prompt"][start_char:end_char] != sample["erase_span"]["text"]:
        raise ValueError(f"{sample['id']}: erase span text does not match the prompt")
    start, end = token_span(enc["offset_mapping"], start_char, end_char)
    if not 0 < start < end < len(enc["input_ids"]):
        raise ValueError(f"{sample['id']}: span {start}-{end} leaves no prefix or no suffix in {len(enc['input_ids'])} tokens")
    target = str(sample["targets"]["erased_train_text"]) + (tokenizer.eos_token or "")
    return {"id": sample["id"], "ids": list(enc["input_ids"]), "start": start, "end": end,
            "query": tokenizer(sample["query_suffix"], add_special_tokens=False)["input_ids"],
            "target": tokenizer(target, add_special_tokens=False)["input_ids"]}


def _assign_conv(layer: Any, conv_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    """`LinearAttentionLayer.update_conv_state` of transformers 5.12 with assignment in place of `copy_`."""
    if not layer.is_conv_states_initialized:
        layer.lazy_initialization(conv_states=conv_states)
    if not layer.has_previous_state:
        layer.conv_states = conv_states
        layer.has_previous_state = True
    elif conv_states.shape[-1] >= layer.conv_kernel_size:
        layer.conv_states = conv_states[..., -layer.conv_kernel_size:]
    else:
        rolled = layer.conv_states.roll(shifts=-conv_states.shape[-1], dims=-1)
        rolled[:, :, -conv_states.shape[-1]:] = conv_states
        layer.conv_states = rolled
    return layer.conv_states


def _assign_recurrent(layer: Any, recurrent_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    """`LinearAttentionLayer.update_recurrent_state` with assignment in place of `copy_`."""
    if not layer.is_recurrent_states_initialized:
        layer.lazy_initialization(recurrent_states=recurrent_states)
    layer.recurrent_states = recurrent_states
    return layer.recurrent_states


def _assigning(runner: hs.HybridRunner, cache: Any) -> Any:
    """Make the Gated DeltaNet layers of `cache` assign their new states instead of copying them into the old ones.

    transformers updates these states in place (for CUDA graphs); under autograd that overwrites the initial state
    that the recurrence saved for its backward pass. Values are unchanged; only the storage differs.
    """
    from types import MethodType
    for layer_id in runner.linear_ids:
        layer = cache.layers[layer_id]
        layer.update_conv_state = MethodType(_assign_conv, layer)
        layer.update_recurrent_state = MethodType(_assign_recurrent, layer)
    return cache


def step(runner: hs.HybridRunner, ids: List[int], state: Optional[hs.HybridState], keep: Optional[int] = None) -> Any:
    """`HybridRunner.step` for one row with autograd left on; `keep` limits the logits to the last positions."""
    device = runner.model.device
    tokens = torch.tensor([ids], device=device)
    if state is None:
        cache, mask = None, torch.ones(1, 0, dtype=torch.bool, device=device)
        position = torch.zeros(1, dtype=torch.long, device=device)
    else:
        cache, mask, position = runner.to_cache(state), state.state["mask"], state.state["position"]
        if torch.is_grad_enabled():
            cache = _assigning(runner, cache)
    mask = torch.cat([mask, torch.ones(1, len(ids), dtype=torch.bool, device=device)], dim=1)
    positions = position[:, None] + torch.arange(len(ids), device=device)
    extra = {} if keep is None else {"logits_to_keep": keep}
    out = runner.model(input_ids=tokens, attention_mask=mask.long(), position_ids=positions, past_key_values=cache,
                       use_cache=True, **extra)
    return SimpleNamespace(logits=out.logits, past_key_values=runner.from_cache(out.past_key_values, mask,
                                                                                position + len(ids)))


@torch.no_grad()
def read(runner: hs.HybridRunner, peft_model: Any, encoded: Dict[str, Any], skipped: bool) -> Dict[str, hs.HybridState]:
    """The frozen model reads the context in two calls; with `skipped`, also the run that skips the span."""
    ids, start, end = encoded["ids"], encoded["start"], encoded["end"]
    with adapter(peft_model, False):
        prefix = step(runner, ids[:start], None, keep=1).past_key_values if start else None
        full = step(runner, ids[start:], prefix, keep=1).past_key_values
        out = {"prefix": prefix, "full": full}
        if skipped:
            out["skipped"] = step(runner, ids[end:], prefix, keep=1).past_key_values
    return out


def steer(runner: hs.HybridRunner, peft_model: Any, prefix: Optional[hs.HybridState], span: List[int]
          ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Keys and values of the span's slots in every attention layer, as the eraser computes them after the prefix."""
    with adapter(peft_model, True):
        state = step(runner, span, prefix, keep=1).past_key_values
    n = len(span)
    return [(k[..., -n:, :], v[..., -n:, :]) for k, v in zip(state.state["keys"], state.state["values"])]


def edited(full: hs.HybridState, steering: List[Tuple[torch.Tensor, torch.Tensor]], start: int,
           recurrent: Optional[hs.HybridState] = None) -> hs.HybridState:
    """The record-present cache with the span's attention entries replaced (and attended to).

    With `recurrent`, the recurrent and convolution state are taken from that state instead (E2). The slots and the
    next position stay those of the record-present run, as KVEraser keeps length and positions.
    """
    keys, values = [], []
    for (k, v), (sk, sv) in zip(zip(full.state["keys"], full.state["values"]), steering):
        n = sk.shape[-2]
        keys.append(torch.cat([k[..., :start, :], sk.to(k.dtype), k[..., start + n:, :]], dim=-2))
        values.append(torch.cat([v[..., :start, :], sv.to(v.dtype), v[..., start + n:, :]], dim=-2))
    source = recurrent if recurrent is not None else full
    mask = full.state["mask"].clone()
    mask[:, start:start + steering[0][0].shape[-2]] = True
    return hs.HybridState({"conv": list(source.state["conv"]), "recurrent": list(source.state["recurrent"]),
                           "keys": keys, "values": values, "mask": mask, "position": full.state["position"].clone()})


def answer_loss(runner: hs.HybridRunner, peft_model: Any, state: hs.HybridState, query: List[int],
                target: List[int]) -> torch.Tensor:
    """Cross-entropy of the target after the question, read by the frozen model (`answer_loss` of KVEraser)."""
    with adapter(peft_model, False):
        logits = step(runner, query + target[:-1], state, keep=len(target)).logits[0]
    return F.cross_entropy(logits.float(), torch.tensor(target, device=logits.device))


def sample_loss(runner: hs.HybridRunner, peft_model: Any, encoded: Dict[str, Any], variant: str) -> torch.Tensor:
    """One training sample: read, reread the span with the eraser, replace its entries, score the answer."""
    states = read(runner, peft_model, encoded, skipped=(variant == "e2"))
    steering = steer(runner, peft_model, states["prefix"], encoded["ids"][encoded["start"]:encoded["end"]])
    cache = edited(states["full"], steering, encoded["start"], states.get("skipped"))
    return answer_loss(runner, peft_model, cache, encoded["query"], encoded["target"])
