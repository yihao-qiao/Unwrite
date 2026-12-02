"""Batched worlds for a hybrid model: Qwen3.5, Gated DeltaNet layers interleaved with full attention.

The FLA models of the main experiment keep a fixed-size state in every layer, so each world is one batch row of
one cache. Qwen3.5's attention layers instead keep a key and a value for every earlier token. Worlds still share
one slot layout here: a world that has not read the record keeps the record's slots but masks them out, and its
position ids skip them, so its attention layers see what a run without the record would see.

`HybridState` holds the cache as plain tensors under `.state`, so `leaves` and `rebuild` from
`evaluate_linear_attention_step0` apply unchanged. Keys and values carry an extra singleton axis (5-D) so that
`is_recurrent_state` (4-D matrices) still picks out only the Gated DeltaNet states; convolution caches are 3-D.
"""
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Optional

import torch

LINEAR, ATTENTION = "linear_attention", "full_attention"


def use_torch_kernels() -> None:
    """Make transformers' Qwen3.5 fall back to its PyTorch recurrence and convolution, as Ramesh ran it.

    Must run before the Qwen3.5 modelling module is imported; the module checks availability at import time.
    """
    import sys
    from transformers.utils import import_utils
    assert "transformers.models.qwen3_5.modeling_qwen3_5" not in sys.modules, "Qwen3.5 module already imported"
    import_utils.is_flash_linear_attention_available = lambda: False
    import_utils.is_causal_conv1d_available = lambda: False


class HybridState:
    """One cache for several worlds: per-layer tensors, the slot mask and each row's next position id."""

    def __init__(self, state: Dict[str, Any]) -> None:
        self.state = state

    @property
    def rows(self) -> int:
        return self.state["mask"].shape[0]

    @property
    def slots(self) -> int:
        return self.state["mask"].shape[1]


class HybridRunner:
    """Runs the model on a `HybridState` without changing it, like `Runner` in the main experiment."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.config = model.config.get_text_config()
        types = list(self.config.layer_types)
        self.linear_ids = [index for index, kind in enumerate(types) if kind == LINEAR]
        self.attention_ids = [index for index, kind in enumerate(types) if kind == ATTENTION]
        assert len(self.linear_ids) + len(self.attention_ids) == len(types), "Unknown layer type"

    def to_cache(self, state: HybridState) -> Any:
        """A fresh transformers cache holding copies of the state's tensors."""
        from transformers.cache_utils import DynamicCache
        cache = DynamicCache(config=self.config)
        tensors = state.state
        for index, layer_id in enumerate(self.linear_ids):
            layer = cache.layers[layer_id]
            layer.update_conv_state(tensors["conv"][index])
            layer.update_recurrent_state(tensors["recurrent"][index])
            assert layer.has_previous_state
        for index, layer_id in enumerate(self.attention_ids):
            cache.layers[layer_id].update(tensors["keys"][index].squeeze(1), tensors["values"][index].squeeze(1))
        assert cache.get_seq_length() == state.slots, "Cache length does not match the slot mask"
        return cache

    def from_cache(self, cache: Any, mask: torch.Tensor, position: torch.Tensor) -> HybridState:
        layers = cache.layers
        return HybridState({"conv": [layers[i].conv_states for i in self.linear_ids],
                            "recurrent": [layers[i].recurrent_states for i in self.linear_ids],
                            "keys": [layers[i].keys.unsqueeze(1) for i in self.attention_ids],
                            "values": [layers[i].values.unsqueeze(1) for i in self.attention_ids],
                            "mask": mask, "position": position})

    @torch.no_grad()
    def step(self, ids: torch.Tensor, state: Optional[HybridState]) -> Any:
        """Read `ids` ([rows, n]) in every world; returns logits and the advanced state."""
        rows, length = ids.shape
        device = ids.device
        if state is None:
            cache, mask = None, torch.ones(rows, 0, dtype=torch.bool, device=device)
            position = torch.zeros(rows, dtype=torch.long, device=device)
        else:
            assert state.rows == rows, "Input rows do not match the worlds in the state"
            cache, mask, position = self.to_cache(state), state.state["mask"], state.state["position"]
        mask = torch.cat([mask, torch.ones(rows, length, dtype=torch.bool, device=device)], dim=1)
        positions = position[:, None] + torch.arange(length, device=device)
        out = self.model(input_ids=ids, attention_mask=mask.long(), position_ids=positions, past_key_values=cache,
                         use_cache=True)
        return SimpleNamespace(logits=out.logits, past_key_values=self.from_cache(out.past_key_values, mask,
                                                                                position + length))


class HybridPropagator:
    """Ramesh's propagation through the Gated DeltaNet layers of a hybrid model.

    Same construction as `propagation.Propagator`: each layer's own recurrence is called a second time
    on the factual row's inputs, starting from the factual state plus the saved difference. Only the single-token path is
    wrapped, so `carry` must surround one-token steps; the closing assertion catches anything else.
    """

    def __init__(self, model: torch.nn.Module, linear_ids: List[int], row: int) -> None:
        self.row, self.count = row, len(linear_ids)
        self.saved_differences: Optional[List[List[torch.Tensor]]] = None
        self.index = 0
        layers = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers
        for layer_id in linear_ids:
            module = layers[layer_id].linear_attn
            module.recurrent_gated_delta_rule = self._wrap(module.recurrent_gated_delta_rule)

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
    def carry(self, saved_differences: List[torch.Tensor], *more: List[torch.Tensor]) -> Iterator[List[torch.Tensor]]:
        """Advance each list of saved differences (one per Gated DeltaNet layer) through the one-token step run inside."""
        self.saved_differences, self.index = [saved_differences, *more], 0
        try:
            yield saved_differences
            assert self.index == self.count, "Not every layer's saved difference was advanced exactly once"
        finally:
            self.saved_differences = None


def splice(before: HybridState, after: HybridState, record: slice, skip_positions: bool) -> HybridState:
    """A world that has not read the record, laid out on the slots of the world that has.

    Recurrent and convolution state come from `before` (end of the prefix). Keys and values come from `after`, so
    the slots line up; the record's slots are masked and never attended to. With `skip_positions` the next
    position id is the one a run without the record would use; otherwise it follows the factual run.
    """
    tensors = {"conv": [t.clone() for t in before.state["conv"]],
               "recurrent": [t.clone() for t in before.state["recurrent"]],
               "keys": [t.clone() for t in after.state["keys"]],
               "values": [t.clone() for t in after.state["values"]],
               "mask": after.state["mask"].clone(),
               "position": (before if skip_positions else after).state["position"].clone()}
    tensors["mask"][:, record] = False
    return HybridState(tensors)


def mask_slots(state: HybridState, record: slice) -> HybridState:
    """The same worlds with the record's slots hidden from attention (Ramesh's attention masking)."""
    tensors = dict(state.state)
    tensors["mask"] = state.state["mask"].clone()
    tensors["mask"][:, record] = False
    return HybridState(tensors)


def borrow_last_slot(state: HybridState, rows: List[int], source: int) -> None:
    """In place: rows `rows` take the key and value that row `source` stored for the token just read."""
    if not rows:
        return
    index = torch.tensor(rows, device=state.state["mask"].device)
    for name in ("keys", "values"):
        for tensor in state.state[name]:
            tensor[index, ..., -1, :] = tensor[source, ..., -1, :]
