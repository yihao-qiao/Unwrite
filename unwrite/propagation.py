"""Propagation through a pretrained linear-attention model.

Ramesh (arXiv 2609.06872) carries the state difference saved at the record
boundary through the later transitions of the factual run. Within one layer the recurrent update is affine in the state once
the layer's inputs are fixed, so its linear part can be applied to a saved difference by
calling the layer's own recurrence twice with the factual inputs: once from the
factual state and once from the factual state plus the saved difference. No gate has to
be re-derived, and the result is exact for either update rule.

Unlike the counterfactual row, the saved difference never changes what later layers
see: every layer's inputs stay those of the factual run.
"""
import importlib
from contextlib import contextmanager
from typing import Any, Callable, Iterator, List, Optional

import torch

# Layer modules and the recurrence each one calls for short inputs.
TARGETS = (("fla.layers.gla", "fused_recurrent_gla"),
           ("fla.layers.gated_deltanet", "fused_recurrent_gated_delta_rule"))
# Keyword arguments of those recurrences that carry one row per world.
BATCHED = ("q", "k", "v", "g", "gk", "beta")


class Propagator:
    """Patches the recurrences once; saved differences move only inside `carry`."""

    def __init__(self, row: int) -> None:
        self.row = row
        self.saved_differences: Optional[List[List[torch.Tensor]]] = None
        self.index = 0
        for module_name, function_name in TARGETS:
            module = importlib.import_module(module_name)
            setattr(module, function_name, self._wrap(getattr(module, function_name)))

    def _wrap(self, original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            output, state = original(*args, **kwargs)
            if self.saved_differences is None:
                return output, state
            assert not args, "The recurrence is expected to be called with keyword arguments only"
            rows = slice(self.row, self.row + 1)
            single = {key: value[rows] if key in BATCHED and value is not None else value for key, value in kwargs.items()}
            for saved_differences in self.saved_differences:
                saved_difference = saved_differences[self.index]
                assert saved_difference.shape == state[rows].shape, "Saved difference does not match this layer's state"
                single["initial_state"] = kwargs["initial_state"][rows] + saved_difference
                _, moved = original(**single)
                saved_differences[self.index] = moved - state[rows]
            self.index += 1
            return output, state
        return wrapped

    @contextmanager
    def carry(self, saved_differences: List[torch.Tensor], *more: List[torch.Tensor]) -> Iterator[List[torch.Tensor]]:
        """Advance each list of saved differences (one per layer, in layer order) through the forward pass run inside the block."""
        self.saved_differences, self.index = [saved_differences, *more], 0
        try:
            yield saved_differences
            assert self.index == len(saved_differences), "Not every layer's saved difference was advanced exactly once"
        finally:
            self.saved_differences = None
