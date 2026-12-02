"""Token-by-token stepping against one call on a pretrained linear-attention model.

Records how the library exposes the recurrent state and how far advancing the model one token at a time departs
from processing the same text in one call (the first check of Appendix "Mechanism Checks"). Inference only; no
weights are changed.
"""
import argparse
import copy
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List

import torch

logger = logging.getLogger(__name__)

def leaves(node: Any) -> Iterator[torch.Tensor]:
    """Every tensor stored anywhere inside a cache object."""
    if isinstance(node, torch.Tensor):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from leaves(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from leaves(value)
    elif hasattr(node, "state"):
        yield from leaves(node.state)
    elif hasattr(node, "layers"):
        yield from leaves(list(node.layers))


def rebuild(node: Any, fn: Callable[..., torch.Tensor], *others: Any) -> Any:
    """Copy a cache, replacing each tensor by fn(tensor, *matching tensors)."""
    if isinstance(node, torch.Tensor):
        return fn(node, *others)
    if isinstance(node, dict):
        return {key: rebuild(value, fn, *[o[key] for o in others]) for key, value in node.items()}
    if isinstance(node, (list, tuple)):
        return type(node)(rebuild(value, fn, *[o[i] for o in others]) for i, value in enumerate(node))
    if hasattr(node, "state"):
        clone = copy.copy(node)
        clone.state = rebuild(node.state, fn, *[o.state for o in others])
        return clone
    if hasattr(node, "layers"):
        clone = copy.copy(node)
        clone.layers = rebuild(list(node.layers), fn, *[list(o.layers) for o in others])
        return clone
    return node


def describe(node: Any, depth: int = 0) -> List[str]:
    pad = "  " * depth
    if isinstance(node, torch.Tensor):
        return [f"{pad}Tensor {tuple(node.shape)} {node.dtype}"]
    if isinstance(node, dict):
        return [line for key, value in node.items() for line in [f"{pad}[{key}]"] + describe(value, depth + 1)]
    if isinstance(node, (list, tuple)):
        lines = [f"{pad}{type(node).__name__} len {len(node)}"]
        return lines + [line for value in node[:2] for line in describe(value, depth + 1)]
    if hasattr(node, "state"):
        return [f"{pad}{type(node).__name__}.state"] + describe(node.state, depth + 1)
    if hasattr(node, "layers"):
        return [f"{pad}{type(node).__name__}.layers"] + describe(list(node.layers), depth + 1)
    return [f"{pad}{type(node).__name__}"]



class Runner:
    """Thin wrapper that always hands the model a private copy of the cache."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model

    @torch.no_grad()
    def step(self, ids: torch.Tensor, cache: Any) -> Any:
        private = None if cache is None else rebuild(cache, lambda t: t.clone())
        return self.model(ids, past_key_values=private, use_cache=True)



def probe(runner: Runner, tokenizer: Any, device: str) -> Dict[str, Any]:
    """Record the cache layout, token-by-token against one call, and the batch layout."""
    ids = tokenizer("The capital of France is Paris. The capital of Japan is", return_tensors="pt").input_ids.to(device)
    out = runner.step(ids, None)
    cache = out.past_key_values
    report: Dict[str, Any] = {
        "cache_type": type(cache).__name__,
        "layout": describe(cache)[:60],
        "leaf_count": sum(1 for _ in leaves(cache)),
        "leaf_shapes": sorted({str(tuple(t.shape)) for t in leaves(cache)}),
        "total_state_floats": sum(t.numel() for t in leaves(cache)),
        "top_next_tokens": [tokenizer.decode(i) for i in out.logits[0, -1].topk(5).indices],
    }
    stepwise = None
    for position in range(ids.shape[1]):
        result = runner.step(ids[:, position:position + 1], stepwise)
        stepwise = result.past_key_values
    report["full_vs_stepwise_max_logit_diff"] = float((result.logits[0, -1] - out.logits[0, -1]).abs().max())
    report["logit_scale"] = float(out.logits[0, -1].abs().max())
    report["full_vs_stepwise_max_state_diff"] = max(
        float((a - b).abs().max()) for a, b in zip(leaves(cache), leaves(stepwise)))
    double = runner.step(ids.repeat(2, 1), None).past_key_values
    report["batch_is_dim0"] = all(t.shape[0] == 2 for t in leaves(double))
    report["batch_rows_identical"] = all(torch.equal(t[0], t[1]) for t in leaves(double))
    token = ids[:, -1:]
    tick = time.perf_counter()
    for _ in range(20):
        runner.step(token, cache)
    torch.cuda.synchronize()
    report["seconds_per_single_token_step"] = (time.perf_counter() - tick) / 20
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="m-a-p/340M-20B-GLA-pure-baseline")
    parser.add_argument("--output", type=Path, default=Path("results/linear_attention_step0"))
    args = parser.parse_args()
    assert torch.cuda.is_available(), "A CUDA GPU is required"
    import fla  # noqa: F401  (registers the model classes)
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda"
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model, loading = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, output_loading_info=True)
    model = model.to(device).eval()
    runner = Runner(model)
    meta = {"model": args.model, "config": {k: v for k, v in model.config.to_dict().items()
                                             if isinstance(v, (int, float, str, bool, type(None)))},
            "missing_keys": len(loading["missing_keys"]), "unexpected_keys": len(loading["unexpected_keys"]),
            "torch": torch.__version__, "transformers": transformers.__version__, "fla": fla.__version__,
            "gpu": torch.cuda.get_device_name(0)}
    assert meta["missing_keys"] == 0 and meta["unexpected_keys"] == 0, "Checkpoint does not match the model"
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    report = probe(runner, tokenizer, device)
    (args.output / "probe.json").write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Probe: %s", json.dumps({k: v for k, v in report.items() if k != "layout"}, indent=2))


if __name__ == "__main__":
    main()
