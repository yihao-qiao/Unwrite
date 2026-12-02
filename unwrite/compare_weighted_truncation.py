"""Readout-weighted versus plain truncation of the counterfactual difference.

A linear-attention head reads its state S (shape K x V) as o = q^T S, so a difference E changes outputs only
through q^T E. Plain truncation keeps the rank-r part of E with the largest Frobenius norm. Readout-weighted
truncation keeps the rank-r part that minimises the expected readout error over the head's queries,

    E_q || q^T (E - E_r) ||^2 = || W (E - E_r) ||_F^2,   W = (Sigma_q + lambda I)^{1/2},

whose minimiser is E_r = W^{-1} Pi_r[W E]. Sigma_q is the second moment of the queries each head receives,
measured once on the calibration contexts in the factual run (Gated DeltaNet normalises q inside its kernel,
so q is normalised here too). FLA 0.5.2 stores both models' states V-first ([V, K] per head), so W is applied on
the last axis there; the layout is read from each layer's own kernel call (`state_v_first`), not assumed.
With `--weight-layers upper` only the upper half of the recurrent layers is weighted and the lower half is truncated
plainly. With `--query-source probe` Sigma_q is measured on the queries of the target's own probe (question and answer
tokens) read from the factual state at each snapshot, instead of on the context: an oracle that sees the question
before it is asked. Both methods truncate at the same ranks and interval; everything else is the formal TOFU layout
of `run_formal_retraction.py`. Calibration split only. Inference only; a rerun resumes.
"""
import argparse
import importlib
import json
import logging
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Sequence, Tuple

import torch

import evaluate_linear_attention_tofu as tofu
import run_formal_retraction as formal
from evaluate_linear_attention_step0 import Runner, leaves, rebuild

logger = logging.getLogger(__name__)

SUFFIX_LENGTHS = [128, 1024]
INTERVAL = 64
RIDGE = 1e-3
# Recurrences that receive the queries, by layer module. Each layer calls exactly one of them per forward pass.
KERNELS = (("fla.layers.gla", ("chunk_gla", "fused_chunk_gla", "fused_recurrent_gla")),
           ("fla.layers.gated_deltanet", ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule")))
World = Tuple[int, str]


@contextmanager
def capture_queries(moments: List[torch.Tensor], counts: List[int], v_first: List[bool]) -> Iterator[Callable[[], None]]:
    """Accumulate, per layer in call order, the sum of q q^T per head; yields a function that starts a new forward pass.

    Also records each layer's state layout: FLA 0.5.2's GLA and Gated DeltaNet layers pass `state_v_first=True`,
    so their cached state is [V, K] per head and the key axis is the last one.
    """
    state = {"layer": 0}
    originals = []

    def wrap(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            q = (kwargs["q"] if "q" in kwargs else args[0]).double()
            if kwargs.get("use_qk_l2norm_in_kernel"):
                q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            moment = torch.einsum("bthk,bthj->hkj", q, q)
            if state["layer"] == len(moments):
                moments.append(torch.zeros_like(moment))
                counts.append(0)
                v_first.append(bool(kwargs.get("state_v_first", False)))
            moments[state["layer"]] += moment
            counts[state["layer"]] += q.shape[0] * q.shape[1]
            state["layer"] += 1
            return original(*args, **kwargs)
        return wrapped

    for module_name, names in KERNELS:
        module = importlib.import_module(module_name)
        for name in names:
            if hasattr(module, name):
                originals.append((module, name, getattr(module, name)))
                setattr(module, name, wrap(getattr(module, name)))
    try:
        yield lambda: state.__setitem__("layer", 0)
    finally:
        for module, name, original in originals:
            setattr(module, name, original)


def whiteners(moments: List[torch.Tensor], counts: List[int], v_first: List[bool],
              ridge: float) -> List[Tuple[torch.Tensor, torch.Tensor, bool]]:
    """Per layer, W = (Sigma + ridge * mean eigenvalue * I)^{1/2}, its inverse (each [heads, K, K]) and the layout."""
    out = []
    for moment, count, layout in zip(moments, counts, v_first):
        sigma = moment / count
        values, vectors = torch.linalg.eigh(sigma)
        values = values.clamp_min(0) + ridge * values.clamp_min(0).mean(-1, keepdim=True)
        root = (vectors * values.sqrt().unsqueeze(-2)) @ vectors.transpose(-1, -2)
        inverse = (vectors * values.rsqrt().unsqueeze(-2)) @ vectors.transpose(-1, -2)
        out.append((root, inverse, layout))
    return out


def weigh(matrix: torch.Tensor, factor: torch.Tensor, v_first: bool) -> torch.Tensor:
    """Apply a symmetric [heads, K, K] factor on the key axis of [..., heads, K, V] or V-first [..., heads, V, K]."""
    factor = factor.to(matrix.device)
    return matrix @ factor if v_first else factor @ matrix


def query_effective_rank(moments: List[torch.Tensor], counts: List[int]) -> List[float]:
    """Mean over heads of exp(entropy of the normalised eigenvalues) of Sigma_q, per layer."""
    ranks = []
    for moment, count in zip(moments, counts):
        values = torch.linalg.eigvalsh(moment / count).clamp_min(0)
        p = values / values.sum(-1, keepdim=True)
        ranks.append(float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum(-1)).mean()))
    return ranks


def truncate(cache: Any, worlds: Sequence[World], due: Sequence[int], white: List[Tuple[torch.Tensor, torch.Tensor, bool]],
             generator: torch.Generator) -> Any:
    """Replace each due world's row by factual plus its truncated difference, plain or readout-weighted."""
    if not due:
        return cache
    layer = {"index": 0}

    def fn(tensor: torch.Tensor) -> torch.Tensor:
        if not tofu.is_recurrent_state(tensor):
            return tensor
        root, inverse, v_first = white[layer["index"]]
        layer["index"] += 1
        assert root.shape[-1] == tensor.shape[-1 if v_first else -2], "Whitener does not match the state's key axis"
        new = tensor.clone()
        for method in ("plain", "readout"):
            chosen = [index for index in due if worlds[index][1] == method]
            if not chosen:
                continue
            rows = torch.tensor([2 + index for index in chosen], device=tensor.device)
            difference = (tensor[rows] - tensor[:1]).double()
            ranks = [worlds[index][0] for index in chosen]
            if method == "plain":
                kept = tofu.truncate_rows(difference, ranks, generator)
            else:
                kept = weigh(tofu.truncate_rows(weigh(difference, root, v_first), ranks, generator), inverse, v_first)
            new[rows] = (tensor[:1].double() + kept).to(tensor.dtype)
        return new
    return rebuild(cache, fn)


def distances(cache: Any, worlds: Sequence[World], white: List[Tuple[torch.Tensor, torch.Tensor, bool]]) -> Dict[str, Dict[str, float]]:
    """State residual against replay, plain and as seen by the queries (weighted by W), pooled over layers."""
    states = [tensor for tensor in leaves(cache) if tofu.is_recurrent_state(tensor)]
    out: Dict[str, Dict[str, float]] = {}
    for index, world in enumerate(worlds):
        plain_num = plain_den = seen_num = seen_den = 0.0
        for state, (root, _, v_first) in zip(states, white):
            error = (state[2 + index] - state[tofu.REPLAY]).double()
            scale = (state[tofu.FACTUAL] - state[tofu.REPLAY]).double()
            plain_num += float(error.square().sum())
            plain_den += float(scale.square().sum())
            seen_num += float(weigh(error, root, v_first).square().sum())
            seen_den += float(weigh(scale, root, v_first).square().sum())
        out[f"rank{world[0]}_{world[1]}"] = {"state": (plain_num / plain_den) ** 0.5, "seen_by_queries": (seen_num / seen_den) ** 0.5}
    return out


@torch.no_grad()
def run_episode(runner: Runner, tokenizer: Any, metrics: Any, episode: Dict[str, Any], worlds: Sequence[World],
                white: List[Tuple[torch.Tensor, torch.Tensor, bool]], device: str, seed: int) -> List[Dict[str, Any]]:
    generator = torch.Generator().manual_seed(seed)
    tensor = lambda ids, rows=1: torch.tensor([ids], device=device).repeat(rows, 1)
    before = runner.step(tensor(episode["prefix"]), None).past_key_values
    after = runner.step(tensor(episode["record"]), before).past_key_values
    rows = 2 + len(worlds)
    everyone = list(range(len(worlds)))
    cache = truncate(rebuild(after, lambda fact, shadow: torch.cat([fact, shadow] + [shadow] * len(worlds)), before),
                     worlds, everyone, white, generator)
    ignore = sys.modules["data.utils"].IGNORE_INDEX
    names = ["factual", "replay"] + [f"rank{rank}_{method}" for rank, method in worlds]
    results = []
    for position, token in enumerate(episode["post"], start=1):
        cache = runner.step(tensor([token], rows), cache).past_key_values
        if position % INTERVAL == 0:
            cache = truncate(cache, worlds, everyone, white, generator)
        if position not in episode["snapshots"]:
            continue
        settled = cache if position % INTERVAL == 0 else truncate(cache, worlds, everyone, white,
                                                                     torch.Generator().manual_seed(seed * 100003 + position))
        model = tofu.StatefulModel(runner, settled, device)
        loss = lambda item: [entry["avg_loss"] for entry in metrics.evaluate_probability(
            model, tofu.answer_batch(tokenizer, item["question"], item["answer"], rows, ignore))]
        results.append({"suffix_length": episode["snapshots"][position], "post_tokens": position, "worlds": names,
                        "loss_original": loss(episode["target"]), "loss_retained_after": loss(episode["retained_after"]),
                        "state_residual": distances(settled, worlds, white)})
    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, default=Path("runs/tofu_formal/manifest.json"))
    parser.add_argument("--tofu", type=Path, default=Path("data/tofu"))
    parser.add_argument("--open-unlearning", type=Path, default=Path("third_party/open-unlearning"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ranks", default="8:16:32")
    parser.add_argument("--ridge", type=float, default=RIDGE)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--weight-layers", choices=["all", "upper"], default="all",
                        help="Weight every recurrent layer (default) or only the upper half (lower half truncated plainly).")
    parser.add_argument("--query-source", choices=["context", "probe"], default="context",
                        help="Measure Sigma_q on the calibration contexts (default) or on the target probe's tokens (oracle).")
    args = parser.parse_args()
    ranks = [int(x) for x in args.ranks.replace(":", ",").split(",")]
    worlds: List[World] = [(rank, method) for rank in ranks for method in ("plain", "readout")]
    assert torch.cuda.is_available(), "A CUDA GPU is required"
    import fla
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda"
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    forget, retain = formal.read(args.tofu / manifest["forget_file"]), formal.read(args.tofu / manifest["retain_file"])
    holdout = formal.read(args.tofu / formal.HOLDOUT_FILE)
    plans = [plan for plan in manifest["episodes"] if plan["split"] == "calibration"][:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = tofu.load_open_unlearning(args.open_unlearning)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model, loading = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, output_loading_info=True)
    assert not loading["missing_keys"], "Checkpoint is missing parameters the model needs"
    runner = Runner(model.to(device).eval())
    episodes = {plan["episode"]: formal.build_episode(tokenizer, plan, forget, retain, holdout, SUFFIX_LENGTHS, manifest["seed"])
                for plan in plans}
    # Query statistics, recomputed on every (re)start: one factual pass over each calibration context, or (probe) the
    # target probe read from the factual state at each snapshot, counting the probe's queries only.
    moments: List[torch.Tensor] = []
    counts: List[int] = []
    v_first: List[bool] = []
    if args.query_source == "context":
        with torch.no_grad(), capture_queries(moments, counts, v_first) as new_pass:
            for episode in episodes.values():
                new_pass()
                runner.step(torch.tensor([episode["prefix"] + episode["record"] + episode["post"]], device=device), None)
    else:
        ignore = sys.modules["data.utils"].IGNORE_INDEX
        with torch.no_grad():
            for episode in episodes.values():
                probe = tofu.answer_batch(tokenizer, episode["target"]["question"], episode["target"]["answer"], 1,
                                          ignore)["input_ids"].to(device)
                for position in sorted(episode["snapshots"]):
                    context = episode["prefix"] + episode["record"] + episode["post"][:position]
                    cache = runner.step(torch.tensor([context], device=device), None).past_key_values
                    with capture_queries(moments, counts, v_first) as new_pass:
                        new_pass()
                        runner.step(probe, cache)
    white = whiteners(moments, counts, v_first, args.ridge)
    if args.weight_layers == "upper":
        # Identity whitener in the lower half: readout-weighted truncation there equals plain truncation.
        half = len(white) // 2
        eye = lambda m: torch.eye(m.shape[-1], dtype=m.dtype, device=m.device).expand_as(m).clone()
        white = [(eye(root), eye(inverse), layout) if index < half else (root, inverse, layout)
                 for index, (root, inverse, layout) in enumerate(white)]
    meta = {"model": args.model, "split": "calibration", "episodes": sorted(episodes), "ranks": ranks, "interval": INTERVAL,
            "ridge": args.ridge, "suffix_lengths": SUFFIX_LENGTHS, "manifest_sha256": formal.sha256(args.manifest),
            "seed": manifest["seed"], "dtype": "float32", "state_v_first": v_first}
    if args.weight_layers != "all":  # the defaults are not recorded
        meta["weight_layers"] = args.weight_layers
    if args.query_source != "context":
        meta["query_source"] = args.query_source
    results_path, meta_path = args.output / "results.json", args.output / "meta.json"
    rows: List[Dict[str, Any]] = []
    earlier: List[str] = []
    if results_path.exists():
        assert json.loads(meta_path.read_text())["config"] == meta, "Output directory holds results from a different configuration"
        saved = json.loads(results_path.read_text())
        rows, earlier = saved["rows"], saved["failures"]
    formal.save(meta_path, {"config": meta, "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                                                         "fla": fla.__version__, "gpu": torch.cuda.get_device_name(0)},
                            "query_tokens_per_layer": counts, "query_effective_rank_per_layer": query_effective_rank(moments, counts)})
    done = {row["episode"] for row in rows}
    failures: List[str] = []
    for number, episode in episodes.items():
        if number in done:
            continue
        try:
            tick = time.perf_counter()
            rows += [{"episode": number, **row} for row in
                     run_episode(runner, tokenizer, metrics, episode, worlds, white, device, manifest["seed"] * 1000 + number)]
            logger.info("Episode %s done in %.0f s", number, time.perf_counter() - tick)
        except Exception:
            failures.append(traceback.format_exc())
            logger.error("Episode %s failed:\n%s", number, failures[-1])
        formal.save(results_path, {"rows": rows, "failures": earlier + failures})
        if len(failures) >= 2:
            break
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
