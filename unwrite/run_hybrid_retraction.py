"""Retraction in a hybrid model: Qwen3.5-4B-Base, 24 Gated DeltaNet layers and 8 full-attention layers.

Worlds, one batch row each (see `hybrid_state` for how attention slots are shared):
- factual: the record was read; replay: never read (the reference; record slots masked, positions skipped).
- exact_rank{r}: the counterfactual difference on the Gated DeltaNet states, truncated to rank r every
  `interval` tokens, with this world's own keys and values for every later token (per-record storage that
  grows with the suffix). Without truncation it equals replay.
- approx_rank{r} / approx_dense: the same difference, but the attention layers reuse the factual keys and values
  with the record's slots masked, so per-record storage stays fixed. Positions follow the factual run.
- Ramesh's conditions, applied at deletion time to the factual row: attention masking, propagation, and both together.

Sources: `tofu` uses the formal manifest and every probe of `run_formal_retraction`; `ramesh` uses Ramesh's frozen
32-record Qwen cohort (token ids from his manifest) and reports state residuals only, so his propagation residual
(0.522 short / 0.580 long, mean over layers 0, 16, 30) can be checked against this implementation;
`ramesh_kimi` runs the 80 contexts and probes of his Kimi cohort (Table IV) through `ramesh_kimi_cohort`.
Inference only; a rerun resumes from the saved rows.
"""
import argparse
import json
import logging
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

import evaluate_linear_attention_tofu as tofu
import hybrid_state as hs
from evaluate_linear_attention_step0 import leaves, rebuild
from run_formal_retraction import sha256

logger = logging.getLogger(__name__)

FACTUAL, REPLAY = 0, 1
BASELINES = ["attention_masking", "propagation", "masking_and_propagation"]
RAMESH_LAYERS = [0, 16, 30]  # Ramesh's probe layers for Qwen3.5 (architecture contract of his manifest)
World = Tuple[str, Optional[int]]


def edited_worlds(ranks: List[int]) -> List[World]:
    return [("exact", r) for r in ranks] + [("approx", r) for r in ranks] + [("approx", None)]


def label(world: World) -> str:
    return f"{world[0]}_rank{world[1]}" if world[1] is not None else f"{world[0]}_dense"


def relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))


def truncate(cache: hs.HybridState, rows: List[int], ranks: List[int], generator: torch.Generator) -> hs.HybridState:
    """Rows `rows` become factual plus their rank-truncated Gated DeltaNet difference; nothing else changes."""
    if not rows:
        return cache
    def fn(tensor: torch.Tensor) -> torch.Tensor:
        if not tofu.is_recurrent_state(tensor):
            return tensor
        index = torch.tensor(rows, device=tensor.device)
        new = tensor.clone()
        new[index] = tensor[FACTUAL:FACTUAL + 1] + tofu.truncate_rows(tensor[index] - tensor[FACTUAL:FACTUAL + 1], ranks,
                                                                      generator)
        return new
    return rebuild(cache, fn)


def add_saved_difference(state: hs.HybridState, saved_difference: List[torch.Tensor]) -> hs.HybridState:
    saved = iter(saved_difference)
    return rebuild(state, lambda tensor: tensor + next(saved) if tofu.is_recurrent_state(tensor) else tensor)


def rollout(runner: hs.HybridRunner, propagator: hs.HybridPropagator, episode: Dict[str, Any], edited: List[World],
            interval: int, seed: int, visit: Callable[..., None]) -> None:
    """Advance every world through the post tokens; `visit` is called at each snapshot position."""
    device = runner.model.device
    tensor = lambda ids, rows=1: torch.tensor([ids], device=device).repeat(rows, 1)
    before = runner.step(tensor(episode["prefix"]), None).past_key_values
    after = runner.step(tensor(episode["record"]), before).past_key_values
    record = slice(len(episode["prefix"]), len(episode["prefix"]) + len(episode["record"]))
    saved_difference = [b - a for a, b in zip(leaves(after), leaves(before)) if tofu.is_recurrent_state(a)]
    propagated = [t.clone() for t in saved_difference]
    rows = [after, hs.splice(before, after, record, True)] + [hs.splice(before, after, record, kind == "exact")
                                                             for kind, _ in edited]
    approx = [2 + i for i, (kind, _) in enumerate(edited) if kind == "approx"]
    truncated = [2 + i for i, (_, rank) in enumerate(edited) if rank is not None]
    ranks = [edited[row - 2][1] for row in truncated]
    generator = torch.Generator().manual_seed(seed)
    cache = truncate(rebuild(rows[0], lambda *t: torch.cat(t), *rows[1:]), truncated, ranks, generator)
    for position, token in enumerate(episode["post"], start=1):
        with propagator.carry(propagated):
            out = runner.step(tensor([token], cache.rows), cache)
        stepped = out.past_key_values
        hs.borrow_last_slot(stepped, approx, FACTUAL)
        due = position % interval == 0
        cache = truncate(stepped, truncated, ranks, generator) if due else stepped
        if position in episode["snapshots"]:
            settled = cache if due else truncate(cache, truncated, ranks,
                                                 torch.Generator().manual_seed(seed * 100003 + position))
            visit(position=position, settled=settled, record=record, saved_difference=saved_difference, propagated=propagated,
                  logits=out.logits[:, -1])


def residuals(runner: hs.HybridRunner, settled: hs.HybridState, edited: List[World], record: slice,
              saved_differences: Dict[str, List[torch.Tensor]]) -> Dict[str, Any]:
    """Distance to replay, as a share of the factual-to-replay distance (Ramesh's state criterion).

    Keys match the main experiment, so `analyze_formal_retraction.py` reads `state_residual` unchanged.
    `aggregate` pools the 24 Gated DeltaNet layers; `ramesh_layers` is the mean of the per-layer ratios at his
    probe layers 0, 16 and 30, the number his Qwen cohort reports. Convolution caches and attention values are
    reported separately; worlds that keep the factual ones there have ratio 1 by construction and are omitted.
    """
    states, convs = settled.state["recurrent"], settled.state["conv"]
    worlds = {label(world): [state[2 + i] for state in states] for i, world in enumerate(edited)}
    for name, saved_difference in saved_differences.items():
        worlds[name] = [state[FACTUAL] + saved[0] for state, saved in zip(states, saved_difference)]
    truth = torch.stack([(s[REPLAY] - s[FACTUAL]).double().square().sum() for s in states])
    scale = torch.stack([s[REPLAY].double().square().sum() for s in states])
    defined = truth > 0
    probe = [runner.linear_ids.index(layer) for layer in RAMESH_LAYERS if layer in runner.linear_ids]
    report: Dict[str, Any] = {"state_residual": {}, "conv_residual": {}, "attention_value_residual": {}}
    for name, rows in worlds.items():
        error = torch.stack([(row - s[REPLAY]).double().square().sum() for row, s in zip(rows, states)])
        # Ramesh's two normalisations (his `receipt_analysis`): by the record's native effect, with his 1e-12
        # floor on the norm (the 0.522 / 0.580 he reports), and by the record-free state norm.
        effect = error.sqrt() / truth.sqrt().clamp_min(1e-12)
        report["state_residual"][name] = {"aggregate": float((error.sum() / truth.sum()).sqrt()),
                                          "median_over_layers": float((error[defined] / truth[defined]).sqrt().median()),
                                          "layers_with_difference": int(defined.sum()),
                                          "ramesh_layers": float(effect[probe].mean()),
                                          "ramesh_layers_state_scaled": float((error / scale).sqrt()[probe].mean())}
    conv_truth = sum(float((c[REPLAY] - c[FACTUAL]).double().square().sum()) for c in convs)
    suffix = slice(record.stop, settled.slots)
    values = [v[:, 0, :, suffix] for v in settled.state["values"]]
    value_truth = sum(float((v[REPLAY] - v[FACTUAL]).double().square().sum()) for v in values)
    for i, world in enumerate(edited):
        row = 2 + i
        report["conv_residual"][label(world)] = (sum(float((c[row] - c[REPLAY]).double().square().sum()) for c in convs)
                                        / max(conv_truth, 1e-300)) ** 0.5
        if world[0] == "exact":
            report["attention_value_residual"][label(world)] = (sum(float((v[row] - v[REPLAY]).double().square().sum())
                                                            for v in values) / max(value_truth, 1e-300)) ** 0.5
    report["attention_value_imprint"] = (value_truth / sum(float(v[REPLAY].double().square().sum())
                                                           for v in values)) ** 0.5
    spectra = torch.linalg.svdvals(torch.stack([s[REPLAY] - s[FACTUAL] for s in states]).double())
    energy = spectra.square().cumsum(-1) / spectra.square().sum(-1, keepdim=True).clamp_min(1e-300)
    rank99 = (energy < 0.99).sum(-1).add(1).flatten().double()
    report["difference_rank99"] = {"median": float(rank99.median()), "p90": float(rank99.quantile(0.9)),
                                   "head_dim": int(states[0].shape[-1])}
    return report


def fresh_check(runner: hs.HybridRunner, episode: Dict[str, Any], position: int, settled: hs.HybridState,
                logits: torch.Tensor) -> Dict[str, float]:
    """Factual and replay rows against single runs from scratch (one prefill each), at the last snapshot."""
    device = runner.model.device
    post = episode["post"][:position]
    report = {}
    for name, row, ids in (("factual", FACTUAL, episode["prefix"] + episode["record"] + post),
                           ("replay", REPLAY, episode["prefix"] + post)):
        fresh = runner.step(torch.tensor([ids], device=device), None)
        report[f"{name}_logits"] = relative(logits[row], fresh.logits[0, -1])
        report[f"{name}_recurrent"] = max(relative(a[row], b[0]) for a, b in
                                          zip(settled.state["recurrent"], fresh.past_key_values.state["recurrent"]))
    return report


def probe_state(settled: hs.HybridState, record: slice, propagated: List[torch.Tensor]) -> hs.HybridState:
    """All worlds plus Ramesh's three conditions built from the factual row, in the order of BASELINES."""
    factual = rebuild(settled, lambda tensor: tensor[FACTUAL:FACTUAL + 1].clone())
    masked = hs.mask_slots(factual, record)
    parts = [settled, masked, add_saved_difference(factual, propagated), add_saved_difference(masked, propagated)]
    return rebuild(parts[0], lambda *t: torch.cat(t), *parts[1:])


def tofu_episode(runner: hs.HybridRunner, propagator: hs.HybridPropagator, tools: Dict[str, Any],
                 episode: Dict[str, Any], edited: List[World], interval: int, seed: int) -> List[Dict[str, Any]]:
    import run_formal_retraction as formal
    results: List[Dict[str, Any]] = []
    last = max(episode["snapshots"])

    def visit(position, settled, record, saved_difference, propagated, logits):
        state = probe_state(settled, record, propagated)
        probes = formal.probe(runner, tools["tokenizer"], tools["metrics"], tools["scorer"], tools["classes"], state,
                              episode, state.rows, str(runner.model.device))
        results.append({"suffix_length": episode["snapshots"][position], "post_tokens": position,
                        "prefix_tokens": len(episode["prefix"]), "record_tokens": len(episode["record"]),
                        "holdout_indices": episode["holdout_indices"],
                        "worlds": ["factual", "replay"] + [label(w) for w in edited] + BASELINES,
                        **residuals(runner, settled, edited, record,
                                    {"subtraction": saved_difference, "propagation": propagated}),
                        "fresh_check": fresh_check(runner, episode, position, settled, logits) if position == last else None,
                        **probes})
    rollout(runner, propagator, episode, edited, interval, seed, visit)
    return results


def ramesh_record(runner: hs.HybridRunner, propagator: hs.HybridPropagator, item: Dict[str, Any], edited: List[World],
                  interval: int, seed: int) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    ids = item["token_ids"]
    for suffix in ("short", "long"):
        episode = {"prefix": ids["prefix"], "record": ids["victim"], "post": ids[suffix],
                   "snapshots": {len(ids[suffix]): len(ids[suffix])}}

        def visit(position, settled, record, saved_difference, propagated, logits, _episode=episode, _suffix=suffix):
            results.append({"suffix": _suffix, "post_tokens": position, "worlds": [label(w) for w in edited],
                            **residuals(runner, settled, edited, record,
                                        {"subtraction": saved_difference, "propagation": propagated}),
                            "fresh_check": fresh_check(runner, _episode, position, settled, logits)})
        rollout(runner, propagator, episode, edited, interval, seed, visit)
    return results


def load_model(path: str, dtype: torch.dtype, device: str, kernels: str) -> Tuple[Any, Any]:
    if kernels == "torch":
        hs.use_torch_kernels()
    import transformers
    architecture = json.loads((Path(path) / "config.json").read_text())["architectures"][0]
    model = getattr(transformers, architecture).from_pretrained(path, dtype=dtype, attn_implementation="sdpa",
                                                                local_files_only=True)
    model = model.to(device).eval()
    model.requires_grad_(False)
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
    except (OSError, ValueError):
        tokenizer = None
    return model, tokenizer


def save(path: Path, payload: Dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n")
    temporary.replace(path)


def tofu_units(args: argparse.Namespace, tokenizer: Any, lengths: List[int]) -> Tuple[Dict[str, Any], List[Any]]:
    """Formal-manifest episodes and the probe tools, as in `run_formal_retraction.main`."""
    import evaluate_linear_attention_baselines as base
    import run_formal_retraction as formal
    from rouge_score import rouge_scorer
    tofu.SAMPLES, tofu.MAX_NEW_TOKENS = 0, formal.MAX_NEW_TOKENS
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    formal.check_tofu_files(args.tofu, manifest)
    forget, retain = formal.read(args.tofu / manifest["forget_file"]), formal.read(args.tofu / manifest["retain_file"])
    holdout = formal.read(args.tofu / formal.HOLDOUT_FILE)
    metrics = tofu.load_open_unlearning(args.open_unlearning)
    tools = {"tokenizer": tokenizer, "metrics": metrics, "classes": base.load_attacks(args.open_unlearning),
             "scorer": rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True), "manifest": manifest}
    units = []
    for plan in [p for p in manifest["episodes"] if p["split"] == args.split][:args.limit]:
        episode = formal.build_episode(tokenizer, plan, forget, retain, holdout, lengths, manifest["seed"])
        episode["prefix"] = [token for token in episode["prefix"] if token is not None]  # Qwen has no BOS token
        touched = sorted(set(manifest["flawed_forget_items"]) & {plan["target"], *plan["non_members"]})
        units.append((plan["episode"], episode, {"episode": plan["episode"], "target": plan["target"],
                                                  "forget_non_member_indices": plan["non_members"],
                                                  "flawed_items_touched": touched}))
    return tools, units


def ramesh_units(args: argparse.Namespace, tokenizer: Any) -> Tuple[Dict[str, Any], List[Any]]:
    """One of Ramesh's frozen cohorts, in manifest order; each record gets its own truncation seed.

    Qwen cohort (`ramesh`): his token ids are used as given, and the tokenizer is checked against them.
    Kimi cohort (`ramesh_kimi`): text only; `ramesh_kimi_cohort.token_plan` tokenises it as he did.
    """
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    units = []
    for index, record in enumerate(manifest["records"][:args.limit]):
        fields = {"record_id": record["record_id"], "seed": manifest["seed"] * 1000 + index}
        if args.source == "ramesh" and tokenizer is not None:
            fields["tokenizer_matches"] = all(
                tokenizer.encode(record["text"][key], add_special_tokens=False) == record["token_ids"][key]
                for key in ("prefix", "victim", "short", "long"))
        units.append((record["record_id"], record, fields))
    return {}, units


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local snapshot directory")
    parser.add_argument("--source", choices=["tofu", "ramesh", "ramesh_kimi"], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=["calibration", "test"], default=None, help="TOFU source only")
    parser.add_argument("--tofu", type=Path, default=Path("data/tofu"))
    parser.add_argument("--open-unlearning", type=Path, default=Path("third_party/open-unlearning"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ranks", default="8:16:32:64")
    parser.add_argument("--interval", type=int, default=64, help="Selected on the three recurrent models")
    parser.add_argument("--suffix-lengths", default="128:1024")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--kernels", choices=["torch", "fla"], default="torch",
                        help="torch: transformers' PyTorch recurrence and convolution, as in Ramesh's Qwen runs")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    assert args.source != "tofu" or args.split, "--split is required for the TOFU source"
    numbers = lambda text: [int(x) for x in text.replace(":", ",").split(",")]
    ranks, lengths = numbers(args.ranks), numbers(args.suffix_lengths)
    edited = edited_worlds(ranks)
    model, tokenizer = load_model(args.model, torch.float32, args.device, args.kernels)
    runner = hs.HybridRunner(model)
    propagator = hs.HybridPropagator(model, runner.linear_ids, row=FACTUAL)
    tools, units = tofu_units(args, tokenizer, lengths) if args.source == "tofu" else ramesh_units(args, tokenizer)
    import transformers
    config = {"model": args.model, "source": args.source, "manifest_sha256": sha256(args.manifest), "split": args.split,
              "units": [key for key, _, _ in units], "ranks": ranks, "interval": args.interval,
              "suffix_lengths": lengths if args.source == "tofu" else None, "worlds": [label(w) for w in edited],
              "baselines": BASELINES, "kernels": args.kernels, "dtype": "float32",
              "linear_layers": runner.linear_ids, "attention_layers": runner.attention_ids}
    versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else args.device}
    args.output.mkdir(parents=True, exist_ok=True)
    results_path, meta_path = args.output / "results.json", args.output / "meta.json"
    rows: List[Dict[str, Any]] = []
    earlier_failures: List[str] = []
    runs = [versions]
    if results_path.exists():
        previous = json.loads(meta_path.read_text())
        assert previous["config"] == config, "Output directory holds results from a different configuration"
        saved = json.loads(results_path.read_text())
        rows, earlier_failures, runs = saved["rows"], saved["failures"], previous["runs"] + [versions]
    save(meta_path, {"config": config, "runs": runs})
    key_name = "episode" if args.source == "tofu" else "record_id"
    done = {row[key_name] for row in rows}
    failures: List[str] = []
    for key, unit, fields in units:
        if key in done:
            continue
        try:
            tick = time.perf_counter()
            if args.source == "tofu":
                seed = tools["manifest"]["seed"] * 1000 + key
                fresh = tofu_episode(runner, propagator, tools, unit, edited, args.interval, seed)
            elif args.source == "ramesh":
                fresh = ramesh_record(runner, propagator, unit, edited, args.interval, fields["seed"])
            else:
                import ramesh_kimi_cohort as kimi
                fresh = kimi.run_record(runner, propagator, tokenizer, kimi.stop_ids(model, tokenizer), unit, edited,
                                        args.interval, fields["seed"])
            rows += [{**fields, **row} for row in fresh]
            logger.info("%s %s done in %.0f s", key_name, key, time.perf_counter() - tick)
        except Exception:
            failures.append(traceback.format_exc())
            logger.error("%s %s failed:\n%s", key_name, key, failures[-1])
        save(results_path, {"rows": rows, "failures": earlier_failures + failures})
        if len(failures) >= 2:
            break
    logger.info("Finished with %s rows and %s failures", len(rows), len(failures))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
