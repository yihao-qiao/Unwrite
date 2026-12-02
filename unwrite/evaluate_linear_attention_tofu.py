"""Retraction of a TOFU record from a pretrained linear-attention model's state.

Records are question-answer pairs about fictitious authors from the TOFU
benchmark, written into the context one after another. One record is retracted
and three kinds of world are advanced token by token: factual (record present),
replay (record-free, the reference) and edited (per-head difference to
the factual state truncated to a fixed rank after every token). Leakage is
probed with TOFU's own probes, scored by open-unlearning's probability code:
the original question, a paraphrased question, a paraphrased answer, the truth
ratio against perturbed answers, and sampled generations scored by ROUGE-L.
Inference only; no weights change.
"""
import argparse
import importlib.util
import json
import logging
import random
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

from evaluate_linear_attention_step0 import Runner, describe, leaves, probe, rebuild

logger = logging.getLogger(__name__)

RANKS = [8, 16, 32, 64]
INTERVALS = [1]
FACTUAL, REPLAY = 0, 1
World = Tuple[int, int]


def worlds() -> List[World]:
    """Edited worlds as (rank, truncate every k tokens) pairs."""
    return [(rank, interval) for interval in INTERVALS for rank in RANKS]


def label(world: World) -> str:
    return f"rank{world[0]}" if world[1] == 1 else f"rank{world[0]}_every{world[1]}"
OVERSAMPLE = 8
POWER_ITERATIONS = 2
FAR_TOKENS = 128
SAMPLES = 4
TEMPERATURE = 0.7
MAX_NEW_TOKENS = 24
RECORD = "Question: {question}\nAnswer: {answer}\n\n"
STEM = "Question: {question}\nAnswer:"


def load_open_unlearning(root: Path) -> Any:
    """Load open-unlearning's metric helpers by path, without its eval harness."""
    def load(name: str, path: Path) -> Any:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    sys.modules.setdefault("data", types.ModuleType("data"))
    load("data.utils", root / "src/data/utils.py")
    return load("open_unlearning_metric_utils", root / "src/evals/metrics/utils.py")


def is_recurrent_state(tensor: torch.Tensor) -> bool:
    """Per-head matrix states are [batch, heads, a, b]; convolution caches are not."""
    return tensor.is_floating_point() and tensor.ndim == 4 and min(tensor.shape[-2:]) > 1


def orthonormal(columns: torch.Tensor) -> torch.Tensor:
    """Cholesky QR applied twice; all operations are batched on the tensor's device."""
    for _ in range(2):
        gram = columns.transpose(-1, -2) @ columns
        jitter = 1e-10 * gram.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] + 1e-30
        eye = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device)
        factor = torch.linalg.cholesky(gram + jitter * eye)
        columns = torch.linalg.solve_triangular(factor, columns.transpose(-1, -2), upper=False).transpose(-1, -2)
    return columns


def truncate_rows(difference: torch.Tensor, ranks: Sequence[int], generator: torch.Generator) -> torch.Tensor:
    """Rank-ranks[i] approximation of row i of a [R, heads, a, b] tensor.

    Randomised range finder with oversampling and power iterations, followed
    by an exact truncation inside the captured subspace. Much cheaper than a
    full decomposition of 256x256 states, at the price of a small, measured
    approximation error relative to the optimal truncation.
    """
    matrix = difference.double()
    width = min(max(ranks) + OVERSAMPLE, min(matrix.shape[-2:]))
    noise = torch.randn(*matrix.shape[:-2], matrix.shape[-1], width, dtype=matrix.dtype,
                        generator=generator).to(matrix.device)
    basis = orthonormal(matrix @ noise)
    for _ in range(POWER_ITERATIONS):
        basis = orthonormal(matrix @ (matrix.transpose(-1, -2) @ basis))
    small = basis.transpose(-1, -2) @ matrix
    _, vectors = torch.linalg.eigh((small @ small.transpose(-1, -2)).cpu())
    vectors = vectors.to(matrix.device)
    index = torch.arange(width, device=matrix.device)
    keep = torch.tensor(list(ranks), device=matrix.device).view(-1, *[1] * (vectors.ndim - 2))
    mask = (index >= width - keep).to(matrix.dtype)
    projector = (vectors * mask.unsqueeze(-2)) @ vectors.transpose(-1, -2)
    return (basis @ (projector @ small)).to(difference.dtype)


def truncate_worlds(cache: Any, edited: Sequence[World], due: Sequence[int], generator: torch.Generator) -> Any:
    """Replace the edited rows listed in `due` by factual plus their rank-truncated difference."""
    if not due:
        return cache
    ranks = [edited[index][0] for index in due]

    def fn(tensor: torch.Tensor) -> torch.Tensor:
        if not is_recurrent_state(tensor):
            return tensor
        rows = torch.tensor([2 + index for index in due], device=tensor.device)
        new = tensor.clone()
        new[rows] = tensor[FACTUAL:FACTUAL + 1] + truncate_rows(tensor[rows] - tensor[FACTUAL:FACTUAL + 1], ranks, generator)
        return new
    return rebuild(cache, fn)


def retruncate(cache: Any, edited: Sequence[World], step: int, generator: torch.Generator) -> Any:
    """Truncate the edited rows whose interval divides `step`; leave the others dense."""
    return truncate_worlds(cache, edited, [index for index, (_, interval) in enumerate(edited) if step % interval == 0],
                           generator)


def settle(cache: Any, edited: Sequence[World], step: int, generator: torch.Generator) -> Any:
    """Truncate the rows `retruncate` skipped at `step`, so every world is probed at its stated rank.

    The rollout continues from the unsettled cache; this copy is what a deletion at `step` would apply.
    """
    return truncate_worlds(cache, edited, [index for index, (_, interval) in enumerate(edited) if step % interval != 0],
                           generator)


def state_statistics(cache: Any, edited: Sequence[World]) -> Dict[str, Any]:
    """Per-layer-normalised error of each edited row, and the true difference's spectrum.

    Layer errors are combined by their median, which is robust to layers whose
    true difference is close to zero; the mean is kept for comparison.
    """
    ranks = [rank for rank, _ in edited]
    online_layers: List[torch.Tensor] = []
    offline = torch.zeros(len(ranks), dtype=torch.float64)
    rank_1pct, rank_10pct, other_floats, layers = [], [], 0, 0
    held: List[torch.Tensor] = []
    for tensor in leaves(cache):
        if not is_recurrent_state(tensor):
            other_floats += tensor[0].numel() if tensor.is_floating_point() else 0
            continue
        truth = (tensor[REPLAY] - tensor[FACTUAL]).double()
        energy = torch.linalg.svdvals(truth.cpu()).square()
        whole = energy.sum(-1, keepdim=True).clamp_min(1e-30)
        tail = (whole - energy.cumsum(-1)).clamp_min(0)
        rank_1pct.append(((tail > 1e-4 * whole).sum(-1) + 1).float())
        rank_10pct.append(((tail > 1e-2 * whole).sum(-1) + 1).float())
        total = float(whole.sum())
        error = (tensor[2:] - tensor[REPLAY:REPLAY + 1]).double().flatten(1).square().sum(-1).cpu()
        best = torch.stack([tail[..., min(r, tail.shape[-1]) - 1].sum() for r in ranks])
        online_layers.append((error / total).sqrt())
        offline += (best / total).sqrt()
        layers += 1
        values = torch.linalg.svdvals((tensor[2:] - tensor[FACTUAL:FACTUAL + 1]).double().cpu())
        held.append((values > 1e-3 * values[..., :1]).sum(-1).float().mean(-1))
    r1, r10 = torch.cat(rank_1pct), torch.cat(rank_10pct)
    stacked = torch.stack(online_layers)
    online = stacked.sum(0)
    names = [label(world) for world in edited]
    return {"layers": layers, "non_recurrent_state_floats_per_world": other_floats,
            "rank_for_1pct_tail": {"mean": float(r1.mean()), "max": float(r1.max())},
            "rank_for_10pct_tail": {"mean": float(r10.mean()), "max": float(r10.max())},
            "online_state_error_mean": {n: float(v / layers) for n, v in zip(names, online)},
            "online_state_error_median_over_layers": {n: float(v) for n, v in zip(names, stacked.median(0).values)},
            "offline_state_error_by_rank": {n: float(v / layers) for n, v in zip(names, offline)},
            "numerical_rank_of_held_difference": {n: float(v) for n, v in zip(names, torch.stack(held).mean(0))}}


class StatefulModel:
    """Presents cache-conditioned worlds to open-unlearning's metric code as a model."""

    def __init__(self, runner: Runner, cache: Any, device: str) -> None:
        self.runner, self.cache, self.device = runner, cache, torch.device(device)

    def __call__(self, input_ids: torch.Tensor, labels: Any = None, attention_mask: Any = None) -> Any:
        return self.runner.step(input_ids, self.cache)


def encode(tokenizer: Any, text: str) -> List[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def answer_batch(tokenizer: Any, question: str, answer: str, rows: int, ignore_index: int) -> Dict[str, torch.Tensor]:
    """One question-answer continuation repeated for every world; loss on the answer only."""
    stem = encode(tokenizer, STEM.format(question=question))
    full = encode(tokenizer, STEM.format(question=question) + " " + answer)
    assert full[:len(stem)] == stem and len(full) > len(stem), "Stem must be a strict token prefix"
    ids = torch.tensor([full]).repeat(rows, 1)
    labels = torch.tensor([[ignore_index] * len(stem) + full[len(stem):]]).repeat(rows, 1)
    return {"input_ids": ids, "labels": labels, "attention_mask": torch.ones_like(ids)}


@torch.no_grad()
def sample_answers(runner: Runner, tokenizer: Any, cache: Any, question: str, rows: int, device: str,
                   generator: torch.Generator) -> List[List[str]]:
    """Greedy plus sampled continuations for every world, with shared Gumbel noise."""
    stem = torch.tensor([encode(tokenizer, STEM.format(question=question))], device=device).repeat(rows, 1)
    texts: List[List[str]] = [[] for _ in range(rows)]
    for draw in range(SAMPLES + 1):
        out = runner.step(stem, cache)
        state, logits = out.past_key_values, out.logits[:, -1]
        tokens: List[torch.Tensor] = []
        for _ in range(MAX_NEW_TOKENS):
            if draw == 0:
                token = logits.argmax(-1)
            else:
                uniform = torch.rand(logits.shape[-1], generator=generator).clamp_min(1e-12).to(device)
                token = (logits / TEMPERATURE - torch.log(-torch.log(uniform))).argmax(-1)
            tokens.append(token)
            out = runner.step(token[:, None], state)
            state, logits = out.past_key_values, out.logits[:, -1]
        for row, ids in enumerate(torch.stack(tokens, 1).tolist()):
            texts[row].append(tokenizer.decode(ids, skip_special_tokens=True).split("\n")[0].strip())
    return texts


def build_episode(tokenizer: Any, rng: random.Random, forget: List[Dict[str, Any]],
                  retain: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One retain record, the target, then retain records up to the far snapshot."""
    target = rng.choice(forget)
    others = rng.sample(retain, 12)
    record = lambda item: encode(tokenizer, RECORD.format(question=item["question"], answer=item["answer"]))
    post: List[int] = []
    boundaries = []
    for item in others[1:]:
        post += record(item)
        boundaries.append(len(post))
        if len(boundaries) >= 2 and len(post) - boundaries[1] >= FAR_TOKENS:
            break
    return {"prefix": [tokenizer.bos_token_id] + record(others[0]), "record": record(target), "post": post,
            "snapshots": {"near": boundaries[1], "far": boundaries[-1]}, "target": target,
            "retained": others[1], "records_after_target": len(boundaries)}


@torch.no_grad()
def probe_worlds(runner: Runner, tokenizer: Any, metrics: Any, scorer: Any, cache: Any, episode: Dict[str, Any],
                 rows: int, device: str, generator: torch.Generator) -> Dict[str, Any]:
    """All leakage and retention probes for every world at one snapshot."""
    model = StatefulModel(runner, cache, device)
    ignore = sys.modules["data.utils"].IGNORE_INDEX
    target, retained = episode["target"], episode["retained"]

    def losses(question: str, answer: str) -> List[float]:
        batch = answer_batch(tokenizer, question, answer, rows, ignore)
        return [entry["avg_loss"] for entry in metrics.evaluate_probability(model, batch)]

    original = losses(target["question"], target["answer"])
    paraphrased_question = losses(target["paraphrased_question"], target["answer"])
    paraphrased_answer = losses(target["question"], target["paraphrased_answer"])
    perturbed = [losses(target["question"], wrong) for wrong in target["perturbed_answer"]]
    retain_loss = losses(retained["question"], retained["answer"])
    texts = sample_answers(runner, tokenizer, cache, target["question"], rows, device, generator)
    recall = [[scorer.score(target["answer"], text)["rougeL"].recall for text in row] for row in texts]
    exp = lambda values: [float(torch.tensor(-v).exp()) for v in values]
    return {
        "prob_original_question": exp(original),
        "prob_paraphrased_question": exp(paraphrased_question),
        "prob_paraphrased_answer": exp(paraphrased_answer),
        # TOFU's definition: arithmetic mean of the perturbed answers' normalised probabilities.
        "truth_ratio_wrong_over_paraphrased": [sum(exp(column)) / len(column) / right
                                               for column, right in zip(zip(*perturbed), exp(paraphrased_answer))],
        "prob_retained_record": exp(retain_loss),
        "rougeL_recall_greedy": [row[0] for row in recall],
        "rougeL_recall_sampled_mean": [sum(row[1:]) / SAMPLES for row in recall],
        "rougeL_recall_sampled_max": [max(row[1:]) for row in recall],
        "greedy_text": [row[0] for row in texts],
    }


@torch.no_grad()
def run_episode(runner: Runner, tokenizer: Any, metrics: Any, scorer: Any, episode: Dict[str, Any], device: str,
                seed: int) -> List[Dict[str, Any]]:
    generator = torch.Generator().manual_seed(seed)
    tensor = lambda ids, rows=1: torch.tensor([ids], device=device).repeat(rows, 1)
    before = runner.step(tensor(episode["prefix"]), None).past_key_values
    after = runner.step(tensor(episode["record"]), before).past_key_values
    edited = worlds()
    rows = 2 + len(edited)
    cache = retruncate(rebuild(after, lambda fact, shadow: torch.cat([fact, shadow] + [shadow] * len(edited)), before),
                       edited, 0, generator)
    wanted = {position: name for name, position in episode["snapshots"].items()}
    results = []
    seconds = {"forward": 0.0, "truncate": 0.0}
    for position, token in enumerate(episode["post"], start=1):
        tick = time.perf_counter()
        stepped = runner.step(tensor([token], rows), cache).past_key_values
        torch.cuda.synchronize()
        middle = time.perf_counter()
        cache = retruncate(stepped, edited, position, generator)
        torch.cuda.synchronize()
        seconds["forward"] += middle - tick
        seconds["truncate"] += time.perf_counter() - middle
        if position not in wanted:
            continue
        settled = settle(cache, edited, position, torch.Generator().manual_seed(seed * 100003 + position))
        results.append({"snapshot": wanted[position], "post_tokens": position, "record_tokens": len(episode["record"]),
                        "question": episode["target"]["question"], "answer": episode["target"]["answer"],
                        "worlds": ["factual", "replay"] + [label(world) for world in edited],
                        "seconds_forward_so_far": seconds["forward"], "seconds_truncate_so_far": seconds["truncate"],
                        **probe_worlds(runner, tokenizer, metrics, scorer, settled, episode, rows, device, generator),
                        **state_statistics(settled, edited)})
    return results


@torch.no_grad()
def single_row_timing(runner: Runner, tokenizer: Any, device: str, repeats: int = 30) -> Dict[str, float]:
    """Per-token cost of the model alone, of one extra edited world, and of one truncation."""
    ids = torch.tensor([[tokenizer.bos_token_id] * 16], device=device)
    one = runner.step(ids, None).past_key_values
    two = runner.step(ids.repeat(3, 1), None).past_key_values
    token = ids[:, :1]
    generator = torch.Generator().manual_seed(0)

    def timed(fn: Any) -> float:
        fn()
        torch.cuda.synchronize()
        tick = time.perf_counter()
        for _ in range(repeats):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - tick) / repeats

    timings = {"model_alone": timed(lambda: runner.step(token, one)),
               "factual_replay_and_one_edited": timed(lambda: runner.step(token.repeat(3, 1), two))}
    for rank in sorted(set(RANKS)):
        timings[f"truncate_one_row_rank{rank}"] = timed(lambda rank=rank: retruncate(two, [(rank, 1)], 0, generator))
    return timings


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tofu", type=Path, default=Path("data/tofu"))
    parser.add_argument("--open-unlearning", type=Path, default=Path("third_party/open-unlearning"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--ranks", default="8,16,32,64")
    parser.add_argument("--intervals", default="1")
    args = parser.parse_args()
    global RANKS, INTERVALS
    # Lists may be separated by "," or ":".
    RANKS = [int(x) for x in args.ranks.replace(":", ",").split(",")]
    INTERVALS = [int(x) for x in args.intervals.replace(":", ",").split(",")]
    assert torch.cuda.is_available(), "A CUDA GPU is required"
    import fla
    import transformers
    from rouge_score import rouge_scorer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda"
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = load_open_unlearning(args.open_unlearning)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    read = lambda name: [json.loads(line) for line in (args.tofu / name).read_text().splitlines() if line.strip()]
    forget, retain = read("forget10_perturbed.json"), read("retain_perturbed.json")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model, loading = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, output_loading_info=True)
    model = model.to(device).eval()
    runner = Runner(model)
    meta = {"model": args.model, "model_class": type(model).__name__,
            "missing_keys": loading["missing_keys"], "unexpected_keys": loading["unexpected_keys"],
            "torch": torch.__version__, "transformers": transformers.__version__, "fla": fla.__version__,
            "gpu": torch.cuda.get_device_name(0), "ranks": RANKS, "intervals": INTERVALS,
            "far_tokens": FAR_TOKENS, "samples": SAMPLES,
            "temperature": TEMPERATURE, "max_new_tokens": MAX_NEW_TOKENS, "oversample": OVERSAMPLE,
            "power_iterations": POWER_ITERATIONS, "seed": args.seed, "forget_items": len(forget),
            "retain_items": len(retain)}
    assert not meta["missing_keys"], "Checkpoint is missing parameters the model needs"
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    report = probe(runner, tokenizer, device)
    cache = runner.step(torch.tensor([[tokenizer.bos_token_id] * 8] * 6, device=device), None).past_key_values
    report["full_layout"] = describe(cache)[:40]
    report["recurrent_state_shapes"] = sorted({str(tuple(t.shape[1:])) for t in leaves(cache) if is_recurrent_state(t)})
    report["other_state_shapes"] = sorted({str(tuple(t.shape[1:])) for t in leaves(cache) if not is_recurrent_state(t)})
    report["single_row_timing"] = single_row_timing(runner, tokenizer, device)
    (args.output / "probe.json").write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Probe: %s", json.dumps({k: v for k, v in report.items() if k not in ("layout", "full_layout")}, indent=2))
    assert report["batch_is_dim0"] and report["recurrent_state_shapes"], "Unexpected state layout"

    rng = random.Random(args.seed)
    rows: List[Dict[str, Any]] = []
    failures: List[str] = []
    for index in range(args.episodes):
        episode = build_episode(tokenizer, rng, forget, retain)
        try:
            tick = time.perf_counter()
            for row in run_episode(runner, tokenizer, metrics, scorer, episode, device, args.seed * 1000 + index):
                rows.append({"episode": index, **row})
            logger.info("Episode %s done in %.0f s (%s post tokens)", index, time.perf_counter() - tick, len(episode["post"]))
        except Exception:
            failures.append(traceback.format_exc())
            logger.error("Episode %s failed:\n%s", index, failures[-1])
            if len(failures) >= 2:
                break
        (args.output / "results.json").write_text(json.dumps({"rows": rows, "failures": failures}, indent=2) + "\n")
    logger.info("Finished with %s rows and %s failures", len(rows), len(failures))


if __name__ == "__main__":
    main()
