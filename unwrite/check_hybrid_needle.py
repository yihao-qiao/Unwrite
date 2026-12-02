"""Checks of `run_hybrid_needle` on small randomly initialised Qwen3.5 models (CPU, no download, PyTorch kernels).

1. Key re-rotation: a key rotated to position p and then by -shift equals the key rotated to p - shift.
2. Delete-and-shift against a run that never read the record, on a model whose first layer is full attention
   (its keys depend only on the token and its position): the later tokens' keys there must match that run's, and
   so must the next position id. Attention masking alone, which keeps the old positions, must not match.
3. With an empty prefix, delete-and-shift and attention masking give the same next-token logits (RoPE scores
   depend only on the distance, and the shift moves the query and the later keys together); with a prefix they
   differ.
4. `run_item` end to end: every per-world list has one entry per world, and the record-present, replay and
   instruction rows match single runs from scratch; the block rollout gives the same item results as the one-token
   rollout, and asking the final questions two rows at a time (`probe_rows`) gives the same results as all at once.
5. With `--tokenizer` and `--data` (the real Qwen3.5 tokenizer and KVEraser's eval splits): every item builds for
   both variants, the record decodes to the erase span, and the later sentence lies inside the post tokens.

Run: python unwrite/check_hybrid_needle.py [--tokenizer DIR --data data/kveraser]   (exits non-zero on failure)
"""
import argparse
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_state as hs  # noqa: E402

logger = logging.getLogger(__name__)
PREFIX, RECORD, SUFFIX = 7, 5, 9


def tiny_model(layer_types: List[str]) -> torch.nn.Module:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    config = Qwen3_5TextConfig(
        vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=len(layer_types), num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=4, layer_types=layer_types,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 1, 0], "mrope_interleaved": True},
        mtp_num_hidden_layers=0)
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(config).eval()
    for layer in model.model.layers:  # decay rates near a trained model's (see check_hybrid_state.py)
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.A_log.data = torch.log(torch.empty_like(layer.linear_attn.A_log).uniform_(0.01, 0.1))
    return model


def relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def compare(name: str, value: float, limit: float, failures: List[str], above: bool = False) -> None:
    ok = value > limit if above else value <= limit
    logger.info("%-66s %.2e %s %.0e  %s", name, value, ">" if above else "<=", limit, "ok" if ok else "FAIL")
    if not ok:
        failures.append(name)


def ids(values: List[int]) -> torch.Tensor:
    return torch.tensor([values])


def check_shift(needle, failures: List[str]) -> None:
    runner = hs.HybridRunner(tiny_model(["full_attention", "linear_attention", "linear_attention", "full_attention"]))
    compare("1. rotate to p, then by -shift  vs  rotate to p - shift", needle.rotation_check(runner), 1e-5, failures)
    generator = torch.Generator().manual_seed(1)
    prefix, record, post = (torch.randint(0, 97, (n,), generator=generator).tolist() for n in (PREFIX, RECORD, SUFFIX))
    factual = runner.step(ids(prefix + record + post), None).past_key_values
    fresh = runner.step(ids(prefix + post), None).past_key_values
    span = slice(PREFIX, PREFIX + RECORD)
    shifted = needle.delete_and_shift(runner, factual, span)
    later = slice(PREFIX + RECORD, PREFIX + RECORD + SUFFIX)
    target = fresh.state["keys"][0][:, :, :, PREFIX:]
    compare("2. first-layer later keys after delete-and-shift  vs  no-record run",
            relative(shifted.state["keys"][0][:, :, :, later], target), 1e-5, failures)
    compare("2. next position id after delete-and-shift  vs  no-record run",
            float((shifted.state["position"] - fresh.state["position"]).abs().max()), 0, failures)
    compare("2. (teeth) same keys under attention masking alone",
            relative(hs.mask_slots(factual, span).state["keys"][0][:, :, :, later], target), 1e-3, failures, above=True)
    compare("2. factual state untouched by delete-and-shift",
            relative(factual.state["keys"][0], runner.step(ids(prefix + record + post), None).past_key_values
                     .state["keys"][0]), 0, failures)
    token = ids([5])
    for lead, name, limit, above in ((0, "3. no prefix: next logits, delete-and-shift  vs  masking", 1e-5, False),
                                     (PREFIX, "3. (teeth) with a prefix the two differ", 1e-4, True)):
        state = runner.step(ids(prefix[:lead] + record + post) if lead else ids(record + post), None).past_key_values
        span = slice(lead, lead + RECORD)
        a = runner.step(token, needle.delete_and_shift(runner, state, span)).logits[0, -1]
        b = runner.step(token, hs.mask_slots(state, span)).logits[0, -1]
        compare(name, relative(a, b), limit, failures, above=above)


def check_item(needle, failures: List[str]) -> None:
    import run_hybrid_retraction as hr
    import hybrid_chunked as hc
    model = tiny_model((["linear_attention"] * 3 + ["full_attention"]) * 2)
    runner = hs.HybridRunner(model)
    propagator = hs.HybridPropagator(model, runner.linear_ids, row=hr.FACTUAL)
    advance = lambda *a: hr.rollout(runner, propagator, *a)  # noqa: E731
    tokenizer = SimpleNamespace(decode=lambda row, skip_special_tokens=False: " ".join(str(t) for t in row))
    generator = torch.Generator().manual_seed(2)
    draw = lambda n: torch.randint(10, 97, (n,), generator=generator).tolist()  # noqa: E731
    sample = {"prefix": draw(PREFIX), "record": draw(RECORD), "post": draw(70), "query": draw(4), "forget": draw(9),
              "kept_ids": draw(3), "deleted_ids": draw(3), "kept": "11", "deleted": "12", "answers": ["11"],
              "later_span": [10, 20]}
    edited = [("approx", 4), ("approx", 8), ("exact", 4), ("exact", 8)]
    row = needle.run_item(runner, advance, tokenizer, sample, edited, 32, 7, "instruct")
    block_model = tiny_model((["linear_attention"] * 3 + ["full_attention"]) * 2)
    block_runner = hs.HybridRunner(block_model)
    block_propagator = hc.BlockPropagator(block_model, block_runner.linear_ids, row=hr.FACTUAL)
    block = needle.run_item(block_runner, lambda *a: hc.rollout(block_runner, block_propagator, check_item.attention, *a),
                            tokenizer, sample, edited, 32, 7, "instruct")
    gap = max(abs(a - b) / abs(b) for key in ("loss_kept", "loss_deleted") for a, b in zip(block[key], row[key]))
    compare("4. block rollout  vs  one-token rollout: number losses, every world", gap, 1e-5, failures)
    compare("4. block rollout  vs  one-token rollout: greedy answers that differ",
            float(sum(a != b for a, b in zip(block["greedy_text"], row["greedy_text"]))), 0, failures)
    grouped = needle.run_item(block_runner, lambda *a: hc.rollout(block_runner, block_propagator, check_item.attention, *a),
                              tokenizer, sample, edited, 32, 7, "instruct", probe_rows=2)
    gap = max(abs(a - b) / abs(b) for key in ("loss_kept", "loss_deleted") for a, b in zip(grouped[key], block[key]))
    compare("4. questions two rows at a time  vs  all rows at once: number losses", gap, 1e-5, failures)
    compare("4. questions two rows at a time  vs  all rows at once: greedy answers that differ",
            float(sum(a != b for a, b in zip(grouped["greedy_text"], block["greedy_text"]))), 0, failures)
    compare("4. questions two rows at a time: same number of entries per list",
            float(any(len(grouped[key]) != len(block[key]) for key in block if isinstance(block[key], list))), 0, failures)
    count = len(row["worlds"])
    sizes = {key: len(value) for key, value in row.items() if isinstance(value, list) and key not in
             ("worlds", "later_span")}
    compare(f"4. every per-world list has {count} entries", float(any(n != count for n in sizes.values())), 0, failures)
    fresh = lambda tokens, question: needle.number_losses(  # noqa: E731
        runner, runner.step(ids(tokens), None).past_key_values, question, sample["kept_ids"])[0]
    full = sample["prefix"] + sample["record"] + sample["post"]
    for index, name, tokens, question in ((0, "record present", full, "query"),
                                          (1, "replay", sample["prefix"] + sample["post"], "query"),
                                          (count - 1, "instruction", full, "forget")):
        expected = fresh(tokens, sample[question])
        compare(f"4. {name} row loss  vs  a run from scratch", abs(row["loss_kept"][index] - expected) / expected, 1e-4,
                failures)
    shift = row["worlds"].index("delete_and_shift")
    state = runner.step(ids(full), None).past_key_values
    expected = needle.number_losses(runner, needle.delete_and_shift(runner, state, slice(PREFIX, PREFIX + RECORD)),
                                    sample["query"], sample["kept_ids"])[0]
    compare("4. delete-and-shift row loss  vs  built from a run from scratch",
            abs(row["loss_kept"][shift] - expected) / expected, 1e-4, failures)


def check_data(needle, tokenizer_dir: Path, data: Path, failures: List[str]) -> None:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    for path in sorted(data.glob("eval_niah_ctx*.jsonl"), key=lambda p: int(p.stem.split("ctx")[1])):
        bad, lengths = [], {"base": [], "instruct": []}
        for line in path.read_text(encoding="utf-8").splitlines():
            raw = json.loads(line)
            for variant in ("base", "instruct"):
                try:
                    sample = needle.build(tokenizer, raw, variant)
                    assert tokenizer.decode(sample["record"]).strip() == raw["erase_span_text"], "record text"
                    start, stop = sample["later_span"]
                    assert 0 <= start < stop <= len(sample["post"]), "later span"
                    assert raw["erased_answers"][0] in tokenizer.decode(sample["post"][start:stop]), "later sentence"
                    lengths[variant].append(len(sample["prefix"]) + len(sample["record"]) + len(sample["post"]))
                except AssertionError as error:
                    bad.append(f"{raw['id']}/{variant}: {error}")
        logger.info("%s: %d items, tokens base %d-%d, instruct %d-%d", path.name, len(lengths["base"]),
                    min(lengths["base"], default=0), max(lengths["base"], default=0),
                    min(lengths["instruct"], default=0), max(lengths["instruct"], default=0))
        compare(f"5. {path.name}: items that fail to build", float(len(bad)), 0, failures)
        for message in bad[:5]:
            logger.info("   %s", message)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    hs.use_torch_kernels()
    import hybrid_chunked as hc
    import run_hybrid_needle as needle
    check_item.attention = hc.BorrowedAttention()
    failures: List[str] = []
    with torch.no_grad():
        check_shift(needle, failures)
        check_item(needle, failures)
    if args.tokenizer and args.data:
        check_data(needle, args.tokenizer, args.data, failures)
    logger.info("%s", "all checks passed" if not failures else f"FAILED: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
