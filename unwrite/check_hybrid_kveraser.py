"""Checks of `hybrid_kveraser` and `train_hybrid_kveraser` on small randomly initialised Qwen3.5 models (CPU).

1. The span mapping takes every token that overlaps the character span, as KVEraser's `_span_to_token_range`.
2. With a fresh LoRA (B = 0) the eraser is the frozen model: the steering entries equal the record-present entries
   of the span, the E1 cache equals the record-present cache and gives its answer loss; the E2 cache takes recurrent
   and convolution state from the run that skipped the span.
3. With a non-zero LoRA, the frozen reads (adapter off) equal a model without LoRA, and the steering entries move.
4. Under autograd (the path training takes, with the cache updates by assignment) the steering entries and the loss
   equal those computed without autograd, for spans of 1, 2, 3 and 5 tokens (single-token, rolled and full
   convolution updates).
5. The gradient reaches the LoRA only through the steering entries: with the steering entries detached every LoRA
   gradient is zero; with the adapter also left on in the answer pass (positive control) it is not.
6. The LoRA sits on 4 projections per attention layer and 3 per MLP, nowhere else.
7. Training: optimiser steps on one sample lower its loss; and `train` run straight through equals `train` stopped
   half-way and resumed from its checkpoint (adapter weights and losses), with gradient accumulation 2.
8. With `--tokenizer` and `--data-root`: the end token is `<|im_end|>`; every training and validation row encodes,
   its span decodes to text that contains the erased span, and its target ends with the end token.

Run: python unwrite/check_hybrid_kveraser.py [--tokenizer DIR --data-root DIR]   (exits non-zero on failure)
"""
import argparse
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_kveraser as hk  # noqa: E402
import hybrid_state as hs  # noqa: E402
from check_hybrid_needle import compare, relative, tiny_model  # noqa: E402

logger = logging.getLogger(__name__)
TYPES = ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"]


def sample(seed: int, start: int = 11, length: int = 5) -> Dict[str, Any]:
    generator = torch.Generator().manual_seed(seed)
    draw = lambda n: torch.randint(10, 97, (n,), generator=generator).tolist()  # noqa: E731
    return {"id": f"toy{seed}", "ids": draw(30), "start": start, "end": start + length, "query": draw(4), "target": draw(3)}


def model_with_lora(seed: int = 5):
    model = tiny_model(TYPES)
    torch.manual_seed(seed)
    peft_model = hk.attach(model, trainable=True)
    return hs.HybridRunner(model), peft_model


def randomise(peft_model, scale: float = 0.05) -> None:
    generator = torch.Generator().manual_seed(3)
    for name, parameter in peft_model.named_parameters():
        if "lora_B" in name:
            parameter.data = scale * torch.randn(parameter.shape, generator=generator)


class CharTokenizer:
    """One token per character, with offsets; enough to drive `hk.encode` and the training loop."""
    eos_token = "|"

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {"input_ids": [10 + ord(c) % 80 for c in text]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out


def toy_rows(count: int) -> List[Any]:
    generator = torch.Generator().manual_seed(11)
    letters = "abcdefghijklmnopqrstuvwxyz"
    word = lambda n: "".join(letters[i] for i in torch.randint(0, 26, (n,), generator=generator).tolist())  # noqa: E731
    rows = []
    for i in range(count):
        prompt = word(30)
        rows.append(("toy", {"id": f"r{i}", "cached_prompt": prompt, "query_suffix": word(4),
                             "erase_span": {"text": prompt[9:14], "cached_prompt_char_span": [9, 14]},
                             "targets": {"erased_train_text": word(2)}}))
    return rows


def check_span(failures: List[str]) -> None:
    offsets = [(0, 3), (3, 5), (5, 9), (9, 12), (12, 14)]
    compare("1. span (4, 10) over five tokens -> tokens 1..3", float(hk.token_span(offsets, 4, 10) != (1, 4)), 0, failures)
    compare("1. span (5, 9) exactly one token -> token 2", float(hk.token_span(offsets, 5, 9) != (2, 3)), 0, failures)


def check_cache(failures: List[str]) -> None:
    runner, peft_model = model_with_lora()
    plain_runner = hs.HybridRunner(tiny_model(TYPES))
    item = sample(1)
    states = hk.read(runner, peft_model, item, skipped=True)
    span = item["ids"][item["start"]:item["end"]]
    with torch.no_grad():
        steering = hk.steer(runner, peft_model, states["prefix"], span)
    gap = max(relative(sk, k[..., item["start"]:item["end"], :]) for (sk, _), k in zip(steering, states["full"].state["keys"]))
    compare("2. fresh LoRA: steering keys  vs  record-present keys of the span", gap, 1e-5, failures)
    e1 = hk.edited(states["full"], steering, item["start"])
    gap = max(relative(a, b) for a, b in zip(e1.state["keys"] + e1.state["values"],
                                             states["full"].state["keys"] + states["full"].state["values"]))
    compare("2. fresh LoRA: E1 cache  vs  record-present cache", gap, 1e-5, failures)
    with torch.no_grad():
        loss_e1 = hk.answer_loss(runner, peft_model, e1, item["query"], item["target"])
        loss_full = hk.answer_loss(runner, peft_model, states["full"], item["query"], item["target"])
    compare("2. fresh LoRA: E1 answer loss  vs  record-present answer loss", abs(float(loss_e1 - loss_full)), 1e-5, failures)
    e2 = hk.edited(states["full"], steering, item["start"], states["skipped"])
    same = all(a is b for a, b in zip(e2.state["recurrent"] + e2.state["conv"],
                                      states["skipped"].state["recurrent"] + states["skipped"].state["conv"]))
    compare("2. E2 takes recurrent and convolution state from the skipping run", float(not same), 0, failures)

    randomise(peft_model)
    after = hk.read(runner, peft_model, item, skipped=False)
    with torch.no_grad():
        reference = hs.HybridRunner.step(plain_runner, torch.tensor([item["ids"][:item["start"]]]), None).past_key_values
        reference = hs.HybridRunner.step(plain_runner, torch.tensor([item["ids"][item["start"]:]]), reference).past_key_values
    gap = max(relative(a, b) for a, b in zip(after["full"].state["keys"] + after["full"].state["recurrent"],
                                             reference.state["keys"] + reference.state["recurrent"]))
    compare("3. LoRA on, adapter off: frozen read  vs  model without LoRA", gap, 1e-5, failures)
    with torch.no_grad():
        moved = hk.steer(runner, peft_model, after["prefix"], span)
    gap = max(relative(m, s) for (m, _), (s, _) in zip(moved, steering))
    compare("3. (teeth) LoRA on: steering keys differ from the frozen ones", gap, 1e-3, failures, above=True)


def check_autograd(failures: List[str]) -> None:
    runner, peft_model = model_with_lora()
    randomise(peft_model)
    for length in (1, 2, 3, 5):
        item = sample(2, start=12, length=length)
        states = hk.read(runner, peft_model, item, skipped=True)
        span = item["ids"][item["start"]:item["end"]]
        with torch.no_grad():
            plain = hk.steer(runner, peft_model, states["prefix"], span)
            loss_plain = float(hk.sample_loss(runner, peft_model, item, "e2"))
        with torch.enable_grad():
            tracked = hk.steer(runner, peft_model, states["prefix"], span)
            loss_tracked = hk.sample_loss(runner, peft_model, item, "e2")
            loss_tracked.backward()
        gap = max(relative(a.detach(), b) for (a, _), (b, _) in zip(tracked, plain))
        compare(f"4. span of {length}: steering keys with autograd  vs  without", gap, 1e-6, failures)
        compare(f"4. span of {length}: E2 loss with autograd  vs  without", abs(float(loss_tracked.detach()) - loss_plain), 1e-5, failures)
        peft_model.zero_grad(set_to_none=True)


def lora_grad_norm(peft_model) -> float:
    return sum(float(p.grad.norm()) for n, p in peft_model.named_parameters() if ".lora_" in n and p.grad is not None)


def check_gradient_path(failures: List[str]) -> None:
    runner, peft_model = model_with_lora()
    randomise(peft_model)
    item = sample(1)
    original = hk.steer
    hk.steer = lambda *a, **k: [(s.detach(), v.detach()) for s, v in original(*a, **k)]
    try:
        loss = hk.sample_loss(runner, peft_model, item, "e1")
        if loss.requires_grad:  # without the steering entries the loss must not depend on the LoRA at all
            loss.backward()
        compare("5. steering entries detached: LoRA gradient norm", lora_grad_norm(peft_model), 0, failures)
        peft_model.zero_grad(set_to_none=True)
        leak = hk.adapter
        hk.adapter = lambda model, enabled: leak(model, True)  # positive control: LoRA on in the answer pass too
        try:
            hk.sample_loss(runner, peft_model, item, "e1").backward()
            compare("5. (teeth) adapter left on in the answer pass: LoRA gradient norm", lora_grad_norm(peft_model), 1e-8,
                    failures, above=True)
        finally:
            hk.adapter = leak
    finally:
        hk.steer = original
    peft_model.zero_grad(set_to_none=True)
    hk.sample_loss(runner, peft_model, item, "e1").backward()
    compare("5. (teeth) normal path: LoRA gradient norm", lora_grad_norm(peft_model), 1e-8, failures, above=True)
    base = [n for n, p in peft_model.named_parameters() if ".lora_" not in n and p.grad is not None]
    compare("5. base weights with a gradient", float(len(base)), 0, failures)
    modules = hk.lora_modules(peft_model)
    expected = 4 * len(runner.attention_ids) + 3 * len(TYPES)
    compare(f"6. LoRA modules: {len(modules)}, expected {expected} (q/k/v/o and MLP only)",
            float(len(modules) != expected or any("linear_attn" in m for m in modules)), 0, failures)


def check_training(failures: List[str]) -> None:
    import train_hybrid_kveraser as train
    runner, peft_model = model_with_lora()
    item = sample(1)
    optimizer = torch.optim.AdamW([p for n, p in peft_model.named_parameters() if ".lora_" in n], lr=1e-2)
    start = float(hk.sample_loss(runner, peft_model, item, "e2").detach())
    for _ in range(30):
        optimizer.zero_grad(set_to_none=True)
        hk.sample_loss(runner, peft_model, item, "e2").backward()
        optimizer.step()
    end = float(hk.sample_loss(runner, peft_model, item, "e2").detach())
    compare("7. E2 loss after 30 steps on one sample / before (a clear decrease)", end / start, 0.9, failures)

    rows, tokenizer = toy_rows(8), CharTokenizer()
    order = train.finetune_order(len(rows), 42, 1)
    with tempfile.TemporaryDirectory() as straight, tempfile.TemporaryDirectory() as resumed:
        runs = {}
        for name, folder, stops in (("straight", straight, [None]), ("resumed", resumed, [4, None])):
            for stop in stops:
                runner, peft_model = model_with_lora()  # a fresh process: same initial weights, then the checkpoint
                result = train.train(runner, peft_model, tokenizer, rows, order, "e1", 2, Path(folder), lr=1e-2,
                                     save_every=2, save_seconds=1e9, stop_after=stop)
            runs[name] = (result, {n: p.detach().clone() for n, p in peft_model.named_parameters() if ".lora_" in n})
        (a, wa), (b, wb) = runs["straight"], runs["resumed"]
        gap = max(relative(wb[n], wa[n]) for n in wa if wa[n].norm() > 0)
        compare("7. resumed  vs  straight training: LoRA weights", gap, 1e-6, failures)
        compare("7. resumed  vs  straight training: per-sample losses",
                max(abs(x - y) for x, y in zip(a["losses"], b["losses"])) + abs(len(a["losses"]) - len(b["losses"])),
                1e-6, failures)
        compare("7. (teeth) training moved the LoRA B weights", sum(float(w.norm()) for n, w in wa.items() if "lora_B" in n),
                1e-6, failures, above=True)


def check_data(tokenizer_dir: Path, root: Path, failures: List[str]) -> None:
    from transformers import AutoTokenizer
    import train_hybrid_kveraser as train
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    compare("8. end token is <|im_end|>", float(tokenizer.eos_token != "<|im_end|>"), 0, failures)
    bad, seen, longest = [], 0, 0
    for stage in ("pretrain", "finetune"):
        for split, rows in train.samples_for(root, stage).items():
            for dataset, row in rows:
                try:
                    enc = hk.encode(tokenizer, row)
                except ValueError as error:
                    bad.append(f"{dataset}/{split}/{row['id']}: {error}")
                    continue
                span = tokenizer.decode(enc["ids"][enc["start"]:enc["end"]])
                if row["erase_span"]["text"].strip() not in span or enc["target"][-1] != tokenizer.eos_token_id:
                    bad.append(f"{dataset}/{split}/{row['id']}")
                seen, longest = seen + 1, max(longest, len(enc["ids"]))
    logger.info("8. %d rows encoded, longest context %d tokens", seen, longest)
    compare("8. rows that fail to encode or decode as expected", float(len(bad)), 0, failures)
    for name in bad[:5]:
        logger.info("   %s", name)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--data-root", type=Path)
    args = parser.parse_args()
    hs.use_torch_kernels()
    failures: List[str] = []
    check_span(failures)
    check_cache(failures)
    check_autograd(failures)
    check_gradient_path(failures)
    check_training(failures)
    if args.tokenizer and args.data_root:
        check_data(args.tokenizer, args.data_root, failures)
    logger.info("all checks passed" if not failures else f"{len(failures)} checks failed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
