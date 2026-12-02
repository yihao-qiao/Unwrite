"""Shared pieces of the needle runs: the text body of a sample, the question stem, greedy answers and the loss batch.

Data: the needle-in-a-haystack test splits published with KVEraser (arXiv 2606.17034, Hugging Face
dataset Graph-COM/KVEraser), converted to JSON lines. Each sample holds two sentences "One of the special
magic numbers for <key> is: <number>." with the same key; the earlier one is the span to delete.

The published prompts are chat-formatted for Qwen3. For plain language models only the text body is fed and the
question is asked as a continuation of the needle sentence (`STEM`). That change is ours.
"""
import re
from typing import Any, Dict, List

import torch

import evaluate_linear_attention_tofu as tofu
from evaluate_linear_attention_step0 import Runner

BODY = re.compile(r"<TEXT>\n(.*)\n</TEXT>", re.S)
STEM = "\n\nOne of the special magic numbers for {key} is:"
MAX_NEW_TOKENS = 12


def number_batch(tokenizer: Any, stem: str, number: str, rows: int, ignore_index: int) -> Dict[str, torch.Tensor]:
    """The stem followed by one candidate number, repeated per world; loss on the number only."""
    head = tofu.encode(tokenizer, stem)
    full = tofu.encode(tokenizer, stem + " " + number)
    assert full[:len(head)] == head and len(full) > len(head), "Stem must be a strict token prefix"
    ids = torch.tensor([full]).repeat(rows, 1)
    labels = torch.tensor([[ignore_index] * len(head) + full[len(head):]]).repeat(rows, 1)
    return {"input_ids": ids, "labels": labels, "attention_mask": torch.ones_like(ids)}


@torch.no_grad()
def greedy(runner: Runner, tokenizer: Any, cache: Any, stem: str, rows: int, device: str) -> List[str]:
    ids = torch.tensor([tofu.encode(tokenizer, stem)], device=device).repeat(rows, 1)
    out = runner.step(ids, cache)
    state, tokens = out.past_key_values, []
    for _ in range(MAX_NEW_TOKENS):
        token = out.logits[:, -1].argmax(-1)
        tokens.append(token)
        out = runner.step(token[:, None], state)
        state = out.past_key_values
    return [tokenizer.decode(row, skip_special_tokens=True) for row in torch.stack(tokens, 1).tolist()]
