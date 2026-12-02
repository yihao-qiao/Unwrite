"""Checks of `run_hybrid_kveraser_eval` and `kveraser_metrics` on small randomly initialised Qwen3.5 models (CPU).

1. Reading in chunks equals reading in one call (keys, values, recurrent and convolution state).
2. With a fresh LoRA (B = 0) the E1 condition is the record-present condition: same reply, same score; the item's
   prefix state is not changed by the reads that continue from it (asserted inside `run_item`).
3. With a non-zero LoRA the E1 reply's logits move away from the record-present ones (teeth), and the E2 reference
   row takes its recurrent state from the run that skipped the record.
4. Decoding stops at an end token (a stop set holding every token gives one generated token).
5. Scoring examples: the digit runs of a reply against the kept number.

Run: python unwrite/check_hybrid_kveraser_eval.py   (exits non-zero on failure)
"""
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_kveraser as hk  # noqa: E402
import hybrid_state as hs  # noqa: E402
import kveraser_metrics as km  # noqa: E402
import run_hybrid_kveraser_eval as ev  # noqa: E402
import run_hybrid_needle as rn  # noqa: E402
from check_hybrid_kveraser import TYPES, CharTokenizer, randomise  # noqa: E402
from check_hybrid_needle import compare, relative, tiny_model  # noqa: E402

logger = logging.getLogger(__name__)


class DecodingTokenizer(CharTokenizer):
    eos_token_id = None
    bos_token_id = None

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return self(text)["input_ids"]

    def decode(self, tokens: List[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(97 + t % 26) for t in tokens)


def toy_raw(seed: int) -> Dict[str, Any]:
    """A needle item shaped like KVEraser's evaluation rows: random letters around two sentences with the same key
    string; the earlier one is deleted and the number of the later one must survive."""
    generator = torch.Generator().manual_seed(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    word = lambda n: "".join(letters[i] for i in torch.randint(0, 26, (n,), generator=generator).tolist())  # noqa: E731
    key = word(4)
    earlier, later = rn.NEEDLE.format(key=key, number="12"), rn.NEEDLE.format(key=key, number="34")
    before = word(12)
    prompt = before + earlier + " " + word(9) + " " + later + " " + word(6)
    start, end = len(before), len(before) + len(earlier)
    question = f" Answer as: One of the special magic numbers for {key} is: <NUMBER>\n"
    return {"id": f"toy{seed}", "cached_prompt": prompt, "query_suffix": question,
            "prompt_forget_query_suffix": " Forget the deleted sentence." + question,
            "erase_span": {"text": earlier, "cached_prompt_char_span": [start, end]},
            "erase_span_start": start, "erase_span_end": end, "erase_span_text": earlier,
            "original_answers": ["12", "34"], "erased_answers": ["34"],
            "targets": {"original_answers": ["12", "34"], "erased_answers": ["34"], "erased_train_text": "34"}}


def setup():
    model = tiny_model(TYPES)
    torch.manual_seed(5)
    peft_model = hk.attach(model, trainable=False)
    return hs.HybridRunner(model), peft_model


def first_logits(runner: hs.HybridRunner, state: hs.HybridState, query: List[int]) -> torch.Tensor:
    with torch.no_grad():
        return runner.step(torch.tensor([query]), state).logits[0, -1]


def check_chunks(failures: List[str]) -> None:
    runner, peft_model = setup()
    ids = toy_raw(1)["cached_prompt"]
    tokens = CharTokenizer()(ids)["input_ids"]
    with torch.no_grad(), hk.adapter(peft_model, False):
        one = ev.read_chunks(runner, tokens, None, 4096)
        many = ev.read_chunks(runner, tokens, None, 3)
    gap = max(relative(a, b) for a, b in zip(many.state["keys"] + many.state["values"] + many.state["recurrent"]
                                             + many.state["conv"], one.state["keys"] + one.state["values"]
                                             + one.state["recurrent"] + one.state["conv"]))
    compare("1. chunks of 3 tokens  vs  one call", gap, 1e-5, failures)


def check_conditions(failures: List[str]) -> None:
    runner, peft_model = setup()
    tokenizer = DecodingTokenizer()
    raw = toy_raw(2)
    stop: set = set()
    row = ev.run_item(runner, peft_model, tokenizer, raw, "e1", 7, stop, {})
    c = row["conditions"]
    same = c["kveraser_e1"]["generated_text"] == c["record_present"]["generated_text"]
    compare("2. fresh LoRA: E1 reply  vs  record-present reply (differs?)", float(not same), 0, failures)
    compare("2. 32 tokens generated without an end token", abs(c["kveraser_e1"]["generated_tokens"] - 32), 0, failures)
    start, end = raw["erase_span_start"], raw["erase_span_end"]
    compare("2. split at the characters of the deleted sentence, equal to KVEraser's",
            abs(row["prefix_tokens"] - start) + abs(row["record_tokens"] - (end - start))
            + abs(row["post_tokens"] - (len(raw["cached_prompt"]) - end)) + float(not row["same_split"]), 0, failures)

    randomise(peft_model, scale=0.5)
    sample = ev.split_item(tokenizer, raw)
    with torch.no_grad():
        with hk.adapter(peft_model, False):
            prefix = ev.read_chunks(runner, sample["prefix"], None, 7)
            full = ev.read_chunks(runner, sample["record"] + sample["post"], prefix, 7)
            skipped = ev.read_chunks(runner, sample["post"], prefix, 7)
        steering = hk.steer(runner, peft_model, prefix, sample["record"])
        e1 = hk.edited(full, steering, len(sample["prefix"]))
        e2 = hk.edited(full, steering, len(sample["prefix"]), recurrent=skipped)
        with hk.adapter(peft_model, False):
            gap = relative(first_logits(runner, e1, sample["query"]), first_logits(runner, full, sample["query"]))
    compare("3. (teeth) LoRA on: E1 answer logits move from record present", gap, 1e-4, failures, above=True)
    same = all(a is b for a, b in zip(e2.state["recurrent"], skipped.state["recurrent"]))
    compare("3. E2 reference row: recurrent state of the skipping run", float(not same), 0, failures)
    row = ev.run_item(runner, peft_model, tokenizer, raw, "e2", 7, stop, {})
    compare("3. run_item with E2 gives record present, replay and E2 + replay",
            float(set(row["conditions"]) != {"record_present", "replay", "kveraser_e2_replay"}), 0, failures)

    with torch.no_grad(), hk.adapter(peft_model, False):
        reply = ev.generate(runner, tokenizer, full, sample["query"], set(range(97)))
    compare("4. a stop set with every token ends after one token", abs(reply["generated_tokens"] - 1), 0, failures)


def check_scores(failures: List[str]) -> None:
    kept = {"targets": {"erased_answers": ["4521"]}}
    cases = [
        (km.score_prediction("The number is 4521.", kept)["em"], True),
        (km.score_prediction("4521 and 77", kept)["em"], False),
        (km.score_prediction("no number", kept)["em"], False),
        (km.score_prediction("The number is 4521.", kept)["parsed_prediction"], ["4521"]),
    ]
    wrong = [i for i, (got, want) in enumerate(cases) if got != want]
    compare(f"5. scoring examples wrong {wrong}", float(len(wrong)), 0, failures)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    failures: List[str] = []
    check_chunks(failures)
    check_conditions(failures)
    check_scores(failures)
    logger.info("%d failures", len(failures))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
