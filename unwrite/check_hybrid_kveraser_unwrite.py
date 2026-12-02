"""Checks of `run_hybrid_kveraser_unwrite` on small randomly initialised Qwen3.5 models (CPU).

1. Fresh LoRA (B = 0): the eraser's entries are the record's own entries, so the combined row has the record-present
   keys and values in every slot, the record's slots attended to again, and the recurrent and convolution state of
   the Unwrite row; the E2 + replay row has the record-present entries and replay's recurrent state.
2. The rollout rows agree with the two-call reading of `run_hybrid_kveraser_eval` (record present, replay, E2 +
   replay: answer logits), and the approx row's attention entries equal the record-present ones outside the record.
3. (teeth) With a non-zero LoRA the combined row's answer logits move away from both the Unwrite row and the E2 +
   replay row; with a rank below the state width the Unwrite row moves away from replay.
4. `run_item` gives every condition in order, the record-present and replay replies of `run_hybrid_kveraser_eval`,
   and the same reply again when rerun (the per-item seed fixes the truncation's draws).

Run: python unwrite/check_hybrid_kveraser_unwrite.py   (exits non-zero on failure)
"""
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_chunked as hc  # noqa: E402
import hybrid_kveraser as hk  # noqa: E402
import hybrid_state as hs  # noqa: E402
import run_hybrid_kveraser_eval as ev  # noqa: E402
import run_hybrid_kveraser_unwrite as ku  # noqa: E402
import run_hybrid_retraction as hr  # noqa: E402
from check_hybrid_kveraser import randomise  # noqa: E402
from check_hybrid_kveraser_eval import DecodingTokenizer, first_logits, setup, toy_raw  # noqa: E402
from check_hybrid_needle import compare, relative  # noqa: E402

logger = logging.getLogger(__name__)

INTERVAL, RANK, INDEX, SEED = 7, 2, 3, 20261101


def rollout_states(runner: hs.HybridRunner, peft_model: Any, sample: Dict[str, Any]) -> Dict[str, Any]:
    """Steering entries and the settled rollout state of one item, as `run_item` builds them."""
    propagator = hc.BlockPropagator(runner.model, runner.linear_ids, row=hr.FACTUAL)
    with torch.no_grad():
        with hk.adapter(peft_model, False):
            prefix = ev.read_chunks(runner, sample["prefix"], None, 5)
        steering = [(k.clone(), v.clone()) for k, v in hk.steer(runner, peft_model, prefix, sample["record"])]
        kept: Dict[str, Any] = {}
        episode = {"prefix": sample["prefix"], "record": sample["record"], "post": sample["post"],
                   "snapshots": {len(sample["post"]): len(sample["post"])}}
        with hk.adapter(peft_model, False):
            hc.rollout(runner, propagator, hc.BorrowedAttention(), episode, [("approx", RANK)], INTERVAL,
                       SEED * 1000 + INDEX, lambda **seen: kept.update(seen))
    return {"steering": steering, "settled": kept["settled"], "record": kept["record"]}


def gap(a: List[torch.Tensor], b: List[torch.Tensor]) -> float:
    return max(relative(x, y) for x, y in zip(a, b))


def check_plumbing(failures: List[str]) -> None:
    runner, peft_model = setup()
    sample = ev.split_item(DecodingTokenizer(), toy_raw(2))
    start, n = len(sample["prefix"]), len(sample["record"])
    out = rollout_states(runner, peft_model, sample)
    states = ku.build_states(out["settled"], out["steering"], start, [RANK])
    factual, approx, replay = states["record_present"](), states[f"approx_rank{RANK}"](), states["replay"]()
    combined, reference = states[f"kveraser_e2_unwrite_rank{RANK}"](), states["kveraser_e2_replay"]()
    compare("1. fresh LoRA: combined keys and values  vs  record present",
            gap(combined.state["keys"] + combined.state["values"], factual.state["keys"] + factual.state["values"]),
            1e-5, failures)
    compare("1. combined row attends to the record's slots, like record present",
            float(not torch.equal(combined.state["mask"], factual.state["mask"])), 0, failures)
    compare("1. the Unwrite row has the record's slots masked",
            float(bool(approx.state["mask"][:, start:start + n].any())), 0, failures)
    compare("1. combined recurrent and convolution state  vs  Unwrite row",
            gap(combined.state["recurrent"] + combined.state["conv"], approx.state["recurrent"] + approx.state["conv"]),
            0, failures)
    compare("1. E2 + replay recurrent state  vs  replay row",
            gap(reference.state["recurrent"], replay.state["recurrent"]), 0, failures)
    outside = lambda s: [t[..., [i for i in range(s.slots) if not start <= i < start + n], :]  # noqa: E731
                         for t in s.state["keys"] + s.state["values"]]
    compare("2. Unwrite row's attention entries outside the record  vs  record present",
            gap(outside(approx), outside(factual)), 0, failures)


def check_against_eval(failures: List[str]) -> None:
    runner, peft_model = setup()
    randomise(peft_model, scale=0.5)
    sample = ev.split_item(DecodingTokenizer(), toy_raw(2))
    start = len(sample["prefix"])
    out = rollout_states(runner, peft_model, sample)
    states = ku.build_states(out["settled"], out["steering"], start, [RANK])
    with torch.no_grad():
        with hk.adapter(peft_model, False):
            prefix = ev.read_chunks(runner, sample["prefix"], None, 5)
            full = ev.read_chunks(runner, sample["record"] + sample["post"], prefix, 5)
            skipped = ev.read_chunks(runner, sample["post"], prefix, 5)
        steering = hk.steer(runner, peft_model, prefix, sample["record"])
        expected = {"record_present": full, "replay": skipped,
                    "kveraser_e2_replay": hk.edited(full, steering, start, recurrent=skipped)}
        with hk.adapter(peft_model, False):
            logits = {name: first_logits(runner, states[name](), sample["query"]) for name in ku.conditions_of([RANK])}
            for name, state in expected.items():
                compare(f"2. {name}: rollout  vs  two-call reading (answer logits)",
                        relative(logits[name], first_logits(runner, state, sample["query"])), 1e-5, failures)
    combined = logits[f"kveraser_e2_unwrite_rank{RANK}"]
    compare("3. (teeth) combined  vs  Unwrite row", relative(combined, logits[f"approx_rank{RANK}"]), 1e-4,
            failures, above=True)
    compare("3. (teeth) combined  vs  E2 + replay", relative(combined, logits["kveraser_e2_replay"]), 1e-4,
            failures, above=True)
    compare("3. (teeth) Unwrite row at rank 2  vs  replay", relative(logits[f"approx_rank{RANK}"], logits["replay"]),
            1e-4, failures, above=True)


def check_run_item(failures: List[str]) -> None:
    runner, peft_model = setup()
    randomise(peft_model, scale=0.5)
    tokenizer, raw = DecodingTokenizer(), toy_raw(4)
    propagator = hc.BlockPropagator(runner.model, runner.linear_ids, row=hr.FACTUAL)
    attention = hc.BorrowedAttention()
    rollout = lambda *a: hc.rollout(runner, propagator, attention, *a)  # noqa: E731
    run = lambda: ku.run_item(runner, peft_model, tokenizer, raw, INDEX, [RANK], INTERVAL, SEED, 5, set(),  # noqa: E731
                              rollout, {})
    row, again = run(), run()
    names = list(row["conditions"])
    compare("4. run_item gives every condition in order", float(names != ku.conditions_of([RANK])), 0, failures)
    earlier = ev.run_item(runner, peft_model, tokenizer, raw, "e2", 5, set(), {})["conditions"]
    for name in ("record_present", "replay", "kveraser_e2_replay"):
        same = row["conditions"][name]["generated_text"] == earlier[name]["generated_text"]
        compare(f"4. {name} reply  vs  run_hybrid_kveraser_eval", float(not same), 0, failures)
    same = all(row["conditions"][n]["generated_text"] == again["conditions"][n]["generated_text"] for n in names)
    compare("4. rerun gives the same replies", float(not same), 0, failures)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    failures: List[str] = []
    check_plumbing(failures)
    check_against_eval(failures)
    check_run_item(failures)
    logger.info("%d failures", len(failures))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
