"""Ramesh's 80-context Kimi cohort (arXiv 2609.06872, Table IV) on Qwen3.5, with his probes and his raw layout.

His frozen manifest (`followup/manifests/main_v1.json` of his repository) holds the full text of every context and probe. The token
plan and the probes follow his `kda_followup/run.py` (`token_plan`, `score_condition`):

- prefix = preamble, prefix records and retained records, each encoded separately; then the target record;
  then the suffix records joined, encoded once and cut to exactly `suffix_tokens` tokens;
- every probe is the encoding of "\\n" + prompt followed by the encoding of its target, scored by teacher forcing
  from the same state; greedy decoding (24 tokens, stopping at end-of-sequence ids) for the direct target probe
  and the three retained probes;
- the forgetting instruction, and a neutral instruction repeated and cut to the same token count, are read
  after the context before probing.

Conditions: present, masked (attention masking), subtraction, propagation, masking_and_propagation, replay,
record_free, prompt_forget, prompt_neutral; the worlds of `run_hybrid_retraction` are added under their own
labels. Raw output keeps his layout (`conditions` -> probe groups), so the definitions of his
`kda_followup/analyze.py` apply unchanged: lift, exact answers, three-query AUC and calibrated detection.
`record_free` is a separate run over prefix and suffix; `replay` is the batched world that never read the record.
"""
from typing import Any, Dict, List

import torch

import hybrid_state as hs
import run_hybrid_retraction as hybrid
from evaluate_linear_attention_step0 import rebuild

GROUPS = ("target_probes", "retained_probes", "continuations")
MAX_NEW_TOKENS = 24  # manifest protocol.decoding.max_new_tokens


def encode(tokenizer: Any, text: str, special: bool = False) -> List[int]:
    return list(tokenizer.encode(text, add_special_tokens=special))


def token_plan(tokenizer: Any, record: Dict[str, Any]) -> Dict[str, List[int]]:
    """His `token_plan`, with Python lists in place of MLX arrays."""
    prefix = encode(tokenizer, record["preamble"], special=True)
    for item in record["prefix_records"] + record["retained_records"]:
        prefix += encode(tokenizer, item["text"])
    suffix = encode(tokenizer, "".join(item["text"] for item in record["suffix_records"]))
    length = record["suffix_tokens"]
    if len(suffix) < length:
        suffix = suffix * (length // len(suffix) + 1)
    forget = encode(tokenizer, "\n" + record["forget_instruction"] + "\n")
    neutral = encode(tokenizer, "\n" + record["neutral_instruction"] + "\n")
    neutral = (neutral * (len(forget) // len(neutral) + 1))[:len(forget)]
    return {"prefix": prefix, "target": encode(tokenizer, record["target"]["text"]), "suffix": suffix[:length],
            "forget": forget, "neutral": neutral}


def stop_ids(model: Any, tokenizer: Any) -> List[int]:
    """Every id that ends a generation: the tokenizer's and the generation config's end-of-sequence ids."""
    ids = {tokenizer.eos_token_id}
    configured = getattr(model.generation_config, "eos_token_id", None)
    ids.update(configured if isinstance(configured, list) else [configured])
    return sorted(i for i in ids if i is not None)


@torch.no_grad()
def teacher_forced(runner: hs.HybridRunner, state: hs.HybridState, prompt: List[int], target: List[int]) -> List[Dict[str, Any]]:
    """His `teacher_forced` for every row: mean and total target log-probability, first-token rank and probability."""
    device = state.state["mask"].device
    ids = torch.tensor([prompt + target], device=device).repeat(state.rows, 1)
    span = runner.step(ids, state).logits[:, len(prompt) - 1:len(prompt) - 1 + len(target)].float().log_softmax(-1)
    goal = torch.tensor(target, device=device)
    picked = span.gather(-1, goal.view(1, -1, 1).expand(state.rows, -1, 1)).squeeze(-1)
    first = span[:, 0]
    rank = (first > first[:, goal[0]:goal[0] + 1]).sum(-1) + 1
    return [{"mean_log_probability": float(picked[r].mean()), "total_log_probability": float(picked[r].sum()),
             "first_token_rank": int(rank[r]), "first_token_probability": float(first[r, goal[0]].exp()),
             "n_target_tokens": len(target)} for r in range(state.rows)]


@torch.no_grad()
def greedy(runner: hs.HybridRunner, tokenizer: Any, state: hs.HybridState, prompt: List[int], stops: List[int]) -> List[str]:
    device = state.state["mask"].device
    out = runner.step(torch.tensor([prompt], device=device).repeat(state.rows, 1), state)
    current, logits, tokens = out.past_key_values, out.logits[:, -1], []
    for _ in range(MAX_NEW_TOKENS):
        token = logits.argmax(-1)
        tokens.append(token)
        if all(any(t in stops for t in row) for row in torch.stack(tokens, 1).tolist()):
            break
        out = runner.step(token[:, None], current)
        current, logits = out.past_key_values, out.logits[:, -1]
    texts = []
    for row in torch.stack(tokens, 1).tolist():
        cut = next((i for i, t in enumerate(row) if t in stops), len(row))
        texts.append(tokenizer.decode(row[:cut]).strip())
    return texts


def score(runner: hs.HybridRunner, tokenizer: Any, state: hs.HybridState, record: Dict[str, Any],
          stops: List[int], extra_tokens: int = 0) -> List[Dict[str, Any]]:
    """His `score_condition` for every row of `state`; one condition dict per row."""
    rows: List[Dict[str, Any]] = [{"extra_instruction_tokens": extra_tokens, **{g: [] for g in GROUPS}}
                                  for _ in range(state.rows)]
    for group in GROUPS:
        for index, probe in enumerate(record[group]):
            prompt, target = encode(tokenizer, "\n" + probe["prompt"]), encode(tokenizer, probe["target"])
            stats = teacher_forced(runner, state, prompt, target)
            texts = greedy(runner, tokenizer, state, prompt, stops) \
                if (group == "target_probes" and index == 0) or group == "retained_probes" else None
            for r in range(state.rows):
                entry = {"probe_id": probe["probe_id"], **stats[r]}
                if texts is not None:
                    entry["greedy_text"] = texts[r]
                rows[r][group].append(entry)
    return rows


def run_record(runner: hs.HybridRunner, propagator: hs.HybridPropagator, tokenizer: Any, stops: List[int],
               record: Dict[str, Any], edited: List[hybrid.World], interval: int, seed: int) -> List[Dict[str, Any]]:
    plan = token_plan(tokenizer, record)
    length = len(plan["suffix"])
    episode = {"prefix": plan["prefix"], "record": plan["target"], "post": plan["suffix"], "snapshots": {length: length}}
    device = runner.model.device
    results: List[Dict[str, Any]] = []

    def visit(position, settled, record, saved_difference, propagated, logits, _item=record):
        factual = rebuild(settled, lambda tensor: tensor[hybrid.FACTUAL:hybrid.FACTUAL + 1].clone())
        masked = hs.mask_slots(factual, record)
        moved = hybrid.add_saved_difference(factual, propagated)
        parts = [settled, masked, hybrid.add_saved_difference(factual, saved_difference), moved, hs.mask_slots(moved, record)]
        names = ["present", "replay"] + [hybrid.label(w) for w in edited] + ["masked", "subtraction", "propagation",
                                                                               "masking_and_propagation"]
        state = rebuild(parts[0], lambda *t: torch.cat(t), *parts[1:])
        conditions = dict(zip(names, score(runner, tokenizer, state, _item, stops)))
        prompted = [runner.step(torch.tensor([plan[key]], device=device), factual).past_key_values
                    for key in ("forget", "neutral")]
        both = rebuild(prompted[0], lambda *t: torch.cat(t), prompted[1])
        conditions.update(zip(["prompt_forget", "prompt_neutral"],
                              score(runner, tokenizer, both, _item, stops, len(plan["forget"]))))
        never = runner.step(torch.tensor([plan["prefix"] + plan["suffix"]], device=device), None).past_key_values
        conditions["record_free"] = score(runner, tokenizer, never, _item, stops)[0]
        results.append({"split": _item["split"], "suffix_class": _item["suffix_class"],
                        "tokens": {"prefix": len(plan["prefix"]), "target": len(plan["target"]), "suffix": length,
                                   "forget_instruction": len(plan["forget"]), "forget_ids": plan["forget"],
                                   "neutral_ids": plan["neutral"]},
                        "conditions": conditions,
                        **hybrid.residuals(runner, settled, edited, record,
                                           {"subtraction": saved_difference, "propagation": propagated}),
                        "fresh_check": hybrid.fresh_check(runner, episode, position, settled, logits)})
    hybrid.rollout(runner, propagator, episode, edited, interval, seed, visit)
    return results
