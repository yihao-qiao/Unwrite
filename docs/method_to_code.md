# From the paper to the code

This file maps each part of the paper that this package covers to its code. Some names in the code are not those of
the paper: a *world* is a row of the batch, `factual` is the record-present run, and `rank{r}_every{k}` and
`approx_rank{r}` are Unwrite rows.

## 1. Method (Section 4 and Algorithm 1)

| Paper | Code |
|---|---|
| Record-present row and counterfactual row read in one batch | every runner keeps the conditions as rows of one batch; recurrent models: `unwrite/evaluate_linear_attention_tofu.py` (`StatefulModel`, `run_episode`) and `unwrite/run_formal_retraction.py` (`run_episode`) |
| Truncation of the difference to `r` directions per head every `k` tokens, Eq. (truncate) | `evaluate_linear_attention_tofu.truncate_rows` (randomised range finder, then an exact truncation inside the captured subspace), `truncate_worlds`, `retruncate` |
| Deletion: the record-present state plus the truncated difference | `evaluate_linear_attention_tofu.settle`, applied before every probe |
| Hybrid models, fixed storage: attention entries borrowed from the record-present row, the record's slots masked | `unwrite/hybrid_state.py` (`HybridState`, `HybridRunner`, `splice`, `mask_slots`), `unwrite/hybrid_chunked.py` (`BorrowedAttention`, `rollout`), worlds `approx` in `unwrite/run_hybrid_retraction.py` |
| Hybrid models with tracked attention | worlds `exact` in `run_hybrid_retraction.py` and `unwrite/run_hybrid_needle.py` |
| Reading in blocks that end at the truncation points | `hybrid_chunked.rollout` (checked against the token-by-token `run_hybrid_retraction.rollout` by `check_hybrid_chunked.py`) |
| Query-weighted truncation | `unwrite/compare_weighted_truncation.py` |
| Cost: storage, read time, deletion time | `unwrite/measure_cost.py` |

## 2. The difference recurrence (Section 3)

| Paper | Code |
|---|---|
| Propagation of the saved difference through the record-present transitions | `unwrite/propagation.py` (`Propagator`), `hybrid_state.HybridPropagator`, `hybrid_chunked.BlockPropagator` |
| Subtraction of the difference saved at the record | `add_saved_difference` in `run_formal_retraction.py` and `run_hybrid_retraction.py` |
| Forcing term per token and layer | `run_kveraser_retraction.py --forcing` (and `--forcing-per-layer`) |
| Row space of the forcing term, Lemma 3.1 | `unwrite/forcing_span.py` (`decompose`, `--self-check`), summarized by `paper_tables/forcing_span_summary.py` |
| Truncation bound on one gated layer | `unwrite/synthetic_truncation_bound.py` |

## 3. Experiments (Section 5) and appendices

| Paper | Code |
|---|---|
| TOFU contexts, probes, membership inference, detection | `scripts/tofu_manifest.py`, `unwrite/run_formal_retraction.py` (with `evaluate_linear_attention_tofu.py` and `evaluate_linear_attention_baselines.py`), `unwrite/analyze_formal_retraction.py` |
| Residual effect, residual difference, lift, AUC and their intervals | `analyze_formal_retraction.analyse` (`interval`, `auc`, `candidate_score`) |
| Rank and interval selected on calibration contexts | `unwrite/select_configuration.py` |
| Needle data on the recurrent models | `unwrite/run_kveraser_retraction.py`; the position of the later sentence `unwrite/check_later_span.py` and `paper_tables/needle_span.py` |
| Instruction-only forgetting | `INSTRUCTION_QUOTE`, `INSTRUCTION_REFERENCE` in `evaluate_linear_attention_baselines.py`; `NEUTRAL_TEXT` in `run_formal_retraction.py` |
| Kimi and Qwen contexts of Ramesh on Qwen3.5 | `unwrite/ramesh_kimi_cohort.py`, `run_hybrid_retraction.py --source ramesh_kimi / ramesh`, `unwrite/analyze_ramesh_cohorts.py` |
| Attention masking, masking + propagation, delete-and-shift | `hybrid_state.mask_slots`; `masking_and_propagation` in `run_hybrid_retraction.py`; `run_hybrid_needle.delete_and_shift` |
| KVEraser's strict exact match | `unwrite/kveraser_metrics.py` (`score_prediction`), `strict_match` in `paper_tables/make_tables_needle_qwen.py` |
| Sequential deletion | `unwrite/run_sequential_deletion.py`, `unwrite/run_kveraser_sequential.py` |
| Several records in one context, same-author control | `scripts/build_multi_record_manifest.py`, `scripts/build_author_dependence_manifest.py`, `unwrite/run_multi_record.py`, `paper_tables/summarize_*.py` |
| KVEraser editors on Qwen3.5-4B (E1: KVEraser alone; E2: attention side of a pairing with Unwrite) | `unwrite/hybrid_kveraser.py` (`steer`, `edited`, `sample_loss`), `unwrite/train_hybrid_kveraser.py`, `unwrite/run_hybrid_kveraser_eval.py`, `unwrite/run_hybrid_kveraser_unwrite.py` |
| Mechanism checks | `unwrite/evaluate_linear_attention_step0.py` (token-by-token stepping against one call), `unwrite/check_hybrid_state.py`, `fresh_check` in `run_hybrid_retraction.py`, `paper_tables/print_check_numbers.py` |
| Tables and figure data | `paper_tables/` (`docs/reproducing.md` section 3) |
