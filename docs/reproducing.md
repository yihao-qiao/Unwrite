# Reproducing the tables and figures

This file lists the runs behind each table and figure and the scripts that turn them into the paper's files. Prepare
the data, models and third-party sources first (`docs/data.md`).

## 1. Environments

| Environment | Used for | Definition |
|---|---|---|
| `envs/linear` | GLA 340M, GDN 340M, GDN 1.3B (flash-linear-attention), the manifests, the table scripts | `envs/linear/pyproject.toml` |
| `envs/qwen35` | Qwen3.5-4B, Qwen3.5-4B-Base, Qwen3.5-9B-Base and the KVEraser editors | `envs/qwen35/pyproject.toml` |

```bash
uv sync --project envs/linear && source envs/linear/.venv/bin/activate     # the same for envs/qwen35
```

Every run uses one GPU and float32. The Qwen3.5 runs use the PyTorch recurrence and convolution of transformers
(`--kernels torch`), not fused kernels.

## 2. Runs and tables

Each run writes `results/<run name>/` with `meta.json` (its configuration) and `results.json`; a rerun with the same
configuration resumes. The run names below are the ones the table scripts read. `<GLA>`, `<GDN340>`, `<GDN13>`,
`<QWEN4B-BASE>`, `<QWEN4B>` and `<QWEN9B-BASE>` stand for the snapshot directories of `docs/data.md` section 3, and
`<model>` for `gla340m`, `gdn340m` or `gdn1300m`.

The table scripts read `results/` and write `tables/` and `figures/data/`; `paper_tables/macros.tex` holds the LaTeX
macros the tables use.

```bash
python paper_tables/summarize_multi_record.py --results results
python paper_tables/summarize_author_dependence.py --results results
python paper_tables/make_tables_tofu.py --results results --out tables --figure-data figures/data
python paper_tables/make_figure_data.py --results results --figure-data figures/data
python paper_tables/make_tables_needle_qwen.py --results results --data data \
    --ramesh delta-attention-record-omission/followup/manifests --out tables
python paper_tables/make_tables_hybrid_needle.py --results results --data data --out tables
python paper_tables/make_tables_multi.py --results results --out tables
python paper_tables/make_tables_cost.py --results results --out tables --figure-data figures/data
python paper_tables/make_data_examples.py --data data --out tables
python paper_tables/forcing_span_summary.py --results results
python paper_tables/print_check_numbers.py --results results
python unwrite/synthetic_truncation_bound.py            # CPU; writes figures/data/synthetic_bound_*.csv
```

`make_tables_tofu.py` runs before `make_figure_data.py`, which checks the `length.csv` the first one writes.

## 3. Tables and figures

| Paper | Runs (`results/...`) | Script | Output |
|---|---|---|---|
| Table 2 (TOFU) | `formal_test_<model>`, `formal_cal2_gla340m`, `formal_cal2_gdn340m`, `formal_cal_gdn1300m` | `make_tables_tofu.py` | `tab_tofu.tex` |
| Table 3 (needle data) | `kv_test_ctx1000_<model>`, `kv_test_ctx{2000,4000,8000}_gdn1300m` | `make_tables_needle_qwen.py` | `tab_needle.tex` |
| Figure 4 (forcing term) | `kv_ctrl_{samekey,diffkey}_ctx1000_<model>`, `kv_layers_{samekey,diffkey}_ctx1000_<model>`, `later_span_ctx1000.json` | `make_figure_data.py` | `forcing_*.csv` |
| Table 4 (same and different key) | `kv_ctrl_{samekey,diffkey}_ctx1000_<model>` | `make_tables_needle_qwen.py` | `tab_needle_control.tex` |
| Figure 5 (rank) | `formal_test_<model>` | `make_figure_data.py` | `rank_*.csv` |
| Figure 6 (length) | `formal_length_gdn1300m` | `make_tables_tofu.py`, `make_figure_data.py` | `length.csv`, `length_ci.csv` |
| Table 5 (hybrid model) | `hybrid_kimi_cohort`, `hybrid_ramesh_f32`, `hybrid_tofu_test`, `hybrid_tofu_cal` | `make_tables_needle_qwen.py` | `tab_qwen.tex` |
| Table 6 (hybrid needle data) | `hybrid_needle_base_ctx<N>_s<first>` | `make_tables_hybrid_needle.py` | `tab_hybrid_needle.tex` |
| Table 7, Figure 7 (cost) | `cost_gdn1300m`, `formal_test_<model>` | `make_tables_cost.py` | `tab_cost.tex`, `cost_*.csv` |
| Table 8 (models) | none (`paper_tables/model_configs/`) | `make_tables_tofu.py` | `tab_models.tex` |
| Table 9 (selection) | `runs/tofu_formal/selection.json` | `make_tables_tofu.py` | `tab_selection.tex` |
| Figure 8 (truncation bound) | none (synthetic, CPU) | `unwrite/synthetic_truncation_bound.py` | `synthetic_bound_*.csv` |
| Tables 10-12 (TOFU, every metric) | `formal_test_<model>` | `make_tables_tofu.py` | `tab_tofu_full_<model>.tex` |
| Table 13 (paraphrases) | `formal_test_<model>` | `make_tables_tofu.py` | `tab_tofu_paraphrase.tex` |
| Table 14 (needle data, every size) | `kv_test_ctx{1000,2000,4000}_<model>`, `kv_test_ctx8000_gdn1300m` | `make_tables_needle_qwen.py` | `tab_needle_full.tex` |
| Figure 9 (forcing by layer) | `kv_layers_diffkey_ctx1000_<model>` | `make_figure_data.py` | `forcing_layers_*.csv` |
| Tables 15-16 (rank, interval, length) | `formal_test_<model>`, `formal_length_gdn1300m` | `make_tables_tofu.py` | `tab_interval.tex`, `tab_length.tex` |
| Table 17 (weighted truncation) | `wtrunc2_cal_<model>`, `wtrunc_upper_cal_<model>`, `wtrunc_probe_cal_<model>` | `make_tables_tofu.py` | `tab_weighted.tex` |
| Table 18 (chat model) | `hybrid_needle_instruct_ctx<N>_s<first>` | `make_tables_hybrid_needle.py` | `tab_hybrid_needle_instruct.tex` |
| Table 19 (chat model, KVEraser editors) | `kveval_e1/eval_niah_ctx<N>`, `kvunw_e2_r32_*/eval_niah_ctx<N>`, `hybrid_needle_instruct_ctx<N>_s<first>` | `make_tables_hybrid_needle.py` | `tab_hybrid_needle_editors.tex` |
| Tables 20-21 (hybrid, full) | as Table 5 | `make_tables_needle_qwen.py` | `tab_qwen_kimi.tex`, `tab_qwen_full.tex` |
| Tables 22-23 (Qwen3.5-9B-Base) | `hybrid9b_kimi_cohort`, `hybrid9b_ramesh_f32`, `hybrid9b_tofu_test`, `hybrid9b_tofu_cal`, `hybrid9b_needle_base_ctx{1000,4000}_s<first>` | `make_tables_needle_qwen.py`, `make_tables_hybrid_needle.py` | `tab_qwen9b.tex`, `tab_qwen9b_needle.tex` |
| Table 24 (sequential deletion) | `seqdel_test_<model>`, `seqdel4_test_<model>`, `seqdel4_cal_gla340m`, `kvseq_ctx1000_<model>`, `kvseq_ctx{2000,4000}_gdn1300m` | `make_tables_needle_qwen.py` | `tab_sequential.tex` |
| Table 25 (memory load) | `multi_load_<model>_s<k>`, `multi_seq_<model>_s<k>` | `summarize_multi_record.py`, `make_tables_multi.py` | `tab_load.tex` |
| Table 26 (same author) | `author_<model>_s<k>` | `summarize_author_dependence.py`, `make_tables_multi.py` | `tab_author.tex` |
| Tables 27-29 (cost, appendix) | `cost_<model>` | `make_tables_cost.py` | `tab_cost_{models,deletion,read}.tex` |
| Data examples (appendix) | none (data and manifests) | `make_data_examples.py` | `examples_*.tex` |
| Mechanism checks (appendix) | `fspan_{same_key,different_key}_ctx1000_<model>`, `hybrid_tofu_{test,cal}`, `linear_attention_step0_<model>` | `forcing_span_summary.py`, `print_check_numbers.py` | logged |

## 4. Commands of the runs

### Recurrent models (`envs/linear`)

```bash
# TOFU, calibration and test (run names formal_cal2_gla340m, formal_cal2_gdn340m, formal_cal_gdn1300m; formal_test_<model>)
python unwrite/run_formal_retraction.py --model <GLA> --split calibration --output results/formal_cal2_gla340m
python unwrite/run_formal_retraction.py --model <GLA> --split test --intervals 1:16:64:256 --output results/formal_test_gla340m
python unwrite/analyze_formal_retraction.py results/formal_test_gla340m --calibration results/formal_cal2_gla340m
python unwrite/select_configuration.py results/formal_cal2_gla340m results/formal_cal2_gdn340m results/formal_cal_gdn1300m

# length scan on GDN 1.3B
python unwrite/run_formal_retraction.py --model <GDN13> --split test --manifest runs/tofu_length/manifest.json \
    --ranks 16:32:64 --intervals 64 --suffix-lengths 1024:2048:4096:8192:16384 --output results/formal_length_gdn1300m
python unwrite/analyze_formal_retraction.py results/formal_length_gdn1300m

# weighted truncation (calibration contexts)
python unwrite/compare_weighted_truncation.py --model <GLA> --output results/wtrunc2_cal_gla340m
python unwrite/compare_weighted_truncation.py --model <GLA> --weight-layers upper --output results/wtrunc_upper_cal_gla340m
python unwrite/compare_weighted_truncation.py --model <GLA> --query-source probe --output results/wtrunc_probe_cal_gla340m

# needle data
python unwrite/run_kveraser_retraction.py --model <GLA> --data data/kveraser/niah_ctx1000_test.jsonl \
    --output results/kv_test_ctx1000_gla340m
python unwrite/run_kveraser_retraction.py --model <GLA> --data data/kveraser/niah_ctx1000_test.jsonl \
    --variant different_key --forcing --output results/kv_ctrl_diffkey_ctx1000_gla340m      # samekey: --variant same_key
python unwrite/run_kveraser_retraction.py --model <GLA> --data data/kveraser/niah_ctx1000_test.jsonl \
    --forcing --forcing-per-layer --output results/kv_layers_samekey_ctx1000_gla340m        # diffkey: --variant different_key
python -I unwrite/check_later_span.py <GLA>/tokenizer.json data/kveraser/niah_ctx1000_test.jsonl \
    results/later_span_ctx1000.json
python unwrite/forcing_span.py --model <GLA> --data data/kveraser/niah_ctx1000_test.jsonl \
    --output results/fspan_same_key_ctx1000_gla340m                                          # and --variant different_key

# sequential deletion
python unwrite/run_sequential_deletion.py --model <GLA> --split test --rank 32 --interval 64 --output results/seqdel_test_gla340m
python unwrite/run_sequential_deletion.py --model <GLA> --split test --rank 32 --interval 64 --deletions 4 \
    --output results/seqdel4_test_gla340m
python unwrite/run_kveraser_sequential.py --model <GLA> --data data/kveraser/niah_ctx1000_test.jsonl \
    --rank 32 --interval 64 --output results/kvseq_ctx1000_gla340m

# several records in one context (shards with --start/--limit are pooled by the summarizers)
python unwrite/run_multi_record.py --model <GLA> --experiment load --output results/multi_load_gla340m_s0
python unwrite/run_multi_record.py --model <GLA> --experiment sequence --output results/multi_seq_gla340m_s0
python unwrite/run_multi_record.py --model <GLA> --experiment load --manifest runs/multi_record/manifest_author.json \
    --output results/author_gla340m_s0

# cost (one GPU, timed)
python unwrite/measure_cost.py --model <GDN13> --output results/cost_gdn1300m

# token-by-token stepping against one call (GLA 340M only, as in the appendix; writes probe.json)
python unwrite/evaluate_linear_attention_step0.py --model <GLA> --output results/linear_attention_step0_gla340m
```

The same commands run on `<GDN340>` and `<GDN13>` with the run names of their model.

### Hybrid models (`envs/qwen35`)

```bash
# Kimi contexts, Qwen contexts and TOFU on Qwen3.5-4B-Base (the same for <QWEN9B-BASE> with the prefix hybrid9b_)
M=delta-attention-record-omission/followup/manifests
python unwrite/run_hybrid_retraction.py --model <QWEN4B-BASE> --source ramesh_kimi --manifest $M/main_v1.json \
    --output results/hybrid_kimi_cohort
python unwrite/run_hybrid_retraction.py --model <QWEN4B-BASE> --source ramesh \
    --manifest $M/qwen_confirmation_20260911.json --output results/hybrid_ramesh_f32
python unwrite/run_hybrid_retraction.py --model <QWEN4B-BASE> --source tofu --split calibration \
    --manifest runs/tofu_formal/manifest.json --output results/hybrid_tofu_cal
python unwrite/run_hybrid_retraction.py --model <QWEN4B-BASE> --source tofu --split test \
    --manifest runs/tofu_formal/manifest.json --output results/hybrid_tofu_test
python unwrite/analyze_formal_retraction.py results/hybrid_tofu_test --calibration results/hybrid_tofu_cal

# needle data, 1K to 32K (base: Qwen3.5-4B-Base; instruct: Qwen3.5-4B with KVEraser's chat prompts)
python unwrite/run_hybrid_needle.py --model <QWEN4B-BASE> --variant base --rollout block \
    --data data/kveraser/eval_niah_ctx1000.jsonl --output results/hybrid_needle_base_ctx1000_s000
python unwrite/run_hybrid_needle.py --model <QWEN4B> --variant instruct --rollout block \
    --data data/kveraser/eval_niah_ctx32000.jsonl --start 0 --limit 10 --probe-rows 4 \
    --output results/hybrid_needle_instruct_ctx32000_s000
```

A shard directory is named after its first item (`_s000`, `_s010`, ...); a length enters a table when its shards
hold all 100 items. `--probe-rows` bounds the memory of the final questions at 16K and 32K tokens; at 32K one item
needs up to about 128 GiB of GPU memory.

### KVEraser editors on Qwen3.5-4B (`envs/qwen35`)

```bash
python unwrite/train_hybrid_kveraser.py --model <QWEN4B> --data-root data/kveraser_train --stage pretrain \
    --variant e2 --output results/kvetrain_pretrain_e2
python unwrite/train_hybrid_kveraser.py --model <QWEN4B> --data-root data/kveraser_train --stage finetune \
    --variant e2 --init results/kvetrain_pretrain_e2/adapter --output results/kvetrain_finetune_e2
python unwrite/run_hybrid_kveraser_eval.py --model <QWEN4B> --adapter results/kvetrain_finetune_e1/adapter --eraser e1 \
    --data data/kveraser/eval_niah_ctx1000.jsonl --output results/kveval_e1
python unwrite/run_hybrid_kveraser_unwrite.py --model <QWEN4B> --adapter results/kvetrain_finetune_e2/adapter \
    --data data/kveraser/eval_niah_ctx1000.jsonl --output results/kvunw_e2_r32_ctx1000
```

E1 is trained in the same way with `--variant e1`. Training needs a GPU with at least 80 GB; the run saves the
adapter, the optimizer and its position every `--save-every` samples and resumes from them.

## 5. Checks on CPU

The checks build small randomly initialised Qwen3.5 models and need no data or download (`envs/qwen35`):

```bash
python unwrite/check_hybrid_state.py
python unwrite/check_hybrid_needle.py
python unwrite/check_hybrid_chunked.py
python unwrite/check_hybrid_kveraser.py
python unwrite/check_hybrid_kveraser_eval.py
python unwrite/check_hybrid_kveraser_unwrite.py
python unwrite/forcing_span.py --self-check
```
