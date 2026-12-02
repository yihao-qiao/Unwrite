# Data, models and third-party sources

Every dataset, model and third-party file is obtained by the user under its own licence. Run the commands below from
the package root; they fill `data/`, the Hugging Face cache and two clones next to the package code.

## 1. Datasets

```bash
python scripts/fetch_data.py --data data              # TOFU and KVEraser's needle test splits (1K to 16K)
python scripts/fetch_kveraser_eval.py --data data     # KVEraser's evaluation needle splits, 1K to 32K, for Qwen3.5
python scripts/fetch_kveraser_train.py --out data/kveraser_train   # KVEraser's training data (editor runs only)
```

- **TOFU** (`locuslab/TOFU`, MIT) at revision `324592d84ae4f482ac7249b9285c2ecdb53e3a68`: `forget10_perturbed.json`,
  `retain_perturbed.json` and `holdout10.json` in `data/tofu/`.
- **KVEraser needle data** (`Graph-COM/KVEraser` on Hugging Face). The test splits `niah_ctx{N}_test.jsonl` come from
  revision `54c2dc02304290e706a029443665c6b26af4ad7c`. The evaluation splits `eval_niah_ctx{N}.jsonl`, which carry
  KVEraser's chat prompts, and the training data come from revision `7bb2c5b2f11c8d030a6911bb86ab14996837e043`.
  `fetch_kveraser_eval.py` checks that the items they share with the test splits are identical. The dataset card
  names no licence at these revisions.

## 2. Fixed manifests

`runs/` holds the TOFU manifests that fix every context before any run. They contain item indices into the TOFU
files and the files' SHA-256, and no text:

| File | Used by | Built by |
|---|---|---|
| `runs/tofu_formal/manifest.json` | TOFU contexts of the recurrent and hybrid models (40 calibration, 40 test) | `scripts/tofu_manifest.py` |
| `runs/tofu_formal/selection.json` | the rank and interval selected on the calibration contexts | `unwrite/select_configuration.py` |
| `runs/tofu_length/manifest.json` | length scan to 16K tokens (100 contexts) | `scripts/tofu_manifest.py` |
| `runs/tofu_multi/manifest.json` | sequential deletion | `scripts/tofu_multi_manifest.py` |

To rebuild the three TOFU manifests from the TOFU files:

```bash
python scripts/tofu_manifest.py
python scripts/tofu_manifest.py --seed 20261011 --calibration 0 --test 100 --records-after 397 \
    --output runs/tofu_length/manifest.json
python scripts/tofu_multi_manifest.py
```

The multi-record manifests hold the text of KVEraser essays and TOFU records and are not included. Build them from the
data above with the tokenizer of the recurrent models:

```bash
python scripts/download_model.py m-a-p/340M-20B-GLA-pure-baseline c59b1ec11520f15c69c8db04b596bd1ec9ed32ae
python -I scripts/build_multi_record_manifest.py <snapshot>/tokenizer.json \
    data/kveraser/niah_ctx4000_test.jsonl data/tofu runs/multi_record/manifest_tofu.json
python -I scripts/build_author_dependence_manifest.py <snapshot>/tokenizer.json \
    data/kveraser/niah_ctx4000_test.jsonl data/tofu runs/multi_record/manifest_author.json
```

Both builders are seeded; `unwrite/run_multi_record.py` checks every context's tokenization against the manifest.

## 3. Models

`scripts/download_model.py REPO REVISION` downloads one snapshot and prints its directory, which is passed as `--model`.

| Model | Repository | Revision |
|---|---|---|
| GLA 340M | `m-a-p/340M-20B-GLA-pure-baseline` | `c59b1ec11520f15c69c8db04b596bd1ec9ed32ae` |
| GDN 340M | `m-a-p/340M-20B-GatedDeltaNet-pure-baseline` | `14661a98768e1f5d5493ff7b18f2d6809717a4c8` |
| GDN 1.3B | `m-a-p/1.3B-100B-GatedDeltaNet-pure` | `930ed6ae4ac629c86cb9855bb3dcb0a0974a29aa` |
| Qwen3.5-4B-Base | `Qwen/Qwen3.5-4B-Base` | `57370f0ea82c3cca33558a95212e032c344e5fd5` |
| Qwen3.5-4B (chat) | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Qwen3.5-9B-Base | `Qwen/Qwen3.5-9B-Base` | `68c46c4b3498877f3ef123c856ecfde50c39f404` |

## 4. Third-party sources

```bash
git clone https://github.com/locuslab/open-unlearning third_party/open-unlearning
git -C third_party/open-unlearning checkout 17cbbc87192e6934deb92875c359c91bbd837fb4
git clone https://github.com/vishrmsh/delta-attention-record-omission
git -C delta-attention-record-omission checkout fda16ca584af3b86f1a10be881fc0a085f1d6e4d
```

- **OpenUnlearning** (MIT). Its probability, generation and membership-inference code is loaded from
  `third_party/open-unlearning/src` by path (`--open-unlearning`); the package is not installed.
- **Ramesh's repository** (no licence file at this commit). Its two manifests are read in place:
  `followup/manifests/main_v1.json` (the Kimi contexts: 40 calibration and 40 evaluation contexts) and
  `followup/manifests/qwen_confirmation_20260911.json` (the Qwen contexts: 32 records with a short and a long suffix).
  The table scripts take its `followup/manifests` directory with `--ramesh`.

## 5. Layout

```
data/tofu/                 forget10_perturbed.json, retain_perturbed.json, holdout10.json
data/kveraser/             niah_ctx{N}_test.jsonl, eval_niah_ctx{N}.jsonl
data/kveraser_train/       qwen3_8b/v1/ (manifest.json, pretrain/, finetune/)
runs/                      fixed manifests (section 2)
third_party/open-unlearning/
delta-attention-record-omission/
results/<run name>/        one directory per run (docs/reproducing.md)
```
