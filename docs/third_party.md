# Third-party code, data and models

This file lists the upstream code, data and model weights the package uses and their licences. The commands that
obtain them are in `docs/data.md`.

## 1. Code

- **KVEraser** (Apache License 2.0), `github.com/Graph-COM/KVEraser` at commit
  `f6209d4d7a34a05c738d2ed9d005ee08808ddfdc`. `unwrite/kveraser_metrics.py` reimplements the parsing and scoring of
  needle answers of its `kveraser/data.py` and `kveraser/metrics.py` line by line; its docstring states the one change. The
  editor of `unwrite/hybrid_kveraser.py` and `unwrite/train_hybrid_kveraser.py` follows its `pretrain.py`,
  `finetune.py` and `kveraser/training.py`. No other file of it is included. Its licence text, from
  that commit, is in `third_party/KVEraser-LICENSE`.
- **OpenUnlearning** (MIT), `github.com/locuslab/open-unlearning` at commit
  `17cbbc87192e6934deb92875c359c91bbd837fb4`. Its `src/data/utils.py`, `src/evals/metrics/utils.py` and
  `src/evals/metrics/mia/*.py` are loaded from the user's clone; none of it is included.
- **Ramesh, *Exact Record Omission in Delta Attention*** (arXiv 2609.06872), `github.com/vishrmsh/delta-attention-
  record-omission` at commit `fda16ca584af3b86f1a10be881fc0a085f1d6e4d`. The repository has no licence file; its two
  manifests are read from the user's clone and are not included. `unwrite/ramesh_kimi_cohort.py` follows the token
  plan and probes of its `kda_followup/run.py`.
- **flash-linear-attention** 0.5.2 (MIT) and **transformers** (Apache License 2.0) are installed from PyPI.

## 2. Data

- **TOFU** (MIT), `locuslab/TOFU` at revision `324592d84ae4f482ac7249b9285c2ecdb53e3a68`. The manifests in `runs/`
  hold indices into its files.
- **KVEraser datasets**, `Graph-COM/KVEraser` on Hugging Face at revisions `54c2dc02304290e706a029443665c6b26af4ad7c`
  and `7bb2c5b2f11c8d030a6911bb86ab14996837e043`. The dataset card names no licence; no item is included.

## 3. Models

GLA 340M, GDN 340M and GDN 1.3B (`m-a-p`), and Qwen3.5-4B-Base, Qwen3.5-4B and Qwen3.5-9B-Base (`Qwen`), at the
revisions in `docs/data.md`. Their weights are obtained by the user under the licence of each repository.

## 4. Settings of the baselines

- **Subtraction and propagation** follow Ramesh: the difference saved at the record is subtracted at deletion, or
  carried through the later transitions of the record-present run first.
- **Attention masking, masking + propagation** (hybrid models) follow Ramesh; **delete-and-shift** and
  **instruction-only forgetting** follow KVEraser (its forget prompt with the record quoted).
- **KVEraser editors**: a LoRA of rank 16 (alpha 32, dropout 0) on the `q/k/v/o` projections of the attention layers and
  on all MLP projections; pre-training on 72,000 Wikipedia span-erasure samples (one epoch, AdamW, learning rate 1e-5,
  weight decay 0.01, gradient clipping 1.0, accumulation 8), then fine-tuning on 11,491 task samples (accumulation 1,
  from the pre-trained adapter with a new optimizer), seed 42.

## 5. Figure in the README

`assets/overview.png` is Figure 1 of the paper. The user and the assistant are Microsoft Fluent Emoji (MIT License,
Copyright (c) Microsoft Corporation), with the colours of the user's top and hair and of the robot's lamps changed. The licence
text is in `third_party/FluentEmoji-LICENSE`.
