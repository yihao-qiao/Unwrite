# <img src="assets/logo.svg" height="32" alt=""> Unwrite: Deleting Records from Linear Attention Memory without Replay

[![arXiv](https://img.shields.io/badge/-arXiv%202612.04321-lightgrey?style=social&logo=arxiv)](https://arxiv.org/abs/2612.04321)
[![Project Page](https://img.shields.io/badge/-Project%20Page-lightgrey?style=social&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxNiAxNiI%2BPGcgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMCwwKSBzY2FsZSgxLjApIiBmaWxsPSJub25lIiBzdHJva2U9IiMzMzMzMzMiIHN0cm9rZS13aWR0aD0iMS40IiBzdHJva2UtbGluZWNhcD0icm91bmQiPjxjaXJjbGUgY3g9IjgiIGN5PSI4IiByPSI2LjYiLz48ZWxsaXBzZSBjeD0iOCIgY3k9IjgiIHJ4PSIyLjkiIHJ5PSI2LjYiLz48cGF0aCBkPSJNMS40IDhIMTQuNk0yLjYgNC42SDEzLjRNMi42IDExLjRIMTMuNCIvPjwvZz48L3N2Zz4%3D)](https://yihao-qiao.github.io/Unwrite/)

This is the implementation of Unwrite and of the experiments listed in `docs/reproducing.md`. Unwrite keeps, for each
record that may later be deleted, a second row of the batch that never read the record, advances it with the model's
own forward step, and stores its difference from the record-present state at a fixed rank. The core is the truncation
and deletion in `unwrite/evaluate_linear_attention_tofu.py` (`truncate_rows`, `truncate_worlds`, `settle`) and, on
hybrid models, `unwrite/hybrid_state.py` and `unwrite/hybrid_chunked.py`.

<p align="center"><img src="assets/overview.png" width="860" alt="Deleting a message from softmax attention and from linear attention"></p>

## Install

The recurrent models (GLA, Gated DeltaNet) and the Qwen3.5 hybrids run in two environments:

```bash
uv sync --project envs/linear     # GLA 340M, GDN 340M, GDN 1.3B; manifests and table scripts
uv sync --project envs/qwen35     # Qwen3.5-4B, Qwen3.5-4B-Base, Qwen3.5-9B-Base and the KVEraser editors
```

## Quick start

The checks build small randomly initialised Qwen3.5 models and run on CPU in about two minutes:

```bash
source envs/qwen35/.venv/bin/activate
python unwrite/check_hybrid_state.py
python unwrite/check_hybrid_chunked.py
python unwrite/forcing_span.py --self-check
```

## Data

`docs/data.md` gives the commands that download TOFU and the KVEraser needle data at pinned revisions, the model
snapshots, OpenUnlearning and the manifests of Ramesh's repository. `runs/` holds the fixed TOFU manifests and the
configuration selected on calibration contexts. Every dataset, model and third-party file is obtained by the user
under its own licence.

## Reproducing the tables

Each experiment script writes one run directory under `results/`, and the scripts in `paper_tables/` write the
tables and figure data:

```bash
python unwrite/run_formal_retraction.py --model <snapshot> --split test --intervals 1:16:64:256 \
    --output results/formal_test_gla340m
python paper_tables/make_tables_tofu.py --results results --out tables
```

`docs/reproducing.md` lists the runs, scripts and outputs of every table and figure. `docs/method_to_code.md` maps
the paper to the code.

## Citation

```bibtex
@article{qiao2026unwrite,
  title   = {Unwrite: Deleting Records from Linear Attention Memory without Replay},
  author  = {Qiao, Yihao and Hu, Sihao},
  journal = {arXiv preprint arXiv:2612.04321},
  year    = {2026}
}
```

## License

The code is released under the MIT License (`LICENSE`). Upstream code, data and model weights keep their own
licences, listed in `docs/third_party.md`.
