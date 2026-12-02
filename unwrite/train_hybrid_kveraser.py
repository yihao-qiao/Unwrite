"""Train a KVEraser LoRA eraser on Qwen3.5-4B (E1: KVEraser alone; E2: the attention side of a pairing with Unwrite).

Follows KVEraser's `pretrain.py`, `finetune.py` and `kveraser/training.py` (github.com/Graph-COM/KVEraser, f6209d4,
read, not run): one epoch, batch size 1, AdamW (lr 1e-5, weight decay 0.01), gradient clipping at 1.0, gradient
accumulation 8 for pre-training and 1 for fine-tuning, seed 42; pre-training shuffles the 72,000 Wikipedia
span-erasure samples by sha1("seed:epoch"), fine-tuning concatenates the task training splits in the manifest's
`finetune_order` and shuffles them with random.Random(seed). Fine-tuning starts from the pre-trained adapter of the
same eraser with a fresh optimizer. The data are the published Parquet files (text with character spans), read from
`--data-root` and checked against the manifest's SHA-256 and row counts. The forward computation is
`hybrid_kveraser.sample_loss`.

Departures, none of which changes the computation: the run saves the adapter, the optimizer and its position at an
accumulation boundary every `--save-every` samples or `--save-seconds` seconds and resumes from them; a resumed run
must have the same configuration; the model stays in eval mode (LoRA dropout is 0, so train mode would change nothing); the cross-entropy is
taken in float32; pre-training validation uses the first `--max-validation` of its 8,000 rows, fine-tuning all of its
rows, with the loss also reported per dataset.
"""
import argparse
import hashlib
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

import hybrid_kveraser as hk
import hybrid_state as hs
import run_hybrid_retraction as hr

logger = logging.getLogger(__name__)

PREFIX = "qwen3_8b/v1"
PRETRAIN = "pretrain/wiki/span"
Row = Tuple[str, Dict[str, Any]]  # (dataset, record)


def load_split(root: Path, manifest: Dict[str, Any], dataset: str, split: str) -> List[Dict[str, Any]]:
    """Rows of one split in shard order, after checking size, SHA-256 and row count against the manifest."""
    import pyarrow.parquet as pq
    rows: List[Dict[str, Any]] = []
    for entry in sorted(manifest["datasets"][dataset][split], key=lambda e: e["path"]):
        path = root / entry["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.stat().st_size != entry["bytes"] or digest != entry["sha256"]:
            raise ValueError(f"{path}: size or SHA-256 differs from the manifest")
        table = pq.read_table(path)
        if table.num_rows != entry["rows"]:
            raise ValueError(f"{path}: {table.num_rows} rows, manifest says {entry['rows']}")
        rows += table.to_pylist()
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{dataset}/{split}: duplicate ids")
    return rows


def pretrain_order(count: int, seed: int, epoch: int) -> List[int]:
    """`epoch_sample_order` of KVEraser's pretrain.py."""
    digest = hashlib.sha1(f"{seed}:{epoch}".encode("utf-8")).digest()
    indices = list(range(count))
    random.Random(int.from_bytes(digest[:8], byteorder="big")).shuffle(indices)
    return indices


def finetune_order(count: int, seed: int, epoch: int) -> List[int]:
    """`epoch_sample_order` of KVEraser's finetune.py."""
    rng = random.Random(seed)
    indices: List[int] = []
    for _ in range(epoch):
        indices = list(range(count))
        rng.shuffle(indices)
    return indices


def samples_for(root: Path, stage: str) -> Dict[str, List[Row]]:
    manifest = json.loads((root / PREFIX / "manifest.json").read_text())
    if manifest["format"] != PREFIX:
        raise ValueError("Unexpected data format")
    names = [PRETRAIN] if stage == "pretrain" else list(manifest["finetune_order"])
    return {split: [(name, row) for name in names for row in load_split(root, manifest, name, split)]
            for split in ("train", "validation")}


def load_adapter(peft_model: Any, path: Path) -> None:
    """Load adapter weights and fail on any key that does not match or on an adapter that is still zero."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    result = set_peft_model_state_dict(peft_model, load_file(str(path)))
    missing = [k for k in result.missing_keys if ".lora_" in k]
    if result.unexpected_keys or missing:
        raise ValueError(f"Adapter {path} does not match: unexpected {result.unexpected_keys[:3]}, missing {missing[:3]}")
    norm = sum(float(p.norm()) for n, p in peft_model.named_parameters() if "lora_B" in n)
    if not norm > 0:
        raise ValueError(f"Adapter {path} has an all-zero lora_B")


def check_init(init: Path, variant: str) -> None:
    """The fine-tuning start must be a finished pre-training run of the same eraser."""
    config = json.loads((init.parent / "run_config.json").read_text())
    if config.get("stage") != "pretrain" or config.get("variant") != variant:
        raise ValueError(f"{init} is from stage {config.get('stage')}, eraser {config.get('variant')}; "
                         f"expected a pre-training run of {variant}")
    if not (init / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(init / "adapter_model.safetensors")


def save_checkpoint(path: Path, peft_model: Any, optimizer: torch.optim.Optimizer, done: int, losses: List[float],
                    norms: List[float]) -> None:
    from peft import get_peft_model_state_dict
    tmp = path.with_suffix(".tmp")
    torch.save({"adapter": get_peft_model_state_dict(peft_model), "optimizer": optimizer.state_dict(),
                "done": done, "losses": losses, "norms": norms}, tmp)
    tmp.replace(path)


def train(runner: hs.HybridRunner, peft_model: Any, tokenizer: Any, rows: List[Row], order: List[int], variant: str,
          accum: int, output: Path, lr: float = 1e-5, weight_decay: float = 0.01, clip: float = 1.0,
          save_every: int = 400, save_seconds: float = 600.0, stop_after: Optional[int] = None) -> Dict[str, Any]:
    """The training loop of KVEraser's `train_epoch`, resumable from `output/checkpoint.pt`.

    `stop_after` ends the run after that many samples (at a saved boundary), to test resuming.
    """
    parameters = [p for n, p in peft_model.named_parameters() if ".lora_" in n]
    if not parameters or any(p.requires_grad for n, p in peft_model.named_parameters() if ".lora_" not in n):
        raise ValueError("Only the LoRA parameters may be trainable")
    for p in parameters:
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    checkpoint = output / "checkpoint.pt"
    done, losses, norms = 0, [], []
    if checkpoint.exists():
        from peft import set_peft_model_state_dict
        saved = torch.load(checkpoint, map_location=parameters[0].device, weights_only=False)
        result = set_peft_model_state_dict(peft_model, saved["adapter"])
        if result.unexpected_keys or [k for k in result.missing_keys if ".lora_" in k]:
            raise ValueError("Checkpoint adapter does not match the model")
        optimizer.load_state_dict(saved["optimizer"])
        done, losses, norms = saved["done"], saved["losses"], saved["norms"]
        logger.info("resumed after %d of %d samples", done, len(order))
    peft_model.eval()  # LoRA dropout is 0; the reference's train mode changes nothing
    optimizer.zero_grad(set_to_none=True)
    tick = last_save = time.perf_counter()
    for position in range(done, len(order)):
        group_start = position // accum * accum
        group_end = min(group_start + accum, len(order))
        encoded = hk.encode(tokenizer, rows[order[position]][1])
        loss = hk.sample_loss(runner, peft_model, encoded, variant)
        value = float(loss.detach())
        if not math.isfinite(value):
            raise FloatingPointError(f"Non-finite loss for sample {encoded['id']}")
        (loss / (group_end - group_start)).backward()  # outside `disable_adapter`, where LoRA grads would be dropped
        losses.append(value)
        if position + 1 == group_end:
            norms.append(float(torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            last = position + 1 == len(order) or (stop_after is not None and position + 1 >= stop_after)
            if last or (position + 1) % save_every == 0 or time.perf_counter() - last_save > save_seconds:
                save_checkpoint(checkpoint, peft_model, optimizer, position + 1, losses, norms)
                last_save = time.perf_counter()
            if stop_after is not None and position + 1 >= stop_after:
                return {"done": position + 1, "losses": losses, "norms": norms}
        if (position + 1) % 50 == 0:
            recent = losses[-50:]
            logger.info("%d/%d samples, loss %.4f (last 50), grad norm %.3g (last step), %.2f s/sample, peak %.1f GiB",
                        position + 1, len(order), sum(recent) / len(recent), norms[-1] if norms else float("nan"),
                        (time.perf_counter() - tick) / 50,
                        torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0)
            tick = time.perf_counter()
    return {"done": len(order), "losses": losses, "norms": norms}


def validate(runner: hs.HybridRunner, peft_model: Any, tokenizer: Any, rows: List[Row], variant: str) -> Dict[str, Any]:
    by_dataset: Dict[str, List[float]] = {}
    with torch.no_grad():
        for name, row in rows:
            by_dataset.setdefault(name, []).append(float(hk.sample_loss(runner, peft_model, hk.encode(tokenizer, row), variant)))
    values = [v for vs in by_dataset.values() for v in vs]
    return {"validation_loss": sum(values) / len(values), "validation_samples": len(values),
            "per_dataset": {name: {"loss": sum(vs) / len(vs), "samples": len(vs)} for name, vs in by_dataset.items()}}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local Qwen3.5-4B snapshot")
    parser.add_argument("--data-root", type=Path, required=True, help="Directory holding qwen3_8b/v1/")
    parser.add_argument("--stage", choices=["pretrain", "finetune"], required=True)
    parser.add_argument("--variant", choices=["e1", "e2"], required=True)
    parser.add_argument("--init", type=Path, help="Pre-trained adapter directory of the same eraser (fine-tuning)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--accum", type=int, help="Default 8 (pretrain) or 1 (finetune)")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-validation", type=int, help="Default 1000 for pre-training, all for fine-tuning")
    parser.add_argument("--save-every", type=int, default=400)
    parser.add_argument("--save-seconds", type=float, default=600.0)
    parser.add_argument("--kernels", choices=["torch"], default="torch", help="Only the checked PyTorch kernels")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if (args.output / "metrics.json").exists():  # the run has already finished
        logger.info("%s already finished; nothing to do", args.output)
        return
    accum = args.accum or (8 if args.stage == "pretrain" else 1)
    max_validation = args.max_validation if args.max_validation else (1000 if args.stage == "pretrain" else None)
    if args.stage == "finetune":
        if args.init is None:
            parser.error("--init is required for fine-tuning")
        check_init(args.init, args.variant)
    if args.save_every % accum:
        parser.error("--save-every must be a multiple of the accumulation steps")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    import peft
    import transformers
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(accum=accum, max_validation=max_validation, lora_rank=hk.LORA_RANK, lora_alpha=hk.LORA_ALPHA,
                  target_pattern=hk.TARGET_PATTERN,
                  peft=peft.__version__, transformers=transformers.__version__, torch=torch.__version__,
                  dtype="bf16 backbone, fp32 adapter, fp32 cross-entropy")
    args.output.mkdir(parents=True, exist_ok=True)
    previous = args.output / "run_config.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        changed = sorted(k for k in set(old) | set(config) if k not in ("train_samples", "trainable_parameters", "lora_modules")
                         and old.get(k) != config.get(k))
        if changed:
            raise ValueError(f"Output directory holds a run with a different configuration: {changed}")

    data = samples_for(args.data_root, args.stage)
    order = (pretrain_order if args.stage == "pretrain" else finetune_order)(len(data["train"]), args.seed, 1)
    order = order[:args.max_samples] if args.max_samples else order
    model, tokenizer = hr.load_model(args.model, torch.bfloat16, args.device, args.kernels)
    if tokenizer.eos_token != "<|im_end|>":
        raise ValueError(f"Unexpected end token {tokenizer.eos_token!r}")
    runner = hs.HybridRunner(model)
    peft_model = hk.attach(model, trainable=True)
    modules = hk.lora_modules(peft_model)
    expected = 4 * len(runner.attention_ids) + 3 * (len(runner.attention_ids) + len(runner.linear_ids))
    if len(modules) != expected or any("visual" in m or "mtp" in m for m in modules):
        raise ValueError(f"{len(modules)} LoRA modules, expected {expected} in the language model: {modules[:4]}")
    if args.init is not None:
        load_adapter(peft_model, args.init / "adapter_model.safetensors")
    config.update(train_samples=len(order), lora_modules=len(modules),
                  trainable_parameters=sum(p.numel() for n, p in peft_model.named_parameters() if ".lora_" in n))
    hr.save(previous, config)
    logger.info("%d LoRA modules, %d trainable parameters, %d training samples", len(modules),
                config["trainable_parameters"], len(order))

    result = train(runner, peft_model, tokenizer, data["train"], order, args.variant, accum, args.output, args.lr,
                   args.weight_decay, args.clip, args.save_every, args.save_seconds)
    peft_model.save_pretrained(args.output / "adapter")
    validation = data["validation"][:max_validation] if max_validation else data["validation"]
    metrics = {"train_loss": sum(result["losses"]) / len(result["losses"]), "train_samples": len(result["losses"]),
               "optimizer_steps": len(result["norms"]), **validate(runner, peft_model, tokenizer, validation, args.variant)}
    hr.save(args.output / "metrics.json", metrics)
    logger.info("done: train loss %.4f, validation loss %.4f on %d samples; per dataset %s", metrics["train_loss"],
                metrics["validation_loss"], metrics["validation_samples"],
                {k: round(v["loss"], 4) for k, v in metrics["per_dataset"].items()})


if __name__ == "__main__":
    main()
