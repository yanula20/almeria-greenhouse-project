"""
scripts/train.py
================

Train one Almería greenhouse-detection baseline.

The script is intentionally model-agnostic: it loads a YAML config from
``experiments/baselines/<name>/config.yaml``, builds the corresponding
``AlmeriaSegmentationModule``, wires up DataLoaders for the train and
val splits, and hands everything to PyTorch Lightning's ``Trainer``.
W&B logging, checkpointing, early stopping, and LR monitoring are all
attached automatically. Adding a fourth baseline never touches this
file — it only adds a new YAML config and (if needed) a new model
wrapper under :mod:`almeria.models`.

Usage
-----
::

    # Full training run
    python scripts/train.py --baseline s2_unet

    # 1-epoch smoke test (4 train + 4 val batches; cheap end-to-end check)
    python scripts/train.py --baseline s2_unet --smoke

    # Override the config path explicitly
    python scripts/train.py --baseline s2_unet \\
        --config experiments/baselines/s2_unet/config_v2.yaml

Inside Docker via the Makefile this is just::

    make train BASELINE=s2_unet
    make smoke
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# Disable cuDNN at runtime — host-side issue on baylan.
#
# We've tried: nvidia/cuda base + Python 3.12 + matched torch, the
# pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime base (where torch + cuDNN +
# CUDA are version-matched by construction), explicit LD_LIBRARY_PATH for
# CUDA libs, and single-GPU passthrough via device_ids/CUDA_VISIBLE_DEVICES.
# Every variant still fails with CUDNN_STATUS_NOT_INITIALIZED on the first
# convolution. The failure is consistent across base images, so it's not a
# version mismatch — it's at the kernel-module / NVIDIA-Container-Toolkit /
# driver-state layer on the host. Fixing it requires sysadmin access.
#
# Workaround: disable cuDNN entirely. PyTorch falls back to native CUDA
# convolution kernels. The math is identical; training is ~2-3x slower but
# correct. Acceptable for a 3-baseline benchmark.
torch.backends.cudnn.enabled = False

# Enable TF32 matrix math on Ampere+ Tensor Cores.
# PyTorch defaults to FP32 for matmuls which leaves performance on the table
# on Ampere (RTX A6000 is Ampere, sm_86). 'high' uses TF32 — a 19-bit
# mantissa, 8-bit exponent format that's ~2-3x faster than FP32 and accurate
# enough that segmentation IoU is indistinguishable from FP32 within
# stochastic variation. PyTorch warns at startup if this isn't set.
torch.set_float32_matmul_precision("high")

import lightning.pytorch as pl
import yaml
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import DataLoader

from almeria.config import settings
from almeria.data import AlmeriaPatchDataset
from almeria.training import AlmeriaSegmentationModule, load_config


# ---------------------------------------------------------------------------
# CLI parsing
# ---------------------------------------------------------------------------

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="train.py",
        description=(
            "Train one Almería baseline. See "
            "experiments/baselines/<name>/config.yaml for per-baseline settings."
        ),
    )
    parser.add_argument(
        "--baseline",
        required=True,
        type=str,
        help=(
            "Name of the baseline; must match a directory under "
            "experiments/baselines/."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Explicit config.yaml path. Default: "
            "$ALMERIA_PROJECT_ROOT/experiments/baselines/<baseline>/config.yaml"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Override the config seed (seed sweep). The run id gets an "
            "_s<seed> suffix so seed runs never shadow the reference run."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Smoke test: 1 epoch, 4 train + 4 val batches. End-to-end "
            "sanity check that everything wires up correctly."
        ),
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_config_path(args: argparse.Namespace) -> Path:
    if args.config is not None:
        return args.config
    return (
        settings.project_root
        / "experiments"
        / "baselines"
        / args.baseline
        / "config.yaml"
    )


def _make_run_id(config_name: str) -> str:
    """Timestamp-prefixed run id used for output paths and W&B run names."""
    return f"{datetime.utcnow().strftime('%Y-%m-%dT%H%M%S')}_{config_name}"


def _build_dataloaders(
    config,
) -> tuple[DataLoader, DataLoader]:
    train_ds = AlmeriaPatchDataset(
        split="train", aerial_size=config.data.aerial_size
    )
    val_ds = AlmeriaPatchDataset(
        split="val", aerial_size=config.data.aerial_size
    )

    # pin_memory is forced OFF on this host. The configured value
    # (config.data.pin_memory) is ignored because the host's CUDA driver
    # rejects page-locked memory allocations from inside Docker with
    # "CUDA error: invalid argument". This is the same host-side issue
    # cluster as the cuDNN init failure documented at the top of this file.
    # Performance impact: marginal slowdown on the CPU→GPU transfer leg.
    pin_memory = False

    train_loader = DataLoader(
        train_ds,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=config.data.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=pin_memory,
        persistent_workers=config.data.num_workers > 0,
    )
    return train_loader, val_loader


def _build_callbacks(output_dir: Path) -> list:
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return [
        ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename="best-epoch{epoch:02d}-iou{val_iou:.4f}",
            monitor="val_iou",
            mode="max",
            save_top_k=3,
            save_last=True,
            auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval="epoch"),
        EarlyStopping(
            monitor="val_iou",
            mode="max",
            patience=10,
            verbose=True,
        ),
    ]


def _build_logger(config, run_id: str, output_dir: Path) -> WandbLogger:
    wandb_project = os.environ.get(
        "WANDB_PROJECT", "almeria-greenhouse-baselines"
    )
    return WandbLogger(
        project=wandb_project,
        group=config.wandb.group,
        name=run_id,
        tags=config.wandb.tags,
        save_dir=str(output_dir),
        config=config.model_dump(),
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # ---- Resolve and load config -------------------------------------
    config_path = _resolve_config_path(args)
    if not config_path.exists():
        print(f"ERROR: config not found: {config_path}", file=sys.stderr)
        return 1
    config = load_config(config_path)

    run_name = config.name
    if args.seed is not None:
        config = config.model_copy(update={"seed": args.seed})
        config.wandb.tags.append(f"seed{args.seed}")
        run_name = f"{config.name}_s{args.seed}"

    # ---- Reproducibility ---------------------------------------------
    pl.seed_everything(config.seed, workers=True)

    # ---- Output / run id ---------------------------------------------
    run_id = _make_run_id(run_name)
    output_dir = settings.project_root / "outputs" / "baselines" / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot the resolved config alongside the checkpoints so the
    # exact configuration that produced a model is recoverable from
    # disk alone, without rerunning from the YAML.
    (output_dir / "config_resolved.yaml").write_text(
        yaml.safe_dump(config.model_dump(), sort_keys=False)
    )

    # ---- DataLoaders -------------------------------------------------
    train_loader, val_loader = _build_dataloaders(config)
    print(
        f"DataLoaders: train={len(train_loader.dataset):,} patches in "
        f"{len(train_loader)} batches; "
        f"val={len(val_loader.dataset):,} patches in "
        f"{len(val_loader)} batches."
    )

    # ---- Module -------------------------------------------------------
    module = AlmeriaSegmentationModule(config)
    n_params = sum(p.numel() for p in module.model.parameters())
    n_train = sum(p.numel() for p in module.model.parameters() if p.requires_grad)
    print(f"Model: {config.model.name}  ({n_params:,} parameters, "
          f"{n_train:,} trainable)")

    # ---- Logger + callbacks ------------------------------------------
    wandb_logger = _build_logger(config, run_id, output_dir)
    callbacks = _build_callbacks(output_dir)

    # ---- Trainer -----------------------------------------------------
    trainer_kwargs = dict(
        max_epochs=config.training.max_epochs,
        precision=config.training.precision,
        gradient_clip_val=config.training.gradient_clip_val,
        accumulate_grad_batches=config.training.accumulate_grad_batches,
        log_every_n_steps=config.training.log_every_n_steps,
        check_val_every_n_epoch=config.training.check_val_every_n_epoch,
        deterministic=config.training.deterministic,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,                              # single A6000 is plenty
        logger=wandb_logger,
        callbacks=callbacks,
        default_root_dir=str(output_dir),
    )

    if args.smoke:
        trainer_kwargs.update(
            max_epochs=1,
            limit_train_batches=4,
            limit_val_batches=4,
        )
        print("SMOKE MODE: 1 epoch, 4 train batches, 4 val batches.")

    print(f"\n=== Training {config.name} ===")
    print(f"  config:     {config_path}")
    print(f"  output dir: {output_dir}")
    print(f"  run id:     {run_id}")
    print()

    trainer = pl.Trainer(**trainer_kwargs)
    trainer.fit(module, train_loader, val_loader)

    print()
    print(f"Training complete.")
    if trainer.checkpoint_callback is not None:
        print(f"Best checkpoint: {trainer.checkpoint_callback.best_model_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
