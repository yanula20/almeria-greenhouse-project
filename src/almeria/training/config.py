"""
src/almeria/training/config.py
==============================

Pydantic-validated configuration for a single baseline training run.

Each baseline lives under ``experiments/baselines/<name>/config.yaml`` and
follows this schema:

.. code-block:: yaml

    name: pnoa_unet                 # human-readable identifier, used as W&B run name prefix
    description: PNOA-only U-Net baseline

    model:
      name: pnoa_unet               # must match a name registered in almeria.models
      kwargs:                       # passed verbatim to the model constructor
        encoder_name: resnet18
        encoder_weights: imagenet
        encoder_depth: 5

    data:
      aerial_size: 512              # spatial size of aerial+mask tensors
      batch_size: 16
      num_workers: 8
      pin_memory: true

    training:
      max_epochs: 50
      precision: bf16-mixed         # PyTorch Lightning precision string
      gradient_clip_val: 1.0
      accumulate_grad_batches: 1

    optimizer:
      lr: 1.0e-3
      weight_decay: 1.0e-4

    scheduler:
      T_max: 50                     # cosine schedule total steps (typically == max_epochs)
      eta_min: 1.0e-6               # final LR

    loss:
      pos_weight: null              # null = unweighted BCE; positive number = upweight positives

    wandb:
      group: pnoa_unet              # W&B group; one project, baselines as groups
      tags:
        - baseline
        - pnoa-only

    seed: 42

Missing fields fall back to sensible defaults declared below.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Sub-schemas
# ---------------------------------------------------------------------------

class ModelConfig(BaseModel):
    """Model section of a baseline config."""

    name: str = Field(..., description="Registered model name in almeria.models.")
    kwargs: dict = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")


class DataConfig(BaseModel):
    """DataLoader / Dataset settings."""

    aerial_size: int = 512
    batch_size: int = 16
    num_workers: int = 8
    pin_memory: bool = True

    model_config = ConfigDict(extra="forbid")


class TrainingControlConfig(BaseModel):
    """PyTorch Lightning Trainer settings (subset we expose to YAML)."""

    max_epochs: int = 50
    precision: str = "bf16-mixed"
    gradient_clip_val: Optional[float] = 1.0
    accumulate_grad_batches: int = 1
    log_every_n_steps: int = 10
    check_val_every_n_epoch: int = 1
    deterministic: bool = False

    model_config = ConfigDict(extra="forbid")


class OptimizerConfig(BaseModel):
    """AdamW hyperparameters."""

    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    betas: tuple[float, float] = (0.9, 0.999)
    # Partial fine-tuning only: learning rate for the unfrozen encoder
    # blocks. None = one learning rate (``lr``) for every trainable param.
    encoder_lr: Optional[float] = None

    model_config = ConfigDict(extra="forbid")


class SchedulerConfig(BaseModel):
    """CosineAnnealingLR hyperparameters."""

    T_max: int = 50
    eta_min: float = 1.0e-6

    model_config = ConfigDict(extra="forbid")


class LossConfig(BaseModel):
    """Binary cross-entropy loss settings."""

    pos_weight: Optional[float] = None  # null/None = unweighted BCE

    model_config = ConfigDict(extra="forbid")


class WandbConfig(BaseModel):
    """W&B logger settings. Project comes from $WANDB_PROJECT env var."""

    group: str
    tags: list[str] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Top-level schema
# ---------------------------------------------------------------------------

class TrainingConfig(BaseModel):
    """Full training-run configuration for one baseline."""

    name: str
    description: str = ""
    seed: int = 42

    model: ModelConfig
    data: DataConfig = Field(default_factory=DataConfig)
    training: TrainingControlConfig = Field(default_factory=TrainingControlConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    wandb: WandbConfig

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_config(path: str | Path) -> TrainingConfig:
    """Load and validate a baseline YAML config.

    Parameters
    ----------
    path : str or Path
        Path to ``config.yaml``. Either an absolute path or one relative
        to the current working directory.

    Returns
    -------
    TrainingConfig
        A fully-validated, type-safe config object. Any unknown YAML field
        raises a :class:`pydantic.ValidationError` so typos surface
        immediately instead of being silently ignored.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open() as f:
        data = yaml.safe_load(f)
    return TrainingConfig.model_validate(data)
