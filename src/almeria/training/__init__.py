"""Training infrastructure for the Almería baseline benchmark.

Public API:

- :class:`AlmeriaSegmentationModule` — PyTorch Lightning module that wraps
  any registered baseline (from :mod:`almeria.models`) with a binary
  segmentation training loop, IoU + F1 metrics, AdamW optimizer, and a
  cosine LR schedule.
- :class:`TrainingConfig` — Pydantic-validated YAML config loader.
- :func:`load_config` — convenience loader function.
"""

from almeria.training.config import TrainingConfig, load_config
from almeria.training.module import AlmeriaSegmentationModule

__all__ = ["AlmeriaSegmentationModule", "TrainingConfig", "load_config"]
