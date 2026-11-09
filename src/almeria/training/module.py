"""
src/almeria/training/module.py
==============================

PyTorch Lightning ``LightningModule`` that wraps any registered Almería
baseline with a complete binary segmentation training loop.

Components:

- **Model**       — built from ``almeria.models.build(name, **kwargs)`` per
                    the config's ``model`` section.
- **Loss**        — ``BCEWithLogitsLoss`` (numerically stable; expects
                    raw logits). Optional ``pos_weight`` to compensate
                    for class imbalance.
- **Metrics**     — per-stage ``BinaryJaccardIndex`` (foreground-only IoU on
                    the greenhouse class -- NOT a mean over classes) and
                    ``BinaryF1Score`` from ``torchmetrics``. Predictions
                    are binarised at the 0.5 sigmoid threshold.
- **Optimizer**   — ``AdamW``.
- **Scheduler**   — ``CosineAnnealingLR``.

The module is model-agnostic at the Lightning level: it calls
``self.model(batch)`` and the wrapper inside ``almeria.models`` decides
which keys of the batch dict it consumes. To add a fourth baseline, you
write a new model wrapper and a new YAML config — no change to this
module.

Spatial-resolution policy
-------------------------
Different baselines produce logits at different resolutions (S2 U-Net
outputs 64×64, the others output 512×512). For consistent loss and
metric reporting across baselines, this module **upsamples logits to
the mask resolution** via bilinear interpolation before computing loss
and metrics. This intentionally penalises low-resolution baselines for
not predicting at high resolution — the methodologically honest thing
for a cross-resolution benchmark.
"""

from __future__ import annotations

from typing import Optional

import lightning.pytorch as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.classification import BinaryF1Score, BinaryJaccardIndex

from almeria.models import build as build_model
from almeria.training.config import TrainingConfig


# ---------------------------------------------------------------------------
# Lightning module
# ---------------------------------------------------------------------------

class AlmeriaSegmentationModule(pl.LightningModule):
    """Binary segmentation training loop for the Almería baseline benchmark."""

    def __init__(self, config: TrainingConfig) -> None:
        super().__init__()

        # Save the entire config so Lightning's checkpoints embed the run
        # config and W&B's hparams panel shows every setting.
        self.save_hyperparameters(config.model_dump())

        self.config = config

        # ---- Model ----
        self.model = build_model(config.model.name, **config.model.kwargs)

        # ---- Loss ----
        # BCEWithLogitsLoss expects raw logits. pos_weight (if set) lets us
        # upweight the positive class — useful if the dataset is imbalanced;
        # greenhouse is ~50 % of training pixels, so unweighted BCE is fine, but
        # the option exists in the config schema for completeness.
        pos_weight = (
            torch.tensor(config.loss.pos_weight)
            if config.loss.pos_weight is not None
            else None
        )
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        # ---- Metrics ----
        # One instance per stage so train/val/test states never bleed
        # into each other. torchmetrics handles distributed reduction
        # automatically when running with Lightning's multi-GPU support.
        self.train_iou = BinaryJaccardIndex(threshold=0.5)
        self.val_iou   = BinaryJaccardIndex(threshold=0.5)
        self.test_iou  = BinaryJaccardIndex(threshold=0.5)

        self.train_f1 = BinaryF1Score(threshold=0.5)
        self.val_f1   = BinaryF1Score(threshold=0.5)
        self.test_f1  = BinaryF1Score(threshold=0.5)

    # ------- forward ------------------------------------------------------

    def forward(self, batch: dict) -> torch.Tensor:
        """Model-agnostic forward: delegates to the wrapper class."""
        return self.model(batch)

    # ------- shared step --------------------------------------------------

    def _shared_step(
        self,
        batch: dict,
        stage: str,
    ) -> torch.Tensor:
        """Run forward, resize logits to mask resolution, compute loss + metrics."""
        logits = self.model(batch)            # (B, 1, H_out, W_out)
        target = batch["mask"]                # (B, 1, H_mask, W_mask), float {0, 1}

        # Align spatial resolution. S2 U-Net outputs 64×64 logits but the
        # mask is at aerial_size (typically 512); bilinearly upsample so
        # all baselines are scored at the same resolution.
        if logits.shape[-2:] != target.shape[-2:]:
            logits = F.interpolate(
                logits,
                size=target.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        loss = self.loss_fn(logits, target)

        # Update metrics — torchmetrics expects probability or binary preds
        # (depending on the metric). For these binary metrics with threshold,
        # we can pass either logits (after sigmoid) or already-binarised preds;
        # passing sigmoid(logits) is the conventional choice.
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            iou_metric = getattr(self, f"{stage}_iou")
            f1_metric  = getattr(self, f"{stage}_f1")
            iou_metric.update(probs, target.int())
            f1_metric.update(probs, target.int())

        return loss

    # ------- step hooks ---------------------------------------------------

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss = self._shared_step(batch, "train")
        # Log per-step train loss for the W&B step plot.
        self.log("train_loss", loss, on_step=True, on_epoch=True,
                 prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss = self._shared_step(batch, "val")
        self.log("val_loss", loss, on_step=False, on_epoch=True,
                 prog_bar=True, sync_dist=True)
        return loss

    def test_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss = self._shared_step(batch, "test")
        self.log("test_loss", loss, on_step=False, on_epoch=True,
                 sync_dist=True)
        return loss

    # ------- epoch-end metric reporting -----------------------------------

    def on_train_epoch_end(self) -> None:
        self.log("train_iou", self.train_iou.compute(), prog_bar=True, sync_dist=True)
        self.log("train_f1",  self.train_f1.compute(),  prog_bar=False, sync_dist=True)
        self.train_iou.reset()
        self.train_f1.reset()

    def on_validation_epoch_end(self) -> None:
        self.log("val_iou", self.val_iou.compute(), prog_bar=True, sync_dist=True)
        self.log("val_f1",  self.val_f1.compute(),  prog_bar=False, sync_dist=True)
        self.val_iou.reset()
        self.val_f1.reset()

    def on_test_epoch_end(self) -> None:
        self.log("test_iou", self.test_iou.compute(), sync_dist=True)
        self.log("test_f1",  self.test_f1.compute(),  sync_dist=True)
        self.test_iou.reset()
        self.test_f1.reset()

    # ------- optimizer / scheduler ----------------------------------------

    def configure_optimizers(self) -> dict:
        # Two learning rates when partially fine-tuning a foundation model:
        # the unfrozen encoder blocks ("backbone.*") get encoder_lr, the
        # head keeps lr. Otherwise one group, exactly as before.
        oc = self.config.optimizer
        if oc.encoder_lr is None:
            params = self.model.parameters()
        else:
            enc = [p for n, p in self.model.named_parameters()
                   if p.requires_grad and n.startswith("backbone.")]
            rest = [p for n, p in self.model.named_parameters()
                    if p.requires_grad and not n.startswith("backbone.")]
            params = [{"params": enc, "lr": oc.encoder_lr},
                      {"params": rest, "lr": oc.lr}]
        opt = torch.optim.AdamW(
            params,
            lr=self.config.optimizer.lr,
            weight_decay=self.config.optimizer.weight_decay,
            betas=self.config.optimizer.betas,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,
            T_max=self.config.scheduler.T_max,
            eta_min=self.config.scheduler.eta_min,
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": sched,
                "interval": "epoch",
                "frequency": 1,
            },
        }
