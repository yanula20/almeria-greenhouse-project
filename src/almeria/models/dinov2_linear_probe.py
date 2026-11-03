"""
src/almeria/models/dinov2_linear_probe.py
=========================================

Baseline 4 of N: linear-probe segmentation on top of a frozen DINOv2
ViT-B/14 encoder applied to PNOA RGB aerial imagery.

This is the "modern self-supervised encoder, no fine-tuning" reference
point — what can pretrained DINOv2 features achieve on Almería greenhouse
detection with no encoder training, only a single 1×1 convolution as the
prediction head? It also previews the M2 teacher: M2 will distil these
exact features into a Sentinel-2 student, so this baseline measures the
teacher's standalone ceiling.

Architecture
------------
- Backbone: ``facebook/dinov2-base`` (ViT-B/14, 86 M params), loaded
  frozen via Hugging Face ``transformers``.
- Input: PNOA RGB at 518×518 → 37×37 patch tokens (37 × 14 = 518) plus
  a CLS token; we discard the CLS token for dense prediction.
- Head: a single 1×1 convolution over the 37×37 token grid, mapping
  768 → 1 channel.
- Output: bilinear upsample from 37×37 → 512×512 to match the mask.

Only ``self.head`` has trainable parameters (~769 weights including bias).
"""

from __future__ import annotations

from typing import Optional

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from almeria.models.registry import register


# DINOv2 ViT-B/14 native input size is 518×518 (37 patches × 14 pixels each).
_DINOV2_INPUT_SIZE: int = 518
_DINOV2_PATCH_SIZE: int = 14
_DINOV2_TOKEN_GRID: int = _DINOV2_INPUT_SIZE // _DINOV2_PATCH_SIZE  # 37


@register("dinov2_linear_probe")
class DINOv2LinearProbe(nn.Module):
    """Frozen DINOv2 ViT-B/14 + 1×1-conv segmentation head."""

    def __init__(
        self,
        backbone_name: str = "facebook/dinov2-base",
        output_size: int = 512,
        num_classes: int = 1,
        unfreeze_last_n: int = 0,
    ) -> None:
        super().__init__()
        # Lazy import so users without `transformers` aren't blocked at
        # `import almeria.models`.
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(backbone_name)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Partial fine-tuning: unfreeze the last N transformer blocks and
        # the final LayerNorm. 0 = linear probe (the original baseline).
        self.unfreeze_last_n = int(unfreeze_last_n)
        if self.unfreeze_last_n > 0:
            for blk in self.backbone.encoder.layer[-self.unfreeze_last_n:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.backbone.layernorm.parameters():
                p.requires_grad = True

        feat_dim = self.backbone.config.hidden_size  # 768 for ViT-B
        self.head = nn.Conv2d(feat_dim, num_classes, kernel_size=1)
        self.output_size = int(output_size)

        # Stash for serialisation / logging
        self.backbone_name = backbone_name
        self.feat_dim = feat_dim

    def train(self, mode: bool = True) -> "DINOv2LinearProbe":
        """Keep the frozen backbone in eval() even when the head trains."""
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, batch: dict) -> torch.Tensor:
        """Return raw logits of shape ``(B, 1, output_size, output_size)``."""
        x = batch["aerial"]  # (B, 3, H, W); expect H == W == 518 from the dataset

        # Defensive resize. The dataset's aerial_size YAML knob is normally
        # set to 518 for this baseline, but if a config picks a different
        # size we bring it back to DINOv2's expected 518×518.
        if x.shape[-1] != _DINOV2_INPUT_SIZE or x.shape[-2] != _DINOV2_INPUT_SIZE:
            x = F.interpolate(
                x,
                size=(_DINOV2_INPUT_SIZE, _DINOV2_INPUT_SIZE),
                mode="bilinear",
                align_corners=False,
            )

        # No gradients through a frozen encoder; with unfrozen blocks,
        # autograd only tracks from the first unfrozen block onwards.
        ctx = torch.no_grad() if self.unfreeze_last_n == 0 else contextlib.nullcontext()
        with ctx:
            outputs = self.backbone(pixel_values=x)

        # outputs.last_hidden_state: (B, 1 + N_patches, hidden_dim)
        # Drop the CLS token (index 0) and reshape patch tokens to a grid.
        patches = outputs.last_hidden_state[:, 1:, :]  # (B, 37*37, 768)
        B = patches.shape[0]
        patches = patches.permute(0, 2, 1).reshape(
            B, self.feat_dim, _DINOV2_TOKEN_GRID, _DINOV2_TOKEN_GRID,
        )                                              # (B, 768, 37, 37)

        logits = self.head(patches)                    # (B, 1, 37, 37)
        logits = F.interpolate(
            logits,
            size=(self.output_size, self.output_size),
            mode="bilinear",
            align_corners=False,
        )                                              # (B, 1, output_size, output_size)
        return logits
