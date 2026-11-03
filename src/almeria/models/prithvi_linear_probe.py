"""
src/almeria/models/prithvi_linear_probe.py
==========================================

Linear-probe segmentation on top of a frozen Prithvi-EO encoder applied
to Sentinel-2 multispectral imagery.

Loading path
------------
Prithvi's Hugging Face ``config.json`` is not loadable via
``transformers.AutoModel`` (the call routes through ``TimmWrapperConfig``
which crashes on ``num_labels=None`` in current transformers versions).
The robust path is IBM's official **TerraTorch** toolkit, which maintains
the model-registration logic correctly. See
``docs/foundation_models_notes.md`` for the background and alternatives.

Architecture
------------
- Backbone: ``prithvi_eo_v1_100`` (ViT-Base, ~100M params, hidden=768)
  loaded via ``terratorch.registry.BACKBONE_REGISTRY.build``.
- Input: the 6 HLS bands Prithvi was pretrained on -- Blue, Green, Red,
  Narrow NIR, SWIR 1, SWIR 2 = B2, B3, B4, B8A, B11, B12 = our indices
  [0, 1, 2, 7, 8, 9] -- resized 64×64 → 224×224, with an added time-dim of 1.
- Head: a single 1×1 convolution over the 14×14 patch-token grid
  (224 / 16 = 14), mapping 768 → 1 channel.
- Output: bilinear upsample 14×14 → 512×512 to match the mask.

Only ``self.head`` has trainable parameters.
"""

from __future__ import annotations

from typing import Optional

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from almeria.models.registry import register


# Native input parameters for Prithvi-EO-v1-100 (ViT-Base)
_PRITHVI_INPUT_SIZE: int = 224
_PRITHVI_PATCH_SIZE: int = 16
_PRITHVI_TOKEN_GRID: int = _PRITHVI_INPUT_SIZE // _PRITHVI_PATCH_SIZE  # 14

# Indices of the 6 HLS-equivalent bands inside our 10-band S2 export
# ordered [B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12].
#
# Prithvi-EO-1.0-100M is pretrained on HLS V2 L30 with, IN ORDER:
#   Blue, Green, Red, Narrow NIR, SWIR 1, SWIR 2
# whose Sentinel-2 equivalents are B2, B3, B4, B8A, B11, B12 -> (0,1,2,7,8,9).
#
# NOTE: this was previously (0,1,2,3,4,5), i.e. B2,B3,B4,B5,B6,B7. Those last
# three are RED-EDGE bands, not NIR/SWIR, so half the channels carried the
# wrong spectral content and the probe never saw NIR or SWIR at all -- the
# part of the spectrum where plastic film is most distinctive. Fixed 2026-09.
_PRITHVI_BAND_INDICES: tuple = (0, 1, 2, 7, 8, 9)


@register("prithvi_linear_probe")
class PrithviLinearProbe(nn.Module):
    """Frozen Prithvi-EO + 1×1-conv segmentation head on Sentinel-2."""

    def __init__(
        self,
        backbone_name: str = "prithvi_eo_v1_100",
        output_size: int = 512,
        num_classes: int = 1,
        hidden_dim: int = 768,
        unfreeze_last_n: int = 0,
    ) -> None:
        super().__init__()
        # Lazy import so missing TerraTorch only disables this baseline.
        try:
            from terratorch.registry import BACKBONE_REGISTRY
        except ImportError as exc:
            raise ImportError(
                "TerraTorch is required for the Prithvi linear-probe baseline. "
                "Install with `uv add terratorch`. See "
                "docs/foundation_models_notes.md for context."
            ) from exc

        self.backbone = BACKBONE_REGISTRY.build(backbone_name, pretrained=True)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Partial fine-tuning: unfreeze the last N transformer blocks and
        # the final norm. 0 = linear probe (the original baseline).
        self.unfreeze_last_n = int(unfreeze_last_n)
        if self.unfreeze_last_n > 0:
            for blk in self.backbone.blocks[-self.unfreeze_last_n:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.backbone.norm.parameters():
                p.requires_grad = True

        self.head = nn.Conv2d(hidden_dim, num_classes, kernel_size=1)
        self.output_size = int(output_size)
        self.hidden_dim = hidden_dim
        self.backbone_name = backbone_name

    def train(self, mode: bool = True) -> "PrithviLinearProbe":
        """Keep the frozen backbone in eval() while the head trains."""
        super().train(mode)
        self.backbone.eval()
        return self

    def _extract_patch_features(self, output) -> torch.Tensor:
        """Coerce Prithvi/TerraTorch's various output shapes into a
        ``(B, N_patches, hidden)`` tensor.

        TerraTorch backbones can return:
          - A list of per-layer feature tensors (most common); the last
            element is the dense patch features.
          - A single tensor.
          - A tuple/namedtuple with a hidden-state attribute.
        """
        # List of per-layer features → take the last
        if isinstance(output, (list, tuple)) and len(output) > 0:
            last = output[-1]
            if torch.is_tensor(last):
                output = last
        # ModelOutput-style object
        if hasattr(output, "last_hidden_state"):
            output = output.last_hidden_state
        if not torch.is_tensor(output):
            raise RuntimeError(
                f"Unrecognised Prithvi output type: {type(output).__name__}"
            )
        # Already in (B, N, D) — done.
        if output.dim() == 3:
            return output
        # In (B, D, h, w) — flatten spatial dims into N.
        if output.dim() == 4:
            B, D, H, W = output.shape
            return output.flatten(2).transpose(1, 2)  # (B, H*W, D)
        raise RuntimeError(
            f"Unexpected Prithvi feature rank: {output.dim()} "
            f"(shape {tuple(output.shape)})"
        )

    def forward(self, batch: dict) -> torch.Tensor:
        """Return raw logits of shape ``(B, 1, output_size, output_size)``."""
        x = batch["s2"]                                  # (B, 10, 64, 64)
        # Subselect Prithvi's 6 bands
        x = x[:, list(_PRITHVI_BAND_INDICES), :, :]      # (B, 6, 64, 64)
        # Resize to Prithvi's native 224×224
        x = F.interpolate(
            x,
            size=(_PRITHVI_INPUT_SIZE, _PRITHVI_INPUT_SIZE),
            mode="bilinear",
            align_corners=False,
        )                                                # (B, 6, 224, 224)
        # Add time dim (Prithvi expects (B, C, T, H, W))
        x = x.unsqueeze(2)                               # (B, 6, 1, 224, 224)

        ctx = torch.no_grad() if self.unfreeze_last_n == 0 else contextlib.nullcontext()
        with ctx:
            output = self.backbone(x)
        patches = self._extract_patch_features(output)   # (B, N, hidden)

        # Drop CLS if the backbone emits one
        expected_n = _PRITHVI_TOKEN_GRID * _PRITHVI_TOKEN_GRID
        if patches.shape[1] == expected_n + 1:
            patches = patches[:, 1:, :]
        elif patches.shape[1] != expected_n:
            raise RuntimeError(
                f"Prithvi backbone returned {patches.shape[1]} tokens; "
                f"expected {expected_n} or {expected_n + 1}."
            )

        B = patches.shape[0]
        feats = patches.permute(0, 2, 1).reshape(
            B, self.hidden_dim, _PRITHVI_TOKEN_GRID, _PRITHVI_TOKEN_GRID,
        )                                                # (B, 768, 14, 14)

        logits = self.head(feats)                        # (B, 1, 14, 14)
        logits = F.interpolate(
            logits,
            size=(self.output_size, self.output_size),
            mode="bilinear",
            align_corners=False,
        )                                                # (B, 1, 512, 512)
        return logits
