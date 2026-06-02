"""
src/almeria/models/pnoa_unet.py
===============================

Baseline 2 of 3: U-Net taking 3-band PNOA RGB aerial input. Predicts a
1-channel logits map at the same spatial resolution as the input (the
Dataset's ``aerial_size``).

PNOA is RGB only (the standard ``PNOA_MA_OF`` product) so the encoder
can be ImageNet-pretrained without channel-count translation. The
default encoder is ResNet-18 for consistency with the S2 baseline.
"""

from __future__ import annotations

from typing import Optional

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from almeria.models.registry import register


@register("pnoa_unet")
class PNOAUNet(nn.Module):
    """PNOA-aerial-only U-Net baseline.

    Parameters
    ----------
    in_channels : int, default 3
        Number of input channels (RGB). Fixed to 3 unless the dataset
        switches to PNOA-CIR (RGB+NIR).
    encoder_name : str, default "resnet18"
    encoder_weights : str or None, default "imagenet"
        ImageNet pretraining works directly here because PNOA is RGB.
    encoder_depth : int, default 5
        Default smp depth (5×2 = 32× downsampling). With the default
        aerial input size of 512, the encoder produces 16×16 feature
        maps — fine for U-Net. If the configured ``aerial_size`` is not
        divisible by 32, the smp encoder will refuse to build.
    """

    def __init__(
        self,
        in_channels: int = 3,
        encoder_name: str = "resnet18",
        encoder_weights: Optional[str] = "imagenet",
        encoder_depth: int = 5,
    ) -> None:
        super().__init__()
        # Default smp decoder channels for depth=5.
        decoder_channels = (256, 128, 64, 32, 16)[:encoder_depth]

        self.net = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            encoder_depth=encoder_depth,
            decoder_channels=decoder_channels,
            in_channels=in_channels,
            classes=1,
            activation=None,        # raw logits
        )

        self.in_channels = in_channels
        self.encoder_name = encoder_name
        self.encoder_weights = encoder_weights
        self.encoder_depth = encoder_depth

    def forward(self, batch: dict) -> torch.Tensor:
        """Return raw segmentation logits.

        Consumes only ``batch["aerial"]``. Output shape matches the input
        spatial resolution: ``(B, 1, aerial_size, aerial_size)``.
        """
        return self.net(batch["aerial"])
