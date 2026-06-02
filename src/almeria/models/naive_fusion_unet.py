"""
src/almeria/models/naive_fusion_unet.py
=======================================

Baseline 3 of 3: the naive cross-resolution fusion U-Net. Bilinearly
upsamples the 10-band Sentinel-2 patch from 64×64 to the PNOA spatial
size (default 512), concatenates with the 3-band PNOA RGB along the
channel dimension to form a 13-channel input, then a single U-Net
segments at PNOA resolution.

This is the methodologically *naive* fusion: it ignores the resolution
mismatch entirely (just upsamples low-res to high-res via bilinear
interpolation) and treats the result as a single 13-channel image. It
exists as a baseline that Milestone 2's cross-resolution method is
expected to outperform.
"""

from __future__ import annotations

from typing import Optional

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from almeria.models.registry import register


@register("naive_fusion_unet")
class NaiveFusionUNet(nn.Module):
    """Naive bilinear-upsample-then-concat fusion U-Net baseline.

    Parameters
    ----------
    target_size : int, default 512
        Spatial size at which fusion happens. Must match the dataset's
        ``aerial_size`` so the upsampled S2 and the aerial line up
        pixel-for-pixel. For the default 512, this is 32×-divisible and
        the smp encoder handles it natively at ``encoder_depth=5``.
    s2_channels : int, default 10
    aerial_channels : int, default 3
    encoder_name : str, default "resnet18"
    encoder_weights : str or None, default None
        ImageNet pretraining is NOT applied by default because the
        13-channel input would otherwise repeat or truncate the
        pretrained 3-channel first-conv. Pass ``"imagenet"`` to let smp
        do its first-layer broadcasting trick if you want to test that.
    encoder_depth : int, default 5
    """

    def __init__(
        self,
        target_size: int = 512,
        s2_channels: int = 10,
        aerial_channels: int = 3,
        encoder_name: str = "resnet18",
        encoder_weights: Optional[str] = None,
        encoder_depth: int = 5,
    ) -> None:
        super().__init__()

        in_channels = s2_channels + aerial_channels
        decoder_channels = (256, 128, 64, 32, 16)[:encoder_depth]

        self.target_size = int(target_size)
        self.net = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            encoder_depth=encoder_depth,
            decoder_channels=decoder_channels,
            in_channels=in_channels,
            classes=1,
            activation=None,
        )

        # Stash hyperparameters
        self.in_channels = in_channels
        self.s2_channels = s2_channels
        self.aerial_channels = aerial_channels
        self.encoder_name = encoder_name
        self.encoder_weights = encoder_weights
        self.encoder_depth = encoder_depth

    def forward(self, batch: dict) -> torch.Tensor:
        """Run cross-resolution naive fusion.

        Bilinearly upsamples ``batch["s2"]`` (64×64) to ``target_size``,
        then concatenates with ``batch["aerial"]`` (which the dataset is
        expected to deliver already at ``target_size``). The combined
        13-channel input goes through a single U-Net.

        Returns
        -------
        torch.Tensor
            Shape ``(B, 1, target_size, target_size)``, raw logits.
        """
        s2 = batch["s2"]
        aerial = batch["aerial"]

        # Defensive resize — if the dataset's aerial_size differs from
        # this model's target_size for any reason, bring both to target.
        if s2.shape[-1] != self.target_size:
            s2 = F.interpolate(
                s2,
                size=(self.target_size, self.target_size),
                mode="bilinear",
                align_corners=False,
            )
        if aerial.shape[-1] != self.target_size:
            aerial = F.interpolate(
                aerial,
                size=(self.target_size, self.target_size),
                mode="bilinear",
                align_corners=False,
            )

        x = torch.cat([s2, aerial], dim=1)  # (B, 13, T, T)
        return self.net(x)
