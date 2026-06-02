"""
src/almeria/models/s2_unet.py
=============================

Baseline 1 of 3: U-Net taking 10-band Sentinel-2 input at 64×64 spatial
resolution. Predicts a 1-channel logits map at the same resolution.

The 64×64 input is small relative to most U-Net training setups (typical
encoders downsample by 32×, so 64→2). To keep the encoder usable at this
resolution we cap ``encoder_depth`` at 3 by default, meaning the encoder
downsamples 64→8 across three stages. This is consistent with the
literature on small-patch remote-sensing segmentation.
"""

from __future__ import annotations

from typing import Optional

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from almeria.models.registry import register


@register("s2_unet")
class S2UNet(nn.Module):
    """Sentinel-2-only U-Net baseline.

    Parameters
    ----------
    in_channels : int, default 10
        Number of input channels. Defaults to 10 to match the dataset's
        S2 band selection [B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12].
    encoder_name : str, default "resnet18"
        Any encoder name accepted by ``segmentation_models_pytorch``.
        ResNet-18 is a reasonable default for a benchmark baseline:
        small, fast, well-understood.
    encoder_weights : str or None, default "imagenet"
        Pretrained weights for the encoder. smp handles the 10→3 channel
        mismatch on the first convolution automatically (extra channels
        are initialised by averaging the pretrained 3-channel weights).
        Pass ``None`` to train the encoder from scratch.
    encoder_depth : int, default 3
        Number of downsampling stages in the encoder. 64→32→16→8 with
        ``encoder_depth=3``; raising this to the smp default of 5 would
        downsample 64→2 which loses too much spatial detail for the task.
    """

    def __init__(
        self,
        in_channels: int = 10,
        encoder_name: str = "resnet18",
        encoder_weights: Optional[str] = "imagenet",
        encoder_depth: int = 3,
    ) -> None:
        super().__init__()
        # smp.Unet's `decoder_channels` tuple length must match encoder_depth.
        # We pick standard powers-of-two scales for 3 stages.
        decoder_channels = (128, 64, 32)[:encoder_depth]

        self.net = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            encoder_depth=encoder_depth,
            decoder_channels=decoder_channels,
            in_channels=in_channels,
            classes=1,
            activation=None,        # raw logits — sigmoid happens in loss / metrics
        )

        # Stash hyperparameters for serialisation / logging
        self.in_channels = in_channels
        self.encoder_name = encoder_name
        self.encoder_weights = encoder_weights
        self.encoder_depth = encoder_depth

    def forward(self, batch: dict) -> torch.Tensor:
        """Return raw segmentation logits.

        Parameters
        ----------
        batch : dict
            One batch from :class:`almeria.data.AlmeriaPatchDataset`. This
            wrapper consumes only ``batch["s2"]``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, 1, 64, 64)``, dtype float32. Logits, NOT
            probabilities — apply ``sigmoid`` downstream if needed.
        """
        return self.net(batch["s2"])
