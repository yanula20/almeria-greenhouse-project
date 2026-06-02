"""
src/almeria/data/dataset.py
===========================

PyTorch ``Dataset`` over the paired-patch directories produced by
:mod:`almeria.patches` (Phase 3) and split-assigned by
:mod:`almeria.splits` (Phase 4).

Each ``__getitem__`` call yields a dict containing:

- ``s2``       : ``float32`` tensor of shape ``(10, 64, 64)``, Sentinel-2
                 surface reflectance scaled to a nominal [0, 1] range
                 (raw L2A values are 0 – ~10,000, so we divide by 10,000).
                 No-data sentinel values (65535) are replaced with 0.0.
- ``aerial``   : ``float32`` tensor of shape ``(3, aerial_size, aerial_size)``,
                 PNOA RGB in [0, 1]. Default ``aerial_size=518`` matches the
                 DINOv2 ViT-B/14 patch tokeniser; pass a different size to
                 the constructor for other architectures.
- ``mask``     : ``float32`` tensor of shape ``(1, aerial_size, aerial_size)``,
                 binary greenhouse mask downsampled from the stored
                 2560×2560 PNOA-resolution mask via nearest-neighbour
                 (preserves binary semantics).
- ``patch_id``, ``source_quadrant`` (str)
- ``greenhouse_fraction`` (float), ``greenhouse_binary`` (int)

Filtering by split uses the canonical ``splits/split.json`` written by
:mod:`almeria.splits`, falling back to walking each patch's metadata.json
and consulting :data:`almeria.splits_config.SPLIT_MAP` if the splits file
isn't present yet.

Example
-------
::

    from torch.utils.data import DataLoader
    from almeria.data import AlmeriaPatchDataset

    train_ds = AlmeriaPatchDataset(split="train")
    val_ds   = AlmeriaPatchDataset(split="val")

    train_loader = DataLoader(
        train_ds, batch_size=16, shuffle=True,
        num_workers=8, pin_memory=True,
    )
    batch = next(iter(train_loader))
    assert batch["s2"].shape     == (16, 10, 64,  64)
    assert batch["aerial"].shape == (16, 3,  518, 518)
    assert batch["mask"].shape   == (16, 1,  518, 518)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from almeria.config import settings
from almeria.splits_config import SPLIT_MAP


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SAMPLES_SUBDIR = "samples"
SPLITS_SUBDIR  = "splits"
SPLIT_FILE     = "split.json"

# Sentinel-2 L2A surface reflectance is stored as uint16 with a scaling
# factor of 10,000 — i.e. a stored value of 5000 means 0.5 reflectance.
S2_REFLECTANCE_SCALE: float = 10_000.0
S2_NODATA: int = 65535

# Default aerial size — 518 = 37 × 14 (DINOv2 ViT-B/14 patch tokeniser).
DEFAULT_AERIAL_SIZE: int = 518

VALID_SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class AlmeriaPatchDataset(Dataset):
    """Per-patch paired-modality dataset for the Almería benchmark.

    Parameters
    ----------
    split : {"train", "val", "test"}
        Which geographic split to expose. Filter uses the canonical
        ``splits/split.json`` if present, else walks each patch's
        ``metadata.json`` and consults :data:`SPLIT_MAP`.
    samples_dir : Path, optional
        Override the samples root. Default:
        ``settings.processed_dir / "samples"``.
    aerial_size : int, default 518
        Spatial size of the returned ``aerial`` and ``mask`` tensors. The
        518×518 PNG stored on disk is used directly when ``aerial_size==518``
        (the common case); otherwise the PNG is loaded and resized to the
        requested size with bilinear interpolation. The mask is always
        downsampled from the stored 2560×2560 binary mask using nearest-
        neighbour resampling to preserve binary values.
    splits_file : Path, optional
        Override the path to the canonical ``splits/split.json``.

    Notes
    -----
    The dataset is read-only and stateless after construction; the only
    state it carries is the sorted list of ``patch_id`` strings for the
    requested split, so it's cheap to fork into PyTorch DataLoader workers.
    """

    def __init__(
        self,
        split: str,
        samples_dir: Optional[Path] = None,
        aerial_size: int = DEFAULT_AERIAL_SIZE,
        splits_file: Optional[Path] = None,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(
                f"Unknown split {split!r}; must be one of {VALID_SPLITS}"
            )

        self.split: str = split
        self.aerial_size: int = int(aerial_size)
        self.samples_dir: Path = (
            samples_dir or (settings.processed_dir / SAMPLES_SUBDIR)
        )

        if not self.samples_dir.exists():
            raise FileNotFoundError(
                f"Samples directory not found: {self.samples_dir}. "
                "Has Phase 3 (patches) been run?"
            )

        splits_path = splits_file or (
            settings.processed_dir / SPLITS_SUBDIR / SPLIT_FILE
        )
        self.patch_ids: list[str] = self._build_patch_list(splits_path)

        if not self.patch_ids:
            raise RuntimeError(
                f"No patches found for split={split!r} under {self.samples_dir}"
            )

    # ------- patch list construction --------------------------------------

    def _build_patch_list(self, splits_path: Path) -> list[str]:
        """Return the sorted list of patch_ids belonging to ``self.split``."""
        if splits_path.exists():
            assignment = json.loads(splits_path.read_text())
            return sorted(
                pid for pid, s in assignment.items() if s == self.split
            )
        # Fallback: walk metadata.json files. Slower but works if the
        # canonical split.json hasn't been generated yet.
        ids: list[str] = []
        for patch_dir in sorted(self.samples_dir.iterdir()):
            if not patch_dir.is_dir():
                continue
            meta_file = patch_dir / "metadata.json"
            if not meta_file.exists():
                continue
            meta = json.loads(meta_file.read_text())
            if SPLIT_MAP.get(meta["source_quadrant"]) == self.split:
                ids.append(meta["patch_id"])
        return sorted(ids)

    # ------- standard Dataset protocol ------------------------------------

    def __len__(self) -> int:
        return len(self.patch_ids)

    def __getitem__(self, idx: int) -> dict:
        patch_id = self.patch_ids[idx]
        patch_dir = self.samples_dir / patch_id

        s2 = self._read_s2(patch_dir / "sentinel_64x64_multiband.tif")
        aerial = self._read_aerial(patch_dir / "aerial_518x518.png")
        mask = self._read_mask(patch_dir / "greenhouse_mask.tif")

        # Per-patch metadata. We keep only tensorable / scalar fields here
        # so PyTorch's default collate_fn doesn't trip over nested dicts.
        meta = json.loads((patch_dir / "metadata.json").read_text())

        return {
            "s2":      s2,
            "aerial":  aerial,
            "mask":    mask,
            "patch_id":            patch_id,
            "source_quadrant":     meta["source_quadrant"],
            "greenhouse_fraction": float(meta.get("greenhouse_fraction", 0.0)),
            "greenhouse_binary":   int(meta.get("greenhouse_binary", 0)),
        }

    # ------- per-modality readers -----------------------------------------

    def _read_s2(self, path: Path) -> torch.Tensor:
        """Read the 10-band Sentinel-2 patch.

        Returns
        -------
        torch.Tensor
            Shape ``(10, 64, 64)``, dtype ``float32``, range ~[0, 1].
            No-data pixels (raw value 65535) are mapped to 0.0.
        """
        with rasterio.open(path) as src:
            arr = src.read()                              # (10, 64, 64) uint16
        arr = arr.astype(np.float32)
        np.putmask(arr, arr == S2_NODATA, 0.0)
        arr /= S2_REFLECTANCE_SCALE
        return torch.from_numpy(arr)

    def _read_aerial(self, path: Path) -> torch.Tensor:
        """Read the PNOA 518×518 RGB PNG, resize if needed.

        Returns
        -------
        torch.Tensor
            Shape ``(3, aerial_size, aerial_size)``, dtype ``float32``,
            range [0, 1]. The PNG on disk is 518×518; if the requested
            ``aerial_size`` is different, we resize with bilinear interpolation.
        """
        img = Image.open(path).convert("RGB")
        # np.array (not np.asarray) ensures we get a writable copy — PIL's
        # internal buffer is read-only, which makes torch.from_numpy complain.
        arr = np.array(img, dtype=np.uint8)              # (H, W, 3), writable
        arr = np.transpose(arr, (2, 0, 1))               # (3, H, W)
        tensor = torch.from_numpy(arr).float().div_(255.0)
        if self.aerial_size != tensor.shape[-1]:
            tensor = F.interpolate(
                tensor.unsqueeze(0),
                size=(self.aerial_size, self.aerial_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        return tensor

    def _read_mask(self, path: Path) -> torch.Tensor:
        """Read the binary greenhouse mask and downsample to aerial_size.

        Returns
        -------
        torch.Tensor
            Shape ``(1, aerial_size, aerial_size)``, dtype ``float32``,
            values in {0.0, 1.0}. Nearest-neighbour resampling preserves
            binary semantics during downsampling from 2560×2560 → aerial_size.
        """
        with rasterio.open(path) as src:
            arr = src.read()                              # (1, 2560, 2560) uint8
        tensor = torch.from_numpy(arr.astype(np.float32))
        if tensor.shape[-1] != self.aerial_size:
            tensor = F.interpolate(
                tensor.unsqueeze(0),
                size=(self.aerial_size, self.aerial_size),
                mode="nearest",
            ).squeeze(0)
        return tensor

    # ------- niceties -----------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"AlmeriaPatchDataset(split={self.split!r}, "
            f"n_patches={len(self.patch_ids)}, "
            f"aerial_size={self.aerial_size}, "
            f"samples_dir={self.samples_dir!s})"
        )
