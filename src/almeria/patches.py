"""
src/almeria/patches.py
======================

Paired patch cutter for the Almería cross-resolution multimodal greenhouse
dataset (Milestone 1, Phase 3).

For every PNOA H25 quadrant, this module slides a 64×64 Sentinel-2 window
across the tile's S2 footprint with stride 32 (50 % overlap), and for each
window position writes a per-patch directory containing five files: the
10-band S2 crop, the 3-band PNOA RGB crop at native 0.25 m resolution, a
518×518 bilinear-downsampled RGB PNG sized for the DINOv2 ViT-B/14 patch
tokeniser, a binary greenhouse mask at PNOA resolution, and a JSON metadata
record. Patches whose footprint is dominated by no-data (PNOA tile edges
or Sentinel-2 persistent-cloud sentinels) or by water are filtered out.

Sample directory layout under ``$ALMERIA_PROCESSED_DIR/samples/``::

    samples/h25_<sheet>_<quad>__patch_<NNNN>/
    ├── sentinel_64x64_multiband.tif    # 10 bands B2..B12, uint16, EPSG:25830, DEFLATE
    ├── aerial_native_2560x2560.tif     # 3 bands RGB,    uint8,  EPSG:25830, DEFLATE
    ├── aerial_518x518.png              # 3 bands RGB,    uint8,  bilinear  (518/14 = 37 ViT tokens)
    ├── greenhouse_mask.tif             # 1 band binary,  uint8,  EPSG:25830, DEFLATE
    └── metadata.json

The split assignment is deliberately NOT written here — it is left to
Phase 4 (``almeria.splits``), which reads each patch's ``source_quadrant``
field and looks it up in ``almeria.splits_config.SPLIT_MAP``.

Filtering policy
----------------
A candidate patch is dropped if ANY of:

- ``pnoa_nodata_fraction > 0.90`` — PNOA tile edges (pure-black (0,0,0)
  pixels; PNOA tiles ship with no explicit nodata sentinel).
- ``s2_nodata_fraction > 0.50``  — Sentinel-2 nodata sentinel 65535 in
  any band (the new SCL-cloud-masked composite marks persistent-cloud
  locations this way).
- ``s2_water_fraction > 0.90``   — water detected via B8 NIR < 1000 raw
  L2A reflectance.

There is no per-patch cloud filter; cloud handling is fully delegated to
the GEE composite (scene-level CLOUDY_PIXEL_PERCENTAGE < 10 plus per-scene
SCL masking of classes 3, 8, 9, 10, then per-pixel median over surviving
scenes — see ``scripts/download_sentinel2.py``).

CLI examples
------------
::

    # Cut all 6 quadrants
    uv run python -m almeria.patches

    # One quadrant
    uv run python -m almeria.patches --quadrant 1058_1

    # Iterate + compute stats, write nothing (cheap; useful for tuning filters)
    uv run python -m almeria.patches --dry-run

    # With a JSON QC report aggregating every kept and dropped patch
    uv run python -m almeria.patches --report outputs/patches_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

from almeria.config import settings
from almeria.io import PNOATile
from almeria.labels import (
    extract_quadrant_id,
    find_pnoa_tiles,
    find_s2_mosaic,
    pnoa_mask_path,
    s2_mask_path,
)


# ---------------------------------------------------------------------------
# Locked patch geometry — these constants encode the methodological decisions
# from the progress report and must not be changed without re-cutting the
# entire dataset.
# ---------------------------------------------------------------------------

PATCH_S2_SIZE: int = 64            # 64 × 64 S2 pixels per patch
PATCH_S2_STRIDE: int = 32          # 50 % overlap on the S2 grid
PATCH_PNOA_SIZE: int = 2560        # 2560 × 2560 PNOA pixels per patch (S2 × 40)
PATCH_DINOV2_SIZE: int = 518       # 518 / 14 = 37 ViT-B/14 tokens per side

# Filtering thresholds
MAX_PNOA_NODATA_FRACTION: float = 0.90
MAX_S2_NODATA_FRACTION: float = 0.50
MAX_S2_WATER_FRACTION: float = 0.90

# Binary-label cutoff on the continuous greenhouse-coverage fraction
GREENHOUSE_BINARY_THRESHOLD: float = 0.10

# Sentinel-2 conventions
S2_NODATA: int = 65535
S2_NIR_BAND_INDEX: int = 7         # 1-indexed; B8 is the 7th band in [B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12]
S2_WATER_NIR_THRESHOLD: int = 1000 # raw L2A reflectance (× 10000 scaling)

# Provenance strings baked into each metadata.json
S2_COMPOSITE_WINDOW: str = "2022-08-01..2022-08-31"
S2_CLOUD_FILTER: str = (
    "scene-level CLOUDY_PIXEL_PERCENTAGE<10; per-scene SCL classes 3,8,9,10 "
    "masked; per-pixel median over surviving scenes"
)
PNOA_FLIGHT_WINDOW: str = "2022-08"    # PNOA delivery batch convention (not in XML)

# Output subdirectory under settings.processed_dir
SAMPLES_SUBDIR: str = "samples"


# ---------------------------------------------------------------------------
# Patch report dataclass — one per candidate patch (kept or dropped).
# When ``kept`` is True the same record (minus the two run-status fields)
# is also serialised to the patch's metadata.json on disk.
# ---------------------------------------------------------------------------

@dataclass
class PatchReport:
    patch_id: str
    source_quadrant: str
    source_pnoa_tile: str
    source_s2_mosaic: str
    bbox_epsg25830: tuple                       # (xmin, ymin, xmax, ymax)
    pnoa_product_creation_date: Optional[str]
    pnoa_flight_window: str
    s2_composite_window: str
    s2_cloud_filter: str
    greenhouse_pixel_count: int
    greenhouse_fraction: float
    greenhouse_binary: int
    pnoa_nodata_fraction: float
    s2_nodata_fraction: float
    s2_water_fraction: float

    # Run-status fields — present in the global JSON report but stripped
    # from the per-patch metadata.json (those exist only on disk if kept).
    kept: bool = True
    drop_reason: Optional[str] = None

    def to_patch_metadata(self) -> dict:
        """Serialise as the on-disk metadata.json for a kept patch."""
        d = asdict(self)
        d.pop("kept", None)
        d.pop("drop_reason", None)
        d["bbox_epsg25830"] = list(self.bbox_epsg25830)
        return d


# ---------------------------------------------------------------------------
# Patch specification — geometry only, computed before any I/O.
# ---------------------------------------------------------------------------

@dataclass
class PatchSpec:
    patch_id: str
    source_quadrant: str
    s2_window: Window                # absolute, on the S2 mosaic grid
    pnoa_window: Window              # absolute, on the parent PNOA tile grid
    bbox: tuple                      # (xmin, ymin, xmax, ymax) in EPSG:25830


def make_patch_id(quadrant_id: str, idx: int) -> str:
    """e.g. (\"h25_1058_1\", 42) → \"h25_1058_1__patch_0042\"."""
    return f"{quadrant_id}__patch_{idx:04d}"


# ---------------------------------------------------------------------------
# Output raster profiles — DEFLATE-compressed, internally tiled where the
# raster is big enough to benefit. The S2 patches (64 × 64) are too small
# for internal tiling so we disable it for that case.
# ---------------------------------------------------------------------------

def _tif_profile(width: int, height: int, count: int, dtype: str) -> dict:
    profile: dict = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": count,
        "dtype": dtype,
        "compress": "DEFLATE",
        "zlevel": 6,
        "predictor": 2 if dtype != "uint8" else 1,
    }
    if width >= 256 and height >= 256:
        profile.update({
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
        })
    return profile


# ---------------------------------------------------------------------------
# The cutter
# ---------------------------------------------------------------------------

class PatchCutter:
    """Cut paired patches from one PNOA tile + S2 mosaic + masks.

    Used as a context manager so input rasters stay open across all patches
    in a quadrant (avoids reopening the same COG ~1,288 times).

    Example
    -------
    >>> with PatchCutter(pnoa, s2, mask_pnoa, mask_s2, out_dir) as cutter:
    ...     reports = cutter.cut_all()
    """

    def __init__(
        self,
        pnoa_tile_path: Path,
        s2_mosaic_path: Path,
        pnoa_mask_path_: Path,
        s2_mask_path_: Path,
        out_dir: Path,
        dry_run: bool = False,
    ) -> None:
        self.pnoa_tile_path = Path(pnoa_tile_path)
        self.s2_mosaic_path = Path(s2_mosaic_path)
        self.pnoa_mask_path = Path(pnoa_mask_path_)
        self.s2_mask_path = Path(s2_mask_path_)
        self.out_dir = Path(out_dir)
        self.dry_run = dry_run

        self.quadrant_id = extract_quadrant_id(self.pnoa_tile_path)

        # PNOA XML metadata is opened once per tile.
        tile = PNOATile(self.pnoa_tile_path)
        self.pnoa_product_creation_date = tile.metadata.acquisition_date

        # Open handles deferred to __enter__.
        self._pnoa = None
        self._s2 = None
        self._mask_pnoa = None

    # ------- context manager ----------------------------------------------

    def __enter__(self) -> "PatchCutter":
        self._pnoa = rasterio.open(self.pnoa_tile_path)
        self._s2 = rasterio.open(self.s2_mosaic_path)
        self._mask_pnoa = rasterio.open(self.pnoa_mask_path)
        return self

    def __exit__(self, *exc) -> None:
        for src in (self._pnoa, self._s2, self._mask_pnoa):
            if src is not None:
                src.close()
        self._pnoa = self._s2 = self._mask_pnoa = None

    # ------- geometry generation ------------------------------------------

    def iter_patch_specs(self) -> Iterator[PatchSpec]:
        """Yield a PatchSpec for every candidate window position.

        Patches are aligned to the S2 mosaic grid. The PNOA window for each
        patch is computed by snapping the patch's NW corner to the nearest
        PNOA pixel — exact PNOA-pixel boundaries are not guaranteed, but
        the deviation is sub-pixel at PNOA resolution (~0.25 m).
        """
        # Tile footprint in S2 pixel coordinates.
        from rasterio.windows import from_bounds
        tile_bounds = self._pnoa.bounds
        tile_win_s2 = from_bounds(*tile_bounds, transform=self._s2.transform)
        tile_win_s2 = tile_win_s2.round_offsets(op="floor").round_lengths(op="ceil")
        tile_col_off = int(tile_win_s2.col_off)
        tile_row_off = int(tile_win_s2.row_off)
        tile_w_s2 = int(tile_win_s2.width)
        tile_h_s2 = int(tile_win_s2.height)

        n_cols = (tile_w_s2 - PATCH_S2_SIZE) // PATCH_S2_STRIDE + 1
        n_rows = (tile_h_s2 - PATCH_S2_SIZE) // PATCH_S2_STRIDE + 1

        s2_transform = self._s2.transform

        idx = 0
        for row in range(n_rows):
            for col in range(n_cols):
                s2_col = tile_col_off + col * PATCH_S2_STRIDE
                s2_row = tile_row_off + row * PATCH_S2_STRIDE
                s2_win = Window(s2_col, s2_row, PATCH_S2_SIZE, PATCH_S2_SIZE)

                # Ground bbox of the patch from the S2 grid.
                west, north = s2_transform * (s2_col, s2_row)
                east, south = s2_transform * (
                    s2_col + PATCH_S2_SIZE,
                    s2_row + PATCH_S2_SIZE,
                )
                bbox = (float(west), float(south), float(east), float(north))

                # Snap NW corner to nearest PNOA pixel; PNOA window is then
                # exactly PATCH_PNOA_SIZE × PATCH_PNOA_SIZE pixels.
                pnoa_row_off, pnoa_col_off = self._pnoa.index(west, north)
                pnoa_win = Window(
                    int(pnoa_col_off),
                    int(pnoa_row_off),
                    PATCH_PNOA_SIZE,
                    PATCH_PNOA_SIZE,
                )

                yield PatchSpec(
                    patch_id=make_patch_id(self.quadrant_id, idx),
                    source_quadrant=self.quadrant_id,
                    s2_window=s2_win,
                    pnoa_window=pnoa_win,
                    bbox=bbox,
                )
                idx += 1

    # ------- per-patch work -----------------------------------------------

    def cut_one(self, spec: PatchSpec) -> PatchReport:
        """Read windows, compute stats, optionally write the five files."""
        # ---- read input crops --------------------------------------------
        # PNOA RGB (3, 2560, 2560). boundless=True lets the read pad with
        # the dataset's fill value (0 here, since PNOA has nodata=None) for
        # windows that extend past the tile edge.
        pnoa_data = self._pnoa.read(
            window=spec.pnoa_window,
            boundless=True,
            fill_value=0,
        )  # shape: (3, H, W), uint8

        # S2 multi-band (10, 64, 64). The mosaic's nodata=65535 fills past-
        # edge pixels and persistent-cloud pixels alike.
        s2_data = self._s2.read(
            window=spec.s2_window,
            boundless=True,
            fill_value=S2_NODATA,
        )  # shape: (10, 64, 64), uint16

        # Greenhouse mask at PNOA resolution, same window as the PNOA crop.
        mask_data = self._mask_pnoa.read(
            1,
            window=spec.pnoa_window,
            boundless=True,
            fill_value=0,
        )  # shape: (H, W), uint8 binary

        # ---- compute QC stats --------------------------------------------
        pnoa_total = pnoa_data.shape[1] * pnoa_data.shape[2]
        s2_total = s2_data.shape[1] * s2_data.shape[2]

        # PNOA no-data: pure (0, 0, 0) triples
        pnoa_black = (
            (pnoa_data[0] == 0) & (pnoa_data[1] == 0) & (pnoa_data[2] == 0)
        )
        pnoa_nodata_fraction = float(pnoa_black.sum()) / pnoa_total

        # S2 no-data: any band == 65535
        s2_nodata_mask = (s2_data == S2_NODATA).any(axis=0)
        s2_nodata_fraction = float(s2_nodata_mask.sum()) / s2_total

        # S2 water: B8 NIR < threshold AND pixel is valid (not nodata)
        s2_nir = s2_data[S2_NIR_BAND_INDEX - 1]  # 1-indexed → 0-indexed
        s2_water = (s2_nir < S2_WATER_NIR_THRESHOLD) & (~s2_nodata_mask)
        s2_water_fraction = float(s2_water.sum()) / s2_total

        # Greenhouse stats at PNOA resolution
        greenhouse_pixel_count = int(mask_data.sum())
        greenhouse_fraction = greenhouse_pixel_count / pnoa_total
        greenhouse_binary = int(greenhouse_fraction >= GREENHOUSE_BINARY_THRESHOLD)

        # ---- filter decision ---------------------------------------------
        drop_reason: Optional[str] = None
        if pnoa_nodata_fraction > MAX_PNOA_NODATA_FRACTION:
            drop_reason = (
                f"pnoa_nodata>{MAX_PNOA_NODATA_FRACTION} "
                f"({pnoa_nodata_fraction:.3f})"
            )
        elif s2_nodata_fraction > MAX_S2_NODATA_FRACTION:
            drop_reason = (
                f"s2_nodata>{MAX_S2_NODATA_FRACTION} "
                f"({s2_nodata_fraction:.3f})"
            )
        elif s2_water_fraction > MAX_S2_WATER_FRACTION:
            drop_reason = (
                f"s2_water>{MAX_S2_WATER_FRACTION} "
                f"({s2_water_fraction:.3f})"
            )
        kept = drop_reason is None

        report = PatchReport(
            patch_id=spec.patch_id,
            source_quadrant=spec.source_quadrant,
            source_pnoa_tile=self.pnoa_tile_path.name,
            source_s2_mosaic=self.s2_mosaic_path.name,
            bbox_epsg25830=spec.bbox,
            pnoa_product_creation_date=self.pnoa_product_creation_date,
            pnoa_flight_window=PNOA_FLIGHT_WINDOW,
            s2_composite_window=S2_COMPOSITE_WINDOW,
            s2_cloud_filter=S2_CLOUD_FILTER,
            greenhouse_pixel_count=greenhouse_pixel_count,
            greenhouse_fraction=greenhouse_fraction,
            greenhouse_binary=greenhouse_binary,
            pnoa_nodata_fraction=pnoa_nodata_fraction,
            s2_nodata_fraction=s2_nodata_fraction,
            s2_water_fraction=s2_water_fraction,
            kept=kept,
            drop_reason=drop_reason,
        )

        if kept and not self.dry_run:
            self._write_patch(spec, pnoa_data, s2_data, mask_data, report)

        return report

    # ------- on-disk writers ----------------------------------------------

    def _write_patch(
        self,
        spec: PatchSpec,
        pnoa_data: np.ndarray,
        s2_data: np.ndarray,
        mask_data: np.ndarray,
        report: PatchReport,
    ) -> None:
        """Materialise the five per-patch artefacts on disk."""
        patch_dir = self.out_dir / spec.patch_id
        patch_dir.mkdir(parents=True, exist_ok=True)

        # ---- 1. Sentinel-2 multi-band crop ------------------------------
        s2_transform = self._s2.window_transform(spec.s2_window)
        s2_profile = _tif_profile(
            PATCH_S2_SIZE, PATCH_S2_SIZE, count=10, dtype="uint16"
        )
        s2_profile.update({
            "transform": s2_transform,
            "crs": self._s2.crs,
            "nodata": S2_NODATA,
        })
        with rasterio.open(
            patch_dir / "sentinel_64x64_multiband.tif", "w", **s2_profile
        ) as dst:
            dst.write(s2_data)
            dst.descriptions = ("B2", "B3", "B4", "B5", "B6", "B7",
                                "B8", "B8A", "B11", "B12")

        # ---- 2. PNOA native-resolution RGB ------------------------------
        pnoa_transform = self._pnoa.window_transform(spec.pnoa_window)
        pnoa_profile = _tif_profile(
            PATCH_PNOA_SIZE, PATCH_PNOA_SIZE, count=3, dtype="uint8"
        )
        pnoa_profile.update({
            "transform": pnoa_transform,
            "crs": self._pnoa.crs,
        })
        with rasterio.open(
            patch_dir / "aerial_native_2560x2560.tif", "w", **pnoa_profile
        ) as dst:
            dst.write(pnoa_data)
            dst.descriptions = ("R", "G", "B")

        # ---- 3. DINOv2-ready 518×518 RGB PNG ----------------------------
        # PIL wants (H, W, 3) uint8. Bilinear downsample preserves edge
        # information sufficiently for the ViT-B/14 14-pixel patch tokeniser.
        rgb_hwc = np.transpose(pnoa_data, (1, 2, 0))
        img = Image.fromarray(rgb_hwc, mode="RGB")
        img = img.resize(
            (PATCH_DINOV2_SIZE, PATCH_DINOV2_SIZE),
            resample=Image.BILINEAR,
        )
        img.save(patch_dir / "aerial_518x518.png", format="PNG", optimize=True)

        # ---- 4. Greenhouse mask at PNOA resolution ----------------------
        mask_profile = _tif_profile(
            PATCH_PNOA_SIZE, PATCH_PNOA_SIZE, count=1, dtype="uint8"
        )
        mask_profile.update({
            "transform": pnoa_transform,
            "crs": self._pnoa.crs,
        })
        with rasterio.open(
            patch_dir / "greenhouse_mask.tif", "w", **mask_profile
        ) as dst:
            dst.write(mask_data, 1)

        # ---- 5. metadata.json -------------------------------------------
        (patch_dir / "metadata.json").write_text(
            json.dumps(report.to_patch_metadata(), indent=2, default=str)
        )

    # ------- batch driver -------------------------------------------------

    def cut_all(self) -> list[PatchReport]:
        """Cut every patch in this tile; return the report list."""
        return [self.cut_one(spec) for spec in self.iter_patch_specs()]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _summarise(reports: list[PatchReport]) -> None:
    """Print a per-quadrant and global QC summary to stdout."""
    total = len(reports)
    kept = [r for r in reports if r.kept]
    dropped = [r for r in reports if not r.kept]

    # Per-quadrant breakdown
    by_quad: dict[str, dict[str, int]] = {}
    for r in reports:
        d = by_quad.setdefault(
            r.source_quadrant,
            {"total": 0, "kept": 0, "binary_pos": 0,
             "drop_pnoa": 0, "drop_s2nd": 0, "drop_water": 0},
        )
        d["total"] += 1
        if r.kept:
            d["kept"] += 1
            if r.greenhouse_binary:
                d["binary_pos"] += 1
        else:
            reason = r.drop_reason or ""
            if reason.startswith("pnoa_nodata"):
                d["drop_pnoa"] += 1
            elif reason.startswith("s2_nodata"):
                d["drop_s2nd"] += 1
            elif reason.startswith("s2_water"):
                d["drop_water"] += 1

    print()
    print("=" * 90)
    print(f"{'quadrant':12s} {'total':>7s} {'kept':>7s} {'gh+':>6s}  "
          f"{'edge':>6s} {'s2nd':>6s} {'water':>6s}")
    print("=" * 90)
    for q in sorted(by_quad):
        d = by_quad[q]
        gh_pct = (100.0 * d["binary_pos"] / d["kept"]) if d["kept"] else 0.0
        print(
            f"{q:12s} "
            f"{d['total']:>7d} {d['kept']:>7d} "
            f"{d['binary_pos']:>5d} ({gh_pct:>4.1f}%) "
            f"{d['drop_pnoa']:>6d} {d['drop_s2nd']:>6d} {d['drop_water']:>6d}"
        )
    print("-" * 90)

    pos = sum(1 for r in kept if r.greenhouse_binary)
    pos_pct = (100.0 * pos / len(kept)) if kept else 0.0
    print(
        f"{'TOTAL':12s} {total:>7d} {len(kept):>7d} "
        f"{pos:>5d} ({pos_pct:>4.1f}%) "
        f"{sum(1 for r in dropped if (r.drop_reason or '').startswith('pnoa_nodata')):>6d} "
        f"{sum(1 for r in dropped if (r.drop_reason or '').startswith('s2_nodata')):>6d} "
        f"{sum(1 for r in dropped if (r.drop_reason or '').startswith('s2_water')):>6d}"
    )
    print()
    print(f"Greenhouse-fraction summary across kept patches:")
    if kept:
        gh = np.array([r.greenhouse_fraction for r in kept])
        print(
            f"  min={gh.min():.4f}  median={np.median(gh):.4f}  "
            f"mean={gh.mean():.4f}  max={gh.max():.4f}"
        )


def _main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m almeria.patches",
        description=(
            "Cut paired (PNOA + Sentinel-2 + mask) patches from the 6-tile "
            "Almería dataset."
        ),
    )
    parser.add_argument(
        "--quadrant",
        type=str,
        default=None,
        help="Limit to one quadrant id like '1058_1'. Default: all 6.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Iterate every candidate patch and compute QC stats but write "
            "no files. Cheap way to tune filtering thresholds."
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help=(
            "Write a JSON QC report covering every kept and dropped patch."
        ),
    )
    parser.add_argument(
        "--pnoa-dir",
        type=Path,
        default=None,
        help="Override the PNOA tile directory.",
    )
    parser.add_argument(
        "--s2-path",
        type=Path,
        default=None,
        help="Override the Sentinel-2 mosaic path.",
    )
    parser.add_argument(
        "--mask-dir",
        type=Path,
        default=None,
        help="Override the mask directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "Override the samples output directory. "
            "Default: $ALMERIA_PROCESSED_DIR/samples/."
        ),
    )
    args = parser.parse_args(argv)

    pnoa_dir = args.pnoa_dir or settings.pnoa_dir
    s2_path = args.s2_path or find_s2_mosaic()
    mask_dir = args.mask_dir or (settings.processed_dir / "masks")
    out_dir = args.out_dir or (settings.processed_dir / SAMPLES_SUBDIR)

    tiles = find_pnoa_tiles(pnoa_dir)
    if args.quadrant:
        tiles = [t for t in tiles if args.quadrant in t.name]
        if not tiles:
            print(
                f"ERROR: no PNOA tile matched --quadrant {args.quadrant!r}",
                file=sys.stderr,
            )
            return 1

    print(f"PNOA tiles to process: {len(tiles)}")
    for t in tiles:
        print(f"  {t.name}")
    print(f"S2 mosaic: {s2_path}")
    print(f"Mask dir : {mask_dir}")
    print(f"Out dir  : {out_dir}{'  (DRY RUN — no writes)' if args.dry_run else ''}")
    print()

    all_reports: list[PatchReport] = []
    for tile in tiles:
        mask_p = pnoa_mask_path(tile, mask_dir)
        mask_s = s2_mask_path(tile, mask_dir)
        if not mask_p.exists():
            print(
                f"ERROR: PNOA-resolution mask not found at {mask_p}. "
                "Run `python -m almeria.labels --quadrant "
                f"{extract_quadrant_id(tile).removeprefix('h25_')}` first.",
                file=sys.stderr,
            )
            return 1

        print(f"Cutting {extract_quadrant_id(tile)} from {tile.name}…")
        with PatchCutter(
            pnoa_tile_path=tile,
            s2_mosaic_path=s2_path,
            pnoa_mask_path_=mask_p,
            s2_mask_path_=mask_s,
            out_dir=out_dir,
            dry_run=args.dry_run,
        ) as cutter:
            reports = cutter.cut_all()

        kept = sum(1 for r in reports if r.kept)
        print(f"  candidates={len(reports)}  kept={kept}  dropped={len(reports) - kept}")
        all_reports.extend(reports)

    _summarise(all_reports)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps([asdict(r) for r in all_reports], indent=2, default=str)
        )
        print(f"\nWrote JSON report: {args.report}")

    return 0


if __name__ == "__main__":
    sys.exit(_main())
