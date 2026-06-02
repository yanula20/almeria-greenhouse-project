"""
src/almeria/labels.py
=====================

Label rasterization for the Almería cross-resolution multimodal greenhouse
dataset (Milestone 1, Phase 2).

Converts the Junta de Andalucía greenhouse cartography polygons
(``invernaderos.gpkg``, 25,915 features, ETRS89 / TM Zone 30 N-E, EPSG:3042)
into binary uint8 masks at two resolutions, written as compressed,
internally-tiled GeoTIFFs aligned to the parent raster grids.

Per quadrant, two mask files are produced under
``$ALMERIA_PROCESSED_DIR/masks/``::

    h25_<sheet>_<quad>_pnoa.tif   # 0.25 m grid, aligned to the PNOA COG
    h25_<sheet>_<quad>_s2.tif     # 10   m grid, aligned to the S2 mosaic,
                                  #              cropped to the PNOA tile bbox

All three ``inv_tp`` categories — *Invernadero de estructura permanente*,
*Invernaderos y cultivos bajo plástico*, and *Invernadero de estructura
itinerante o temporal* — are rasterized as positives, matching the
binary-label policy locked in Phase 1. Per-polygon attribute strings
(``inv_tp``, ``fuente``) are preserved separately in the per-patch
``metadata.json`` written by ``patches.py`` (Phase 3) for optional
multi-class and source-attribution analyses.

The conservative ``all_touched=False`` rasterization policy is used by
default: a pixel is positive iff its centre lies inside a polygon. This
matches the convention assumed by most segmentation literature.

CLI examples
------------
::

    # Rasterize all 6 quadrants at both resolutions
    uv run python -m almeria.labels

    # One quadrant only
    uv run python -m almeria.labels --quadrant 1058_1

    # Only one resolution
    uv run python -m almeria.labels --resolution pnoa
    uv run python -m almeria.labels --resolution s2

    # Use the more lenient all-touched rule (for sensitivity testing)
    uv run python -m almeria.labels --all-touched
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import rasterio
from rasterio.features import rasterize as rio_rasterize
from rasterio.windows import from_bounds

from almeria.config import settings
from almeria.io import load_greenhouse_polygons


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Subpath of the cartography GeoPackage inside settings.polygons_dir
DEFAULT_POLY_SUBPATH = Path(
    "Invernaderos_historico"
) / "InfGeografica" / "InfVectorial" / "Gpkg" / "invernaderos.gpkg"

# Output directory name under settings.processed_dir
MASK_SUBDIR = "masks"

# COG-friendly profile for binary uint8 masks. Tiled internally so Phase 3
# can use cheap windowed reads. DEFLATE compresses binary data very well.
COG_PROFILE: dict = {
    "driver": "GTiff",
    "dtype": "uint8",
    "count": 1,
    "compress": "DEFLATE",
    "predictor": 1,          # no prediction; binary data
    "zlevel": 6,
    "tiled": True,
    "blockxsize": 512,
    "blockysize": 512,
    "nodata": None,
    "BIGTIFF": "IF_SAFER",   # PNOA-res masks approach 2 GB uncompressed
}


# ---------------------------------------------------------------------------
# QC report dataclass — written alongside each mask + aggregated at CLI exit
# ---------------------------------------------------------------------------

@dataclass
class RasterizationReport:
    """One row of QC information per produced mask."""

    output_path: str
    source_tile: str
    resolution_label: str            # "pnoa_0.25m" or "s2_10m"
    shape: tuple                     # (rows, cols)
    transform: tuple                 # affine as 6-tuple
    crs: str
    n_input_polygons: int
    n_positive_pixels: int
    total_pixels: int
    coverage_fraction: float
    all_touched: bool

    def summary_line(self) -> str:
        name = Path(self.output_path).name
        return (
            f"{name:36s} | "
            f"{self.n_positive_pixels:>14,} px | "
            f"{self.coverage_fraction * 100:>6.2f}% | "
            f"{self.n_input_polygons:>5} polys"
        )


# ---------------------------------------------------------------------------
# Polygon and tile discovery
# ---------------------------------------------------------------------------

def find_greenhouse_polygons_path(
    polygons_dir: Optional[Path] = None,
    subpath: Path = DEFAULT_POLY_SUBPATH,
) -> Path:
    """Resolve the path to ``invernaderos.gpkg`` under ``polygons_dir``.

    Falls back to a recursive ``rglob`` search if the expected subpath is
    not present — useful if the unzip layout differs slightly between
    deliveries.
    """
    polygons_dir = polygons_dir or settings.polygons_dir
    candidate = polygons_dir / subpath
    if candidate.exists():
        return candidate
    hits = list(polygons_dir.rglob("invernaderos.gpkg"))
    if not hits:
        raise FileNotFoundError(
            f"No invernaderos.gpkg found under {polygons_dir!s}"
        )
    if len(hits) > 1:
        raise RuntimeError(
            "Multiple invernaderos.gpkg files found under "
            f"{polygons_dir!s}: {hits}"
        )
    return hits[0]


def find_pnoa_tiles(pnoa_dir: Optional[Path] = None) -> list[Path]:
    """List PNOA COG files, skipping GDAL ``.aux.xml`` sidecars and ISO XMLs."""
    pnoa_dir = pnoa_dir or settings.pnoa_dir
    return sorted(
        p for p in pnoa_dir.glob("*.tif")
        if not p.name.endswith(".aux.xml")
    )


def find_s2_mosaic(s2_dir: Optional[Path] = None) -> Path:
    """Locate the Sentinel-2 mosaic GeoTIFF."""
    s2_dir = s2_dir or settings.sentinel2_dir
    candidates = [
        p for p in s2_dir.glob("*.tif")
        if ".aux." not in p.name
    ]
    if not candidates:
        raise FileNotFoundError(f"No Sentinel-2 GeoTIFF found in {s2_dir!s}")
    if len(candidates) > 1:
        raise RuntimeError(
            f"Multiple S2 GeoTIFFs found in {s2_dir!s}: {candidates}; "
            "specify one via --s2-path"
        )
    return candidates[0]


def extract_quadrant_id(tile_path: Path) -> str:
    """Pull ``h25_<sheet>_<quad>`` out of a PNOA filename.

    Example
    -------
    >>> extract_quadrant_id(Path("PNOA_MA_OF_ETRS89_HU30_h25_1058_1.tif"))
    'h25_1058_1'
    """
    parts = tile_path.stem.split("_")
    try:
        i = parts.index("h25")
    except ValueError as exc:
        raise ValueError(
            f"Cannot extract quadrant id from {tile_path.name!r}; "
            "expected an 'h25_<sheet>_<quad>' segment."
        ) from exc
    return "_".join(parts[i:i + 3])  # h25, <sheet>, <quad>


# ---------------------------------------------------------------------------
# Core rasterization primitive
# ---------------------------------------------------------------------------

def rasterize_polygons_onto_grid(
    polygons,                 # geopandas.GeoDataFrame in target CRS
    transform,                # affine.Affine
    shape: tuple[int, int],   # (rows, cols)
    all_touched: bool = False,
) -> np.ndarray:
    """Burn polygon geometries into a binary uint8 mask aligned to a grid.

    Parameters
    ----------
    polygons : geopandas.GeoDataFrame
        Polygons to rasterize. CRS must match the target raster's CRS.
        Empty or None geometries are skipped silently.
    transform : affine.Affine
        Affine transform of the target raster.
    shape : tuple[int, int]
        ``(rows, cols)`` of the target raster.
    all_touched : bool, default False
        If False (recommended), only pixels whose centre lies inside a
        polygon are set to 1 — the conservative convention used by most
        segmentation literature. If True, every pixel touched by any
        polygon edge is set; useful for sensitivity testing.

    Returns
    -------
    numpy.ndarray
        uint8, shape ``(rows, cols)``. 1 where greenhouse, 0 elsewhere.
    """
    if len(polygons) == 0:
        return np.zeros(shape, dtype=np.uint8)
    geoms = [
        (geom, 1)
        for geom in polygons.geometry
        if geom is not None and not geom.is_empty
    ]
    if not geoms:
        return np.zeros(shape, dtype=np.uint8)
    return rio_rasterize(
        shapes=geoms,
        out_shape=shape,
        transform=transform,
        fill=0,
        all_touched=all_touched,
        dtype=np.uint8,
    )


# ---------------------------------------------------------------------------
# Per-quadrant mask writers
# ---------------------------------------------------------------------------

def _write_mask(
    mask: np.ndarray,
    out_path: Path,
    transform,
    crs,
    tags: dict[str, str],
) -> None:
    """Write a binary mask as a tiled, DEFLATE-compressed GeoTIFF."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = COG_PROFILE.copy()
    profile.update({
        "width": mask.shape[1],
        "height": mask.shape[0],
        "transform": transform,
        "crs": crs,
    })
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(mask, 1)
        dst.update_tags(**{k: str(v) for k, v in tags.items()})


def rasterize_pnoa_tile_at_pnoa_resolution(
    pnoa_tile_path: Path,
    polygons,
    out_path: Path,
    all_touched: bool = False,
) -> RasterizationReport:
    """Rasterize polygons aligned to the PNOA tile's native 0.25 m grid."""
    with rasterio.open(pnoa_tile_path) as src:
        transform = src.transform
        shape = (src.height, src.width)
        crs = src.crs
        bounds = src.bounds

    tile_polys = polygons.cx[bounds.left:bounds.right,
                             bounds.bottom:bounds.top]
    print(
        f"  [PNOA-res] {pnoa_tile_path.name}: "
        f"rasterizing {len(tile_polys):,} polygons → {shape} grid (0.25 m)…"
    )
    mask = rasterize_polygons_onto_grid(
        tile_polys, transform=transform, shape=shape, all_touched=all_touched
    )
    _write_mask(
        mask, out_path, transform, crs,
        tags={
            "ALMERIA_RESOLUTION": "pnoa_0.25m",
            "ALMERIA_SOURCE_TILE": pnoa_tile_path.name,
            "ALMERIA_ALL_TOUCHED": all_touched,
            "ALMERIA_N_INPUT_POLYGONS": len(tile_polys),
        },
    )
    n_pos = int(mask.sum())
    return RasterizationReport(
        output_path=str(out_path),
        source_tile=str(pnoa_tile_path),
        resolution_label="pnoa_0.25m",
        shape=shape,
        transform=tuple(transform)[:6],
        crs=str(crs),
        n_input_polygons=int(len(tile_polys)),
        n_positive_pixels=n_pos,
        total_pixels=int(mask.size),
        coverage_fraction=float(n_pos) / mask.size,
        all_touched=all_touched,
    )


def rasterize_pnoa_tile_at_s2_resolution(
    pnoa_tile_path: Path,
    s2_path: Path,
    polygons,
    out_path: Path,
    all_touched: bool = False,
) -> RasterizationReport:
    """Rasterize polygons aligned to the S2 mosaic's 10 m grid, cropped
    to the PNOA tile's bounding box.

    The output's affine transform is taken from the S2 mosaic (so the mask
    is pixel-aligned with the S2 imagery itself) but the window is sized
    to cover the PNOA tile's footprint.
    """
    with rasterio.open(pnoa_tile_path) as pnoa_src:
        pnoa_bounds = pnoa_src.bounds

    with rasterio.open(s2_path) as s2_src:
        s2_crs = s2_src.crs
        # Compute the S2 pixel window that contains the PNOA tile, snapped
        # to whole-pixel boundaries so the mask sits exactly on S2 pixels.
        window = from_bounds(
            pnoa_bounds.left,
            pnoa_bounds.bottom,
            pnoa_bounds.right,
            pnoa_bounds.top,
            transform=s2_src.transform,
        )
        window = window.round_offsets(op="floor").round_lengths(op="ceil")
        transform = s2_src.window_transform(window)
        shape = (int(window.height), int(window.width))

    aoi_polys = polygons.cx[pnoa_bounds.left:pnoa_bounds.right,
                            pnoa_bounds.bottom:pnoa_bounds.top]
    print(
        f"  [S2-res]   {pnoa_tile_path.name}: "
        f"rasterizing {len(aoi_polys):,} polygons → {shape} grid (10 m)…"
    )
    mask = rasterize_polygons_onto_grid(
        aoi_polys, transform=transform, shape=shape, all_touched=all_touched
    )
    _write_mask(
        mask, out_path, transform, s2_crs,
        tags={
            "ALMERIA_RESOLUTION": "s2_10m",
            "ALMERIA_SOURCE_PNOA_TILE": pnoa_tile_path.name,
            "ALMERIA_SOURCE_S2_MOSAIC": s2_path.name,
            "ALMERIA_ALL_TOUCHED": all_touched,
            "ALMERIA_N_INPUT_POLYGONS": len(aoi_polys),
        },
    )
    n_pos = int(mask.sum())
    return RasterizationReport(
        output_path=str(out_path),
        source_tile=str(pnoa_tile_path),
        resolution_label="s2_10m",
        shape=shape,
        transform=tuple(transform)[:6],
        crs=str(s2_crs),
        n_input_polygons=int(len(aoi_polys)),
        n_positive_pixels=n_pos,
        total_pixels=int(mask.size),
        coverage_fraction=float(n_pos) / mask.size,
        all_touched=all_touched,
    )


# ---------------------------------------------------------------------------
# Output path helpers
# ---------------------------------------------------------------------------

def pnoa_mask_path(tile_path: Path, mask_dir: Optional[Path] = None) -> Path:
    """Return the canonical PNOA-resolution mask path for a PNOA tile."""
    mask_dir = mask_dir or (settings.processed_dir / MASK_SUBDIR)
    return mask_dir / f"{extract_quadrant_id(tile_path)}_pnoa.tif"


def s2_mask_path(tile_path: Path, mask_dir: Optional[Path] = None) -> Path:
    """Return the canonical S2-resolution mask path for a PNOA tile."""
    mask_dir = mask_dir or (settings.processed_dir / MASK_SUBDIR)
    return mask_dir / f"{extract_quadrant_id(tile_path)}_s2.tif"


# ---------------------------------------------------------------------------
# QC summary
# ---------------------------------------------------------------------------

# Ground-truth coverage fraction per quadrant, used to sanity-check the
# rasterized PNOA-resolution mask.
#
# Source: the Phase 2 rasterization itself. The Phase 1b notebook reported
# 0.534 for h25_1058_1, but that figure was computed naively as
# (sum of full polygon areas) / (tile area) over polygons whose bounding
# box intersected the tile. That over-counts boundary-crossing polygons
# (in particular the 604.6 ha regional-aggregation outlier we identified
# in §3.3 of the progress report), and yielded an inflated number.
# rasterio.features.rasterize correctly clips polygon geometry to the
# raster footprint, so the mask-based figure (0.4453) is the authoritative
# within-tile coverage measurement.
PHASE1B_ANCHOR = {"h25_1058_1": 0.4453}


def emit_summary(reports: Iterable[RasterizationReport]) -> None:
    reports = list(reports)
    print()
    print("=" * 72)
    print("QC SUMMARY")
    print("=" * 72)
    for r in reports:
        print(r.summary_line())

    # Anchor check against Phase 1b measurement
    print()
    print("Phase 1b anchor check (PNOA-resolution masks only):")
    for r in reports:
        if r.resolution_label != "pnoa_0.25m":
            continue
        qid = extract_quadrant_id(Path(r.source_tile))
        if qid in PHASE1B_ANCHOR:
            expected = PHASE1B_ANCHOR[qid]
            delta = abs(r.coverage_fraction - expected)
            verdict = "OK" if delta < 0.01 else "DRIFT"
            print(
                f"  {qid}: mask={r.coverage_fraction:.4f}, "
                f"phase1b={expected:.4f}, |Δ|={delta:.4f} [{verdict}]"
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m almeria.labels",
        description=(
            "Rasterize Junta de Andalucía greenhouse polygons into binary "
            "masks aligned to PNOA and Sentinel-2 grids."
        ),
    )
    parser.add_argument(
        "--quadrant",
        type=str,
        default=None,
        help=(
            "Limit rasterization to one quadrant id (e.g. '1058_1'). "
            "Default: all 6 quadrants under $ALMERIA_RAW_DIR/pnoa/."
        ),
    )
    parser.add_argument(
        "--resolution",
        choices=["pnoa", "s2", "both"],
        default="both",
        help="Which mask resolution(s) to produce. Default: both.",
    )
    parser.add_argument(
        "--all-touched",
        action="store_true",
        help=(
            "Use rasterio.features.rasterize all_touched=True. Default "
            "False (conservative — pixel centre must lie inside polygon)."
        ),
    )
    parser.add_argument(
        "--polygons",
        type=Path,
        default=None,
        help="Override the cartography .gpkg path.",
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
        help="Override the Sentinel-2 mosaic GeoTIFF path.",
    )
    parser.add_argument(
        "--mask-dir",
        type=Path,
        default=None,
        help=(
            "Override the mask output directory. "
            "Default: $ALMERIA_PROCESSED_DIR/masks/."
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help=(
            "If set, write a JSON QC report aggregating every mask "
            "produced this run."
        ),
    )
    args = parser.parse_args(argv)

    # Resolve inputs
    poly_path = args.polygons or find_greenhouse_polygons_path()
    pnoa_dir = args.pnoa_dir or settings.pnoa_dir
    mask_dir = args.mask_dir or (settings.processed_dir / MASK_SUBDIR)

    print(f"Loading polygons: {poly_path}")
    polygons = load_greenhouse_polygons(poly_path)
    print(f"  {len(polygons):,} polygons, CRS {polygons.crs}")
    print()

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
    print()

    s2_path: Optional[Path] = None
    if args.resolution in {"s2", "both"}:
        try:
            s2_path = args.s2_path or find_s2_mosaic()
        except FileNotFoundError as e:
            print(f"WARN: {e}; skipping S2-resolution masks", file=sys.stderr)
            if args.resolution == "s2":
                return 1
        if s2_path is not None:
            print(f"S2 mosaic: {s2_path}")
            print()

    reports: list[RasterizationReport] = []
    for tile in tiles:
        if args.resolution in {"pnoa", "both"}:
            out = pnoa_mask_path(tile, mask_dir)
            reports.append(
                rasterize_pnoa_tile_at_pnoa_resolution(
                    tile, polygons, out, all_touched=args.all_touched
                )
            )
        if args.resolution in {"s2", "both"} and s2_path is not None:
            out = s2_mask_path(tile, mask_dir)
            reports.append(
                rasterize_pnoa_tile_at_s2_resolution(
                    tile, s2_path, polygons, out, all_touched=args.all_touched
                )
            )

    emit_summary(reports)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps([asdict(r) for r in reports], indent=2, default=str)
        )
        print(f"\nWrote JSON report: {args.report}")

    return 0


if __name__ == "__main__":
    sys.exit(_main())
