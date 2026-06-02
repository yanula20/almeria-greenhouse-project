"""
scripts/export_split_tiles.py
=============================

Build a vector layer (shapefile by default, or GeoPackage) of the six PNOA
H25 quadrant footprints, annotated with their geographic split assignment
(train / val / test) sourced from ``almeria.splits_config``. The output is
designed to be dragged into QGIS as an overlay layer so the split is
visually inspectable on top of any basemap, the PNOA tiles, or the
Sentinel-2 mosaic.

Output schema (one row per quadrant):

    quadrant   str    H25 quadrant id, e.g. "h25_1058_1"
    split      str    "train" | "val" | "test"
    sheet      str    MTN50 sheet, e.g. "1058"
    quad_num   int    Quadrant number, 1..4
    tile_file  str    Filename of the source PNOA COG
    x_min      float  Western edge in EPSG:25830 (m)
    y_min      float  Southern edge in EPSG:25830 (m)
    x_max      float  Eastern edge in EPSG:25830 (m)
    y_max      float  Northern edge in EPSG:25830 (m)
    area_km2   float  Tile area in km²
    geometry          Polygon (axis-aligned rectangle in EPSG:25830)

Usage::

    # Default: write outputs/tile_splits.shp (ESRI Shapefile)
    uv run python scripts/export_split_tiles.py

    # Alternative: write a GeoPackage (single-file, modern format)
    uv run python scripts/export_split_tiles.py --format gpkg

    # Override the output path
    uv run python scripts/export_split_tiles.py \\
        --output /tmp/my_splits.shp

QGIS styling
------------

After loading the shapefile into QGIS:
  1. Right-click the layer  →  Properties  →  Symbology.
  2. Change the symbol type from "Single Symbol" to "Categorized".
  3. Set "Value" to ``split`` and click "Classify".
  4. Adjust the colours (e.g. train = blue, val = orange, test = red),
     reduce the fill opacity to ~30 % so underlying imagery shows through,
     and bump the stroke width up to 1 mm.
  5. Right-click the layer  →  Properties  →  Labels  → tick "Single labels",
     value ``quadrant`` (or ``split``) for in-map text annotations.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import geopandas as gpd
import rasterio
from shapely.geometry import box

from almeria.config import settings
from almeria.io import EXPECTED_CRS
from almeria.labels import extract_quadrant_id, find_pnoa_tiles
from almeria.splits_config import SPLIT_MAP


def build_split_tile_layer(
    pnoa_dir: Optional[Path] = None,
) -> "gpd.GeoDataFrame":
    """Return a GeoDataFrame of PNOA tile footprints annotated with split."""
    tiles = find_pnoa_tiles(pnoa_dir or settings.pnoa_dir)
    if not tiles:
        raise FileNotFoundError(
            f"No PNOA tiles found under {pnoa_dir or settings.pnoa_dir}"
        )

    records: list[dict] = []
    sample_crs = None
    for tile in tiles:
        with rasterio.open(tile) as src:
            bounds = src.bounds
            crs = src.crs
        if sample_crs is None:
            sample_crs = crs
        elif str(crs) != str(sample_crs):
            raise ValueError(
                f"Mixed CRSes across tiles: {sample_crs} vs {crs} (on {tile.name})"
            )
        qid = extract_quadrant_id(tile)
        # qid is "h25_<sheet>_<quad>"
        parts = qid.split("_")
        records.append(
            {
                "quadrant": qid,
                "split":    SPLIT_MAP.get(qid, "unknown"),
                "sheet":    parts[1],
                "quad_num": int(parts[2]),
                "tile_file": tile.name,
                "x_min":    float(bounds.left),
                "y_min":    float(bounds.bottom),
                "x_max":    float(bounds.right),
                "y_max":    float(bounds.top),
                "area_km2": float(
                    (bounds.right - bounds.left)
                    * (bounds.top - bounds.bottom)
                    / 1e6
                ),
                "geometry": box(*bounds),
            }
        )

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=sample_crs)
    # Sanity check on CRS — every PNOA tile should be EPSG:25830 by now.
    if gdf.crs.to_epsg() != 25830:
        print(
            f"WARN: tile CRS {gdf.crs} differs from expected {EXPECTED_CRS}",
            file=sys.stderr,
        )
    return gdf


def write_layer(gdf: "gpd.GeoDataFrame", output_path: Path, fmt: str) -> None:
    """Write the GeoDataFrame to disk in the requested format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    driver = {"shp": "ESRI Shapefile", "gpkg": "GPKG"}[fmt]
    gdf.to_file(output_path, driver=driver)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="export_split_tiles.py",
        description=(
            "Export the 6 PNOA tile footprints annotated with their "
            "train/val/test split for use in QGIS."
        ),
    )
    parser.add_argument(
        "--format",
        choices=["shp", "gpkg"],
        default="shp",
        help="Output format. Default: shp (ESRI Shapefile).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Explicit output path. Default: "
            "$ALMERIA_PROJECT_ROOT/outputs/tile_splits.<ext>"
        ),
    )
    parser.add_argument(
        "--pnoa-dir",
        type=Path,
        default=None,
        help="Override the PNOA tile directory.",
    )
    args = parser.parse_args(argv)

    if args.output is None:
        args.output = (
            settings.project_root / "outputs" / f"tile_splits.{args.format}"
        )

    gdf = build_split_tile_layer(pnoa_dir=args.pnoa_dir)
    write_layer(gdf, args.output, args.format)

    print(f"Wrote {len(gdf)} tile footprints to {args.output}")
    if args.format == "shp":
        # Shapefile is a multi-file format; list siblings so the user can
        # zip / move them together.
        siblings = sorted(
            p for p in args.output.parent.glob(f"{args.output.stem}.*")
        )
        print("  sidecar files:")
        for p in siblings:
            print(f"    {p.name}")

    print()
    print(gdf.drop(columns="geometry").to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
