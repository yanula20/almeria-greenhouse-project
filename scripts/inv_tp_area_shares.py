#!/usr/bin/env python3
"""
scripts/inv_tp_area_shares.py
=============================

Area shares of the three REDIAM ``inv_tp`` greenhouse categories (and the
three ``fuente`` provenance values) inside the six H25 quadrants used by the
dataset. Written for AAAI reviewer weakness #3, which asks what the three
merged label sub-categories are and how much each contributes.

Why this exists: the per-quadrant audit reports (docs/qc/*/audit_report.json)
already give POLYGON COUNTS, but they count every polygon that touches a
quadrant, so a polygon on a quadrant boundary is counted twice, and a tiny
polygon weighs the same as a huge one. This script reports AREA instead, and
counts each polygon once:

  1. load the REDIAM cartography (reprojected to EPSG:25830 by the loader),
  2. build the UNION of the six quadrant footprints (bboxes read from the
     audit reports, so no raster needs to be opened),
  3. clip the polygons to that union -- each polygon is clipped once, so
     boundary polygons are not double-counted,
  4. sum clipped area by inv_tp and by fuente, and print both tables.

Note: overlapping polygons (if any) are summed, not dissolved; the script
prints the overlap it finds so that effect is visible rather than hidden.

Deliberately does NOT import ``almeria.data`` (that pulls torch).

Usage::

    uv run python scripts/inv_tp_area_shares.py
"""

import json
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box
from shapely.ops import unary_union

from almeria.config import settings
from almeria.io import load_greenhouse_polygons
from almeria.labels import DEFAULT_POLY_SUBPATH

# Where the per-quadrant audit reports live (inside the repo, not the data root)
QC_DIR = settings.project_root / "docs" / "qc"


def main() -> None:
    # ---- 1. Quadrant footprints from the audit reports ---------------------
    reports = sorted(QC_DIR.glob("*/audit_report.json"))
    assert len(reports) == 6, f"expected 6 quadrant audit reports, found {len(reports)}"
    footprints = []
    for rep in reports:
        bbox = json.loads(rep.read_text())["alignment"]["tile_bbox"]  # [minx, miny, maxx, maxy]
        footprints.append(box(*bbox))
    region = unary_union(footprints)  # union => the seam overlap is counted once
    print(f"Region: 6 quadrants, union area = {region.area / 1e6:.1f} km^2")

    # ---- 2. Load and clip the cartography ----------------------------------
    gpkg = settings.polygons_dir / DEFAULT_POLY_SUBPATH
    gdf = load_greenhouse_polygons(gpkg)                 # EPSG:25830
    gdf = gdf[gdf.intersects(region)].copy()
    gdf["geometry"] = gdf.geometry.intersection(region)  # clip each polygon once
    gdf["area_m2"] = gdf.geometry.area

    # ---- 3. Overlap check (summed areas vs. dissolved area) -----------------
    summed = gdf["area_m2"].sum()
    dissolved = unary_union(gdf.geometry.values).area
    print(f"Greenhouse area: summed {summed / 1e6:.2f} km^2, dissolved {dissolved / 1e6:.2f} km^2 "
          f"(overlap {100 * (summed - dissolved) / summed:.2f}%)")
    print(f"Unique polygons intersecting region: {len(gdf)}\n")

    # ---- 4. Tables by inv_tp and by fuente ---------------------------------
    for field in ("inv_tp", "fuente"):
        table = gdf.groupby(field).agg(polygons=("area_m2", "size"), area_m2=("area_m2", "sum"))
        table["area_km2"] = table["area_m2"] / 1e6
        table["area_share_%"] = 100 * table["area_m2"] / summed
        table["polygon_share_%"] = 100 * table["polygons"] / len(gdf)
        table = table.drop(columns="area_m2").sort_values("area_km2", ascending=False)
        print(f"== by {field} ==")
        print(table.round(2).to_string(), "\n")

    # ---- 5. Cross-tab: confirms inv_tp <-> fuente correspondence ------------
    print("== area share (%) by inv_tp x fuente ==")
    xtab = gdf.pivot_table(index="inv_tp", columns="fuente", values="area_m2",
                           aggfunc="sum", fill_value=0) / summed * 100
    print(xtab.round(2).to_string())


if __name__ == "__main__":
    main()
