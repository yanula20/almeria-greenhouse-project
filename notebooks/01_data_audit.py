# %% [markdown]
# # 01 — Data Audit: PNOA + Sentinel-2 + Greenhouse Polygons
#
# **Milestone 1, Phase 1b** of the Almería cross-resolution multimodal
# greenhouse dataset.
#
# Purpose: verify that the three input modalities — PNOA aerial orthomosaics,
# Sentinel-2 surface-reflectance composite, and Junta de Andalucía greenhouse
# cartography — are spatially registered and ready for patch cutting in
# Phase 3. This notebook is the visual artifact reviewers will cite when asking
# *"how did you verify alignment?"*.
#
# **Inputs** (all in EPSG:25830 after `load_greenhouse_polygons` reprojection):
#
# - One PNOA orthomosaic tile (0.25 m resolution, 3-band RGB)
# - The August 2022 Sentinel-2 median composite over Campo de Dalías
#   (10 bands, 10 m resolution)
# - Junta de Andalucía greenhouse cartography (`invernaderos.gpkg`, 25,915 polygons)
#
# **Outputs**, saved to `docs/qc/<pnoa_tile_stem>/`:
#
# - `01_overview.png` — three-panel comparison: PNOA RGB / S2 false-color /
#   PNOA with polygon overlay
# - `02_zoom_inset.png` — native-resolution zoom over a dense greenhouse area
# - `audit_report.json` — machine-readable record of what was checked

# %%
import json
import sys
from pathlib import Path  # kept for future ad-hoc paths

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

from almeria.config import settings
from almeria.io import PNOATile, S2Mosaic, load_greenhouse_polygons


# %% [markdown]
# ## Configuration
#
# All directory paths come from `almeria.config.settings`, which is populated
# from the project's `.env` file (`ALMERIA_PROJECT_ROOT`, `ALMERIA_DATA_ROOT`,
# etc.). The PNOA tile to audit can be set three ways, in priority order:
#
# 1. CLI flag when running as a script:
#    ``uv run python notebooks/01_data_audit.py --quadrant 1058_1``
#    or ``--tile PNOA_MA_OF_ETRS89_HU30_h25_1058_1.tif``
# 2. Direct edit of `DEFAULT_PNOA_FILENAME` below (notebook-friendly — handy
#    when running cells interactively in VS Code or JupyterLab).
# 3. Otherwise, fall through to the default (currently tile 1058-1).
#
# A common batch pattern is to audit all six quadrants in one shell loop::
#
#     for q in 1057_2 1057_4 1058_1 1058_2 1058_3 1058_4; do
#         uv run python notebooks/01_data_audit.py --quadrant $q
#     done

# %%
import argparse

DEFAULT_PNOA_FILENAME = "PNOA_MA_OF_ETRS89_HU30_h25_1058_1.tif"
S2_FILENAME = "S2_almeria_aug2022.tif"


def _resolve_pnoa_filename() -> str:
    """Return the PNOA tile filename to audit.

    Uses argparse's ``parse_known_args`` so that any unrecognised arguments
    (e.g. Jupyter kernel launcher flags like ``-f /tmp/kernel-XXX.json``)
    are silently ignored — the same file therefore behaves correctly both
    as a CLI script (``python ... --quadrant 1058_2``) and as an inline
    notebook in VS Code / JupyterLab (no CLI args, falls back to default).
    """
    p = argparse.ArgumentParser(
        prog="01_data_audit",
        description="Audit one PNOA tile + S2 + greenhouse polygons.",
    )
    p.add_argument(
        "--tile",
        type=str,
        default=None,
        help="Full PNOA filename inside $ALMERIA_RAW_DIR/pnoa/.",
    )
    p.add_argument(
        "--quadrant",
        type=str,
        default=None,
        metavar="SHEET_QUAD",
        help="H25 quadrant id like '1058_1'. Expands to "
             "'PNOA_MA_OF_ETRS89_HU30_h25_<value>.tif'.",
    )
    args, _ = p.parse_known_args()
    if args.tile:
        return args.tile
    if args.quadrant:
        return f"PNOA_MA_OF_ETRS89_HU30_h25_{args.quadrant}.tif"
    return DEFAULT_PNOA_FILENAME


PNOA_FILENAME = _resolve_pnoa_filename()
print(f"Auditing tile: {PNOA_FILENAME}")

PNOA_PATH = settings.pnoa_dir / PNOA_FILENAME
S2_PATH = settings.sentinel2_dir / S2_FILENAME
POLY_PATH = (
    settings.polygons_dir
    / "Invernaderos_historico"
    / "InfGeografica"
    / "InfVectorial"
    / "Gpkg"
    / "invernaderos.gpkg"
)

QC_DIR = settings.project_root / "docs" / "qc" / PNOA_PATH.stem
QC_DIR.mkdir(parents=True, exist_ok=True)
print(f"QC outputs will land in: {QC_DIR}")


# %% [markdown]
# ## 1. Open each modality and print headers
#
# PNOA reader also parses the ISO 19139 XML sidecar — every field surfaced
# here ends up in the per-patch `metadata.json` later.

# %%
pnoa = PNOATile(PNOA_PATH)
pnoa.assert_crs()
print(pnoa)
print()
print("PNOA XML metadata:")
for k, v in pnoa.metadata.__dict__.items():
    print(f"  {k:18s} {v}")


# %%
s2 = S2Mosaic(S2_PATH)
s2.assert_crs()
print(s2)


# %%
polygons = load_greenhouse_polygons(POLY_PATH)
print(f"\nGreenhouse polygons loaded: {len(polygons):,} features")
print(f"CRS after load: {polygons.crs}")


# %% [markdown]
# ## 2. Compute the PNOA tile footprint and clip the other modalities

# %%
xmin, ymin, xmax, ymax = pnoa.summary.bounds
print(
    f"PNOA tile bbox (EPSG:25830): "
    f"({xmin:.1f}, {ymin:.1f}, {xmax:.1f}, {ymax:.1f})"
)
print(f"  width:  {xmax - xmin:.1f} m  ({(xmax - xmin) / 1000:.2f} km)")
print(f"  height: {ymax - ymin:.1f} m  ({(ymax - ymin) / 1000:.2f} km)")

# Spatial filter polygons to the tile footprint. `.cx` is a coordinate-based
# indexer; it returns rows whose geometry intersects the bbox.
polygons_in_tile = polygons.cx[xmin:xmax, ymin:ymax].copy()
print(f"\nPolygons intersecting tile: {len(polygons_in_tile):,}")
print(
    "Greenhouse-coverage fraction (polygon area / tile area): "
    f"{polygons_in_tile.area.sum() / ((xmax - xmin) * (ymax - ymin)):.3f}"
)

# Clip S2 to the same bbox with a windowed read (cheap, no full load).
with rasterio.open(S2_PATH) as src:
    s2_window = from_bounds(xmin, ymin, xmax, ymax, transform=src.transform)
    s2_crop = src.read(window=s2_window)
    s2_crop_transform = src.window_transform(s2_window)
print(f"\nS2 crop shape: {s2_crop.shape}  (bands, rows, cols)")


# %% [markdown]
# ## 3. Read a downsampled PNOA overview for plotting
#
# Full PNOA tile is ~60k × 38k pixels per band — too large to plot natively
# at any sensible figure size. Downsample on read to ~2000 pixels wide for
# the overview panel; the zoom inset below reads a small native-resolution
# window separately.

# %%
DOWNSAMPLE_W = 2000
with rasterio.open(PNOA_PATH) as src:
    scale = DOWNSAMPLE_W / src.width
    out_h = int(src.height * scale)
    pnoa_overview = src.read(
        out_shape=(src.count, out_h, DOWNSAMPLE_W),
        resampling=Resampling.bilinear,
    )
print(f"PNOA overview shape: {pnoa_overview.shape}  (bands, rows, cols)")
pnoa_rgb = np.transpose(pnoa_overview, (1, 2, 0))  # → (H, W, 3) for imshow


# %% [markdown]
# ## 4. Build a Sentinel-2 false-color RGB for visualization
#
# Band order in the exported mosaic is
# `[B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12]`, so 0-indexed: B3=1, B4=2, B8=6.
# Standard agricultural false-color uses NIR/Red/Green → highlights healthy
# vegetation in red and plastic greenhouses as bright white/pink.

# %%
S2_NODATA = 65535


def s2_false_color(bands_arr: np.ndarray) -> np.ndarray:
    """2–98 percentile-stretched NIR/Red/Green false-color RGB for display.

    Parameters
    ----------
    bands_arr : np.ndarray, shape (10, H, W), uint16
        Sentinel-2 crop in the exported band order.

    Returns
    -------
    np.ndarray, shape (H, W, 3), float32 in [0, 1]
    """
    bands = bands_arr[[6, 2, 1]].astype(np.float32)  # B8 (NIR), B4 (R), B3 (G)
    nodata = (bands_arr == S2_NODATA).any(axis=0)
    rgb = np.zeros_like(bands)
    for i in range(3):
        band = bands[i]
        valid = ~nodata & (band > 0)
        if valid.any():
            lo, hi = np.percentile(band[valid], [2, 98])
            rgb[i] = np.clip((band - lo) / max(hi - lo, 1.0), 0, 1)
    return np.transpose(rgb, (1, 2, 0))


s2_rgb = s2_false_color(s2_crop)
print(f"S2 false-color RGB shape: {s2_rgb.shape}")


# %% [markdown]
# ## 5. Three-panel overview plot
#
# Left: downsampled PNOA RGB. Middle: S2 false-color. Right: PNOA with all
# intersecting polygon boundaries overlaid in red. If the polygons line up
# with visible plastic in panels 1 and 3, alignment passes.

# %%
extent = (xmin, xmax, ymin, ymax)

fig, axes = plt.subplots(1, 3, figsize=(20, 7))

axes[0].imshow(pnoa_rgb, extent=extent)
axes[0].set_title(f"PNOA RGB (0.25 m, downsampled)\n{PNOA_PATH.name}")
axes[0].set_xlabel("Easting (m, EPSG:25830)")
axes[0].set_ylabel("Northing (m, EPSG:25830)")

axes[1].imshow(s2_rgb, extent=extent)
axes[1].set_title("Sentinel-2 false color\n(NIR/R/G, Aug 2022 median, 10 m)")
axes[1].set_xlabel("Easting (m)")

axes[2].imshow(pnoa_rgb, extent=extent)
polygons_in_tile.boundary.plot(
    ax=axes[2], color="red", linewidth=0.25, alpha=0.7
)
axes[2].set_title(
    f"PNOA + {len(polygons_in_tile):,} greenhouse polygons (red)"
)
axes[2].set_xlim(xmin, xmax)
axes[2].set_ylim(ymin, ymax)
axes[2].set_xlabel("Easting (m)")

plt.tight_layout()
overview_path = QC_DIR / "01_overview.png"
plt.savefig(overview_path, dpi=150, bbox_inches="tight")
print(f"Saved: {overview_path}")
plt.show()


# %% [markdown]
# ## 6. Native-resolution zoom inset
#
# Pick a polygon near the tile centre with area > 0.5 ha (so the zoom region
# is unambiguously in plasticulture). Read a 500 m × 500 m crop at native
# 0.25 m resolution (2000 × 2000 pixels) and overlay all polygons that fall
# inside that window. This is the pixel-level alignment evidence for the
# paper.

# %%
mid_x = (xmin + xmax) / 2
mid_y = (ymin + ymax) / 2
ZOOM_SIZE_M = 500  # 500 m × 500 m window

candidates = polygons_in_tile[polygons_in_tile["area_ha"] > 0.5].copy()
if len(candidates) == 0:
    print(
        "No polygons > 0.5 ha in this tile — falling back to the largest "
        "available polygon.",
        file=sys.stderr,
    )
    candidates = polygons_in_tile.nlargest(1, "area_ha").copy()

candidates["centroid_dist"] = (
    (candidates.geometry.centroid.x - mid_x) ** 2
    + (candidates.geometry.centroid.y - mid_y) ** 2
) ** 0.5
zoom_polygon = candidates.nsmallest(1, "centroid_dist").iloc[0]
zx = zoom_polygon.geometry.centroid.x
zy = zoom_polygon.geometry.centroid.y

zxmin, zxmax = zx - ZOOM_SIZE_M / 2, zx + ZOOM_SIZE_M / 2
zymin, zymax = zy - ZOOM_SIZE_M / 2, zy + ZOOM_SIZE_M / 2

with rasterio.open(PNOA_PATH) as src:
    zoom_window = from_bounds(zxmin, zymin, zxmax, zymax, transform=src.transform)
    pnoa_zoom = src.read(window=zoom_window)

pnoa_zoom_rgb = np.transpose(pnoa_zoom, (1, 2, 0))
zoom_polys = polygons_in_tile.cx[zxmin:zxmax, zymin:zymax]
print(
    f"Zoom centre: ({zx:.1f}, {zy:.1f})  |  "
    f"PNOA crop: {pnoa_zoom_rgb.shape}  |  "
    f"polygons in zoom: {len(zoom_polys)}"
)

fig, ax = plt.subplots(figsize=(10, 10))
ax.imshow(pnoa_zoom_rgb, extent=(zxmin, zxmax, zymin, zymax))
zoom_polys.boundary.plot(ax=ax, color="red", linewidth=1.0)
ax.set_xlim(zxmin, zxmax)
ax.set_ylim(zymin, zymax)
ax.set_title(
    f"PNOA native resolution (0.25 m) with greenhouse polygons\n"
    f"500 m × 500 m centred at ({zx:.0f}, {zy:.0f})"
)
ax.set_xlabel("Easting (m, EPSG:25830)")
ax.set_ylabel("Northing (m, EPSG:25830)")
plt.tight_layout()

zoom_path = QC_DIR / "02_zoom_inset.png"
plt.savefig(zoom_path, dpi=150, bbox_inches="tight")
print(f"Saved: {zoom_path}")
plt.show()


# %% [markdown]
# ## 7. Save a machine-readable audit report
#
# The JSON report is the paper-citable record of what was checked. It lives
# next to the figures and can be regenerated by re-running this notebook.

# %%
report = {
    "pnoa": {
        "path": str(PNOA_PATH),
        **pnoa.summary.to_dict(),
        "xml_metadata": {
            k: (str(v) if v is not None else None)
            for k, v in pnoa.metadata.__dict__.items()
        },
    },
    "s2": {
        "path": str(S2_PATH),
        **s2.summary.to_dict(),
        "crop_shape": list(s2_crop.shape),
    },
    "polygons": {
        "path": str(POLY_PATH),
        "total_features": int(len(polygons)),
        "features_in_tile": int(len(polygons_in_tile)),
        "tile_coverage_fraction": float(
            polygons_in_tile.area.sum() / ((xmax - xmin) * (ymax - ymin))
        ),
        "inv_tp_counts": (
            polygons_in_tile["inv_tp"].value_counts().to_dict()
        ),
        "fuente_counts": (
            polygons_in_tile["fuente"].value_counts().to_dict()
        ),
    },
    "alignment": {
        "all_modalities_epsg25830": True,
        "tile_bbox": [xmin, ymin, xmax, ymax],
        "zoom_centre": [float(zx), float(zy)],
        "zoom_size_m": ZOOM_SIZE_M,
    },
    "figures": [str(overview_path), str(zoom_path)],
}

report_path = QC_DIR / "audit_report.json"
report_path.write_text(json.dumps(report, indent=2, default=str))
print(f"Saved: {report_path}")


# %% [markdown]
# ## What to inspect visually
#
# 1. **Overview panel 1 (PNOA RGB)** — Campo de Dalías should be unmistakable:
#    a continuous white/grey mosaic of plastic roofs over most of the tile.
# 2. **Overview panel 2 (S2 false color)** — same coverage pattern, but at
#    10 m / pixel. Greenhouses appear as bright pinkish-white blobs; bare
#    soil shows brown; vegetation is red; sea is black.
# 3. **Overview panel 3 (PNOA + polygons)** — the red polygon boundaries
#    should sit on top of visible greenhouse roofs, not on bare ground or
#    roads. A few unboundaried greenhouses are expected (label drift —
#    documented in Limitations).
# 4. **Zoom inset** — at native 0.25 m resolution, every polygon edge should
#    align with the visible roof edge to within ~1–2 pixels (~0.5 m). Larger
#    offsets are a registration bug; the visible roofs without polygon
#    coverage are expected label noise.

# %% [markdown]
# ## Next steps
#
# - Repeat this audit for each of the six H25 quadrants (1057-{2,4},
#   1058-{1,2,3,4}) by editing `PNOA_PATH` and re-running. Each run produces
#   its own `docs/qc/<stem>/` directory.
# - The figures land in `docs/qc/` and feed directly into the dataset
#   paper's Figure 1 ("Data sources and alignment").
# - Once all six audits pass, move to Phase 2 (label rasterization,
#   `src/almeria/labels.py`).
