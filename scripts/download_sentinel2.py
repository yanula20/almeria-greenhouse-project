"""
scripts/download_sentinel2.py
=============================

Sentinel-2 L2A August 2022 cloud-masked median composite downloader for
Campo de Dalías, Almería. Replaces the earlier ``gee_sentinel2.py`` script
that did *not* perform per-scene cloud masking.

Produces a 10-band median composite of Sentinel-2 surface reflectance,
cast to uint16, reprojected to EPSG:25830 (matching the PNOA dataset),
at 10 m resolution. Per-scene cloud / cloud-shadow / thin-cirrus pixels
are masked out using the L2A Scene Classification Layer (SCL) **before**
the median is taken, so a single cloudy pixel in one scene cannot
contaminate the composite value at that location.

Cloud-masking policy
--------------------
For each scene, the following SCL classes are masked out (i.e. excluded
from the median):

    3   cloud shadow
    8   medium-probability cloud
    9   high-probability cloud
    10  thin cirrus

Classes kept include: 4 (vegetation), 5 (bare soil), 6 (water),
7 (unclassified), 11 (snow/ice — irrelevant in Almería in August),
and 2 (dark area — kept because deep shadow regions are sometimes valid).

Pixels masked in *every* August scene end up masked in the median; those
locations are then filled with the sentinel value 65535 by ``unmask`` and
tagged as ``nodata`` on the output GeoTIFF.

PREREQUISITES
-------------
Run via uv from the project root (recommended, no separate venv):

    cd $ALMERIA_PROJECT_ROOT
    uv add earthengine-api geemap          # one-time, if not yet installed
    earthengine authenticate                # one-time browser auth
    uv run python scripts/download_sentinel2.py

Alternative (using the standalone venv this script was originally written for):

    cd ~/Documents/moore/sentinel2
    source ~/Documents/moore/.venv/bin/activate
    python /path/to/this/script.py
    deactivate

USAGE
-----
    uv run python scripts/download_sentinel2.py

Output: ``$ALMERIA_SENTINEL2_DIR/S2_almeria_aug2022.tif``
(~196 MB, uint16, 10 bands, EPSG:25830, 10 m), with nodata = 65535 and
per-image tags documenting the cloud-masking policy.

VERIFICATION
------------
After download, sanity-check the file with the existing io.py CLI:

    uv run python -m almeria.io --type s2 \\
        $ALMERIA_SENTINEL2_DIR/S2_almeria_aug2022.tif

Expected: CRS = EPSG:25830, count = 10, resolution = (10.0, 10.0),
nodata = 65535.0.
"""

import ee
import geemap
import rasterio


# ---------------------------------------------------------------------------
# Earth Engine init
# ---------------------------------------------------------------------------
# Replace the project ID with your own EE-registered Cloud project if needed.
ee.Initialize(project="ee-donmoore26762671")


# ---------------------------------------------------------------------------
# Area of interest — Campo de Dalías, matching the PNOA coverage extent.
# Coordinates are lon/lat (EPSG:4326); reprojection to EPSG:25830 happens
# at download time.
# ---------------------------------------------------------------------------
almeria = ee.Geometry.Rectangle([-3.05, 36.65, -2.55, 36.95])


# ---------------------------------------------------------------------------
# Per-scene cloud masking via the SCL band
# ---------------------------------------------------------------------------
# Excluded SCL classes (set to 1 in the mask -> masked):
#   3  cloud shadow
#   8  medium-probability cloud
#   9  high-probability cloud
#   10 thin cirrus
#
# updateMask() sets a per-pixel weight of 0 for excluded pixels, so they
# do not contribute to subsequent reductions (median, mean, etc.).
# ---------------------------------------------------------------------------
SCL_EXCLUDED_CLASSES = (3, 8, 9, 10)


def mask_clouds(image: ee.Image) -> ee.Image:
    """Mask out cloud-related pixels from a single Sentinel-2 L2A scene."""
    scl = image.select("SCL")
    keep = (
        scl.neq(SCL_EXCLUDED_CLASSES[0])
        .And(scl.neq(SCL_EXCLUDED_CLASSES[1]))
        .And(scl.neq(SCL_EXCLUDED_CLASSES[2]))
        .And(scl.neq(SCL_EXCLUDED_CLASSES[3]))
    )
    return image.updateMask(keep)


# ---------------------------------------------------------------------------
# Build the Sentinel-2 collection: L2A surface reflectance (harmonized),
# August 2022, scenes under 10 % cloud, with per-scene SCL cloud masking.
# ---------------------------------------------------------------------------
s2 = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(almeria)
    .filterDate("2022-08-01", "2022-08-31")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 10))
    .map(mask_clouds)              # <-- new: per-scene SCL cloud masking
)

# Fail fast if the filters returned nothing.
n_images = s2.size().getInfo()
print(f"Images found in August 2022 (CLOUDY_PIXEL_PERCENTAGE<10): {n_images}")
assert n_images > 0, "No images match the filters — check date range / AOI."
print(
    f"Per-scene cloud masking active "
    f"(SCL classes {SCL_EXCLUDED_CLASSES} excluded before median)."
)


# ---------------------------------------------------------------------------
# Composite and dtype handling
# ---------------------------------------------------------------------------
# - median()    : per-pixel median across the cloud-masked scenes.
# - select(10)  : keep only the 10 bands relevant for surface segmentation;
#                 SCL is dropped from the output (the masking already used it).
# - toUint16()  : Sentinel-2 SR is natively integer reflectance (0..~10000).
#                 Casting here keeps the file at ~196 MB instead of ~462 MB
#                 (float64) with no meaningful data loss.
# - unmask(65535): any pixel that was masked in *every* August scene becomes
#                 the sentinel 65535, so it's distinguishable from real low
#                 reflectance.
# ---------------------------------------------------------------------------
image = (
    s2.median()
    .select(["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"])
    .toUint16()
    .unmask(65535)
    .clip(almeria)
)


# ---------------------------------------------------------------------------
# Download to local disk
# ---------------------------------------------------------------------------
# Try to resolve the output path via almeria.config.settings if available
# (project-aware path), otherwise fall back to the original hardcoded path.
try:
    from almeria.config import settings
    out_path = str(settings.sentinel2_dir / "S2_almeria_aug2022.tif")
except Exception:
    out_path = "/home/moore/Documents/moore/sentinel2/S2_almeria_aug2022.tif"

print(f"Downloading composite to: {out_path}")

geemap.download_ee_image(
    image,
    filename=out_path,
    region=almeria,
    crs="EPSG:25830",   # matches the PNOA coordinate system
    scale=10,           # 10 m per pixel
)


# ---------------------------------------------------------------------------
# Tag nodata + provenance metadata directly on the GeoTIFF
# ---------------------------------------------------------------------------
# geemap/geedim does not reliably write the GeoTIFF nodata tag, so set it
# explicitly. After this, rasterio / GDAL / QGIS automatically exclude the
# 65535 fill pixels from rendering, NDVI, and statistics.
#
# The provenance tags are paper-grade documentation that travel with the
# file: any reader can run `gdalinfo` and see exactly how the composite
# was constructed.
# ---------------------------------------------------------------------------
with rasterio.open(out_path, "r+") as ds:
    ds.nodata = 65535
    ds.update_tags(
        ALMERIA_SOURCE="COPERNICUS/S2_SR_HARMONIZED (Sentinel-2 L2A, harmonized)",
        ALMERIA_DATE_RANGE="2022-08-01..2022-08-31",
        ALMERIA_SCENE_FILTER="CLOUDY_PIXEL_PERCENTAGE<10",
        ALMERIA_CLOUD_MASK_POLICY=(
            f"Per-scene SCL mask; excluded classes "
            f"{','.join(str(c) for c in SCL_EXCLUDED_CLASSES)} "
            "(cloud shadow, medium-prob cloud, high-prob cloud, thin cirrus)"
        ),
        ALMERIA_COMPOSITE="per-pixel median over cloud-masked scenes",
        ALMERIA_BANDS="B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12",
        ALMERIA_NODATA_SENTINEL="65535",
        ALMERIA_TARGET_CRS="EPSG:25830",
        ALMERIA_TARGET_RESOLUTION_M="10",
        ALMERIA_GEE_PROJECT="ee-donmoore26762671",
    )

print(f"Done. Wrote {out_path}")
print(
    "Provenance tags embedded in the GeoTIFF; inspect via: "
    "gdalinfo <path>  or  uv run python -m almeria.io --type s2 <path>"
)
