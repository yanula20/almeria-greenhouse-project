# Almería Cross-Resolution Multimodal Greenhouse Dataset
## Milestone 1 Progress Report

**Author:** Donald Moore
**Date:** May 2026
**Status:** Phases 0 through 5 + 5b complete. The dataset is built (4,939 paired patches), the geographic train/val/test split is locked, and five baseline models (three U-Nets and two frozen-encoder linear probes) are trained and evaluated against the held-out test split. Phase 6 (package polish, dataset card, paper submission) remains.

---

## 1. Project Overview

This work supports a master's thesis proposing a publishable benchmark dataset and a cross-resolution multimodal greenhouse-detection model for the Campo de Dalías plasticulture region of Almería, Spain. The dataset pairs three modalities that share the EPSG:25830 (ETRS89 / UTM zone 30N) coordinate reference system:

1. **PNOA aerial orthomosaics** at 0.25 m ground sample distance (Plan Nacional de Ortofotografía Aérea, Spain's national orthophoto programme operated by the Instituto Geográfico Nacional, IGN).
2. **Sentinel-2 Level-2A surface reflectance** at 10 m ground sample distance (ESA Copernicus programme, harmonised collection).
3. **Greenhouse cartography polygons** from the Junta de Andalucía's *Mapa de invernaderos histórico de Andalucía*, distributed by the regional environmental information network (REDIAM).

The thesis is structured into three publishable milestones. Milestone 1 is the dataset and benchmark paper covered by this report.

## 2. Scope of This Report

This report documents Phases 0 through 5 + 5b of Milestone 1: visual quality control, programmatic I/O and data audit, polygon-to-raster label rasterization, paired-patch cutting, geographic split assignment, the three baseline U-Net models (Sentinel-2-only, PNOA-only, and naive bilinear-upsample fusion), and two follow-on frozen-encoder linear-probe baselines (DINOv2 on PNOA aerial via Hugging Face Transformers, Prithvi-EO-1.0-100M on Sentinel-2 via IBM TerraTorch). The dataset is complete (4,939 paired patches across six MTN50 H25 quadrants), the geographic train/val/test split is locked (§11 / §12), and all five baselines have been trained and evaluated on the held-out test split — yielding the five-row Results table in §11.3 which serves as the headline numerical contribution for the eventual dataset paper. The remaining phase is Phase 6 (package polish, dataset card, paper submission), targeting the NeurIPS Datasets and Benchmarks track or IEEE Geoscience and Remote Sensing Letters.

## 3. Data Sources

### 3.1 PNOA aerial orthomosaics

The PNOA delivery used here is the *Máxima Actualidad* (most-current) product, delivered as Cloud Optimized GeoTIFF (COG) tiles indexed by the Spanish MTN50 national map sheet system. Six H25 quadrants were downloaded covering the eastern half of MTN50 sheet 1057 and the entirety of sheet 1058:

- H25-1057-2 and H25-1057-4 (eastern half of sheet 1057)
- H25-1058-1, H25-1058-2, H25-1058-3, H25-1058-4 (all of sheet 1058)

Each tile is approximately 60,160 by 37,632 pixels at 0.25 m resolution, three uint8 bands (RGB; the NIR-augmented PNOA-CIR product is a separate delivery and was not downloaded). Total raw size across the six tiles is approximately 2.6 GB. Each TIF ships with two sidecar files: a standards-compliant ISO 19115:2003 / ISO 19139 XML metadata document (used for provenance) and a small GDAL Persistent Auxiliary Metadata (PAM) `.tif.aux.xml` file (band statistics).

Coverage was confirmed visually in QGIS to encompass the densest plasticulture region of Campo de Dalías (the "Sea of Plastic"), El Ejido, Aguadulce, the southern slopes of the Sierra de Gádor, urban Almería, agricultural land without greenhouse cover, and the Mediterranean coastline. The combination of dense plasticulture and varied negative classes (sea, mountains, urban, non-protected agriculture) is methodologically desirable: a benchmark dataset drawn only from saturated greenhouse regions would not allow the model to learn what *not* a greenhouse looks like.

### 3.2 Sentinel-2 surface reflectance

A 10-band cloud-masked median composite was constructed for August 2022 using Google Earth Engine (GEE project `ee-donmoore26762671`) as the cloud-compute and access platform; the underlying source is ESA's Sentinel-2 Level-2A surface reflectance, accessed via the harmonised Earth Engine collection `COPERNICUS/S2_SR_HARMONIZED`. Cloud handling is applied at two levels. At the scene level, an initial `CLOUDY_PIXEL_PERCENTAGE < 10` filter restricts the August 2022 scene pool to acquisitions whose ESA-reported cloud cover is below 10 %. At the pixel level, the Level-2A Scene Classification Layer (SCL) is used to mask out cloud shadow (SCL class 3), medium-probability cloud (class 8), high-probability cloud (class 9), and thin cirrus (class 10) for every surviving scene before the per-pixel median is computed. Locations where every August 2022 scene was masked at that pixel end up flagged as no-data (sentinel value 65535) in the output. The cloud-handling provenance is embedded as `ALMERIA_*` tags in the GeoTIFF header so any reader can verify it with `gdalinfo` alone. The exported composite is a single GeoTIFF at 10 m resolution, 4470 by 3339 pixels, 10 uint16 bands, in band order [B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12]. Coastal-aerosol band B1, water-vapour band B9, and cirrus band B10 (already removed in L2A processing) were excluded to keep the dataset focused on bands useful for surface segmentation. The composite was exported in EPSG:25830 directly from Earth Engine so it shares the PNOA CRS without any reprojection.

### 3.3 Junta de Andalucía greenhouse cartography

The cartography file `invernaderos.gpkg` is a GeoPackage of 25,915 polygon features covering the entirety of Andalucía (not just Campo de Dalías). It carries three attribute fields and was delivered in EPSG:3042 (ETRS89 / TM Zone 30 N-E).

Importantly, EPSG:3042 uses the same projection parameters as EPSG:25830 (same datum, same central meridian, same scale factor, same false easting) but with a swapped axis order — northing-easting rather than easting-northing. In practice, a geopandas read normalises the axis order at parse time, so the projected coordinates are numerically identical to those in EPSG:25830, and the reprojection performed by our I/O layer is effectively a metadata-only axis-order normalisation rather than a true coordinate transformation. This is lossless at the polygon vertex level and explains why visual alignment in QGIS appeared perfect despite the apparent CRS mismatch.

The three attribute fields and their interpretations are:

- **`inv_tp`** ("invernadero tipo" — greenhouse type), a Spanish string with three possible values, all of which constitute plasticulture for the purposes of binary greenhouse detection. The values and their distribution across all of Andalucía are:
  - `Invernadero de estructura permanente` (permanent-structure greenhouse): **14,081 polygons**
  - `Invernaderos y cultivos bajo plástico` (greenhouses and crops under plastic): **8,091 polygons**
  - `Invernadero de estructura itinerante o temporal` (itinerant or temporary structure greenhouse): **3,743 polygons**

- **`fuente`** (source dataset), reflecting the inventory of provenance for each polygon. The three observed values are:
  - `SIGPAC_2024 + sipna20_2024_01` — both the Sistema de Información Geográfica de Parcelas Agrícolas (SIGPAC) 2024 inventory and the *Sistema de Información del Patrimonio Natural de Andalucía* (SIPNA, 2020 vintage, delivered January 2024) agree: **14,364 polygons**
  - `SIGPAC_2024` — SIGPAC alone, corresponding exactly to the `Invernaderos y cultivos bajo plástico` category: **8,091 polygons**
  - `sipna20_2024_01` — SIPNA 2020 alone: **3,460 polygons**

- **`area_ha`** (polygon area in hectares). Statistics across all 25,915 polygons: minimum 0.0011 ha (≈ 11 m², likely digitisation noise on small structures), median 0.59 ha, mean 2.53 ha, 75th percentile 1.77 ha, maximum 604.6 ha. The maximum is an outlier corresponding to a single very large aggregation polygon (≈ 6 km²); whether this represents a true contiguous complex or a SIGPAC dissolved aggregate is noted in §13 Limitations.

## 4. Phase 0 — Visual Quality Control (QGIS)

All six PNOA tiles, the Sentinel-2 composite, and the cartography were loaded as overlay layers in QGIS. Three checks were performed:

1. **Coverage check.** With OpenStreetMap as a basemap, the loaded tiles unambiguously cover the Campo de Dalías plasticulture region. The white-plastic mosaic characteristic of the "Sea of Plastic" is visually dominant in tiles 1058-1 through 1058-4 in particular.

2. **Cross-modality registration check.** The Sentinel-2 composite and PNOA tiles align over identical features (coastlines, urban edges, mountain ridges) with no visually detectable offset.

3. **Label alignment check.** The greenhouse polygons overlay cleanly on visible greenhouse roofs in both the PNOA and Sentinel-2 layers, with the exception of a small number of greenhouses visible in the 2022 PNOA imagery that are not represented in the polygon set. This is consistent with the cartography source mix (SIPNA 2020 + SIGPAC 2024) having coverage gaps in some sub-regions, and corresponds to the temporal-drift label noise discussed in §13.

## 5. Phase 1a — Reproducible I/O Layer

The Python module `src/almeria/io.py` was implemented to provide a reproducible, importable, and command-line-callable interface to all three modalities. The module is the foundation of every subsequent phase: label rasterization, patch cutting, train/val/test split assignment, and baseline evaluation all load data through this interface to guarantee uniform CRS, uniform error handling, and uniform metadata extraction.

### 5.1 Module contents

The module exposes:

- **`PNOATile`** — a wrapper class for a single PNOA COG. Opens the GeoTIFF via rasterio; parses the matching ISO 19139 XML sidecar (e.g., `PNOA_MA_OF_ETRS89_HU30_h25_1058_1.xml`, deliberately *not* the GDAL-generated `.tif.aux.xml`); exposes the raster's CRS, bounds, width/height, band count, dtype, resolution, and nodata sentinel; supports windowed reads; and asserts that the file is in EPSG:25830.

- **`S2Mosaic`** — the analogous wrapper for the Sentinel-2 composite, minus XML parsing (Sentinel-2 metadata lives in the GeoTIFF tags themselves rather than a sidecar).

- **`load_greenhouse_polygons`** — a function that opens the cartography GeoPackage with geopandas, asserts that the file has a CRS, and (by default) auto-reprojects from any source CRS to EPSG:25830 with a stderr notice. The function is the single entry point for polygon loading in all downstream code, so the EPSG:3042 → EPSG:25830 normalisation happens exactly once and is centralised.

- **`PNOAMetadata`** — a dataclass that holds the parsed XML fields and is serialised verbatim into each per-patch `metadata.json` for provenance.

- A command-line interface (`python -m almeria.io <path>`) that auto-classifies a file as PNOA / Sentinel-2 / polygons based on extension and sidecar presence, then prints a one-page summary or JSON record.

### 5.2 PNOA XML metadata extraction

PNOA's XML sidecars follow ISO 19115:2003 / 19139 with the standard `gmd:` (metadata) and `gco:` (common) namespaces. Field extraction is namespace-aware (XPath against these namespaces) rather than substring-based, so the parser is robust across different PNOA deliveries. The fields extracted for each tile and surfaced in the audit report are:

- `file_identifier` — the PNOA fileIdentifier (e.g., `230721_PNOA_MA_OF_ETRS89_HU30_h25_1058_1`)
- `metadata_date` — the `gmd:dateStamp` when the metadata record itself was authored (2023-08-01 in our deliveries)
- `acquisition_date` — the dataset's own `creation` CI_Date from the `MD_DataIdentification/citation` block (2023-07-21 in our deliveries)
- `crs` — the CRS URI from `gmd:referenceSystemInfo`
- `resolution_m` — the `gmd:spatialResolution` distance in metres (0.25)
- `sheet` — the dataset title (containing the MTN50 sheet identifier)
- `organisation` — the responsible IGN contact

An important provenance subtlety surfaced during this phase: the field labelled `acquisition_date` in the dataclass extracts the *orthophoto product creation date* per ISO 19139, not the literal flight date. The actual flight date for this delivery (summer 2022, August in the CNIG portal filter) is encoded only by PNOA's release-batch convention — the 2023-07 production batch contains the August 2022 flights — and does not appear as a dedicated tag in the XML. Per-patch metadata therefore stores both the XML-derived `pnoa_product_creation_date` (2023-07-21) and an external `pnoa_flight_window` ("2022-08") known from PNOA's published batch index.

### 5.3 Polygon attribute schema

The schema interpretation in §3.3 emerged from the Phase 1a inspection step and is documented here to flow into Phase 2's rasterization decisions. For the binary greenhouse mask all three `inv_tp` values are treated as positives — every category represents plasticulture and is visually indistinguishable from satellite imagery. The `inv_tp` string and the `fuente` provenance string are stored at near-zero cost in each patch's `metadata.json` to future-proof the dataset for an optional multi-class baseline and for source-attribution analyses.

### 5.4 Command-line verification

Each of the three modalities was verified through the CLI. All three return populated headers, CRS reports of EPSG:25830 (after auto-reprojection in the polygon case), expected resolutions (0.25 m for PNOA, 10 m for Sentinel-2), and fully-populated XML metadata for the PNOA tile.

## 6. Phase 1b — Data Audit Notebook

The notebook `notebooks/01_data_audit.py` (written in jupytext py:percent format for git-friendly versioning and dual notebook / script use) executes the full per-tile audit in a single reproducible run. It accepts a CLI argument (`--quadrant 1058_1` or `--tile <filename>`) when run as a script, or falls through to a default constant when opened interactively in VS Code or JupyterLab. For a chosen PNOA tile it: opens all three modalities through the I/O layer; computes the tile's bounding box; spatially clips the Sentinel-2 mosaic and the polygon set to that footprint via a windowed raster read and a coordinate-indexed geopandas slice; reads a downsampled PNOA overview (~2000 px wide) suitable for plotting; constructs an NIR/Red/Green false-colour Sentinel-2 image with 2-98 percentile stretching; and emits three artefacts per tile under `docs/qc/<tile_stem>/`:

- `01_overview.png` — a three-panel comparison: PNOA RGB | Sentinel-2 false-colour | PNOA with polygon boundaries overlaid in red.
- `02_zoom_inset.png` — a 500 m × 500 m crop at native 0.25 m resolution, centred on a polygon of area > 0.5 ha closest to the tile centre, with overlaid polygon boundaries. This is the pixel-level alignment evidence.
- `audit_report.json` — a machine-readable record containing the PNOA tile's full XML metadata, the Sentinel-2 crop shape, the polygon counts per `inv_tp` and `fuente` value within the tile, and the bounding boxes for both the overview and zoom regions.

### 6.1 Results for tile 1058-1

The first tile audited (H25-1058-1, a training-set tile under the revised geographic split documented in §12) produced the following headline numbers:

- Tile bounding box: 15,040 m by 9,408 m (141.5 km²) centred on Aguadulce / El Ejido.
- Polygons intersecting the tile: **818**.
- **Greenhouse coverage fraction: 0.4453** (44.53 % of the tile area is under plastic), measured authoritatively by Phase 2's pixel-accurate rasterization. A first Phase 1b estimate of 0.534 was produced by summing full polygon areas over polygons whose bounding box intersected the tile; that figure over-counted boundary-crossing polygons (notably the 604.6 ha regional-aggregation outlier discussed in §3.3) and has been superseded by the Phase 2 measurement. 44.5 % still places this tile firmly in the densest plasticulture band of Campo de Dalías and provides near-ideal binary class balance.

Visual inspection of the figures confirmed (a) the dominance of plasticulture in the PNOA RGB and Sentinel-2 false-colour panels, (b) clean alignment of polygon boundaries on visible greenhouse roofs in the overview panel 3, and (c) pixel-level (≤ 1–2 native PNOA pixels, ~ 0.25–0.5 m) alignment between polygon edges and roof edges in the zoom inset.

### 6.2 Results for additional tiles

The audit was repeated on each of the six quadrants and the alignment was visually confirmed in every case. Each run produces its own `docs/qc/<stem>/` directory of figures and a JSON record, which collectively form Figure 1 ("Data sources and alignment") of the eventual dataset paper.

## 7. Phase 2 — Label Rasterization

The greenhouse cartography polygons were converted to binary raster masks at two resolutions matching the parent rasters' pixel grids: PNOA (0.25 m) and Sentinel-2 (10 m). For each of the six H25 quadrants, two mask files were produced under `data/almeria_dataset/processed/masks/`: `h25_<sheet>_<quad>_pnoa.tif` (aligned to the parent PNOA COG's transform, ~60,160 × 37,632 pixels) and `h25_<sheet>_<quad>_s2.tif` (aligned to the Sentinel-2 mosaic's pixel grid, cropped to the PNOA tile's bounding box, ~1,504 × 941 pixels). Rasterization uses `rasterio.features.rasterize` with `all_touched=False` — a pixel is positive iff its centre lies inside a polygon, the conservative convention used by most segmentation literature. All three `inv_tp` categories are rasterized as positives, matching the binary-label policy. Masks are written as DEFLATE-compressed internally-tiled GeoTIFFs with provenance tags embedded in the file header. Implementation lives in `src/almeria/labels.py` with a CLI surface mirroring `io.py`.

### 7.1 Per-quadrant coverage results

| Quadrant | Coverage | Polygons | Planned split |
|----------|---------:|---------:|---------------|
| h25_1057_2 | 25.16 % | 1,237 | test |
| h25_1057_4 | 10.69 % |   208 | test |
| h25_1058_1 | 44.53 % |   818 | train |
| h25_1058_2 | 26.80 % |   716 | train |
| h25_1058_3 | 47.44 % |   336 | train |
| h25_1058_4 | 11.83 % |   120 | val |

The PNOA-resolution and Sentinel-2-resolution masks agree to within 0.01 % on every quadrant (pixel discretization noise only), confirming the rasterization is mathematically consistent at both scales. Aggregate across all six tiles: 3.77 billion positive pixels at 0.25 m = 235.9 km² of greenhouse coverage out of 850.9 km² total tile area = **27.7 % aggregate coverage**. This figure is consistent with the published Campo de Dalías literature (~300 km² of plasticulture in the canonical core region), confirming the six-tile selection captures approximately 80 % of the core.

### 7.2 Phase 1b vs Phase 2 anchor correction

A built-in regression check during Phase 2 compared the rasterization-derived coverage for tile 1058-1 (0.4453) against the Phase 1b notebook's earlier estimate (0.534) and flagged a drift of 8.9 percentage points. Investigation revealed that the Phase 1b figure was computed naively as (sum of full polygon areas) / (tile area) over polygons whose bounding box intersected the tile, which over-counted boundary-crossing polygons (notably the 604.6 ha aggregation polygon, which contributes 4.2 % of any tile its envelope touches). The Phase 2 method correctly clips polygon geometry to the raster footprint via `rasterio.features.rasterize`, producing the authoritative figure. Documentation and downstream anchors were updated. This is the kind of small methodological correction that an explicit anchor check is designed to surface; without it the over-counted figure would have propagated into the paper.

## 8. Phase 3 — Patch Cutting with Paired Geometry

The 12 mask files plus the six PNOA tiles plus the cloud-masked Sentinel-2 composite are reduced to a per-sample dataset of paired patches by `src/almeria/patches.py`. For each PNOA tile, a 64 × 64-pixel Sentinel-2 window is slid across the tile's Sentinel-2 footprint with a stride of 32 pixels (50 % overlap on the S2 grid), yielding ⌊(1504 − 64) / 32⌋ + 1 = 46 patches across and ⌊(941 − 64) / 32⌋ + 1 = 28 patches down per quadrant. Each H25 quadrant therefore produces 46 × 28 = 1,288 candidate patches, and the six-tile dataset produces 7,728 candidates before filtering.

### 8.1 Sample directory layout

Each surviving patch is materialised as a directory under `data/almeria_dataset/processed/samples/`:

```
samples/h25_<sheet>_<quad>__patch_<NNNN>/
├── sentinel_64x64_multiband.tif    # 10 bands B2..B12, uint16, EPSG:25830, 10 m
├── aerial_native_2560x2560.tif     # 3 bands RGB, uint8, EPSG:25830, 0.25 m
├── aerial_518x518.png              # 3 bands RGB, bilinear-downsampled (518/14 = 37 ViT-B/14 tokens)
├── greenhouse_mask.tif             # binary uint8 at PNOA resolution
└── metadata.json
```

The `metadata.json` records the patch identifier, the source PNOA tile and S2 mosaic filenames, the patch bounding box in EPSG:25830, the PNOA product creation date (from XML) and flight window (external batch knowledge), the Sentinel-2 composite window and cloud filter description, the greenhouse pixel count, the continuous greenhouse coverage fraction, the binary label triggered at the 0.10 coverage threshold, and the no-data and water fractions used by the filtering policy. The split assignment is deliberately omitted from `metadata.json` and is materialised separately in Phase 4, so the split can be revised without re-cutting patches.

### 8.2 Patch quality filtering

Three filters drop unusable patches before they enter the dataset:

- **PNOA no-data filter** (threshold 90 %). PNOA tiles ship with no explicit nodata sentinel; tile edges manifest as pure-black (0, 0, 0) RGB triples. A patch is dropped if more than 90 % of its 2560 × 2560 PNOA crop is pure-black.
- **Sentinel-2 no-data filter** (threshold 50 %). The Sentinel-2 nodata sentinel is the uint16 value 65535. After the SCL-based cloud masking in §3.2, persistent-cloud locations (pixels masked in every August 2022 scene) carry this value. A patch is dropped if more than 50 % of its 64 × 64 S2 crop has any band equal to 65535.
- **Water filter** (threshold 90 %). Water reflects very little near-infrared; a pixel is classified as water if Sentinel-2 band B8 < 1,000 in raw L2A reflectance. A patch is dropped if more than 90 % of its S2 crop is water.

No per-patch cloud filter is applied at this stage because the SCL-based scene-level cloud masking is already in the composite (§3.2). The 50 % S2 nodata threshold catches patches that would have been unusable from cloud cover.

### 8.3 Per-quadrant filtering results

| Quadrant | Split | Candidates | Kept | gh+ | gh+ % | Edge drops | S2 nodata drops | Water drops |
|----------|-------|-----------:|-----:|----:|------:|-----------:|----------------:|------------:|
| h25_1057_2 | test  | 1,288 | 1,288 |   612 | 47.5 % |     0 |   0 |     0 |
| h25_1057_4 | test  | 1,288 |   222 |   188 | 84.7 % |   596 |   0 |   470 |
| h25_1058_1 | train | 1,288 | 1,288 |   902 | 70.0 % |     0 |   0 |     0 |
| h25_1058_2 | train | 1,288 |   838 |   578 | 69.0 % |   133 | 120 |   197 |
| h25_1058_3 | train | 1,288 |   965 |   807 | 83.6 % |     0 |   0 |   323 |
| h25_1058_4 | val   | 1,288 |   338 |   203 | 60.1 % |   615 |   0 |   335 |
| **Total**  |       | **7,728** | **4,939** | **3,290** | **66.6 %** | **1,344** | **120** | **1,325** |

The filtering result of **4,939 kept patches** is the final size of the Milestone 1 benchmark dataset.

The drop pattern matches the regional geography. Interior quadrants (1057-2 and 1058-1) yield 100 % of their candidates because they contain no coastline, no orthophoto-coverage edges, and no persistent-cloud holes. The two heavily coastal quadrants (1057-4 and 1058-4) lose 83 % and 74 % of their candidates respectively to a mix of Mediterranean water and PNOA orthophoto-coverage edge. Quadrant 1058-2 is the only one where the Sentinel-2 SCL cloud masking shows up explicitly in the filter (120 patches dropped because every August 2022 scene was cloud-flagged at those locations), providing direct evidence that the per-scene SCL masking step in §3.2 was a meaningful improvement over a scene-level filter alone.

### 8.4 Greenhouse coverage distribution across kept patches

Across the 4,939 kept patches, the continuous greenhouse-coverage fraction has mean 0.4352, median 0.4477, minimum 0.0000, and maximum 0.9966. The kept-patch mean (43.5 %) is higher than the raw-tile aggregate from §7.1 (27.7 %) for two reasons. First and dominantly, the filter dropped patches that were predominantly no-data, sea, or persistent cloud; those patches had very little greenhouse content, so removing them pulls the mean coverage density up. Second, 50 % patch overlap causes plasticulture-dense regions to be sampled more times than sparse regions, biasing the patch mean toward denser regions. Both effects are expected and methodologically benign.

A consistency check: the mean greenhouse fraction for tile 1058-1 across its 1,288 kept patches (44.75 %) matches the tile-level rasterization figure for 1058-1 (44.53 %) to within 0.2 percentage points. This confirms that the patch cutter, the per-tile rasterized mask, and the source polygons all agree on the underlying greenhouse-coverage signal — the kind of cross-phase agreement a benchmark paper relies on.

## 9. Phase 4 — Geographic Split Assignment

The 4,939 kept patches are assigned to train / val / test splits by `src/almeria/splits.py`. The assignment is a pure lookup: walk every sample directory under `data/almeria_dataset/processed/samples/`, read each `metadata.json` to recover its `source_quadrant` field, look up the split via the `SPLIT_MAP` constant in `src/almeria/splits_config.py`, and write a canonical `data/almeria_dataset/processed/splits/split.json` mapping every `patch_id` to `"train"`, `"val"`, or `"test"`. The methodological decisions live in `splits_config.py` (and the discussion below); the splits module is bookkeeping.

### 9.1 Per-split aggregate

| Split | Quadrants | n_patches | gh+ | gh+ % | gh_fraction_mean | gh_fraction_median |
|-------|-----------|----------:|----:|------:|-----------------:|-------------------:|
| train | 1058-1, 1058-2, 1058-3 | 3,091 | 2,287 | 74.0 % | 0.5039 | 0.6018 |
| val   | 1058-4                 |   338 |   203 | 60.1 % | 0.4503 | 0.4873 |
| test  | 1057-2, 1057-4         | 1,510 |   800 | 53.0 % | 0.2910 | 0.1368 |
| **Total** |                    | **4,939** | **3,290** | **66.6 %** | | |

### 9.2 Methodological notes on the split

The geographic disjointness of the split is the single most important property of a remote-sensing benchmark. Training, validation, and test patches come from three completely separate sets of H25 quadrants; no quadrant appears in more than one split, no patches are randomly sampled across split boundaries, and the 50 % patch overlap is contained within each quadrant so it cannot leak across splits. The split is defined along natural MTN50 sheet boundaries (sheet 1057 = test, sheet 1058 = train + val), which is the cleanest possible disjointness specification — a reviewer can verify it by visual inspection of a map.

The within-1058 validation tile was selected after Phase 2 produced per-quadrant coverage measurements. An initial plan placed 1058-1 in the validation slot, but its 44.5 % greenhouse coverage was approximately 2.5 × the test-set aggregate coverage (17.9 %), which would have risked misleading model selection — a model that overfits to dense plasticulture during hyperparameter tuning would look strong on the dense val set but generalise poorly to the sparser test set. The revised assignment places 1058-4 (11.8 % coverage) in the validation slot, where its coverage profile is within six percentage points of the test set. Aggregate split coverage under the revised assignment is 39.6 % for training (168.3 km² of greenhouse over 425.4 km² of tile area), 11.8 % for validation (16.9 km² of greenhouse over 142.4 km² of tile area), and 17.9 % for test (50.7 km² of greenhouse over 283.0 km² of tile area).

### 9.3 Justification of the validation set size

The validation set comprises 338 patches drawn from a single H25 quadrant. This size is small compared to natural-image benchmarks like ImageNet but is generous by remote-sensing benchmark standards. ISPRS Potsdam — frequently cited in the segmentation literature — comprises 38 patches across all splits. ISPRS Vaihingen comprises 33. SpaceNet challenges typically operate in the low hundreds per split. BigEarthNet at 590,000 patches is the outlier in the other direction; most published remote-sensing benchmarks live in the hundreds-to-low-thousands range per split because data is fundamentally expensive to acquire.

The statistical adequacy of 338 patches is straightforward to reason about. For a binary F1 or accuracy estimate at the observed 60 % positive rate, the standard error is approximately √(0.6 × 0.4 / 338) ≈ 2.7 percentage points, with a 95 % confidence interval of about ±5.3 points. That is enough precision to distinguish meaningful hyperparameter differences (architecture and learning-rate choices typically produce performance gaps well above 5 points) and easily enough for early-stopping decisions. For pixel-level mean Intersection-over-Union computed across all validation pixels (338 patches × 2,560² = ~2.2 billion pixels), the effective sample size is substantially larger because each patch contributes many effectively-iid pixel predictions.

The single-quadrant validation assignment was chosen over alternatives (splitting a training quadrant, sub-block splitting within a quadrant, randomly sampling patches across quadrants) to preserve complete geographic disjointness between splits. The val-test binary-positive-rate match (60.1 % vs 53.0 %, a 7-point gap) is within the band where validation performance is a reliable predictor of test performance. The val-test continuous-coverage distribution differs more substantially (val median 0.49 vs test median 0.14) because the test quadrants include more diverse terrain (mountains and non-plasticulture agriculture in 1057-2) while 1058-4 is more uniformly coastal plasticulture; this distinction matters for continuous-regression and weak-supervision tasks (Milestone 2 concerns) but not for the binary segmentation task this benchmark primarily targets.

If hyperparameter selection turns out to be unreliable on a single validation tile during Phase 5, the escape hatch is k-fold cross-validation across the three training quadrants: rotate each of {1058-1, 1058-2, 1058-3} through the validation role while holding 1057-{2, 4} as the constant held-out test set. This yields three independent validation estimates (each 838–1,288 patches) at 3 × the training compute, preserves complete geographic disjointness, and is the standard remedy for small validation sets in this benchmark genre.

## 10. Phase 5 — Baseline Training Infrastructure and Models

Phase 5 establishes the training infrastructure and produces the three baseline segmentation models that anchor the dataset paper. The baselines are not the contribution of Milestone 2; they are the deliberately-simple performance floor against which Milestone 2's cross-resolution multimodal method must be compared. A benchmark paper is not credible without measured baseline numbers, so the substantial engineering effort in this phase pays back as a defensible reference point in the dataset paper's Results section.

### 10.1 Three baselines and their roles

All three baselines share the same neural architecture: a U-Net segmentation network with a ResNet-18 encoder, implemented through the `segmentation_models_pytorch` library. They differ only in what input modality they consume, and each isolates a different aspect of the cross-resolution greenhouse-detection task.

**Baseline 1 — Sentinel-2-only U-Net (`s2_unet`).** Takes the 10-band Sentinel-2 patch (64 × 64 pixels at 10 m resolution) and predicts a greenhouse mask. No PNOA aerial input. This baseline represents the realistic deployment scenario: Sentinel-2 is free, globally available, and revisits every five days, so any operational greenhouse-monitoring system that scaled beyond the dataset's six-tile footprint would be built on this modality. Its accuracy is the *floor of what is possible* from cheap, scalable satellite data alone.

**Baseline 2 — PNOA-aerial-only U-Net (`pnoa_unet`).** Takes the 3-band PNOA RGB patch (the 518 × 518 pre-downsampled aerial image) and predicts the greenhouse mask. No Sentinel-2 input. This baseline represents the upper bound: at 0.25 m native resolution, greenhouses are visually obvious — they are the white plastic rectangles that even a non-expert can recognise by eye — so an aerial-only model should approach the task ceiling. PNOA aerial is also the *least scalable* data source, requiring national-mapping-agency flights on multi-year cycles with no equivalent in most countries, so PNOA-only serves as a research benchmark rather than a deployment plan.

**Baseline 3 — Naive bilinear-upsample fusion U-Net (`naive_fusion_unet`).** Bilinearly upsamples the 10-band Sentinel-2 patch from 64 × 64 to 512 × 512 (matching the PNOA spatial size), concatenates it with the 3-band PNOA RGB along the channel dimension to form a 13-channel input, and runs a single U-Net on the result. The fusion is "naive" because it ignores the fundamental information-content mismatch between the two modalities and treats them as commensurable channels. Its purpose is to demonstrate that *trivial* fusion does not capture the gain available from properly principled cross-resolution methods. Milestone 2's cross-resolution multimodal model is the principled alternative that this baseline exists to motivate.

The three baselines are trained as fully independent runs: each from its own random initialisation, with no weight sharing between them. In particular, the fusion baseline does not load the trained S2 and PNOA baselines and does not share an embedding space with them; its U-Net learns the 13-channel composite from scratch. This is a deliberate choice — it keeps the comparison apples-to-apples and isolates the architectural fusion question from any pretrained-feature transfer that might otherwise confound the numbers.

### 10.2 Training infrastructure

Training runs inside Docker on the baylan compute host. The full stack:

The Docker image is built from `pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime` as the base, providing Python 3.11, torch 2.5.1, CUDA 12.1 runtime, and cuDNN 9 — all version-matched by the PyTorch team. Project Python dependencies (lightning, segmentation-models-pytorch, albumentations, wandb, rasterio, scikit-learn, etc.) are installed on top via `uv pip install --system` from a `uv export`-emitted requirements file; `torch` and `torchvision` are deliberately excluded from this export so the base image's matched build is preserved. The image is built via `docker compose` and orchestrated through a project-root `Makefile` with one-word targets (`make build`, `make smoke`, `make train BASELINE=<name>`, `make train-all`).

PyTorch Lightning supplies the training loop. The `AlmeriaSegmentationModule` class (in `src/almeria/training/module.py`) wraps any registered baseline with `BCEWithLogitsLoss`, per-stage `BinaryJaccardIndex` and `BinaryF1Score` metrics from `torchmetrics`, an AdamW optimiser, and a cosine-annealing learning-rate scheduler. Logits from each baseline are bilinearly upsampled to the mask resolution (512 × 512) before loss and metric computation, so the S2-only baseline (whose native output is 64 × 64) is scored at the same spatial resolution as the other two — methodologically honest for a cross-resolution benchmark because it intentionally penalises low-resolution baselines for not predicting at high resolution.

YAML configuration via Pydantic-validated schemas. Each baseline lives in `experiments/baselines/<name>/config.yaml` and is validated by the `TrainingConfig` Pydantic model in `src/almeria/training/config.py`. Adding a fourth baseline requires only a new YAML file (and optionally a new model wrapper if it introduces a new architecture). The YAML declares the model name, model hyperparameters, dataloader settings, optimiser, scheduler, loss, training-control flags, and W&B grouping in a flat hierarchy.

A small name-to-class registry connects YAML to Python. `almeria.models.build(name, **kwargs)` is the single instantiation point. Each model class self-registers via a `@register("<name>")` decorator at import time, populating a module-level dictionary; the YAML's `model.name` field is the lookup key. New baselines need only a new file under `src/almeria/models/` and a one-line `@register(...)` decorator on the class.

Experiment tracking through Weights & Biases. `lightning.pytorch.loggers.WandbLogger` is wired up in `scripts/train.py`. All runs land in the W&B project `almeria-greenhouse-baselines` under the personal entity, grouped by baseline name. The W&B group dimension lets reviewers compare runs across baselines in a single comparison view. Training and validation loss, IoU, F1, learning rate, GPU utilisation, and the full resolved config are logged automatically; checkpoints and a frozen `config_resolved.yaml` are persisted to `outputs/baselines/<run_id>/` for offline reproducibility.

### 10.3 Host-side compatibility workarounds

Two host-specific compatibility issues were discovered during Phase 5 smoke testing and worked around in the training code. Both are documented as known limitations in §13.

First, cuDNN initialisation fails inside Docker containers on the baylan host with `CUDNN_STATUS_NOT_INITIALIZED` on the first convolution. The failure is consistent across both the `nvidia/cuda` base with manually-installed Python 3.12 and a separately-installed torch, and the matched `pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime` base where torch and cuDNN are version-matched by construction. The failure is also unaffected by setting `LD_LIBRARY_PATH` to the CUDA library directories. Together these confirm the issue is not a torch / cuDNN version mismatch but a kernel-module, NVIDIA Container Toolkit, or driver-state issue at the host level. The workaround is `torch.backends.cudnn.enabled = False` at the top of `scripts/train.py`, which forces PyTorch to use native CUDA convolution kernels instead of cuDNN. Convolutions are roughly 2-3× slower but mathematically identical; training results are unaffected. Resolving the underlying issue requires sysadmin access to update the host's NVIDIA Container Toolkit or driver.

Second, the PyTorch DataLoader's `pin_memory=True` option triggers `CUDA error: invalid argument` when allocating page-locked memory from inside the container. The workaround forces `pin_memory=False` in the DataLoader construction in `scripts/train.py`, overriding the per-baseline YAML setting. The performance impact is a small slowdown on the CPU-to-GPU transfer leg, much smaller than the cuDNN slowdown.

### 10.4 Training and evaluation protocol

All three baselines train for up to 50 epochs against the locked Phase 4 train/val/test split, with early stopping on validation IoU (patience 10 epochs) and three best-checkpoint retention by validation IoU. AdamW optimiser at learning rate 1e-3 with cosine annealing to 1e-6; weight decay 1e-4; gradient clipping at 1.0; bf16-mixed precision. Batch sizes are 32 for the S2-only baseline (small 64 × 64 inputs allow larger batches) and 16 for the two baselines whose inputs are at 512 × 512.

Evaluation is at the PNOA spatial resolution (512 × 512) for all three baselines, via the upsampling policy in §10.2. Reported metrics in the eventual paper are mean Intersection-over-Union (mIoU) and F1 at the 0.10-coverage binary threshold defined in Phase 3.

### 10.5 Phase 5 results

All three U-Net baselines trained successfully against the locked Phase 4 split. Test-set numbers from `scripts/evaluate.py`:

| Baseline             | Modality      | val IoU  | test IoU | test F1  | test loss |
|----------------------|---------------|---------:|---------:|---------:|----------:|
| `pnoa_unet`          | PNOA RGB      |   0.9339 |   0.8739 |   0.9327 |    0.1037 |
| `s2_unet`            | Sentinel-2    |   0.8879 |   0.8537 |   0.9211 |    0.1398 |
| `naive_fusion_unet`  | both          |   0.9172 |   0.8350 |   0.9101 |    0.1402 |

The headline result is that **naive bilinear-upsample fusion underperforms either unimodal baseline** (test IoU 0.835 vs PNOA's 0.874 and Sentinel-2's 0.854). The fusion model has more parameters, sees more channels, and yet ends up below both — the canonical "trivial fusion fails" pattern documented across the cross-resolution remote-sensing literature. This is the load-bearing methodological motivation for Milestones 2 and 3: principled cross-resolution multimodal architectures have a clearly-measured floor to clear.

The val-to-test generalisation gap is also informative. The training quadrants (1058-{1,2,3}) sit in the densest plasticulture core of Campo de Dalías, while the test quadrants (1057-{2,4}) reach into mountainous terrain and the western edge of the orthophoto footprint, so the distribution shift between val and test is meaningful by construction. All three baselines lose ~3-8 IoU points crossing that boundary; the fusion model loses the most (8.2 points), consistent with it having more parameters to overfit to dense-plasticulture training patterns.

## 11. Phase 5b — Modern Frozen-Encoder Linear-Probe Baselines

A follow-on round of Phase 5 (Phase 5b) extends the baseline suite with two additional reference points that use *frozen* modern self-supervised encoders with only a tiny 1×1-convolution classification head trained on top. The two new baselines are deliberately complementary to the three U-Nets above: rather than fully training from scratch (or from ImageNet), they answer the question "how informative are the encoder's pretrained features for this task, with no encoder fine-tuning?"

### 11.1 The two linear-probe baselines

**DINOv2 linear probe on PNOA** (`dinov2_linear_probe`). Backbone: `facebook/dinov2-base` (ViT-B/14, ~86 M frozen parameters), loaded via Hugging Face Transformers. Input: PNOA RGB at 518 × 518 (37 × 14 = 518, matching DINOv2's native ViT-B/14 patch tokeniser). The trained head is a single 1 × 1 convolution mapping 768 → 1 channel (≈ 769 trainable parameters), bilinearly upsampled from the 37 × 37 patch-token grid to 512 × 512 for loss and metric computation.

**Prithvi linear probe on Sentinel-2** (`prithvi_linear_probe`). Backbone: Prithvi-EO-1.0-100M (ViT-Base, ~100 M frozen parameters), loaded via IBM's TerraTorch toolkit at `BACKBONE_REGISTRY.build("prithvi_eo_v1_100", pretrained=True)`. Standard Hugging Face `AutoModel` does not work for Prithvi due to a `TimmWrapperConfig` validation error on the current `transformers` version, so TerraTorch is required (see `docs/foundation_models_notes.md` for the full diagnosis). Input: 6 of our 10 Sentinel-2 bands (indices 0-5, corresponding to HLS B02-B07) resized 64 × 64 → 224 × 224 with an added time dimension of 1. The trained head is the same single 1 × 1 convolution structure mapping 768 → 1 channel, bilinearly upsampled from the 14 × 14 patch-token grid to 512 × 512. A larger and newer variant, **Prithvi-EO-2.0-300M** (ViT-Large, ~300 M parameters, hidden dim 1024), is also available via TerraTorch and could be substituted with a two-line YAML change; this Milestone 1 result uses the v1 100 M variant as the smaller and more commonly-cited reference point.

A third baseline, **SatMAE**, was attempted and dropped indefinitely. Two loading paths were tried — `transformers.AutoModel.from_pretrained("MVRL/satmae-vitbase-multispec-pretrain")` (fails because the community-port `config.json` omits the `model_type` field) and direct weight loading via `huggingface_hub.hf_hub_download` plus `timm.create_model` (fails with a `pos_embed` shape mismatch — the MVRL port uses an unusual `embed_dim = 512, img_size = 192` ViT variant that doesn't correspond cleanly to any standard timm architecture). Recovery would require constructing a custom `timm.VisionTransformer` with depth and num-heads inferred from the checkpoint, which is fragile and not justified for an M1 baseline given Prithvi already fills the satellite-foundation-model slot. The full diagnosis and possible future revival paths are documented in `docs/foundation_models_notes.md` for Milestone 2 reference.

### 11.2 Phase 5b results

| Baseline                | Modality      | val IoU  | test IoU | test F1  | test loss |
|-------------------------|---------------|---------:|---------:|---------:|----------:|
| `dinov2_linear_probe`   | PNOA RGB      |   0.9261 |   0.8696 |   0.9302 |    0.1067 |
| `prithvi_linear_probe`  | Sentinel-2    |   0.8484 |   0.8078 |   0.8937 |    0.1739 |

### 11.3 Combined Phase 5 + 5b Results table

This is the headline numerical contribution of the dataset paper's Results section, sorted by test IoU:

| # | Baseline                | Family                                  | Modality      | test IoU | test F1  |
|---|-------------------------|-----------------------------------------|---------------|---------:|---------:|
| 1 | `pnoa_unet`             | from-scratch / ImageNet U-Net           | PNOA aerial   |   0.8739 |   0.9327 |
| 2 | `dinov2_linear_probe`   | frozen self-supervised + linear head    | PNOA aerial   |   0.8696 |   0.9302 |
| 3 | `s2_unet`               | from-scratch / ImageNet U-Net           | Sentinel-2    |   0.8537 |   0.9211 |
| 4 | `naive_fusion_unet`     | from-scratch fusion U-Net               | both          |   0.8350 |   0.9101 |
| 5 | `prithvi_linear_probe`  | frozen satellite foundation model       | Sentinel-2    |   0.8078 |   0.8937 |

### 11.4 Two findings worth emphasising in the paper

**Naive fusion underperforms either unimodal baseline.** The naive bilinear-upsample-then-concat U-Net (0.835 test IoU) sits below both the PNOA U-Net (0.874) and the Sentinel-2 U-Net (0.854). Trivial channel-concatenation of two resolution-mismatched modalities is not a free lunch — it can actively destroy useful single-modality structure. This is the methodological gap that Milestone 2 (cross-resolution distillation) and Milestone 3 (spectral-spatial cross-attention) are designed to fill.

**Pretrained-feature transfer is asymmetric across modalities.** On the PNOA / aerial side, DINOv2's frozen features nearly match a fully-trained ResNet-18 U-Net (0.870 vs 0.874 — a gap of only 0.4 IoU points despite training only 769 head parameters versus 14 million in the U-Net). On the Sentinel-2 / satellite side, the frozen Prithvi encoder *under-performs* a small from-scratch ResNet-18 U-Net by a meaningful margin (0.808 vs 0.854 — a 4.6-point gap in the other direction). Three plausible contributing factors: Prithvi's pretraining domain (Harmonized Landsat-Sentinel imagery, mostly North American land cover) may not transfer cleanly to Mediterranean plasticulture; a single 1 × 1 convolution head may be too shallow to fully exploit Prithvi's 100 M parameters; and the 64 × 64 → 224 × 224 resize of our small Sentinel-2 patches may introduce interpolation artefacts that confuse an encoder trained on native-resolution satellite imagery. This asymmetry is itself a paper-worthy finding because it argues directly for the Milestone 2 strategy of *distilling* high-resolution aerial features into a satellite student rather than relying on off-the-shelf satellite foundation models.

### 11.5 W&B run identifiers

Every Phase 5 + 5b run is logged to the W&B project `almeria-greenhouse-baselines` under the personal entity. The run IDs corresponding to the table above:

- `pnoa_unet`             — `2026-06-01T182416_pnoa_unet`
- `dinov2_linear_probe`   — `2026-06-02T141550_dinov2_linear_probe`
- `s2_unet`               — `2026-06-01T183821_s2_unet`
- `naive_fusion_unet`     — `2026-06-01T171603_naive_fusion_unet`
- `prithvi_linear_probe`  — `2026-06-02T153353_prithvi_linear_probe`

The full per-step training curves, gradient norms, learning-rate schedules, and resolved configurations are persisted to W&B; locally, the frozen `config_resolved.yaml` and the top-3 best-by-val-IoU checkpoints are persisted to `outputs/baselines/<run_id>/` for offline reproducibility.

## 12. Methodological Decisions Locked In

The following decisions are now fixed and form the methodological backbone of the dataset paper.

**Patch geometry.** Each sample is a paired, spatially co-registered tuple comprising a 64 × 64 Sentinel-2 multi-band patch (640 m × 640 m on the ground), the corresponding 2,560 × 2,560 PNOA RGB crop at native 0.25 m resolution, a 518 × 518 pre-resampled PNOA RGB image sized exactly for the DINOv2 ViT-B/14 patch tokeniser (518 / 14 = 37), a greenhouse mask at PNOA resolution, and a `metadata.json` record.

**Geographic train / validation / test split.** Sheet 1057 (quadrants 1057-2 and 1057-4) is the test set; quadrant 1058-4 is the validation set; quadrants 1058-1, 1058-2, and 1058-3 form the training set. The split definition lives in `src/almeria/splits_config.py` as the canonical source of truth.

**Patch stride.** 50 % overlap on the Sentinel-2 grid (32-pixel stride, 320 m on the ground), yielding 1,288 candidate patches per H25 quadrant and 7,728 across the dataset. Overlap is contained within a single quadrant.

**Sentinel-2 band selection.** Ten bands [B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12], excluding B1 (coastal aerosol), B9 (water vapour), and B10 (cirrus, removed at L2A processing).

**Sentinel-2 cloud handling.** Scene-level filter `CLOUDY_PIXEL_PERCENTAGE < 10` plus per-scene SCL masking of classes 3 (cloud shadow), 8 (medium-probability cloud), 9 (high-probability cloud), and 10 (thin cirrus) before per-pixel median compositing. Persistent-cloud locations are tagged as no-data (sentinel 65535) in the output. Documented in the GeoTIFF header as `ALMERIA_*` tags.

**Patch quality filtering.** Patches are dropped if PNOA no-data exceeds 90 %, Sentinel-2 no-data exceeds 50 %, or Sentinel-2 water fraction exceeds 90 % (water detected via B8 NIR < 1,000 in raw L2A reflectance).

**Labels.** Dual labels per patch: a continuous greenhouse-coverage fraction (greenhouse pixels at PNOA resolution divided by total pixels) and a binary label triggered at the 0.10 coverage threshold. Both are stored, future-proofing the dataset for classification, regression, segmentation, and weak-supervision use cases.

**Positive label inclusion.** All three `inv_tp` cartography categories are rasterized as positives. The `inv_tp` string and `fuente` provenance string are intended for storage in per-patch metadata as future-proofing for multi-class and source-attribution analyses (not yet implemented in the current `metadata.json` schema; a follow-on improvement if Milestone 2 needs it).

## 13. Findings to Document as Limitations

**Temporal drift between imagery and labels.** The PNOA imagery captures the state of the world in August 2022 (flight window) while the greenhouse cartography is a 2024-vintage mix of SIPNA 2020 and SIGPAC 2024 inventories. Greenhouses visible in the 2022 imagery but absent from the 2024 polygon set manifest as false negatives in the training labels; greenhouses built between mid-2022 and 2024 manifest as false positives. The QGIS overlay revealed a small population of the former. A future spot-check sampling random patches and manually counting visible-but-unlabelled greenhouses would quantify the drift fraction; an estimate in the low single digits (~2–5 %) is anticipated and would not materially affect model training but should be reported honestly.

**CRS metadata heterogeneity in source data.** The cartography is delivered in EPSG:3042 rather than the EPSG:25830 used by every other modality. As discussed in §3.3, the difference is purely an axis-order convention; mathematically the projections are identical and the reprojection performed at load time is lossless. Documented here so reviewers and downstream users are not surprised by the apparent CRS mismatch.

**Large aggregate polygons.** A small number of polygons (one with area 604.6 ha) represent regional aggregations rather than single contiguous greenhouses. These are not removed from the dataset but their statistical influence on per-patch coverage fractions and on the area-weighted polygon distribution is noted. Whether the 604.6 ha polygon represents one true very-large complex or a SIGPAC dissolved aggregate is a question for spot inspection if it becomes load-bearing in a downstream analysis.

**Validation set size.** The validation set is 338 patches drawn from a single H25 quadrant. As discussed in §9.3, this is generous by remote-sensing benchmark standards and statistically adequate (~5 % standard error on binary metrics) for the primary task, but smaller than would be typical for natural-image segmentation benchmarks. The k-fold CV escape hatch is available in Phase 5 if needed.

**Validation–test distribution mismatch in continuous coverage.** The validation set has median continuous greenhouse coverage 0.49 while the test set has median 0.14. The binary positive-rate match (60 % vs 53 %) is close — adequate for the primary binary task. For Milestone 2's continuous-coverage regression and weak-supervision objectives, this distribution mismatch will need explicit treatment.

**Single area of interest, single season.** The dataset comprises only the Campo de Dalías plasticulture region during a single growing season (August 2022). Generalisation to other Mediterranean plasticulture regions (Murcia, Sicily, Antalya) or to other seasons (winter under reduced cover) is not claimed. This is a deliberate scope choice for a tractable Master's-thesis benchmark and is noted as future work.

**Cloud-handling residuals.** The Sentinel-2 SCL-based cloud masking dropped 120 patches in quadrant 1058-2 where every August 2022 scene was cloud-contaminated at the same pixel locations. These are genuine no-data holes in the composite, not bugs. Their presence is reported transparently in `metadata.json` (`s2_nodata_fraction`) so downstream code can opt to weight these patches differently if needed.

**cuDNN disabled on the training host (Phase 5).** Convolution acceleration via cuDNN fails to initialise inside Docker on the baylan compute host, returning `CUDNN_STATUS_NOT_INITIALIZED` on the first forward pass. The failure is consistent across multiple Docker base images and unaffected by `LD_LIBRARY_PATH` adjustments, indicating a host-side NVIDIA Container Toolkit, kernel-module, or driver-state issue rather than a torch / cuDNN version mismatch. The workaround is `torch.backends.cudnn.enabled = False` in `scripts/train.py`; convolutions fall back to native CUDA kernels at a 2-3× speed cost but produce identical results. Training numbers are therefore unaffected; only wall-clock time is. Resolving the underlying issue requires sysadmin coordination on baylan.

**DataLoader `pin_memory` disabled on the training host (Phase 5).** Similarly, the PyTorch DataLoader's `pin_memory=True` page-locked-memory allocation fails inside the container with `CUDA error: invalid argument`. The same host-side compatibility cluster is the suspected cause. The workaround forces `pin_memory=False` in `scripts/train.py`; the performance impact is a marginal slowdown on the CPU-to-GPU transfer leg.

## 14. Reproducibility Artefacts Produced

Code (under `src/almeria/`):

- `io.py` — reproducible I/O layer (PNOATile, S2Mosaic, load_greenhouse_polygons, PNOAMetadata, CLI).
- `labels.py` — polygon-to-mask rasterization at PNOA and Sentinel-2 grids, with CLI and JSON QC reports.
- `patches.py` — paired-patch cutter, with CLI, dry-run mode, and JSON QC reports.
- `splits.py` — geographic split assignment, with CLI and JSON QC reports.
- `splits_config.py` — single source of truth for the H25-quadrant→split mapping.
- `config.py` — pydantic-settings configuration populated from `.env`.
- `data/dataset.py` — PyTorch `Dataset` over the per-patch sample directories.
- `models/registry.py` and `models/{s2_unet,pnoa_unet,naive_fusion_unet}.py` — the three U-Net baseline wrappers with a name-to-class registry.
- `models/{dinov2_linear_probe,prithvi_linear_probe}.py` — Phase 5b linear-probe wrappers over frozen DINOv2 (via Hugging Face Transformers) and Prithvi-EO-1.0-100M (via IBM TerraTorch).
- `training/module.py` — PyTorch Lightning `LightningModule` with loss, metrics, optimiser, and scheduler.
- `training/config.py` — Pydantic schemas validating per-baseline YAML configs.

Notebooks and scripts:

- `notebooks/01_data_audit.py` — per-tile audit notebook in jupytext py:percent format, accepts `--quadrant` / `--tile` CLI flags.
- `scripts/download_sentinel2.py` — cloud-masked Sentinel-2 composite downloader from GEE.
- `scripts/export_split_tiles.py` — exports per-quadrant footprints to a shapefile or GeoPackage for QGIS visualisation.
- `scripts/train.py` — Phase 5 baseline-training entry point; reads a YAML config, builds a `LightningModule`, runs Lightning's `Trainer.fit`, logs to W&B.
- `scripts/evaluate.py` — Phase 5 evaluation entry point; auto-discovers baselines from `experiments/baselines/`, loads the highest-`val_iou` checkpoint per baseline, and runs `Trainer.test` on the held-out test split. Produces the Results table consumed by the paper.
- `sync-to-baylan.sh` — one-command rsync sync from the Mac authoring workspace to the baylan compute machine.

Containerisation and orchestration:

- `docker/Dockerfile` — training image based on `pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime` with project dependencies installed on top via `uv pip install --system`.
- `docker/docker-compose.yml` — single-GPU passthrough, env-var wiring (CUDA_VISIBLE_DEVICES, PYTORCH_CUDA_ALLOC_CONF, WANDB_*), bind mounts for source / data / outputs, host-user mapping.
- `Makefile` — project-root entrypoints (`make build`, `make smoke`, `make train BASELINE=<name>`, `make train-all`, `make eval BASELINE=<name>`, `make eval-all`, `make gpu-check`, `make wandb-login`). The `Makefile` passes `--env-file .env` explicitly so W&B credentials and host-path env vars propagate reliably into the container.

Per-baseline configuration (under `experiments/baselines/`):

- `s2_unet/config.yaml`, `pnoa_unet/config.yaml`, `naive_fusion_unet/config.yaml`, `dinov2_linear_probe/config.yaml`, `prithvi_linear_probe/config.yaml` — one YAML per baseline; adding a sixth requires only a new YAML file, since both `make train-all` and `make eval-all` auto-discover from the directory listing.

Datasets and reports (under `data/almeria_dataset/processed/`):

- `masks/` — 12 binary greenhouse-mask GeoTIFFs (six PNOA-resolution, six Sentinel-2-resolution).
- `samples/h25_<sheet>_<quad>__patch_<NNNN>/` — 4,939 paired-patch directories.
- `splits/split.json` — canonical `patch_id → split` assignment for all 4,939 patches.

QC reports (under `outputs/`):

- `labels_report.json` — per-mask rasterization stats with split annotations.
- `patches_report.json` — per-patch QC records (kept and dropped).
- `splits_report.json` — per-split aggregates and patch lists.
- `eval_results.json` — Phase 5 / 5b combined test-set results table for all five trained baselines.
- `baselines/<run_id>/` — per-training-run artefacts: frozen `config_resolved.yaml`, `checkpoints/best-*.ckpt` and `last.ckpt`, and a `wandb/` directory linked to the cloud W&B run.

Per-tile audit figures and JSON records:

- `docs/qc/PNOA_MA_OF_ETRS89_HU30_h25_*/` — six tile audit directories, each containing `01_overview.png`, `02_zoom_inset.png`, and `audit_report.json`.

Documentation:

- `README.md` — top-level project README covering the milestone structure, project layout, quick-start commands, data sources and licences, status table, and headline test-set numbers.
- `docs/foundation_models_notes.md` — operational notes on loading Prithvi (via TerraTorch) and SatMAE (deferred, with the full diagnostic of why neither HuggingFace loader path works). Reference document for Milestone 2 when satellite-foundation-model baselines become relevant again.

W&B experiment-tracking workspace:

- Project `almeria-greenhouse-baselines` on the personal entity, with runs grouped by baseline name (`s2_unet`, `pnoa_unet`, `naive_fusion_unet`, `dinov2_linear_probe`, `prithvi_linear_probe`). The W&B UI is the live and post-hoc dashboard for the Phase 5 + 5b results that flow into the dataset paper's Baseline Results section. The W&B "Group by baseline" view collapses repeated runs and is the easiest way to compare metric curves across baselines.

All data sources used are openly licensed: PNOA orthophotos are distributed under a CC BY 4.0 attribution licence by IGN; Sentinel-2 data is distributed under the Copernicus open data policy by ESA; the Junta de Andalucía greenhouse cartography is distributed under the open conditions of the REDIAM regional information network. The dataset paper will cite each source verbatim from its accompanying metadata package.

## 15. Next Steps

Phases 0 through 5 + 5b are complete; the dataset is built, all five baselines are trained and evaluated, and the headline Results table is locked in (§11.3). The only remaining work for Milestone 1 is **Phase 6**: turning the present artefacts into a publishable paper.

**Phase 6 — Package, dataset card, and paper.** Five sub-tasks:

1. **Package polish.** Make `src/almeria/` a properly installable Python distribution via `pyproject.toml` entry-points so that `pip install -e .` yields callable CLIs (`almeria-build-dataset`, `almeria-train-baseline`, `almeria-eval`). Currently those workflows live in `scripts/*.py` and are invoked via `uv run python scripts/...`; promoting them to entry-points cleans up the install experience for any researcher reproducing the work.

2. **Dataset card.** Write `docs/dataset_card.md` (or `DATASETCARD.md` at the repo root) following the Hugging Face / NeurIPS Datasets & Benchmarks dataset-card convention. Sections: provenance and acquisition, file format and structure, splits, baseline results (this report's §11.3), licences (PNOA CC BY 4.0, Sentinel-2 Copernicus open, REDIAM CC BY 4.0), known limitations (§13), recommended citation, and a contact / maintenance statement.

3. **Reproducibility verification.** Walk a fresh clone of the repository through the full pipeline on a clean machine — install via `uv sync`, regenerate the masks, cut a few patches, run a one-epoch smoke training — to confirm there are no implicit dependencies on the development host. This is the "anyone who downloads this code can regenerate the dataset" guarantee the original Milestone 1 plan called for.

4. **Paper draft.** Write the dataset-paper manuscript itself using the material in this report as raw material. Sections map cleanly: §1-3 of this report flow into the paper's Data Sources section, §7-9 into Methodology, §10-11 into Methodology + Results, §13 into Limitations. Target venue: NeurIPS Datasets and Benchmarks track (deadline historically June each year) or IEEE Geoscience and Remote Sensing Letters as the fallback journal venue.

5. **Code/data release URL — anonymization decision (ask advisor).** The manuscript's methodology and conclusion currently point to `https://github.com/yanula20/almeria-greenhouse-project`, which de-anonymizes a double-blind submission. Decide with the advisor how to handle this for the review build: an anonymized mirror (e.g. anonymous.4open.science), a "URL withheld for review" placeholder, or an `\ifanonymous` toggle that hides the real URL for submission and shows it for camera-ready. The repo is currently private, so it must also be made public (or an anonymized copy created) before reviewers can access it.

After Phase 6 ships the paper, Milestone 1 is complete and the project moves to Milestone 2 (cross-resolution knowledge distillation using DINOv2 as teacher and a Sentinel-2 student). The dataset and split definitions established in Phases 1-4 remain unchanged across all three milestones.
