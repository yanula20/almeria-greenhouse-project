# Almería Cross-Resolution Multimodal Greenhouse Dataset

A master's thesis project on cross-resolution multimodal greenhouse
detection for the Campo de Dalías plasticulture region of Almería, Spain.
The work is structured as three publishable milestones, each building on
the previous.

## Milestones

**Milestone 1 — Dataset paper.** Build and publish a benchmark dataset
that pairs three open data sources at three spatial resolutions:

- PNOA aerial orthomosaics at 0.25 m (Spain's national orthophoto programme, IGN)
- Sentinel-2 Level-2A surface reflectance at 10 m (ESA Copernicus)
- Junta de Andalucía greenhouse cartography polygons (REDIAM)

Outputs: 4,939 paired patches across six MTN50 H25 quadrants, with
geographic train/val/test splits, baseline U-Net models, frozen
modern-encoder linear-probe baselines (DINOv2 on aerial, Prithvi on
satellite), and a dataset paper. Status: complete dataset + 5 baselines
trained; paper drafting underway.

**Milestone 2 — Cross-resolution knowledge distillation.** Train a
Sentinel-2 encoder by distilling DINOv2 features extracted from the
matched PNOA aerial patches. The aerial teacher is discarded at
inference time, so the deployed model uses only the cheap, globally
available Sentinel-2 data while carrying the aerial teacher's spatial
representation inside it.

**Milestone 3 — Spectral fusion.** Add a second encoder specifically
designed for the 10 Sentinel-2 spectral bands, and fuse it with the
M2 satellite encoder via cross-attention. The aerial teacher still
supervises during training; deployed inference is satellite-only.

## Project layout

```
almeria-greenhouse-project/
├── data/almeria_dataset/        # raw + processed data (not in git)
│   ├── raw/{pnoa, sentinel2, polygons}/
│   └── processed/{masks, samples, splits}/
├── docker/                       # Dockerfile + compose for training
├── docs/                         # progress reports, audit figures, notes
├── experiments/baselines/        # per-baseline YAML configs
├── notebooks/                    # jupytext-style audit notebooks
├── outputs/                      # training run artefacts (not in git)
├── scripts/                      # one-off CLI tools
├── src/almeria/                  # main package
│   ├── data/                     # PyTorch Dataset
│   ├── models/                   # baseline model wrappers + registry
│   ├── training/                 # Lightning module + config
│   ├── io.py                     # PNOA / S2 / polygon I/O
│   ├── labels.py                 # polygon-to-mask rasterization
│   ├── patches.py                # paired-patch cutter
│   ├── splits.py                 # geographic split assignment
│   └── splits_config.py          # canonical H25-quadrant -> split mapping
├── Makefile                      # one-word commands (build, train, eval, ...)
├── pyproject.toml                # uv-managed Python project
└── milestone1_progress_report.md
```

## Quick start

Most work happens inside Docker on a GPU machine via the `Makefile`:

```bash
make build               # build the training image (once)
make smoke               # cheap end-to-end sanity check
make train BASELINE=s2_unet
make train-all           # train every YAML config under experiments/baselines/
make eval-all            # evaluate every trained baseline on the test split
```

For host-side scripts (data audit, GEE download, plotting), use the
project's uv environment:

```bash
uv run python notebooks/01_data_audit.py --quadrant 1058_1
uv run python scripts/download_sentinel2.py
```

## Data sources and licences

All data sources are openly available under attribution-based terms:

- PNOA orthophotos: CC BY 4.0 (Instituto Geográfico Nacional / IGN).
  Attribution: `PNOA <year(s)> CC BY 4.0 SCNE Instituto Geográfico Nacional`
- Sentinel-2: Copernicus open data policy, EU Reg. 1159/2013 (ESA / EU).
  Attribution: `Contains modified Copernicus Sentinel data <year>`
- Greenhouse cartography: CC BY 4.0 (Junta de Andalucía — Consejería de
  Sostenibilidad, Medio Ambiente y Economía Azul). REDIAM, *Cartografía de
  invernaderos generada a partir del SIPNA 2020 y SIGPAC 2024* (data date
  2024-06-18). Derived from SIPNA (codes 403, 404) and SIGPAC (use `IV`);
  upstream provenance retained per polygon in the `fuente` attribute.
  Attribution: `Cartografía de invernaderos SIPNA 2020 / SIGPAC 2024 CC BY 4.0 REDIAM, Junta de Andalucía`

Sentinel-2 is not redistributed here — see `scripts/download_sentinel2.py`
for retrieval. PNOA and the greenhouse polygons may be redistributed with
the attributions above.

See `milestone1_progress_report.md` §3 for full provenance details.

## Status

| Phase | Description | Status |
|------|-------------|--------|
| 0    | QGIS visual QC of PNOA + S2 + polygons | complete |
| 1a   | Reproducible I/O layer (src/almeria/io.py) | complete |
| 1b   | Data audit notebook + per-tile figures | complete |
| 2    | Polygon-to-mask rasterization (labels.py) | complete |
| 3    | Paired-patch cutter (patches.py) | complete — 4,939 patches |
| 4    | Geographic split assignment (splits.py) | complete |
| 5    | Three U-Net baselines trained | complete |
| 5b   | Modern frozen-encoder linear-probe baselines | complete (DINOv2 + Prithvi) |
| 6    | Package, dataset card, paper | in progress |

Headline test-set numbers (mean IoU @ PNOA resolution):

- PNOA U-Net: 0.874 (ceiling, RGB aerial)
- DINOv2 ViT-B/14 linear probe on PNOA: 0.870 (frozen self-supervised)
- S2 U-Net: 0.854 (Sentinel-2 floor)
- Naive bilinear-upsample fusion U-Net: 0.835 (below either modality alone)
- Prithvi-EO-1.0-100M linear probe on S2: 0.808 (frozen satellite foundation model)

The Milestone 1 baseline uses **Prithvi-EO-1.0-100M** (ViT-Base,
~100M parameters); a newer larger variant **Prithvi-EO-2.0-300M**
(ViT-Large, ~300M parameters) is also available and could be substituted
in a future revision by changing `backbone_name: prithvi_eo_v2_300_tl`
and `hidden_dim: 1024` in
`experiments/baselines/prithvi_linear_probe/config.yaml`. Both load
cleanly via TerraTorch — see `docs/foundation_models_notes.md`.

Two methodological findings worth highlighting:

1. Naive fusion underperforms both unimodal baselines (0.835 vs PNOA's
   0.874 and S2's 0.854) — the motivation for Milestones 2 and 3.
2. Pretrained-feature transfer is asymmetric across modalities: DINOv2
   frozen features nearly match a trained ResNet on aerial RGB (0.870
   vs 0.874), but the frozen Prithvi satellite encoder underperforms
   a trained-from-scratch ResNet on Sentinel-2 (0.808 vs 0.854). This
   supports the M2 strategy of *distilling* aerial features into a
   satellite student rather than relying on off-the-shelf satellite
   foundation models alone.

## Documentation

- `milestone1_progress_report.md` — comprehensive thesis-quality
  progress report covering Phases 0 through 5.
- `docs/foundation_models_notes.md` — operational notes on loading
  Prithvi (via TerraTorch) and SatMAE (deferred); reference for
  Milestone 2.

## Author

Donald Moore — Master's thesis project, 2026.
