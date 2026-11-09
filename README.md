# Almería Cross-Resolution Multimodal Greenhouse Dataset

A project on cross-resolution multimodal greenhouse detection for the
Campo de Dalías plasticulture region of Almería, Spain. The work is
structured as three publishable milestones, each building on the previous.

## Overview

**Dataset paper.** Build and publish a benchmark dataset that pairs
three open data sources at three spatial resolutions:

- PNOA aerial orthomosaics at 0.25 m (Spain's national orthophoto programme, IGN)
- Sentinel-2 Level-2A surface reflectance at 10 m (ESA Copernicus)
- Junta de Andalucía greenhouse cartography polygons (REDIAM)

Outputs: 4,939 paired patches across six MTN50 H25 quadrants, with
geographic train/val/test splits, baseline U-Net models, frozen
modern-encoder linear-probe baselines (DINOv2 on aerial, Prithvi on
satellite), and a dataset paper.

## Project layout

```
almeria-greenhouse-project/
├── data/almeria_dataset/        # raw + processed data (not in git)
│   ├── raw/{pnoa, sentinel2, polygons}/
│   └── processed/{masks, samples, splits}/
├── docker/                       # Dockerfile + compose for training
├── docs/                         # audit figures, notes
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
└── pyproject.toml                # uv-managed Python project
```

## How the project is wired

The runbook below is the recipe; this is the mental model behind it. The
project has **two configuration layers** and **two execution planes**. The
config layers separate *where things live* from *what to run*; the execution
planes separate *preparing the data* (host, CPU) from *training and evaluating*
(Docker, GPU). Most "how do I run this?" questions are really about which layer
and which plane you are in.

|                | Answers              | Lives in                                      |
|----------------|----------------------|-----------------------------------------------|
| Config layer 1 | **Where** things are | `.env` -> `src/almeria/config.py` (`settings`) |
| Config layer 2 | **What** to run      | `experiments/baselines/<name>/config.yaml`     |
| Plane A        | **Prepare** the data | `uv` on the host (CPU)                          |
| Plane B        | **Train / evaluate** | Docker (GPU)                                    |

**Config layer 1 - where everything lives (`.env` -> `settings`).** `.env`
(copied from `.env.example`, git-ignored) holds two required absolute paths,
`ALMERIA_DATA_ROOT` and `ALMERIA_PROJECT_ROOT`, plus optional knobs and your
Weights & Biases keys. `src/almeria/config.py` turns those into a typed,
validated `Settings` object (`pydantic-settings`): it reads every `ALMERIA_`-
prefixed variable and exposes *derived* paths - `raw_dir`, `processed_dir`,
`samples_dir`, `splits_dir`, `pnoa_dir`, ... - all built from `data_root`. Every
module reads paths off this one object (`from almeria.config import settings`);
nothing hardcodes a filesystem path, so changing `.env` relocates the whole
codebase. `settings = Settings()` runs at **import time**, so a missing or
incomplete `.env` fails fast on any entry point (even `--help`) with a message
telling you to create it.

**Config layer 2 - what to run (`experiments/baselines/<name>/config.yaml`).**
Each baseline - `s2_unet`, `pnoa_unet`, `naive_fusion_unet`,
`dinov2_linear_probe`, `prithvi_linear_probe`, and the partial fine-tunes
`dinov2_partial_ft`, `prithvi_partial_ft` - is a directory holding a
`config.yaml` that defines the *experiment*: model and encoder, batch size,
epochs, optimizer, scheduler, loss, and W&B group. This is deliberately separate
from layer 1 - paths are per-machine and private, hyperparameters are
per-experiment and version-controlled. `scripts/train.py --baseline s2_unet`
resolves `$ALMERIA_PROJECT_ROOT/experiments/baselines/s2_unet/config.yaml` using
`settings.project_root`. So layer 1 answers "where," layer 2 answers "what," and
`settings.project_root` is the hinge that lets a "what" file find its "where."

**Plane A - the `uv` host environment (data preparation, CPU).**
`pyproject.toml` declares the `almeria` package and its dependencies; `uv.lock`
pins every transitive version, so `uv sync` builds an identical `.venv/` on any
machine. Host commands are written `uv run ...`, which keeps the environment
current and runs inside it (the first `uv run` on a fresh clone auto-syncs). This
plane builds the dataset - `make s2`, `make dataset` (masks -> patches ->
splits) - and reads your `.env`. See [Reproducing the
dataset](#reproducing-the-dataset) for the full runbook.

**Plane B - the Docker GPU environment (training & evaluation).** Training and
evaluation run inside the `almeria-greenhouse:latest` image via `make` ->
`docker compose`, not under `uv`. `docker/docker-compose.yml` mounts the source
live (edits need no rebuild), mounts `./data` and `./outputs` (so the dataset is
visible and checkpoints survive), requests a GPU, and passes `WANDB_API_KEY`
through. The same `Settings` contract is satisfied a different way here: compose
sets the `ALMERIA_*` paths directly in its `environment:` block
(`ALMERIA_PROJECT_ROOT=/workspace`,
`ALMERIA_DATA_ROOT=/workspace/data/almeria_dataset`), because inside the
container those are the mounted paths. The mount `./data -> /workspace/data` is
an identity map - `/workspace` is just the repo seen from inside Docker. **That
is why the dataset lives under `<repo>/data/almeria_dataset/`** (the Project
layout above), and why `.env.example` puts `ALMERIA_DATA_ROOT` there too, so the
host (`uv`) and container (Docker) planes read and write the same files. You can
relocate the data and symlink `./data` at it, but the in-repo layout is the
documented default. See [Quick start](#quick-start) for the train/eval commands.

**Why both, and two things to expect.** Reproducing the baselines always crosses
both planes: `uv` builds the dataset, then Docker trains and evaluates it -
running `make train` before the `uv`-side `make dataset` gives you an image with
nothing to read. Two expectations worth setting: the baseline configs use
`seed: 42` but `deterministic: false`, so a single run reproduces **within
run-to-run noise, not bit-for-bit**. For that reason the reported results are
the mean and standard deviation over five seeds (42, 1, 2, 3, 4) - see
[Results](#results); and training **requires a Weights & Biases
account** (it fails with a clear W&B error rather than running offline silently),
so set `WANDB_API_KEY` or run `make wandb-login` before `make train`.

## Reproducing the dataset

The repository ships no imagery or derived patches -- the `data/` tree is
git-ignored. You regenerate everything from the openly licensed sources.
Raw-acquisition details and licences live in [`DATA.md`](DATA.md); the runbook
below is the end-to-end path, and every generation step has a one-word `make`
target.

**1. Install and configure.**

```bash
uv sync                     # create the project environment
cp .env.example .env        # then edit ALMERIA_DATA_ROOT and ALMERIA_PROJECT_ROOT
```

`.env` is host-specific and git-ignored; it tells the pipeline where your data
lives (`ALMERIA_DATA_ROOT`) and where the repo is (`ALMERIA_PROJECT_ROOT`).

**2. Obtain the raw inputs** (full instructions and licences in
[`DATA.md`](DATA.md)). Place them under
`$ALMERIA_DATA_ROOT/raw/{pnoa, sentinel2, polygons}/`:

- **PNOA** orthophotos and **REDIAM** greenhouse polygons -- manual downloads
  from their portals (DATA.md sections 1 and 3).
- **Sentinel-2** composite -- regenerated by script (one-time
  `earthengine authenticate` and your own GEE project first; see DATA.md
  section 2):

  ```bash
  make s2                   # = uv run python scripts/download_sentinel2.py
  ```

**3. Build the processed dataset** (rasterize masks, cut patches, assign
splits):

```bash
make dataset                # runs all three stages, in order
```

or run any stage on its own:

```bash
make masks                  # = uv run python -m almeria.labels  --report outputs/labels_report.json
make patches                # = uv run python -m almeria.patches --report outputs/patches_report.json
make splits                 # = uv run python -m almeria.splits  --report outputs/splits_report.json
```

`make patches` requires the masks from `make masks`, and `make splits`
requires the patches; `make dataset` enforces that order.

**4. Train and evaluate** the baselines (inside Docker -- see Quick start):

```bash
make build && make train-all && make eval-all
```

To reproduce the reported five-seed results instead (seven models x five seeds):

```bash
make seed-sweep SEEDS="42 1 2 3 4"                          # the five baselines
make train-seeds BASELINE=dinov2_partial_ft  SEEDS="42 1 2 3 4"
make train-seeds BASELINE=prithvi_partial_ft SEEDS="42 1 2 3 4"
make eval-seeds                                              # mean +- std -> outputs/seed_sweep.json
```

### Where the generated data lands

Everything is written under `$ALMERIA_DATA_ROOT` and is git-ignored:

| Stage      | Target         | Output                                              | Size   |
|------------|----------------|-----------------------------------------------------|--------|
| Sentinel-2 | `make s2`      | `raw/sentinel2/S2_almeria_aug2022.tif`              | 196 MB |
| Masks      | `make masks`   | `processed/masks/*.tif` (12 GeoTIFFs)               | 33 MB  |
| Patches    | `make patches` | `processed/samples/<patch_id>/` (4,939 directories) | 49 GB  |
| Splits     | `make splits`  | `processed/splits/split.json`                       | 180 KB |
| QC reports | (`--report`)   | `outputs/{labels,patches,splits}_report.json`       | ~6 MB  |

The full generated dataset is about **52 GB**, nearly all of it (~49 GB) in
`processed/samples/` -- a full-resolution 2560 x 2560 aerial crop per patch
across 4,939 patches -- which is exactly why it is regenerated locally rather
than shipped in git.

## Quick start

Most work happens inside Docker on a GPU machine via the `Makefile`:

```bash
make build               # build the training image (once)
make smoke               # cheap end-to-end sanity check
make train BASELINE=s2_unet
make train-all           # train every YAML config under experiments/baselines/
make eval-all            # evaluate every trained baseline on the test split
make train-seeds BASELINE=s2_unet SEEDS="42 1 2 3 4"   # one model, five seeds
make eval-seeds          # test-set mean +- std over every seed run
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

See `DATA.md` for full provenance details.

## Results

Test-set greenhouse-class IoU (scored at the mask resolution), mean +- sample
standard deviation over five seeds (42, 1, 2, 3, 4), ordered by mean:

| Model | Input at test time | Test IoU |
|---|---|---|
| DINOv2 ViT-B/14, last 4 blocks fine-tuned (`dinov2_partial_ft`) | aerial | 0.8828 +- 0.0017 |
| Aerial U-Net (`pnoa_unet`) | aerial | 0.8778 +- 0.0084 |
| DINOv2 ViT-B/14 linear probe (`dinov2_linear_probe`) | aerial | 0.8697 +- 0.0002 |
| Naive fusion U-Net (`naive_fusion_unet`) | aerial + Sentinel-2 | 0.8623 +- 0.0156 |
| Sentinel-2 U-Net (`s2_unet`) | Sentinel-2 | 0.8480 +- 0.0073 |
| Prithvi-EO-1.0-100M, last 4 blocks fine-tuned (`prithvi_partial_ft`) | Sentinel-2 | 0.8296 +- 0.0034 |
| Prithvi-EO-1.0-100M linear probe (`prithvi_linear_probe`) | Sentinel-2 | 0.8183 +- 0.0005 |

The partial fine-tunes unfreeze the last 4 of 12 transformer blocks and the
final norm (encoder learning rate 1e-5, head 1e-3); everything else matches the
probes. Comparisons below use Welch's two-sided t-test on the five per-seed
scores.

Two methodological findings:

1. **Naive fusion does not exploit the second modality.** Upsampling Sentinel-2
   and concatenating it with the aerial image lands below the aerial U-Net on
   average (0.862 vs 0.878) and is the least stable model across seeds (its
   five runs span 0.835-0.874).
2. **Pretrained-feature transfer is asymmetric.** On aerial input DINOv2
   reaches the aerial U-Net's level (0.870 frozen, 0.883 fine-tuned). On
   Sentinel-2, Prithvi stays below the ImageNet-initialized satellite U-Net
   even when partially fine-tuned (0.830 vs 0.848, p = 0.003). This supports
   *distilling* aerial features into a satellite-only model rather than
   relying on off-the-shelf satellite foundation models alone.

Partial fine-tuning improves both foundation models (DINOv2 +0.013,
p < 0.001; Prithvi +0.011, p = 0.002). The close gaps - DINOv2 vs the aerial
U-Net, and naive fusion vs either single-modality U-Net - are not significant
at five seeds.

The baselines use **Prithvi-EO-1.0-100M** (ViT-Base, ~100M parameters); the
larger **Prithvi-EO-2.0-300M** (ViT-Large, ~300M parameters) could be
substituted by changing `backbone_name: prithvi_eo_v2_300_tl` and
`hidden_dim: 1024` in the Prithvi configs. Both load cleanly via TerraTorch -
see `docs/foundation_models_notes.md`.

## Documentation

- `docs/foundation_models_notes.md` — operational notes on loading
  Prithvi (via TerraTorch) and SatMAE (deferred).
