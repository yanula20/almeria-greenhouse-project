# =============================================================================
# Makefile — Almería greenhouse benchmark
#
# One-word entry points for the Phase 5 baseline training pipeline. Every
# target except `help` runs inside the Docker container described by
# docker/docker-compose.yml; the host machine only needs Docker + NVIDIA
# Container Toolkit.
#
# Typical workflow:
#   make build            # one-time image build (or after dep changes)
#   make wandb-login      # one-time W&B auth (writes to ~/.config/wandb)
#   make smoke            # cheap end-to-end sanity check (1 epoch on val)
#   make train BASELINE=s2_unet
#   make train-all
#   make eval BASELINE=s2_unet RUN_ID=2026-06-01_s2_unet_a1b2c3
#
# Lint, tests, and shells all share the same image.
# =============================================================================

SHELL          := /bin/bash
# Pass --env-file explicitly so Compose always loads the project-root .env
# regardless of where `make` was invoked from. Without this, Compose only
# auto-discovers .env from the current working directory, which silently
# leaves $WANDB_API_KEY (and other variables) empty inside the container.
COMPOSE        := docker compose -f docker/docker-compose.yml --env-file .env
DOCKER_IMAGE   := almeria-greenhouse:latest

# Default values overridable on the command line:
#   make train BASELINE=pnoa_unet GPUS=1
BASELINE       ?=
RUN_ID         ?=
SEED           ?=
SEEDS          ?= 1 2 3 4
GPUS           ?= all

# Treat every target as a phony command (no files produced by name).
.PHONY: help build rebuild shell wandb-login smoke \
        dataset masks patches splits s2 \
        train train-all train-seeds seed-sweep eval-seeds eval eval-all test lint format clean nuke gpu-check

# ----------------------------------------------------------------------------
help:
	@echo "Almería greenhouse benchmark — Makefile targets"
	@echo ""
	@echo "  build                    Build the Docker image (uses Dockerfile + uv.lock)."
	@echo "  rebuild                  Build with --no-cache for a clean slate."
	@echo "  shell                    Open an interactive bash shell inside the container."
	@echo "  gpu-check                Verify the container can see all GPUs (nvidia-smi inside)."
	@echo "  wandb-login              Login to W&B inside the container (persists to host)."
	@echo ""
	@echo "  train BASELINE=<name>    Train one baseline (e.g. s2_unet, pnoa_unet, naive_fusion_unet)."
	@echo "  train-all                Train every YAML config under experiments/baselines/."
	@echo "  smoke                    1-epoch smoke-test on the val set (sanity check)."
	@echo "  eval BASELINE=<n> [RUN_ID=<id>]"
	@echo "                           Evaluate a trained model on the test split."
	@echo "                           Defaults to the latest run if RUN_ID is omitted."
	@echo "  eval-all                 Evaluate every baseline (latest runs) and write JSON report."
	@echo ""
	@echo "  Dataset generation (host-side via uv; needs .env from .env.example):"
	@echo "  dataset                  Build processed dataset: masks -> patches -> splits."
	@echo "  masks                    Rasterize greenhouse polygons -> PNOA + S2 masks."
	@echo "  patches                  Cut paired PNOA+S2+mask patches (needs masks)."
	@echo "  splits                   Assign geographic train/val/test splits (needs patches)."
	@echo "  s2                       Regenerate the Sentinel-2 composite (needs GEE auth)."
	@echo ""
	@echo "  test                     Run pytest inside the container."
	@echo "  lint                     Run ruff inside the container."
	@echo "  format                   Run ruff format inside the container."
	@echo ""
	@echo "  clean                    Remove transient outputs (logs, wandb cache)."
	@echo "  nuke                     Remove the Docker image. Forces a full rebuild next time."

# ----------------------------------------------------------------------------
# Image lifecycle
# ----------------------------------------------------------------------------
build:
	$(COMPOSE) build

rebuild:
	$(COMPOSE) build --no-cache

# ----------------------------------------------------------------------------
# Interactive entry points
# ----------------------------------------------------------------------------
shell:
	$(COMPOSE) run --rm train bash

gpu-check:
	$(COMPOSE) run --rm train nvidia-smi

wandb-login:
	$(COMPOSE) run --rm train wandb login

# ----------------------------------------------------------------------------
# Dataset generation (host-side, via uv -- NOT in Docker)
# ----------------------------------------------------------------------------
# Regenerate the processed dataset from the raw inputs documented in DATA.md.
# These run in the project's uv environment on the host (they need the raw
# data + geo stack, not the GPU training image), and read paths from .env
# (ALMERIA_DATA_ROOT / ALMERIA_PROJECT_ROOT) -- copy .env.example first.

# Regenerate the Sentinel-2 Aug-2022 composite (one-time GEE auth; see DATA.md).
s2:
	uv run python scripts/download_sentinel2.py

# Phase 2: rasterize greenhouse polygons into binary PNOA + S2 masks.
masks:
	uv run python -m almeria.labels --report outputs/labels_report.json

# Phase 3: cut paired PNOA + S2 + mask patches (requires masks/).
patches:
	uv run python -m almeria.patches --report outputs/patches_report.json

# Phase 4: assign geographic train/val/test splits (requires samples/).
splits:
	uv run python -m almeria.splits --report outputs/splits_report.json

# Full processed-dataset build: masks -> patches -> splits, in order.
dataset:
	$(MAKE) masks
	$(MAKE) patches
	$(MAKE) splits

# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
# Single-baseline training. Requires BASELINE=<name> matching a directory
# under experiments/baselines/<name>/config.yaml.
train:
	@if [ -z "$(BASELINE)" ]; then \
	    echo "ERROR: BASELINE not set. Example:  make train BASELINE=s2_unet" ; \
	    exit 1 ; \
	fi
	@if [ ! -f "experiments/baselines/$(BASELINE)/config.yaml" ]; then \
	    echo "ERROR: experiments/baselines/$(BASELINE)/config.yaml not found." ; \
	    exit 1 ; \
	fi
	$(COMPOSE) run --rm train \
	    python scripts/train.py --baseline $(BASELINE) $(if $(SEED),--seed $(SEED),)

# Train every baseline whose YAML config exists. Bash loops, not make
# parallelism, so runs are sequential (GPUs are shared, not parallelised).
train-all:
	@for dir in experiments/baselines/*/ ; do \
	    baseline=$$(basename $$dir) ; \
	    echo "" ; \
	    echo "==================================================================" ; \
	    echo "Training baseline: $$baseline" ; \
	    echo "==================================================================" ; \
	    $(MAKE) train BASELINE=$$baseline ; \
	done

# Seed sweep for one baseline:  make train-seeds BASELINE=s2_unet [SEEDS="1 2 3 4"]
# The default SEEDS adds seeds 1-4 to an existing seed-42 run; pass
# SEEDS="42 1 2 3 4" to train all five (as for the reported results).
train-seeds:
	@for s in $(SEEDS) ; do $(MAKE) train BASELINE=$(BASELINE) SEED=$$s ; done

# Seed sweep over the five baselines (SEEDS per baseline, as above).
seed-sweep:
	@for b in pnoa_unet s2_unet naive_fusion_unet dinov2_linear_probe prithvi_linear_probe ; do \
	    $(MAKE) train-seeds BASELINE=$$b ; \
	done

# Test-set mean +- std over every seed run -> outputs/seed_sweep.json
eval-seeds:
	$(COMPOSE) run --rm train \
	    python scripts/eval_seeds.py $(if $(BASELINE),--baseline $(BASELINE),)

# Fast end-to-end smoke test: 1 epoch on the val set (the smallest split),
# limited batches per epoch. Catches schema mismatches and Docker / GPU
# issues without burning time.
smoke:
	$(COMPOSE) run --rm train \
	    python scripts/train.py \
	        --baseline s2_unet \
	        --smoke

# Evaluation on the test set.
#   make eval BASELINE=<name>                 # uses the latest run for that baseline
#   make eval BASELINE=<name> RUN_ID=<id>     # explicit run override
eval:
	@if [ -z "$(BASELINE)" ]; then \
	    echo "ERROR: usage:  make eval BASELINE=<name> [RUN_ID=<run_id>]" ; \
	    exit 1 ; \
	fi
	$(COMPOSE) run --rm train \
	    python scripts/evaluate.py \
	        --baseline $(BASELINE) \
	        $(if $(RUN_ID),--run-id $(RUN_ID),)

# Evaluate every baseline (latest run each) and write a combined JSON report.
eval-all:
	$(COMPOSE) run --rm train \
	    python scripts/evaluate.py --all \
	        --report outputs/eval_results.json

# ----------------------------------------------------------------------------
# Quality gates
# ----------------------------------------------------------------------------
test:
	$(COMPOSE) run --rm train pytest tests/ -v

lint:
	$(COMPOSE) run --rm train ruff check src/ scripts/

format:
	$(COMPOSE) run --rm train ruff format src/ scripts/

# ----------------------------------------------------------------------------
# Cleanup
# ----------------------------------------------------------------------------
clean:
	rm -rf outputs/baselines/temp_* outputs/wandb/latest-run \
	    src/**/__pycache__ tests/**/__pycache__ \
	    .ruff_cache .pytest_cache .mypy_cache

nuke: clean
	$(COMPOSE) down --rmi local --volumes --remove-orphans || true
	docker image rm $(DOCKER_IMAGE) 2>/dev/null || true
