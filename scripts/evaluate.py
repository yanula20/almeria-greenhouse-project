"""
scripts/evaluate.py
===================

Evaluate a trained Almería baseline on the held-out test split.

For each requested baseline, this script:
  1. Locates the most recent run directory under ``outputs/baselines/`` (or
     the explicit ``--run-id``).
  2. Reads ``config_resolved.yaml`` from that directory to reconstruct the
     exact configuration the model was trained with.
  3. Loads the highest-``val_iou`` checkpoint (parsed from the filename).
  4. Runs ``lightning.pytorch.Trainer.test`` over the test split (geographic
     tiles 1057-{2,4}, 1,510 patches), computing the same loss + IoU + F1
     metrics that were tracked during training.
  5. Prints a per-baseline summary and (optionally) writes a JSON report.

Usage
-----
::

    # Evaluate one baseline (uses latest run by default)
    python scripts/evaluate.py --baseline s2_unet

    # Use a specific run id rather than the latest
    python scripts/evaluate.py --baseline s2_unet \\
        --run-id 2026-06-01T183821_s2_unet

    # Use a specific checkpoint file
    python scripts/evaluate.py --baseline s2_unet \\
        --checkpoint /workspace/outputs/baselines/<run>/checkpoints/best-*.ckpt

    # Evaluate all three baselines and produce a combined JSON report
    python scripts/evaluate.py --all \\
        --report outputs/eval_results.json

Inside Docker via the Makefile:
    make eval BASELINE=s2_unet
    make eval-all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

# Same host-side workarounds as train.py — cuDNN init fails inside Docker
# on baylan; TF32 matmul gives a free speedup on the Ampere Tensor Cores.
torch.backends.cudnn.enabled = False
torch.set_float32_matmul_precision("high")

import lightning.pytorch as pl  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from almeria.config import settings  # noqa: E402
from almeria.data import AlmeriaPatchDataset  # noqa: E402
from almeria.training import AlmeriaSegmentationModule, load_config  # noqa: E402


# ---------------------------------------------------------------------------
# Baseline discovery
# ---------------------------------------------------------------------------

def _discover_baselines() -> list[str]:
    """Return the sorted list of baseline names that have a YAML config.

    Walks ``experiments/baselines/`` and treats every subdirectory that
    contains a ``config.yaml`` file as a registered baseline. Mirrors
    how ``make train-all`` discovers baselines, so adding a fourth (or
    fifth) baseline only requires dropping a new directory in
    ``experiments/baselines/``; no edits to this script are needed.
    """
    baselines_dir = settings.project_root / "experiments" / "baselines"
    if not baselines_dir.exists():
        return []
    return sorted(
        d.name
        for d in baselines_dir.iterdir()
        if d.is_dir() and (d / "config.yaml").exists()
    )


# ---------------------------------------------------------------------------
# Run / checkpoint discovery
# ---------------------------------------------------------------------------

def find_latest_run(baseline: str, baselines_dir: Path | None = None) -> Path:
    """Return the most-recently-modified run directory for a baseline.

    Run directories are named ``<timestamp>_<baseline>``; we sort by
    filesystem mtime so the most recent training run wins regardless of
    timestamp-format quirks.
    """
    baselines_dir = baselines_dir or (
        settings.project_root / "outputs" / "baselines"
    )
    candidates = sorted(
        baselines_dir.glob(f"*_{baseline}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    # Filter out smoke runs (those typically have only one checkpoint at
    # epoch 0 with a low IoU; if a real run also exists we prefer it).
    real_runs = [c for c in candidates if not _looks_like_smoke_run(c)]
    pool = real_runs or candidates
    if not pool:
        raise FileNotFoundError(
            f"No runs found for baseline {baseline!r} under {baselines_dir}"
        )
    return pool[0]


def _looks_like_smoke_run(run_dir: Path) -> bool:
    """Heuristic: a smoke run has only epoch-0 checkpoints (--smoke flag)."""
    ckpts = list(run_dir.glob("checkpoints/best-epoch*.ckpt"))
    if not ckpts:
        return False
    # If every checkpoint is from epoch 0, it's almost certainly a smoke run.
    return all("-epoch00-" in c.name for c in ckpts)


def find_best_checkpoint(run_dir: Path) -> Path:
    """Return the checkpoint with the highest val_iou (parsed from filename).

    Lightning's ModelCheckpoint writes filenames like
    ``best-epoch09-iou0.9172.ckpt``. We parse the IoU out of the stem and
    take the maximum.
    """
    ckpts = list(run_dir.glob("checkpoints/best-*.ckpt"))
    if not ckpts:
        # Fallback to last.ckpt if no best-* is present.
        ckpts = list(run_dir.glob("checkpoints/*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints in {run_dir / 'checkpoints'}")

    def iou_score(p: Path) -> float:
        try:
            return float(p.stem.split("iou")[-1])
        except (IndexError, ValueError):
            return -1.0

    return max(ckpts, key=iou_score)


# ---------------------------------------------------------------------------
# Single-baseline evaluation
# ---------------------------------------------------------------------------

def evaluate_one(
    baseline: str,
    run_id: str | None = None,
    checkpoint: Path | None = None,
) -> dict:
    """Evaluate one baseline on the test split.

    Parameters
    ----------
    baseline : str
        Registered baseline name (e.g. ``s2_unet``).
    run_id : str, optional
        Explicit run directory name to evaluate (under outputs/baselines/).
        If None, the most recent run for ``baseline`` is used.
    checkpoint : Path, optional
        Explicit checkpoint path. If None, the highest-val_iou ``best-*.ckpt``
        in the resolved run dir is used.

    Returns
    -------
    dict
        Test-set metrics plus provenance: ``baseline``, ``run_id``,
        ``checkpoint``, ``val_iou_at_train`` (parsed from filename),
        ``test_loss``, ``test_iou``, ``test_f1``.
    """
    # Resolve run directory + checkpoint -----------------------------------
    if checkpoint is not None:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        run_dir = ckpt_path.parent.parent
    elif run_id is not None:
        run_dir = settings.project_root / "outputs" / "baselines" / run_id
        if not run_dir.exists():
            raise FileNotFoundError(f"Run directory not found: {run_dir}")
        ckpt_path = find_best_checkpoint(run_dir)
    else:
        run_dir = find_latest_run(baseline)
        ckpt_path = find_best_checkpoint(run_dir)

    config_path = run_dir / "config_resolved.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"config_resolved.yaml not found in {run_dir}")
    config = load_config(config_path)

    val_iou_at_train = float(ckpt_path.stem.split("iou")[-1])

    print(f"\n=== Evaluating {baseline} ===")
    print(f"  run dir:           {run_dir.name}")
    print(f"  checkpoint:        {ckpt_path.name}")
    print(f"  val_iou at train:  {val_iou_at_train:.4f}")
    print(f"  aerial_size:       {config.data.aerial_size}")

    # Build module and load weights ----------------------------------------
    # Constructing AlmeriaSegmentationModule(config) builds a fresh model;
    # load_state_dict then injects the trained weights from the checkpoint.
    # We deliberately do not use LightningModule.load_from_checkpoint here
    # because our __init__ takes a TrainingConfig (not raw kwargs).
    module = AlmeriaSegmentationModule(config)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    module.load_state_dict(state["state_dict"])
    module.eval()

    # Test DataLoader ------------------------------------------------------
    test_ds = AlmeriaPatchDataset(
        split="test", aerial_size=config.data.aerial_size
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=False,             # same host workaround as training
        persistent_workers=config.data.num_workers > 0,
    )
    print(
        f"  test set:          {len(test_ds):,} patches in "
        f"{len(test_loader)} batches"
    )

    # Run Trainer.test -----------------------------------------------------
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision=config.training.precision,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=True,
    )
    metric_list = trainer.test(module, test_loader, verbose=False)
    metrics = metric_list[0] if metric_list else {}

    test_loss = float(metrics.get("test_loss", float("nan")))
    test_iou = float(metrics.get("test_iou", float("nan")))
    test_f1 = float(metrics.get("test_f1", float("nan")))

    print(f"  test_iou:          {test_iou:.4f}")
    print(f"  test_f1:           {test_f1:.4f}")
    print(f"  test_loss:         {test_loss:.4f}")

    return {
        "baseline":          baseline,
        "run_id":            run_dir.name,
        "checkpoint":        str(ckpt_path),
        "val_iou_at_train":  val_iou_at_train,
        "test_loss":         test_loss,
        "test_iou":          test_iou,
        "test_f1":           test_f1,
        "n_test_patches":    len(test_ds),
        "aerial_size":       config.data.aerial_size,
    }


# ---------------------------------------------------------------------------
# Pretty printer
# ---------------------------------------------------------------------------

def _print_results_table(results: list[dict]) -> None:
    print()
    print("=" * 86)
    print(
        f"{'baseline':22s} {'test_iou':>10s} {'test_f1':>10s} "
        f"{'test_loss':>10s} {'val_iou':>10s}  run_id"
    )
    print("=" * 86)
    for r in results:
        if "error" in r:
            print(f"{r['baseline']:22s}  ERROR: {r['error']}")
            continue
        print(
            f"{r['baseline']:22s} "
            f"{r['test_iou']:>10.4f} "
            f"{r['test_f1']:>10.4f} "
            f"{r['test_loss']:>10.4f} "
            f"{r['val_iou_at_train']:>10.4f}  "
            f"{r['run_id']}"
        )
    print("=" * 86)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="evaluate.py",
        description=(
            "Evaluate a trained Almería baseline on the held-out test split."
        ),
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Registered baseline name. Required unless --all is given.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate every baseline in the registry.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help=(
            "Explicit run directory name under outputs/baselines/. "
            "Default: the most-recent run for the baseline."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "Explicit checkpoint path. Overrides --run-id discovery. "
            "Default: the highest-val_iou best-*.ckpt in the resolved run dir."
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help=(
            "If set, write a JSON results report aggregating every baseline "
            "evaluated this run."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if not args.all and args.baseline is None:
        print("ERROR: pass either --baseline NAME or --all", file=sys.stderr)
        return 1
    if args.all:
        baselines = _discover_baselines()
        if not baselines:
            print(
                "ERROR: --all specified but no baseline configs found under "
                f"{settings.project_root / 'experiments' / 'baselines'}",
                file=sys.stderr,
            )
            return 1
        print(f"Discovered {len(baselines)} baselines: {', '.join(baselines)}")
    else:
        baselines = [args.baseline]

    results: list[dict] = []
    for baseline in baselines:
        try:
            results.append(
                evaluate_one(
                    baseline,
                    run_id=args.run_id if not args.all else None,
                    checkpoint=args.checkpoint if not args.all else None,
                )
            )
        except Exception as e:  # noqa: BLE001
            print(f"\nERROR evaluating {baseline}: {e}", file=sys.stderr)
            results.append({"baseline": baseline, "error": str(e)})

    _print_results_table(results)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(results, indent=2, default=str))
        print(f"\nWrote results JSON: {args.report}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
