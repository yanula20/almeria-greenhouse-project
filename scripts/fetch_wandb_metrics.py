#!/usr/bin/env python3
"""
scripts/fetch_wandb_metrics.py
==============================

Pull the five baselines' training telemetry out of Weights & Biases and pin it
to a small JSON file in the repo, so that
``scripts/make_training_figures.py`` can draw Figures 4.7 and 4.8 offline,
with no network and no credentials.

Run this on the machine that holds the W&B API key (the training host). The
figure script never talks to W&B; it reads only the JSON this writes. That
split is deliberate: the numbers in a thesis figure should be diffable in
version control, not re-fetched from a dashboard that can change under you.

What it records, per baseline
-----------------------------
  * ``runtime_s``       -- W&B's own ``_runtime`` summary field: total
                           wall-clock for the run. All five runs were on the
                           same uncontended GPU, so these are comparable.
  * ``trainable_params`` / ``total_params`` -- counted by instantiating the
                           model from its registry entry, NOT copied from
                           prose. This is the x-axis of Figure 4.7.
  * ``val_iou_curve``   -- [[epoch, val_iou], ...] for Figure 4.8.
  * ``test_iou``        -- from the run summary if present. Usually absent:
                           see Run selection below.
  * ``gpu_util_mean``   -- mean GPU utilisation over the run, when W&B system
                           metrics are available. A run sitting well below
                           100% was waiting on the dataloader, not on the
                           model; the figure caption should say so rather than
                           let wall-clock be read as pure compute cost.

Run selection
-------------
Each baseline has been trained more than once (the June and August sweeps, and
a September retrain of the Prithvi probe after its input-band correction). By
default this picks, within each W&B group, the run whose ``val_iou`` matches
the Val IoU column of Table 4.1 -- so the figures describe the runs the thesis
actually reports. NOT ``test_iou``: the training runs never log it, because the
test pass is a separate evaluation over the saved checkpoints, and matching on
a field the runs do not have degrades silently to "pick the newest".
It prints what it chose and why; ``--prefer latest`` overrides.

Usage::

    # from the repo root, on the host with the W&B key
    uv run python scripts/fetch_wandb_metrics.py
    uv run python scripts/fetch_wandb_metrics.py --entity <your-wandb-entity>
    uv run python scripts/fetch_wandb_metrics.py --prefer latest
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# Table 4.1's Val IoU column -- the selected checkpoint's score. Selection keys
# on THIS, not on test_iou: the training runs never log test_iou, because the
# test pass is a separate evaluation over the saved checkpoints. Matching on a
# field the runs do not have silently degrades to "pick the newest".
TABLE_4_1_VAL_IOU = {
    "pnoa_unet":             0.9339,
    "dinov2_linear_probe":   0.9261,
    "s2_unet":               0.8879,
    "naive_fusion_unet":     0.9172,
    "prithvi_linear_probe":  0.8424,
}

# W&B group name -> the model registry name + kwargs used to count parameters.
# Kwargs mirror experiments/baselines/<name>/config.yaml.
MODEL_KWARGS = {
    "s2_unet":              dict(encoder_name="resnet18", encoder_weights=None,
                                 encoder_depth=3),
    "pnoa_unet":            dict(encoder_name="resnet18", encoder_weights=None,
                                 encoder_depth=5),
    "naive_fusion_unet":    dict(target_size=512, s2_channels=10,
                                 aerial_channels=3, encoder_name="resnet18",
                                 encoder_weights=None, encoder_depth=5),
    "dinov2_linear_probe":  dict(),
    "prithvi_linear_probe": dict(),
}

DEFAULT_PROJECT = os.environ.get("WANDB_PROJECT", "almeria-greenhouse-baselines")
DEFAULT_OUT = Path("experiments/metrics/training_metrics.json")

IOU_MATCH_TOL = 1.5e-3   # summary vs Table 4.1. Loose enough to admit the
                         # s2_unet sweep-to-sweep drift (~0.0008), tight
                         # enough that it cannot match a different baseline.


# ---------------------------------------------------------------------------
# Parameter counts, from the model definitions
# ---------------------------------------------------------------------------

def count_params(name: str) -> dict:
    """Instantiate the baseline and count its parameters.

    Encoder weights are forced to None so this never downloads ImageNet
    weights just to count -- the count is identical either way. The frozen
    probes still pull their backbones (that is where their ~86M/~100M live),
    so this step needs network the first time.
    """
    import torch  # noqa: F401  (imported for its side effects on the registry)
    from almeria.models import build

    model = build(name, **MODEL_KWARGS.get(name, {}))
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    del model
    return {"total_params": int(total), "trainable_params": int(trainable)}


# ---------------------------------------------------------------------------
# W&B
# ---------------------------------------------------------------------------

def pick_run(runs: list, baseline: str, prefer: str):
    """Choose one run from a group. See module docstring."""
    if not runs:
        return None, "no runs in group"
    if prefer == "latest":
        r = max(runs, key=lambda r: r.created_at)
        return r, f"latest of {len(runs)} (created {r.created_at})"

    target = TABLE_4_1_VAL_IOU.get(baseline)
    if target is not None:
        matches = [
            r for r in runs
            if r.summary.get("val_iou") is not None
            and abs(float(r.summary["val_iou"]) - target) <= IOU_MATCH_TOL
        ]
        if len(matches) >= 1:
            r = max(matches, key=lambda r: r.created_at)
            return r, (f"val_iou matches Table 4.1 ({target}); "
                       f"{len(matches)} of {len(runs)} matched")
    r = max(runs, key=lambda r: r.created_at)
    return r, (f"NO run matched Table 4.1 val_iou {target} -- fell back to "
               f"latest of {len(runs)}. CHECK THIS.")


def val_curve(run) -> list:
    """[[epoch, val_iou], ...], de-duplicated and sorted by epoch."""
    seen: dict[int, float] = {}
    try:
        for row in run.scan_history(keys=["epoch", "val_iou"]):
            e, v = row.get("epoch"), row.get("val_iou")
            if e is None or v is None:
                continue
            seen[int(e)] = float(v)
    except Exception as exc:                                # noqa: BLE001
        print(f"    ! val_iou history unavailable: {exc}", file=sys.stderr)
    return [[e, seen[e]] for e in sorted(seen)]


def gpu_util_mean(run) -> Optional[float]:
    """Mean GPU utilisation (percent) over the run, if W&B recorded it."""
    for stream in ("system", "events"):
        try:
            rows = run.history(stream=stream, pandas=False)
        except Exception:                                   # noqa: BLE001
            continue
        vals = []
        for row in rows or []:
            for k, v in row.items():
                if k.startswith("system.gpu") and k.endswith(".gpu") and v is not None:
                    vals.append(float(v))
        if vals:
            return sum(vals) / len(vals)
    return None


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="fetch_wandb_metrics.py")
    ap.add_argument("--entity", default=None,
                    help="W&B entity. Defaults to your default entity.")
    ap.add_argument("--project", default=DEFAULT_PROJECT)
    ap.add_argument("--prefer", choices=["table", "latest"], default="table",
                    help="'table' (default) picks the run whose test_iou "
                         "matches Table 4.1; 'latest' picks the newest.")
    ap.add_argument("--no-params", action="store_true",
                    help="Skip parameter counting (skips loading the models).")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    try:
        import wandb
    except ImportError:
        print("wandb is not installed in this environment. `uv sync` first.",
              file=sys.stderr)
        return 2

    api = wandb.Api()
    entity = args.entity or api.default_entity
    if not entity:
        print("Could not determine a W&B entity; pass --entity.", file=sys.stderr)
        return 2
    path = f"{entity}/{args.project}"
    print(f"W&B project: {path}\n")

    out: dict = {}
    for baseline in TABLE_4_1_VAL_IOU:
        print(f"[{baseline}]")
        try:
            runs = list(api.runs(path, filters={"group": baseline}))
        except Exception as exc:                            # noqa: BLE001
            print(f"    ! query failed: {exc}", file=sys.stderr)
            continue

        run, why = pick_run(runs, baseline, args.prefer)
        if run is None:
            print(f"    ! {why}", file=sys.stderr)
            continue
        print(f"    run    : {run.name}  ({run.id})")
        print(f"    chosen : {why}")

        summary = dict(run.summary) if run.summary else {}
        rec = {
            "run_name":   run.name,
            "run_id":     run.id,
            "run_path":   f"{path}/{run.id}",
            "created_at": str(run.created_at),
            "state":      run.state,
            "runtime_s":  (float(summary["_runtime"])
                           if summary.get("_runtime") is not None else None),
            "test_iou":   (float(summary["test_iou"])
                           if summary.get("test_iou") is not None else None),
            "test_f1":    (float(summary["test_f1"])
                           if summary.get("test_f1") is not None else None),
            "val_iou_curve": val_curve(run),
            "gpu_util_mean": gpu_util_mean(run),
        }
        rec["epochs"] = len(rec["val_iou_curve"])

        if not args.no_params:
            try:
                rec.update(count_params(baseline))
            except Exception as exc:                        # noqa: BLE001
                print(f"    ! parameter count failed: {exc}", file=sys.stderr)

        rt = rec["runtime_s"]
        print(f"    runtime: {rt/60:.1f} min" if rt else "    runtime: (missing)")
        print(f"    params : {rec.get('trainable_params', '?')} trainable "
              f"/ {rec.get('total_params', '?')} total")
        print(f"    epochs : {rec['epochs']} val points"
              f"{'' if rec['epochs'] else '  <-- Figure 4.8 needs these'}")
        if rec["gpu_util_mean"] is not None:
            print(f"    gpu    : {rec['gpu_util_mean']:.0f}% mean utilisation")
        print()
        out[baseline] = rec

    if not out:
        print("Nothing fetched.", file=sys.stderr)
        return 1

    doc = {
        "wandb_project": path,
        "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_selection": args.prefer,
        "note": ("All five runs were trained on the same uncontended GPU, so "
                 "runtime_s is comparable across baselines. Parameter counts "
                 "are measured from the model definitions, not transcribed."),
        "baselines": out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2))
    print(f"Wrote {args.out}")
    print("Now run:  uv run python scripts/make_training_figures.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
