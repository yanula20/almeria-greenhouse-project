#!/usr/bin/env python3
"""
scripts/make_training_figures.py
================================

Draw the two training-telemetry figures for Chapter 4 of the thesis, from the
JSON that ``scripts/fetch_wandb_metrics.py`` pins into the repo. Offline: no
network, no W&B credentials. THESIS ONLY -- the conference paper has no room
for either figure.

Figure A -- ``fig_cost_accuracy.pdf``  (one panel)
    Trainable parameters (log) vs test IoU. The DINOv2 probe trains 769
    parameters -- four orders of magnitude fewer than the aerial U-Net -- and
    lands within 0.0043 IoU of it.

    This deliberately does NOT plot wall-clock. Training time on this host is
    confounded three ways: cuDNN is disabled (scripts/train.py, host-side
    workaround), which slows convolutions 2-3x and so penalises the three
    U-Nets while barely touching the two ViT probes; mean GPU utilisation
    ranges 48-91%, so some runs were dataloader-bound rather than
    compute-bound; and early stopping (patience 10 on val IoU) let runs go
    13-42 epochs, making totals incomparable. Per-epoch times are reported as
    prose in Section 4.4 with those caveats attached. The decisive one is
    cuDNN: it inflates exactly the U-Net numbers that would make the probe
    look cheap, so a timing chart could not separate the finding from the
    handicap. The parameter axis has no hardware in it at all.

Figure B -- ``fig_val_curves.pdf``
    Validation IoU against epoch, all five baselines, with the selected
    checkpoint (the argmax that model selection kept, and the Val IoU column
    of Table 4.1) marked on each curve.

Colour
------
Figure A encodes the *family* (trained from scratch / frozen encoder), two
hues, every point directly labelled -- five hues would fail the all-pairs
colour-vision gate that a scatter has to clear. Figure B is a line chart, so
the adjacent-pair gate applies and five hues pass it; they are assigned in
Table 4.1 row order so the legend and the table read together. Both palettes
were checked with a colour-vision validator rather than by eye.

Usage::

    uv run python scripts/make_training_figures.py
    uv run python scripts/make_training_figures.py --metrics <path> --outdir <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, NullLocator

# --- What Table 4.1 prints. The figures must agree with the table. ---------
TABLE_4_1 = {
    "pnoa_unet":            dict(test_iou=0.8739, val_iou=0.9339),
    "dinov2_linear_probe":  dict(test_iou=0.8696, val_iou=0.9261),
    "s2_unet":              dict(test_iou=0.8537, val_iou=0.8879),
    "naive_fusion_unet":    dict(test_iou=0.8350, val_iou=0.9172),
    "prithvi_linear_probe": dict(test_iou=0.8191, val_iou=0.8424),
}

ORDER = ["pnoa_unet", "dinov2_linear_probe", "s2_unet",
         "naive_fusion_unet", "prithvi_linear_probe"]

FAMILY = {
    "s2_unet": "scratch", "pnoa_unet": "scratch", "naive_fusion_unet": "scratch",
    "dinov2_linear_probe": "frozen", "prithvi_linear_probe": "frozen",
}

# --- Palette (validated; see module docstring) -----------------------------
FAMILY_COLOR  = {"scratch": "#2a78d6", "frozen": "#eb6834"}
FAMILY_MARKER = {"scratch": "o",       "frozen": "s"}
FAMILY_LABEL  = {"scratch": "Trained from scratch",
                 "frozen":  "Frozen encoder + $1{\\times}1$ head"}
SERIES_COLOR = dict(zip(ORDER, ["#2a78d6", "#eb6834", "#1baf7a",
                                "#4a3aa7", "#e34948"]))

INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e3e2df", "#ffffff"

SHORT = {
    "pnoa_unet": "pnoa_unet", "dinov2_linear_probe": "dinov2_probe",
    "s2_unet": "s2_unet", "naive_fusion_unet": "naive_fusion",
    "prithvi_linear_probe": "prithvi_probe",
}

# Label offsets in points, tuned against the rendered output.
OFF_PARAMS = {"pnoa_unet": (-9, 8), "dinov2_linear_probe": (10, -3),
              "s2_unet": (-9, -3), "naive_fusion_unet": (-9, -3),
              "prithvi_linear_probe": (10, -3)}
OFF_TIME = {"pnoa_unet": (0, 10), "dinov2_linear_probe": (-10, -3),
            "s2_unet": (9, -3), "naive_fusion_unet": (0, -16),
            "prithvi_linear_probe": (9, -3)}


def _style(ax, xlabel, ylabel=None):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.7, linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID); ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=8.5, length=3, width=0.8)
    ax.set_xlabel(xlabel, fontsize=9, color=INK_2, labelpad=6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=INK_2, labelpad=6)


def _point(ax, x, y, key, offset):
    fam = FAMILY[key]
    ax.plot(x, y, FAMILY_MARKER[fam], markersize=8.5,
            color=FAMILY_COLOR[fam], markeredgecolor=SURFACE,
            markeredgewidth=1.6, zorder=3, clip_on=False)
    ax.annotate(SHORT[key], (x, y), textcoords="offset points", xytext=offset,
                fontsize=8, color=INK, zorder=4,
                ha="right" if offset[0] < 0 else "left")


def figure_a(data: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 3.5), dpi=300)
    fig.patch.set_facecolor(SURFACE)

    ious = [TABLE_4_1[k]["test_iou"] for k in ORDER]
    lo, hi = min(ious), max(ious)
    pad = (hi - lo) * 0.30
    ax.set_ylim(lo - pad, hi + pad)

    for key in ORDER:
        p = data.get(key, {}).get("trainable_params")
        if p:
            _point(ax, p, TABLE_4_1[key]["test_iou"], key, OFF_PARAMS[key])

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=8))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(2.2e2, 7e7)
    _style(ax, "Trainable parameters (log scale)", "Test IoU")

    handles = [Line2D([], [], linestyle="none", marker=FAMILY_MARKER[f],
                      markersize=8.5, color=FAMILY_COLOR[f],
                      markeredgecolor=SURFACE, markeredgewidth=1.6,
                      label=FAMILY_LABEL[f]) for f in ("scratch", "frozen")]
    leg = ax.legend(handles=handles, loc="lower right", frameon=False,
                    fontsize=8.5, labelspacing=0.4)
    for t in leg.get_texts():
        t.set_color(INK_2)

    fig.subplots_adjust(left=0.125, right=0.98, top=0.965, bottom=0.155)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out.with_suffix('.pdf')}")


def figure_b(data: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.9, 3.6), dpi=300)
    fig.patch.set_facecolor(SURFACE)

    drawn = 0
    for key in ORDER:
        curve = data.get(key, {}).get("val_iou_curve") or []
        if not curve:
            print(f"  ! no val_iou curve for {key}", file=sys.stderr)
            continue
        xs = [e + 1 for e, _ in curve]          # W&B epochs are 0-indexed
        ys = [v for _, v in curve]
        ax.plot(xs, ys, linewidth=1.8, color=SERIES_COLOR[key],
                label=SHORT[key], zorder=3, solid_capstyle="round")
        # Mark the selected checkpoint: the argmax model selection kept.
        bi = max(range(len(ys)), key=ys.__getitem__)
        ax.plot(xs[bi], ys[bi], "o", markersize=6.5, color=SERIES_COLOR[key],
                markeredgecolor=SURFACE, markeredgewidth=1.6, zorder=4)
        drawn += 1

    if not drawn:
        print("No curves to draw -- has fetch_wandb_metrics.py run?",
              file=sys.stderr)
        plt.close(fig)
        return

    _style(ax, "Epoch", "Validation IoU")
    ax.set_xlim(0.5, None)

    # Clip the y-axis to the band the curves actually live in. One baseline
    # (naive fusion) collapses for a single epoch and recovers; left unclipped
    # it owns 80% of the plot height and squashes every curve into a ribbon at
    # the top. Clipping is only honest if the excursion is named, so anything
    # falling outside the band gets an arrow saying where it went.
    lows = [y for k in ORDER for _, y in (data.get(k, {}).get("val_iou_curve") or [])]
    if lows:
        floor = max(0.0, min(y for y in lows if y > 0.30) - 0.04)
        ax.set_ylim(floor, 0.96)
        for key in ORDER:
            for e, y in (data.get(key, {}).get("val_iou_curve") or []):
                if y < floor:
                    ax.annotate(f"{SHORT[key]} collapses to {y:.2f}\nat epoch {e + 1},"
                                f" recovers by {e + 2}",
                                xy=(e + 1, floor), xytext=(-14, 24),
                                textcoords="offset points", fontsize=7.5,
                                color=INK_2, ha="right", zorder=5,
                                arrowprops=dict(arrowstyle="-|>", color=INK_2,
                                                linewidth=0.9,
                                                shrinkA=0, shrinkB=2))
                    break

    # The dot on each curve needs saying out loud, or it is just an
    # unexplained mark: it is the epoch model selection kept, and its height
    # is that baseline's Val IoU column in Table 4.1.
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=6.5,
                          color=INK_2, markeredgecolor=SURFACE,
                          markeredgewidth=1.6))
    labels.append("selected checkpoint (best val IoU)")
    # Upper right: with early stopping the longest run is the flattest, so
    # that corner is the only reliably empty one.
    leg = ax.legend(handles, labels, frameon=False, fontsize=8.5,
                    loc="upper right", ncol=1, handlelength=1.8,
                    labelspacing=0.42)
    for t in leg.get_texts():
        t.set_color(INK_2)

    fig.subplots_adjust(left=0.095, right=0.985, top=0.97, bottom=0.145)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out.with_suffix('.pdf')}")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="make_training_figures.py")
    ap.add_argument("--metrics", type=Path,
                    default=Path("experiments/metrics/training_metrics.json"))
    ap.add_argument("--outdir", type=Path, default=Path("paper/thesis/figures"))
    args = ap.parse_args(argv)

    if not args.metrics.exists():
        print(f"Metrics file not found: {args.metrics}\n"
              f"Run scripts/fetch_wandb_metrics.py on the host with the W&B "
              f"key first.", file=sys.stderr)
        return 2
    doc = json.loads(args.metrics.read_text())
    data = doc.get("baselines", {})
    print(f"metrics from {doc.get('wandb_project')} "
          f"fetched {doc.get('fetched_utc')}\n")

    # Drift guard: W&B's test_iou must agree with what Table 4.1 prints.
    for key in ORDER:
        got = data.get(key, {}).get("test_iou")
        want = TABLE_4_1[key]["test_iou"]
        if got is not None and abs(got - want) > 5e-4:
            print(f"  ! {key}: W&B test_iou {got:.4f} != Table 4.1 {want:.4f}."
                  f" The figure would contradict the table -- check which run "
                  f"was fetched.", file=sys.stderr)

    args.outdir.mkdir(parents=True, exist_ok=True)
    figure_a(data, args.outdir / "fig_cost_accuracy")
    figure_b(data, args.outdir / "fig_val_curves")

    # Numbers for the Section 4.4 training-cost paragraph. Per-epoch, because
    # early stopping makes totals incomparable; caveated, because cuDNN is off.
    rows = [(k, v) for k, v in data.items() if v.get("runtime_s") and v.get("epochs")]
    if rows:
        print("\nTraining cost (for the Section 4.4 prose, NOT for a chart):")
        print(f"  {'baseline':<16}{'s/epoch':>9}{'epochs':>8}{'best@':>7}"
              f"{'total min':>11}{'GPU%':>7}")
        for k, v in sorted(rows, key=lambda kv: kv[1]["runtime_s"] / kv[1]["epochs"]):
            ys = [y for _, y in v["val_iou_curve"]]
            best = (max(range(len(ys)), key=ys.__getitem__) + 1) if ys else 0
            g = v.get("gpu_util_mean")
            print(f"  {SHORT[k]:<16}{v['runtime_s']/v['epochs']:>9.1f}"
                  f"{v['epochs']:>8}{best:>7}{v['runtime_s']/60:>11.1f}"
                  f"{(g if g is not None else float('nan')):>7.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
