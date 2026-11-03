#!/usr/bin/env python3
"""
scripts/make_forward_figures.py
===============================

Render the five forward-pass diagrams used in Chapter 4 of the thesis
(Figures 4.2--4.6) into ``paper/thesis/figures/fig_forward_*.png``.

Why this script exists
----------------------
The previous PNGs were hand-made and had no source in the repository, so
they silently went stale. By the time anyone looked closely they carried
three errors:

  * the Prithvi panel drew ``select B2-B7 / drop B8/B8A/B11/B12``, which is
    the band selection from BEFORE the 2026-09 fix in
    ``src/almeria/models/prithvi_linear_probe.py``. The correct six HLS
    bands are B2, B3, B4, B8A, B11, B12 (indices 0,1,2,7,8,9);
  * every panel labelled its score ``mIoU``. The benchmark reports
    ``BinaryJaccardIndex(threshold=0.5)``, i.e. foreground-only IoU on the
    greenhouse class -- not a mean over classes;
  * the Prithvi panel quoted 0.808, a score from a run that predates the
    band fix. Table 4.1 reports 0.8191.

Fixed 2026-10-31 (checked by building the models with smp 0.5.0): the
s2_unet bottleneck is (B, 128, 8, 8), not 256; s2_unet starts from ImageNet
weights, not from scratch; and the U-Net heads are smp's default 3x3
convolution (145 params; 289 for s2_unet), not 1x1. The probes' heads are 1x1.

Everything a panel says now lives in the SPECS table below, next to the
model file it describes, so the figures can be re-derived and diffed.

Parameter counts
----------------
Measured, not transcribed. The three U-Nets and both probes were instantiated
and counted (scripts/fetch_wandb_metrics.py does the same on the training
host). Two of them need a word:

  * ``s2_unet`` instantiates 11,743,393 parameters but trains 1,249,953. At
    ``encoder_depth=3`` smp still builds the whole ResNet-18 -- it deletes only
    ``fc`` and ``avgpool`` (see segmentation_models_pytorch/encoders/resnet.py)
    -- so ``layer3`` (2,099,712) and ``layer4`` (8,393,728) exist, carry
    ``requires_grad=True``, are never reached by the forward pass, and so never
    receive a gradient. That is 89.4% dead weight, and it is in the released
    checkpoint, which is why the subtitle states both numbers.
  * ``prithvi_linear_probe``: the name says 100M; the ViT-B encoder TerraTorch
    actually builds is 86,237,953. The subtitle reports what is loaded.

Layout
------
Geometry is authored in pixels at dpi=100, matching the originals
(three-column panels come out 1459x953, as before). ``rows`` controls how
the pipeline wraps; a row break draws the dashed carry-over connector.
The Prithvi pipeline is nine stages and wraps 3/3/3 rather than 5/4, so it
is no longer far wider than its siblings and no longer renders flattened
at ``\\linewidth``. Its .tex include uses ``width=0.75\\linewidth``.

Usage::

    uv run python scripts/make_forward_figures.py
    uv run python scripts/make_forward_figures.py --only prithvi_linear_probe
    uv run python scripts/make_forward_figures.py --outdir /tmp/preview
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ---------------------------------------------------------------------------
# Palette. Sampled from the original figures so the regenerated panels drop
# in beside any that are not regenerated.
# ---------------------------------------------------------------------------

KINDS = {
    # kind        edge       fill       legend label
    "input":    ("#2e7d46", "#e8f3ec", "input tensor"),
    "trainable":("#2f5faf", "#e7eef9", "trainable"),
    "frozen":   ("#6b6b6b", "#ececec", "frozen (no grad)"),
    "op":       ("#7a3fa0", "#f3ecf7", "param-free op"),
    "head":     ("#c4651b", "#fcefe3", "prediction head"),
    "loss":     ("#b23a3a", "#fbe9e9", "mask / loss"),
}
LEGEND_ORDER = ["input", "trainable", "frozen", "op", "head", "loss"]
LEGEND_LABELS = {
    "input": "input tensor", "trainable": "trainable",
    "frozen": "frozen (no grad)", "op": "param-free op",
    "head": "prediction head", "loss": "mask / loss",
}

GREY_TEXT = "#7f7f7f"
NOTE_TEXT = "#666666"
ARROW = "#808080"

# --- Geometry, in pixels at dpi=100 (see module docstring) -----------------
BOX_W, BOX_H = 355, 175
HGAP, VPITCH = 128, 400
LEFT, RIGHT = 70, 69
TITLE_Y, SUBTITLE_Y = 76, 146
ROW0_TOP = 193
LEGEND_DROP = 129          # last row bottom -> legend centre
BOTTOM_PAD = 56
DPI = 100

FS_TITLE, FS_SUB = 22.5, 16.2
FS_BOX, FS_SHAPE, FS_NOTE, FS_LEGEND = 15.9, 15.0, 11.5, 13.0

LEGEND_X0, LEGEND_PITCH = 13, 232   # offset from LEFT, then fixed pitch
SWATCH_W, SWATCH_H = 40, 34


# ---------------------------------------------------------------------------
# The five pipelines. Each stage is (kind, label, shape, note).
# Shapes are the tensor shapes in the model's own forward(); see the file
# named in `source` for the authority on each one.
# ---------------------------------------------------------------------------

SPECS = {
    "s2_unet": dict(
        out="fig_forward_s2_unet.png",
        source="src/almeria/models/s2_unet.py",
        title="Baseline 1 — s2_unet  (Sentinel-2-only U-Net)",
        subtitle="ImageNet-init encoder · 1.25M trained of 11.7M built · test IoU 0.854",
        rows=[3, 3],
        stages=[
            ("input",     "Sentinel-2 patch", "(B, 10, 64, 64)",  "10 spectral bands"),
            ("trainable", "ResNet-18 enc (d3)", "(B, 128, 8, 8)", "space ↓  channels ↑"),
            ("trainable", "U-Net decoder",    "(B, 32, 64, 64)",  "skips restore detail"),
            ("head",      "3×3 head",    "(B, 1, 64, 64)",   "289 params · logits @ S2 res"),
            ("op",        "bilinear ↑",  "(B, 1, 512, 512)", "no new detail"),
            ("loss",      "BCE vs mask",      "(B, 1, 512, 512)", "scored @ 512"),
        ],
    ),
    "pnoa_unet": dict(
        out="fig_forward_pnoa_unet.png",
        source="src/almeria/models/pnoa_unet.py",
        title="Baseline 2 — pnoa_unet  (PNOA-aerial-only U-Net)",
        subtitle="ImageNet-init encoder · 14.3M trainable params · test IoU 0.874 (ceiling)",
        rows=[3, 2],
        stages=[
            ("input",     "Aerial RGB patch",  "(B, 3, 512, 512)",  "3 channels"),
            ("trainable", "ResNet-18 enc (d5)", "(B, 512, 16, 16)", "32× downsample"),
            ("trainable", "U-Net decoder",     "(B, 16, 512, 512)", "skips restore detail"),
            ("head",      "3×3 head",     "(B, 1, 512, 512)",  "145 params · logits @ PNOA res"),
            ("loss",      "BCE vs mask",       "(B, 1, 512, 512)",  "already aligned — no ↑"),
        ],
    ),
    "naive_fusion_unet": dict(
        out="fig_forward_naive_fusion.png",
        source="src/almeria/models/naive_fusion_unet.py",
        title="Baseline 3 — naive_fusion_unet  (bilinear-upsample-and-concat)",
        subtitle="Trained from scratch (no ImageNet) · 14.4M params · "
                 "test IoU 0.835 (below either modality)",
        rows=[4, 3],
        stages=[
            ("input",     "S2 patch",          "(B, 10, 64, 64)",   "low-res"),
            ("op",        "bilinear ↑ S2", "(B, 10, 512, 512)", "blurry, no new detail"),
            ("input",     "concat + Aerial",   "(B, 13, 512, 512)", "10 S2 + 3 RGB"),
            ("trainable", "ResNet-18 enc (d5)", "(B, 512, 16, 16)", "one shared encoder"),
            ("trainable", "U-Net decoder",     "(B, 16, 512, 512)", "skips restore detail"),
            ("head",      "3×3 head",     "(B, 1, 512, 512)",  "145 params · logits @ 512"),
            ("loss",      "BCE vs mask",       "(B, 1, 512, 512)",  "scored @ 512"),
        ],
    ),
    "dinov2_linear_probe": dict(
        out="fig_forward_dinov2_probe.png",
        source="src/almeria/models/dinov2_linear_probe.py",
        title="Baseline 4 — dinov2_linear_probe  (frozen DINOv2 + 1×1 head, aerial)",
        subtitle="Frozen ViT-B/14 (86.6M frozen) · only 769 trainable params · test IoU 0.870",
        rows=[4, 3],
        stages=[
            ("input",  "Aerial RGB",         "(B, 3, 518, 518)",  "518 = 14 × 37"),
            ("frozen", "Frozen DINOv2",      "(B, 1370, 768)",    "1 CLS + 37×37 tokens"),
            ("op",     "drop CLS",           "(B, 1369, 768)",    "keep patch tokens"),
            ("op",     "reshape → grid", "(B, 768, 37, 37)",  "tokens → feature image"),
            ("head",   "1×1 head",      "(B, 1, 37, 37)",    "769 params (768+1)"),
            ("op",     "bilinear ↑",    "(B, 1, 518, 518)",  "37 → 518 (mask res)"),
            ("loss",   "BCE vs mask",        "(B, 1, 518, 518)",  "aerial_size = 518"),
        ],
    ),
    "prithvi_linear_probe": dict(
        out="fig_forward_prithvi_probe.png",
        source="src/almeria/models/prithvi_linear_probe.py",
        title="Baseline 5 — prithvi_linear_probe  (frozen Prithvi + 1×1 head, satellite)",
        subtitle="Frozen Prithvi-EO-1.0-100M (86.2M loaded, frozen) · only 769 trainable "
                 "params · test IoU 0.819",
        rows=[3, 3, 3],
        stages=[
            ("input",  "S2 patch",           "(B, 10, 64, 64)",     "all 10 bands"),
            # The correction: Prithvi's HLS bands are Blue, Green, Red,
            # Narrow NIR, SWIR 1, SWIR 2 -> B2, B3, B4, B8A, B11, B12.
            ("op",     "select 6 HLS bands", "(B, 6, 64, 64)",      "B2 B3 B4 B8A B11 B12"),
            ("op",     "resize",             "(B, 6, 224, 224)",    "Prithvi native size"),
            ("op",     "add time dim",       "(B, 6, 1, 224, 224)", "(B,C,T,H,W)"),
            ("frozen", "Frozen Prithvi",     "(B, 196, 768)",       "14×14 tokens"),
            ("op",     "reshape → grid", "(B, 768, 14, 14)",   "tokens → feature image"),
            ("head",   "1×1 head",      "(B, 1, 14, 14)",      "769 params (768+1)"),
            ("op",     "bilinear ↑",    "(B, 1, 512, 512)",    "14 → 512"),
            ("loss",   "BCE vs mask",        "(B, 1, 512, 512)",    "scored @ 512"),
        ],
    ),
}


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _draw_box(ax, x, y, kind, label, shape, note):
    """Draw one stage box with its top-left corner at (x, y) in pixel units."""
    edge, fill, _ = KINDS[kind]
    ax.add_patch(FancyBboxPatch(
        (x + 9, y + 9), BOX_W - 18, BOX_H - 18,
        boxstyle="round,pad=9,rounding_size=16",
        linewidth=2.0, edgecolor=edge, facecolor=fill, zorder=2,
    ))
    cx = x + BOX_W / 2
    ax.text(cx, y + 52, label, ha="center", va="center", zorder=3,
            fontsize=FS_BOX, fontweight="bold", color="#1a1a1a")
    ax.text(cx, y + 105, shape, ha="center", va="center", zorder=3,
            fontsize=FS_SHAPE, family="monospace", color=edge)
    if note:
        ax.text(cx, y + 150, note, ha="center", va="center", zorder=3,
                fontsize=FS_NOTE, style="italic", color=NOTE_TEXT)


def _arrow(ax, x0, y0, x1, y1, dashed=False):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=17,
        linewidth=2.0, color=ARROW, zorder=1,
        linestyle=(0, (7, 5)) if dashed else "solid",
        shrinkA=0, shrinkB=0,
    ))


def render(spec: dict, path: Path) -> None:
    rows, stages = spec["rows"], spec["stages"]
    if sum(rows) != len(stages):
        raise ValueError(
            f"{path.name}: rows sum to {sum(rows)} but there are "
            f"{len(stages)} stages"
        )

    n_max = max(rows)
    width = LEFT + n_max * BOX_W + (n_max - 1) * HGAP + RIGHT
    height = ROW0_TOP + (len(rows) - 1) * VPITCH + BOX_H + LEGEND_DROP + BOTTOM_PAD

    fig = plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)          # y grows downward, like the pixel grid
    ax.axis("off")
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    ax.text(LEFT + 2, TITLE_Y, spec["title"], ha="left", va="center",
            fontsize=FS_TITLE, fontweight="bold", color="#111111")
    ax.text(LEFT + 2, SUBTITLE_Y, spec["subtitle"], ha="left", va="center",
            fontsize=FS_SUB, color=GREY_TEXT)

    # Place the boxes row by row, keeping the pixel coordinates of each so
    # the connectors can be drawn afterwards.
    placed, i = [], 0
    for r, n in enumerate(rows):
        y = ROW0_TOP + r * VPITCH
        for c in range(n):
            x = LEFT + c * (BOX_W + HGAP)
            _draw_box(ax, x, y, *stages[i])
            placed.append((x, y, r, c))
            i += 1

    for k in range(len(placed) - 1):
        x0, y0, r0, _ = placed[k]
        x1, y1, r1, _ = placed[k + 1]
        if r0 == r1:
            _arrow(ax, x0 + BOX_W + 4, y0 + BOX_H / 2,
                   x1 - 4, y1 + BOX_H / 2)
        else:
            # Carry-over to the next row: dashed, from the last box's
            # bottom-right corner down to the top edge of the next row's
            # first box.
            _arrow(ax, x0 + BOX_W, y0 + BOX_H + 4,
                   x1 + BOX_W * 0.53, y1 - 4, dashed=True)

    # Legend
    ly = height - BOTTOM_PAD          # legend centre line
    for j, kind in enumerate(LEGEND_ORDER):
        edge, fill, _ = KINDS[kind]
        lx = LEFT + LEGEND_X0 + j * LEGEND_PITCH
        ax.add_patch(FancyBboxPatch(
            (lx + 4, ly - SWATCH_H / 2 + 4), SWATCH_W - 8, SWATCH_H - 8,
            boxstyle="round,pad=4,rounding_size=6",
            linewidth=1.8, edgecolor=edge, facecolor=fill, zorder=2,
        ))
        ax.text(lx + SWATCH_W + 8, ly, LEGEND_LABELS[kind],
                ha="left", va="center", fontsize=FS_LEGEND, color="#333333")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"wrote {path}  ({width}x{height} px)  <- {spec['source']}")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="make_forward_figures.py")
    ap.add_argument("--only", default=None, choices=sorted(SPECS),
                    help="Render just this baseline.")
    ap.add_argument("--outdir", type=Path,
                    default=Path("paper/thesis/figures"),
                    help="Directory to write the PNGs into.")
    args = ap.parse_args(argv)

    names = [args.only] if args.only else list(SPECS)
    for name in names:
        spec = SPECS[name]
        render(spec, args.outdir / spec["out"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
