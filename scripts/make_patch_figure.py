#!/usr/bin/env python3
"""
scripts/make_patch_figure.py
============================

Render ONE patch as the three co-registered layers it is stored in, for
Section 3.9 of the thesis ("The Scale of a Single Patch").

This exists because the figure it replaces was cropped from a quadrant-level
QC overview and captioned as a 640 m patch. It was not: it showed ~15 km of
coastline. To make that failure impossible to repeat, this script

  * reads a real sample directory from ``<processed>/samples/<patch_id>/``,
  * recomputes the ground extent from the patch's own ``bbox_epsg25830``,
  * REFUSES to render if that extent is not the expected patch size, and
  * draws a scale bar, so the figure states its own scale on its face.

Panels, left to right:
  1. PNOA aerial RGB          2560x2560 @ 0.25 m/px
  2. Sentinel-2 false colour    64x64   @ 10 m/px   (NIR/Red/Green = B8/B4/B3)
     Rendered with nearest-neighbour upsampling so the 64x64 grid stays
     visible -- the resolution gap is the point of the figure, and smoothing
     it would misrepresent the data.
  3. Greenhouse label mask    2560x2560, binary

Deliberately does NOT import ``almeria.data`` (that pulls torch, and the uv
venv's torch build does not match the driver). Only rasterio + matplotlib.

Usage::

    # auto-pick a representative patch from a quadrant (deterministic)
    uv run python scripts/make_patch_figure.py --quadrant h25_1058_2

    # or name one explicitly
    uv run python scripts/make_patch_figure.py --patch-id h25_1058_2_000123

    # control which patch auto-pick lands on
    uv run python scripts/make_patch_figure.py --quadrant h25_1058_2 \\
        --target-fraction 0.55 --out outputs/fig_patch_three_layers

Writes ``<out>.pdf`` and ``<out>.png``. Copy the PDF into
``paper/thesis/figures/`` on the machine that holds the LaTeX sources.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe

from almeria.config import settings

# Band positions inside the 10-band export [B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12],
# 1-indexed as rasterio wants them.
B_GREEN, B_RED, B_NIR = 2, 3, 7
S2_NODATA = 65535

EXPECTED_PATCH_M = 640.0     # ground width of one patch
EXTENT_TOL_M = 1.0           # allow sub-metre float noise only

AERIAL_DISPLAY_PX = 1100     # downsample the 2560 aerial for a lean PDF
SCALEBAR_M = 200             # length of the drawn scale bar


# ---------------------------------------------------------------------------
# Patch selection
# ---------------------------------------------------------------------------

def pick_patch(samples_dir: Path, quadrant: Optional[str],
               target_fraction: float) -> Path:
    """Return the sample dir whose greenhouse fraction is closest to target.

    Deterministic: ties break on patch_id, so the same arguments always give
    the same figure.
    """
    candidates = []
    for meta_path in sorted(samples_dir.glob("*/metadata.json")):
        try:
            m = json.loads(meta_path.read_text())
        except Exception:
            continue
        if quadrant and m.get("source_quadrant") != quadrant:
            continue
        candidates.append((abs(m.get("greenhouse_fraction", 0.0) - target_fraction),
                           meta_path.parent.name, meta_path.parent))
    if not candidates:
        raise SystemExit(
            f"No samples found under {samples_dir}"
            + (f" for quadrant {quadrant!r}" if quadrant else "")
        )
    candidates.sort()
    return candidates[0][2]


# ---------------------------------------------------------------------------
# Layer loading
# ---------------------------------------------------------------------------

def load_aerial(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read([1, 2, 3])                     # (3, H, W) uint8
    img = np.transpose(arr, (1, 2, 0))
    step = max(1, img.shape[0] // AERIAL_DISPLAY_PX)
    return img[::step, ::step]


def load_s2_falsecolour(path: Path) -> np.ndarray:
    """NIR/Red/Green composite, per-band 2-98 percentile stretch."""
    with rasterio.open(path) as src:
        arr = src.read([B_NIR, B_RED, B_GREEN]).astype(np.float32)
    arr[arr == S2_NODATA] = np.nan
    out = np.empty_like(arr)
    for i in range(3):
        band = arr[i]
        finite = band[np.isfinite(band)]
        if finite.size == 0:
            out[i] = 0.0
            continue
        lo, hi = np.percentile(finite, [2, 98])
        out[i] = np.clip((band - lo) / max(hi - lo, 1e-6), 0, 1)
    return np.nan_to_num(np.transpose(out, (1, 2, 0)), nan=0.0)


def load_mask(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        m = src.read(1)
    step = max(1, m.shape[0] // AERIAL_DISPLAY_PX)
    return (m[::step, ::step] > 0).astype(np.float32)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def add_scalebar(ax, extent_m: float, colour: str = "white") -> None:
    """Draw a SCALEBAR_M bar in axes coordinates, sized from the real extent."""
    frac = SCALEBAR_M / extent_m
    x0, y0, h = 0.05, 0.055, 0.016
    ax.add_patch(Rectangle((x0, y0), frac, h, transform=ax.transAxes,
                           facecolor=colour, edgecolor="black", lw=0.6, zorder=5))
    # Stroke the label: greenhouse roofs are near-white, so plain white
    # text disappears on exactly the imagery this figure is about.
    ax.text(x0 + frac / 2, y0 + h + 0.020, f"{SCALEBAR_M:g} m",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8, color=colour, zorder=6,
            path_effects=[pe.withStroke(linewidth=2.0, foreground="black")])


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="make_patch_figure.py")
    ap.add_argument("--patch-id", default=None,
                    help="Render this exact patch (skips auto-selection).")
    ap.add_argument("--quadrant", default="h25_1058_2",
                    help="Restrict auto-selection to this quadrant.")
    ap.add_argument("--target-fraction", type=float, default=0.50,
                    help="Auto-select the patch whose greenhouse fraction is "
                         "closest to this (default 0.50).")
    ap.add_argument("--out", type=Path, default=Path("outputs/fig_patch_three_layers"),
                    help="Output path stem; .pdf and .png are written.")
    args = ap.parse_args(argv)

    samples_dir = settings.samples_dir
    if not samples_dir.exists():
        print(f"Samples dir not found: {samples_dir}\n"
              f"Check ALMERIA_DATA_ROOT — the processed dataset must be present.",
              file=sys.stderr)
        return 2

    patch_dir = (samples_dir / args.patch_id) if args.patch_id else pick_patch(
        samples_dir, args.quadrant, args.target_fraction)
    if not patch_dir.exists():
        print(f"No such patch: {patch_dir}", file=sys.stderr)
        return 2

    meta = json.loads((patch_dir / "metadata.json").read_text())

    # --- the guard: recompute ground extent from the patch's own bbox -------
    xmin, ymin, xmax, ymax = meta["bbox_epsg25830"]
    width_m, height_m = xmax - xmin, ymax - ymin
    print(f"patch            : {patch_dir.name}")
    print(f"quadrant         : {meta.get('source_quadrant')}")
    print(f"greenhouse frac  : {meta.get('greenhouse_fraction'):.4f} "
          f"(binary label {meta.get('greenhouse_binary')})")
    print(f"bbox EPSG:25830  : {xmin:.1f}, {ymin:.1f}, {xmax:.1f}, {ymax:.1f}")
    print(f"ground extent    : {width_m:.1f} m x {height_m:.1f} m")

    if (abs(width_m - EXPECTED_PATCH_M) > EXTENT_TOL_M
            or abs(height_m - EXPECTED_PATCH_M) > EXTENT_TOL_M):
        print(f"\nREFUSING to render: extent is not "
              f"{EXPECTED_PATCH_M:g} m x {EXPECTED_PATCH_M:g} m. "
              f"A figure captioned as one patch must actually be one patch.",
              file=sys.stderr)
        return 1

    aerial = load_aerial(patch_dir / "aerial_native_2560x2560.tif")
    s2     = load_s2_falsecolour(patch_dir / "sentinel_64x64_multiband.tif")
    mask   = load_mask(patch_dir / "greenhouse_mask.tif")

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.5), dpi=300)
    panels = [
        (aerial, None,        "PNOA aerial RGB",      r"$2560\times2560$ @ 0.25 m/px"),
        (s2,     None,        "Sentinel-2 false colour", r"$64\times64$ @ 10 m/px"),
        (mask,   "gray",      "Greenhouse label mask", r"$2560\times2560$, binary"),
    ]
    for ax, (img, cmap, title, sub) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, interpolation="nearest", vmin=0,
                  vmax=1 if cmap else None)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.8); s.set_color("#444444")
        ax.set_title(title, fontsize=9.5, pad=6)
        ax.text(0.5, -0.055, sub, transform=ax.transAxes, ha="center",
                va="top", fontsize=8, color="#444444")

    # Scale bar on the aerial panel only; the three share a footprint.
    add_scalebar(axes[0], width_m, colour="white")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.09, wspace=0.05)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = args.out.with_suffix(f".{ext}")
        fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
        print(f"wrote {p}")

    print("\nCaption facts to quote:")
    print(f"  patch {patch_dir.name}, quadrant {meta.get('source_quadrant')}, "
          f"{width_m:.0f} m x {height_m:.0f} m, "
          f"greenhouse coverage {100*meta.get('greenhouse_fraction', 0):.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
