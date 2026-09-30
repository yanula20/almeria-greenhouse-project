#!/usr/bin/env python3
"""
scripts/patch_overlap_stats.py
==============================

How much do the KEPT patches still overlap each other? Written for AAAI
reviewer weakness #5: the cutter slides a 64-px window with stride 32 (50%
overlap), and the reviewer asks what fraction of overlapping window pairs
BOTH survive quality filtering, since overlapping samples are not
statistically independent.

Everything is derived from patch ids alone. ``patches.py`` numbers every
CANDIDATE window row-major over a fixed 46 x 28 grid per quadrant
(make_patch_id(quadrant, idx), idx counts dropped windows too), so

    row = idx // 46,   col = idx % 46

recovers each kept patch's grid position exactly. Two windows overlap iff
their rows AND cols each differ by at most 1:
    * edge neighbours     (|dr| + |dc| == 1): share 50% of their area
    * diagonal neighbours (|dr| == |dc| == 1): share 25% of their area

Reported per quadrant and per split (read-only; nothing is changed):
  - kept patches, and how many have >= 1 kept overlapping neighbour
  - overlapping candidate pairs in the grid vs. pairs where BOTH are kept
  - a strictly NON-overlapping subset: kept patches on one phase of the
    stride-2 lattice (even/odd row x even/odd col), best of the 4 phases
    -- the size of a sample set with zero shared pixels
  - ground multiplicity: every patch covers 2 x 2 cells of 320 m; the mean
    number of kept patches covering a covered cell = how many times, on
    average, a ground pixel is counted by pixel-accumulated metrics (IoU)

Deliberately does NOT import ``almeria.data`` (that pulls torch).

Usage::

    uv run python scripts/patch_overlap_stats.py
"""

from collections import Counter, defaultdict

from almeria.config import settings
from almeria.splits import SPLIT_ORDER, walk_patches

N_COLS, N_ROWS = 46, 28      # candidate grid per quadrant (46 * 28 = 1,288)


def grid_pos(patch_id: str) -> tuple[int, int]:
    """'h25_1058_1__patch_0042' -> (row, col) on the candidate grid."""
    idx = int(patch_id.rsplit("_", 1)[-1])
    assert 0 <= idx < N_COLS * N_ROWS, f"index out of grid: {patch_id}"
    return idx // N_COLS, idx % N_COLS


def stats(positions: set[tuple[int, int]], n_quadrants: int) -> dict:
    """Overlap statistics for one group of kept positions (per quadrant keys)."""
    # --- overlapping pairs among KEPT patches (count each pair once) ---
    edge = diag = 0
    with_neighbour = 0
    for (q, r, c) in positions:
        has_nb = False
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr, dc) == (0, 0) or (q, r + dr, c + dc) not in positions:
                    continue
                has_nb = True
                if (dr, dc) > (0, 0):          # count each unordered pair once
                    if abs(dr) + abs(dc) == 1:
                        edge += 1
                    else:
                        diag += 1
        with_neighbour += has_nb

    # --- overlapping pairs in the full candidate grid, for the denominator ---
    edge_cand = n_quadrants * ((N_COLS - 1) * N_ROWS + N_COLS * (N_ROWS - 1))
    diag_cand = n_quadrants * 2 * (N_COLS - 1) * (N_ROWS - 1)

    # --- largest non-overlapping subset: best phase of the stride-2 lattice ---
    phase_counts = Counter((r % 2, c % 2) for (_, r, c) in positions)
    non_overlap = max(phase_counts.values()) if phase_counts else 0

    # --- ground multiplicity on the 320 m cell grid (each patch = 2x2 cells) ---
    cover = Counter()
    for (q, r, c) in positions:
        for dr in (0, 1):
            for dc in (0, 1):
                cover[(q, r + dr, c + dc)] += 1
    mult = sum(cover.values()) / len(cover) if cover else 0.0

    n = len(positions)
    return dict(n=n, with_nb=with_neighbour, edge=edge, edge_cand=edge_cand,
                diag=diag, diag_cand=diag_cand, non_overlap=non_overlap,
                unique_km2=len(cover) * 0.32 * 0.32, mult=mult)


def main() -> None:
    records = walk_patches(settings.samples_dir)
    print(f"Kept patches: {len(records)}")

    # Group kept grid positions by quadrant and by split
    by_quad = defaultdict(set)
    by_split = defaultdict(set)
    quads_in_split = defaultdict(set)
    for r in records:
        row, col = grid_pos(r.patch_id)
        key = (r.source_quadrant, row, col)
        by_quad[r.source_quadrant].add(key)
        by_split[r.split].add(key)
        by_split["all"].add(key)
        quads_in_split[r.split].add(r.source_quadrant)
        quads_in_split["all"].add(r.source_quadrant)

    header = (f"{'group':12s} {'kept':>5s} {'w/ nb %':>8s} {'edge pairs kept/cand':>21s} "
              f"{'diag pairs kept/cand':>21s} {'non-ovl':>8s} {'uniq km2':>9s} {'mult':>5s}")

    def line(name: str, s: dict) -> str:
        return (f"{name:12s} {s['n']:5d} {100 * s['with_nb'] / s['n']:8.1f} "
                f"{s['edge']:>7d}/{s['edge_cand']:<6d} ({100 * s['edge'] / s['edge_cand']:4.1f}%) "
                f"{s['diag']:>7d}/{s['diag_cand']:<6d} ({100 * s['diag'] / s['diag_cand']:4.1f}%) "
                f"{s['non_overlap']:8d} {s['unique_km2']:9.1f} {s['mult']:5.2f}")

    print("\n== per quadrant ==")
    print(header)
    for q in sorted(by_quad):
        print(line(q, stats(by_quad[q], 1)))

    print("\n== per split ==")
    print(header)
    for s in SPLIT_ORDER + ["all"]:
        print(line(s, stats(by_split[s], len(quads_in_split[s]))))

    print("\nColumns: 'w/ nb %' = kept patches with >=1 kept overlapping neighbour; "
          "'non-ovl' = largest zero-overlap subset (stride-2 lattice); "
          "'mult' = mean times a covered ground cell is counted.")


if __name__ == "__main__":
    main()
