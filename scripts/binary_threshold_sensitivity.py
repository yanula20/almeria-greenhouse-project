#!/usr/bin/env python3
"""
scripts/binary_threshold_sensitivity.py
=======================================

Sensitivity of the per-patch binary greenhouse label to its coverage
threshold. Written for AAAI reviewer weakness #4, which asks why the
threshold is 0.10 and how the positive / negative ratio would change at
other values (e.g. 0.05 or 0.20).

Context: ``patches.py`` sets ``greenhouse_binary = greenhouse_fraction >=
GREENHOUSE_BINARY_THRESHOLD`` (0.10). That flag is auxiliary metadata --
no baseline trains or is scored on it (all five use the pixel masks) -- so
the threshold cannot move any result in Table 3. It DOES feed two stated
numbers: the "74% of training patches are positive" sentence in Sec. 4.2
and the gh+ column of the thesis cutter-yield table. This script shows how
those numbers would move under other thresholds.

What it does (read-only; nothing on disk is changed):
  1. walk every sample's metadata.json with the SAME loader the split
     builder uses (almeria.splits.walk_patches), so patch set and split
     assignment are identical to the delivered dataset,
  2. sanity-check that the stored greenhouse_binary equals
     (greenhouse_fraction >= 0.10) for every patch,
  3. print the positive rate per split at a range of thresholds,
  4. print the distribution of the continuous coverage fraction per split
     (share of patches that are exactly 0, quartiles, share >= 0.90), which
     explains WHY the rate is or is not sensitive near 0.10.

Deliberately does NOT import ``almeria.data`` (that pulls torch).

Usage::

    uv run python scripts/binary_threshold_sensitivity.py
"""

import statistics

from almeria.config import settings
from almeria.patches import GREENHOUSE_BINARY_THRESHOLD
from almeria.splits import SPLIT_ORDER, walk_patches

# Thresholds to report; 0.10 is the one the dataset ships with.
THRESHOLDS = [0.01, 0.05, 0.10, 0.20, 0.30, 0.50]


def main() -> None:
    # ---- 1. Load every patch record (same loader as the split builder) -----
    records = walk_patches(settings.samples_dir)
    print(f"Patches: {len(records)}  (shipped threshold = {GREENHOUSE_BINARY_THRESHOLD})")

    # Group the continuous coverage fraction by split, plus an "all" group
    fracs = {s: [r.greenhouse_fraction for r in records if r.split == s] for s in SPLIT_ORDER}
    fracs["all"] = [r.greenhouse_fraction for r in records]
    for s in SPLIT_ORDER + ["all"]:
        print(f"  {s:5s}: {len(fracs[s])} patches")

    # ---- 2. Sanity check: stored binary label == fraction >= threshold ------
    mismatches = [r.patch_id for r in records
                  if r.greenhouse_binary != int(r.greenhouse_fraction >= GREENHOUSE_BINARY_THRESHOLD)]
    print(f"\nStored-label check: {len(mismatches)} mismatches"
          + (f" (first: {mismatches[:5]})" if mismatches else " -- stored labels use '>= 0.10'"))

    # ---- 3. Positive rate (%) per split at each threshold -------------------
    print("\n== positive rate (%) = share of patches with coverage >= threshold ==")
    header = "threshold  " + "  ".join(f"{s:>6s}" for s in SPLIT_ORDER + ["all"])
    print(header)
    for t in THRESHOLDS:
        row = [100 * sum(f >= t for f in fracs[s]) / len(fracs[s]) for s in SPLIT_ORDER + ["all"]]
        mark = "  <- shipped" if abs(t - GREENHOUSE_BINARY_THRESHOLD) < 1e-9 else ""
        print(f"{t:9.2f}  " + "  ".join(f"{v:6.1f}" for v in row) + mark)

    # ---- 4. Distribution of the continuous coverage fraction ----------------
    print("\n== coverage-fraction distribution per split ==")
    print("split   n      =0 (%)   q25    median  q75    mean   >=0.90 (%)")
    for s in SPLIT_ORDER + ["all"]:
        f = sorted(fracs[s])
        q25, q50, q75 = statistics.quantiles(f, n=4)
        zero = 100 * sum(v == 0.0 for v in f) / len(f)
        high = 100 * sum(v >= 0.90 for v in f) / len(f)
        print(f"{s:5s}  {len(f):5d}  {zero:7.1f}   {q25:.3f}  {q50:.3f}  {q75:.3f}  "
              f"{statistics.mean(f):.3f}  {high:7.1f}")


if __name__ == "__main__":
    main()
