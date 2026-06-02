"""
src/almeria/splits.py
=====================

Geographic split assignment for the Almería patch dataset (Milestone 1,
Phase 4).

Walks the per-patch sample directories produced by ``almeria.patches``,
reads each ``metadata.json`` to recover the patch's source H25 quadrant,
looks up the train / val / test split via
``almeria.splits_config.SPLIT_MAP``, and writes a canonical
``splits/split.json`` of the form::

    {
        "h25_1057_2__patch_0000": "test",
        "h25_1057_2__patch_0001": "test",
        ...
        "h25_1058_1__patch_0000": "train",
        ...
    }

This module deliberately contains no decisions. Every split decision lives
in :mod:`almeria.splits_config`; the job of ``splits.py`` is purely to
materialise that mapping at the per-patch level and emit a QC summary.

CLI
---
::

    # Default: walk $ALMERIA_PROCESSED_DIR/samples/ and write
    # $ALMERIA_PROCESSED_DIR/splits/split.json
    uv run python -m almeria.splits

    # With a richer JSON report listing the per-split patch ids
    uv run python -m almeria.splits \\
        --report $ALMERIA_PROJECT_ROOT/outputs/splits_report.json

    # Override paths (rarely needed)
    uv run python -m almeria.splits \\
        --samples-dir /tmp/samples --output /tmp/split.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from almeria.config import settings
from almeria.splits_config import SPLIT_MAP, SPLITS


# ---------------------------------------------------------------------------
# Constants — directory and file names under $ALMERIA_PROCESSED_DIR/
# ---------------------------------------------------------------------------

SAMPLES_SUBDIR: str = "samples"
SPLITS_SUBDIR: str = "splits"
SPLIT_FILE: str = "split.json"

SPLIT_ORDER: list[str] = ["train", "val", "test"]


# ---------------------------------------------------------------------------
# Per-patch record assembled by walking the samples directory
# ---------------------------------------------------------------------------

@dataclass
class PatchRecord:
    patch_id: str
    source_quadrant: str
    split: str
    greenhouse_binary: int
    greenhouse_fraction: float


# ---------------------------------------------------------------------------
# Sample-directory walker
# ---------------------------------------------------------------------------

def _read_metadata(meta_path: Path) -> dict:
    """Load a patch's metadata.json with a friendly error message."""
    try:
        return json.loads(meta_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {meta_path}: {exc}") from exc


def walk_patches(samples_dir: Path) -> list[PatchRecord]:
    """Walk every sample directory under ``samples_dir`` and assemble one
    :class:`PatchRecord` per patch.

    Directories without a ``metadata.json`` are skipped with a stderr
    notice (orphans from interrupted runs or non-patch siblings).

    Raises
    ------
    ValueError
        If any patch's ``source_quadrant`` is not in
        :data:`almeria.splits_config.SPLIT_MAP` — that would indicate a
        patch from a quadrant we haven't planned a split for.
    """
    if not samples_dir.exists():
        raise FileNotFoundError(f"Samples directory not found: {samples_dir}")

    records: list[PatchRecord] = []
    skipped: list[str] = []

    for patch_dir in sorted(samples_dir.iterdir()):
        if not patch_dir.is_dir():
            continue
        meta_path = patch_dir / "metadata.json"
        if not meta_path.exists():
            skipped.append(patch_dir.name)
            continue

        meta = _read_metadata(meta_path)
        source_quadrant = meta.get("source_quadrant")
        if source_quadrant is None:
            raise ValueError(
                f"{meta_path} missing 'source_quadrant' field"
            )
        split = SPLIT_MAP.get(source_quadrant)
        if split is None:
            raise ValueError(
                f"Patch {meta.get('patch_id', patch_dir.name)!r} has "
                f"source_quadrant={source_quadrant!r} which is not in "
                "splits_config.SPLIT_MAP — split is undefined."
            )

        records.append(
            PatchRecord(
                patch_id=meta["patch_id"],
                source_quadrant=source_quadrant,
                split=split,
                greenhouse_binary=int(meta.get("greenhouse_binary", 0)),
                greenhouse_fraction=float(meta.get("greenhouse_fraction", 0.0)),
            )
        )

    if skipped:
        print(
            f"NOTE: skipped {len(skipped)} sample directory/directories "
            f"without metadata.json (likely orphans).",
            file=sys.stderr,
        )

    return records


# ---------------------------------------------------------------------------
# QC summary
# ---------------------------------------------------------------------------

def _summarise(records: list[PatchRecord]) -> None:
    """Print per-split and per-quadrant breakdown to stdout."""
    by_split: dict[str, dict] = defaultdict(
        lambda: {"count": 0, "gh_pos": 0, "fractions": []}
    )
    by_quadrant: dict[str, dict] = defaultdict(
        lambda: {"count": 0, "gh_pos": 0, "split": ""}
    )

    for r in records:
        s = by_split[r.split]
        s["count"] += 1
        s["gh_pos"] += r.greenhouse_binary
        s["fractions"].append(r.greenhouse_fraction)

        q = by_quadrant[r.source_quadrant]
        q["count"] += 1
        q["gh_pos"] += r.greenhouse_binary
        q["split"] = r.split

    # Per-split table
    print()
    print("=" * 78)
    print(
        f"{'split':10s} {'patches':>10s} {'gh+':>8s} {'gh+%':>7s} "
        f"{'gh_mean':>10s} {'gh_median':>10s}"
    )
    print("=" * 78)
    total, total_pos = 0, 0
    for split in SPLIT_ORDER:
        d = by_split[split]
        n = d["count"]
        gh = d["gh_pos"]
        pct = (100 * gh / n) if n else 0.0
        mean_f = (sum(d["fractions"]) / n) if n else 0.0
        med_f = statistics.median(d["fractions"]) if n else 0.0
        print(
            f"{split:10s} {n:>10,d} {gh:>8,d} {pct:>6.1f}% "
            f"{mean_f:>10.4f} {med_f:>10.4f}"
        )
        total += n
        total_pos += gh
    pct_total = (100 * total_pos / total) if total else 0.0
    print("-" * 78)
    print(
        f"{'TOTAL':10s} {total:>10,d} {total_pos:>8,d} {pct_total:>6.1f}%"
    )

    # Per-quadrant verification (every patch landed in the right split)
    print()
    print("Per-quadrant assignment (matches splits_config.SPLIT_MAP):")
    print("-" * 78)
    for quadrant in sorted(by_quadrant):
        d = by_quadrant[quadrant]
        expected = SPLIT_MAP[quadrant]
        actual = d["split"]
        verdict = "OK" if actual == expected else "MISMATCH"
        print(
            f"  {quadrant:14s} {d['count']:>6,d} patches  ->  "
            f"{actual:5s}  [{verdict} expected={expected}]"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m almeria.splits",
        description=(
            "Walk the samples directory, look up each patch's split via "
            "almeria.splits_config.SPLIT_MAP, and write a canonical "
            "splits/split.json."
        ),
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=None,
        help=(
            "Override the samples directory. "
            "Default: $ALMERIA_PROCESSED_DIR/samples/."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Path for the canonical split.json. "
            "Default: $ALMERIA_PROCESSED_DIR/splits/split.json."
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help=(
            "If set, also write a richer JSON QC report containing "
            "per-split patch lists and aggregate counts."
        ),
    )
    args = parser.parse_args(argv)

    samples_dir = args.samples_dir or (settings.processed_dir / SAMPLES_SUBDIR)
    output = args.output or (
        settings.processed_dir / SPLITS_SUBDIR / SPLIT_FILE
    )

    print(f"Reading patches from: {samples_dir}")
    records = walk_patches(samples_dir)
    print(f"Found {len(records):,} patches.")

    # Canonical split.json — flat dict keyed by patch_id, sorted for
    # reproducibility under version control.
    assignment = {r.patch_id: r.split for r in records}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(assignment, indent=2, sort_keys=True))
    print(f"Wrote split assignment: {output}")

    _summarise(records)

    if args.report is not None:
        # Per-split aggregate stats
        by_split_lists: dict[str, list[str]] = {s: [] for s in SPLIT_ORDER}
        gh_pos_by_split: dict[str, int] = {s: 0 for s in SPLIT_ORDER}
        gh_fractions_by_split: dict[str, list[float]] = {
            s: [] for s in SPLIT_ORDER
        }
        for r in records:
            by_split_lists[r.split].append(r.patch_id)
            gh_pos_by_split[r.split] += r.greenhouse_binary
            gh_fractions_by_split[r.split].append(r.greenhouse_fraction)
        for s in SPLIT_ORDER:
            by_split_lists[s].sort()

        per_split_stats = {}
        for s in SPLIT_ORDER:
            n = len(by_split_lists[s])
            fracs = gh_fractions_by_split[s]
            per_split_stats[s] = {
                "n_patches":            n,
                "n_greenhouse_positive": gh_pos_by_split[s],
                "positive_rate":        (gh_pos_by_split[s] / n) if n else 0,
                "greenhouse_fraction_mean":   (sum(fracs) / n) if n else 0,
                "greenhouse_fraction_median": statistics.median(fracs) if n else 0,
                "quadrants":            SPLITS[s],
            }

        report = {
            "samples_dir":     str(samples_dir),
            "split_file":      str(output),
            "split_map":       SPLIT_MAP,
            "total_patches":   len(records),
            "per_split_stats": per_split_stats,
            "patches_by_split": by_split_lists,
        }

        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2))
        print(f"\nWrote JSON report: {args.report}")

    return 0


if __name__ == "__main__":
    sys.exit(_main())
