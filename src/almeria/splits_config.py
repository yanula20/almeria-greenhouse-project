"""
src/almeria/splits_config.py
============================

Single source of truth for the Almería dataset's geographic train / val / test
split assignment, keyed by H25 quadrant identifier.

History
-------
The original Phase 1 plan put 1058-1 in the validation slot. Phase 2's
per-quadrant coverage measurements (44.5 % for 1058-1, 17.9 % aggregate for
test) revealed a 2.5x distribution mismatch between val and test that would
have made val an unreliable proxy for test during model selection. The
revised assignment swaps 1058-1 into training and uses 1058-4 (11.8 %
coverage) as the validation tile instead — within 6 percentage points of
the test-set aggregate coverage.

Imported by
-----------
- ``almeria.labels`` : per-row split annotation in the QC report
- ``almeria.splits`` (Phase 4) : per-patch split assignment in ``split.json``
- the dataset paper : authoritative split disclosure

Aggregate per-split statistics (PNOA-resolution masks, Phase 2 measurements):

============   ========   =============   ===================   =======
split          coverage   greenhouse km²  total tile area km²   #quads
============   ========   =============   ===================   =======
train          39.6 %     168.3           425.4                 3
val            11.8 %      16.9           142.4                 1
test           17.9 %      50.7           283.0                 2
============   ========   =============   ===================   =======
"""

from __future__ import annotations

# H25 quadrant id -> "train" | "val" | "test"
SPLIT_MAP: dict[str, str] = {
    "h25_1057_2": "test",
    "h25_1057_4": "test",
    "h25_1058_1": "train",
    "h25_1058_2": "train",
    "h25_1058_3": "train",
    "h25_1058_4": "val",
}

# Inverse lookup: split name -> list of quadrant ids
SPLITS: dict[str, list[str]] = {
    "train": sorted(q for q, s in SPLIT_MAP.items() if s == "train"),
    "val":   sorted(q for q, s in SPLIT_MAP.items() if s == "val"),
    "test":  sorted(q for q, s in SPLIT_MAP.items() if s == "test"),
}


def split_of(quadrant_id: str) -> str:
    """Return the split assignment for a quadrant id.

    Raises
    ------
    KeyError
        If ``quadrant_id`` is not in :data:`SPLIT_MAP`.
    """
    return SPLIT_MAP[quadrant_id]
