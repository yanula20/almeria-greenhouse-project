"""Almería paired-patch dataset I/O.

Public API:

- :class:`AlmeriaPatchDataset` — PyTorch ``Dataset`` over per-patch
  directories produced by :mod:`almeria.patches`.
"""

from almeria.data.dataset import AlmeriaPatchDataset

__all__ = ["AlmeriaPatchDataset"]
