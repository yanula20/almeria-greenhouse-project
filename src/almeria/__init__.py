"""Almería Greenhouse Dataset and Benchmark package.

Top-level package for the master's thesis dataset, baseline training
infrastructure, and (in later milestones) cross-resolution multimodal
greenhouse-detection models.

Public re-exports
-----------------
- :data:`settings` — pydantic-settings-validated runtime configuration
  populated from ``$ALMERIA_PROJECT_ROOT/.env``. Always import from
  :mod:`almeria.config`; the alias here is for convenience.
"""

from almeria.config import settings

__all__ = ["settings"]
