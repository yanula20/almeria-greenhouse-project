"""
src/almeria/config.py
=====================

Project-wide runtime configuration.

Populated from environment variables (typically loaded from the
project-root ``.env``) via ``pydantic-settings``. Every other module
imports the singleton ``settings`` instance from here and reads paths
and runtime knobs off it — no module hardcodes filesystem paths.

The ``.env`` file lives at ``$ALMERIA_PROJECT_ROOT/.env`` on each host
(it's host-specific because absolute paths differ between machines) and
is excluded from the Mac↔baylan rsync.
"""

from pathlib import Path

from pydantic import Field, ValidationError, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Pydantic-validated runtime configuration."""

    model_config = SettingsConfigDict(
        # Walk up from src/almeria/ -> src/ -> project root, where .env lives.
        env_file=Path(__file__).parent.parent.parent / ".env",
        env_file_encoding="utf-8",
        # Only load env vars prefixed ALMERIA_* into the typed fields below;
        # other host env vars (WANDB_*, CUDA_*, etc.) are left untouched.
        env_prefix="ALMERIA_",
        extra="ignore",
    )

    # ---- Required path roots (env: ALMERIA_DATA_ROOT, ALMERIA_PROJECT_ROOT) ----
    data_root: Path = Field(..., description="Dataset root directory")
    project_root: Path = Field(..., description="Project repo root")

    # ---- Runtime knobs ----
    random_seed: int = 42
    log_level: str = "INFO"
    num_workers: int = 8

    # ---- Derived paths (computed, never read from env) ----
    @computed_field
    @property
    def raw_dir(self) -> Path:
        return self.data_root / "raw"

    @computed_field
    @property
    def processed_dir(self) -> Path:
        return self.data_root / "processed"

    @computed_field
    @property
    def samples_dir(self) -> Path:
        return self.processed_dir / "samples"

    @computed_field
    @property
    def splits_dir(self) -> Path:
        return self.processed_dir / "splits"

    @computed_field
    @property
    def experiments_dir(self) -> Path:
        return self.data_root / "experiments"

    @computed_field
    @property
    def sentinel2_dir(self) -> Path:
        return self.raw_dir / "sentinel2"

    @computed_field
    @property
    def pnoa_dir(self) -> Path:
        return self.raw_dir / "pnoa"

    @computed_field
    @property
    def polygons_dir(self) -> Path:
        return self.raw_dir / "polygons"


# Module-level singleton — import `from almeria.config import settings`.
#
# ``Settings()`` runs at import time, so if the required path roots are missing
# every entry point (even ``--help``) fails here. Catch the pydantic error and
# re-raise a short, actionable message instead of a 20-line traceback — the most
# common cause is simply a missing ``.env`` on this machine.
try:
    settings = Settings()
except ValidationError as exc:
    _missing = ", ".join(
        f"ALMERIA_{e['loc'][0].upper()}"
        for e in exc.errors()
        if e.get("type") == "missing" and e.get("loc")
    )
    raise SystemExit(
        "almeria: configuration is incomplete — cannot start.\n"
        f"  Missing required setting(s): {_missing or '(see the pydantic error)'}\n"
        "\n"
        "  This machine has no valid .env. From the repo root, run:\n"
        "      cp .env.example .env\n"
        "  then edit .env and set ALMERIA_DATA_ROOT and ALMERIA_PROJECT_ROOT to\n"
        "  absolute paths on THIS machine (see .env.example for details).\n"
    ) from exc
