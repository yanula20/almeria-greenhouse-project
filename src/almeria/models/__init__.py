"""Baseline U-Net model registry for the Almería benchmark.

The three production baselines (``s2_unet``, ``pnoa_unet``,
``naive_fusion_unet``) all wrap ``segmentation_models_pytorch.Unet`` with
different input-modality handling. Adding a fourth baseline requires
defining a new ``nn.Module`` subclass and decorating it with ``@register``;
the YAML configs reference models by their registered name.

Public API
----------
- :func:`build`        — instantiate a model by registered name.
- :func:`list_models`  — list all registered names.
- :func:`register`     — decorator used by model files to self-register.
"""

from almeria.models.registry import build, list_models, register

# Importing each model module triggers its @register decorator, populating
# the global registry. Keep these imports in dependency order; modules
# that share a base class must be imported after their base.
#
# The three U-Net baselines are imported unconditionally — their deps
# (segmentation_models_pytorch, etc.) are already in pyproject.toml.
from almeria.models import s2_unet              # noqa: F401, E402
from almeria.models import pnoa_unet            # noqa: F401, E402
from almeria.models import naive_fusion_unet    # noqa: F401, E402

# The frozen-encoder linear-probe baselines pull in heavier dependencies
# (transformers for DINOv2, terratorch for Prithvi). Import them under
# try/except so a missing dep makes only the affected baseline unavailable
# rather than breaking every `import almeria.models`.
try:
    from almeria.models import dinov2_linear_probe   # noqa: F401, E402
except ImportError as _e:  # pragma: no cover
    import warnings
    warnings.warn(
        f"dinov2_linear_probe disabled (missing dep): {_e}", stacklevel=2,
    )

try:
    from almeria.models import prithvi_linear_probe  # noqa: F401, E402
except ImportError as _e:  # pragma: no cover
    import warnings
    warnings.warn(
        f"prithvi_linear_probe disabled (missing dep — see "
        f"docs/foundation_models_notes.md): {_e}",
        stacklevel=2,
    )

__all__ = ["build", "list_models", "register"]
