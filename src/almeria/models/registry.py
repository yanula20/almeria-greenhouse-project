"""
src/almeria/models/registry.py
==============================

Lightweight name→class registry for baseline models.

Pattern:

    # Inside a model file:
    from almeria.models.registry import register

    @register("my_baseline")
    class MyBaseline(nn.Module):
        ...

    # From anywhere else:
    from almeria.models import build
    model = build("my_baseline", **kwargs_from_yaml)

The registry is populated at import time by the side-effecting
``@register`` decorators on each model class.
:mod:`almeria.models.__init__` imports the three production model modules
so the registry is ready as soon as ``almeria.models`` is imported.
"""

from __future__ import annotations

from typing import Callable, Type

import torch.nn as nn


# Module-level dict; keys are registered names, values are model classes.
_REGISTRY: dict[str, Type[nn.Module]] = {}


def register(name: str) -> Callable[[Type[nn.Module]], Type[nn.Module]]:
    """Decorator that registers an ``nn.Module`` class under ``name``.

    Raises
    ------
    ValueError
        If ``name`` is already registered (catches typos and duplicate
        registrations early rather than silently overwriting).
    """
    def decorator(cls: Type[nn.Module]) -> Type[nn.Module]:
        if name in _REGISTRY:
            raise ValueError(
                f"Model {name!r} is already registered "
                f"(to {_REGISTRY[name].__name__}). Pick a different name."
            )
        _REGISTRY[name] = cls
        return cls
    return decorator


def list_models() -> list[str]:
    """Return the alphabetically-sorted list of registered model names."""
    return sorted(_REGISTRY)


def build(name: str, **kwargs) -> nn.Module:
    """Instantiate a registered model by name with the given kwargs.

    Raises
    ------
    KeyError
        If ``name`` is not in the registry. The error message lists what
        names ARE available, to aid debugging YAML typos.
    """
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown model {name!r}. "
            f"Registered: {list_models()}"
        )
    return _REGISTRY[name](**kwargs)
