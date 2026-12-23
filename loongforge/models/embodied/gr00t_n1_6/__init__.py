# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""GR00T-N1.6 model package."""

from __future__ import annotations

import importlib

__all__ = [
    "Gr00tN1d6",
    "Gr00tN1d6RLHooks",
    "GrootN1d6ModelConfig",
    "GrootN1d6Policy",
]

_PACKAGE = "loongforge.models.embodied.gr00t_n1_6"
_MODELING_MODULE = f"{_PACKAGE}.modeling_gr00t_n1_6"
_TARGET_MODULES = {
    "Gr00tN1d6RLHooks": f"{_PACKAGE}.rl_hooks",
    "GrootN1d6ModelConfig": f"{_PACKAGE}.model_configuration_gr00t_n1_6",
    "Gr00tN1d6": _MODELING_MODULE,
    "GrootN1d6Policy": _MODELING_MODULE,
}


def __getattr__(name: str):
    """Resolve public model symbols lazily."""
    module_name = _TARGET_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module_name), name)
