# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Global model registry — maps model_type strings to model classes.

Usage:
    # Register
    @register_model("pi05")
    class Pi05Model(nn.Module): ...

    # Build
    model = build_model(model_cfg)   # model_cfg.model_type = "pi05"
"""

import importlib
import logging
import os
import pkgutil
from typing import Dict, Type

import torch
import torch.nn as nn

from loongforge.models.catalog import MODEL_CONFIG_REGISTRY, ModelSpec, TrainingEngine, get_model_spec
from loongforge.models.embodied.rl.interface import RLModelConfig, RLPolicyMixin

logger = logging.getLogger(__name__)

MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {}

_NON_MODEL_SUBPACKAGES = frozenset({"compose", "modules", "rl", "gr00t", "__pycache__"})


def _is_rank_zero() -> bool:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return int(os.environ.get("RANK", "0")) == 0


def register_model(model_type: str):
    """Decorator that registers a model class into MODEL_REGISTRY."""
    def decorator(cls):
        MODEL_REGISTRY[model_type] = cls
        return cls
    return decorator


def _auto_import_model_modules():
    """Auto-import all model sub-packages under loongforge/models/embodied/ to trigger @register_model."""
    import loongforge.models.embodied as _model_pkg

    model_dir = os.path.dirname(_model_pkg.__file__)
    for _, pkg_name, is_pkg in pkgutil.iter_modules([model_dir]):
        if is_pkg and pkg_name not in _NON_MODEL_SUBPACKAGES:
            try:
                modeling_mod = f"loongforge.models.embodied.{pkg_name}.modeling_{pkg_name}"
                importlib.import_module(modeling_mod)
            except ImportError as exc:
                if _is_rank_zero():
                    logger.warning(
                        "Skipping optional model package during auto-registration:\n"
                        "  - package: %s\n"
                        "  - module: %s\n"
                        "  - error: %s\n"
                        "If this run is not training the '%s' model, this warning "
                        "can be ignored. If you intend to train it, fix the missing "
                        "or incompatible dependency.",
                        pkg_name,
                        modeling_mod,
                        exc,
                        pkg_name,
                    )


def resolve_model_recipe(name: str) -> ModelSpec | None:
    """Accept a Torch recipe or an unambiguous family. External registrations have no recipe."""
    families = MODEL_CONFIG_REGISTRY[TrainingEngine.TORCH]
    if name in families:
        recipes = families[name]
        if len(recipes) != 1:
            raise ValueError(f"Select a recipe for {name!r}: {', '.join(recipes)}")
        name = next(iter(recipes))
    elif name in MODEL_REGISTRY:
        return None
    try:
        spec = get_model_spec(name)
    except KeyError as exc:
        raise KeyError(f"Unknown embodied RL model: {name}") from exc
    if spec.engine != TrainingEngine.TORCH:
        raise ValueError(f"{name!r} is not a Torch embodied model")
    return spec


def get_model_class(model_type: str) -> type[nn.Module]:
    """Load only the requested catalog package when its registration is missing."""
    if model_type not in MODEL_REGISTRY:
        recipes = MODEL_CONFIG_REGISTRY[TrainingEngine.TORCH].get(model_type)
        if recipes:
            package = next(iter(recipes.values())).partition("/")[0]
            importlib.import_module(f"loongforge.models.embodied.{package}.modeling_{package}")
        else:
            _auto_import_model_modules()
    if model_type not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model_type: '{model_type}'. Registered: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[model_type]


def build_model(model_cfg) -> nn.Module:
    """Build a model instance by model_cfg.model_type.

    Args:
        model_cfg: typed ModelConfig instance (must have a ``model_type`` attribute).

    Returns:
        Initialized nn.Module.
    """
    return get_model_class(model_cfg.model_type).from_pretrained(model_cfg)


def build_rl_model(config: RLModelConfig) -> RLPolicyMixin:
    """Use the model-owned RL constructor without assuming a particular algorithm."""
    model_class = get_model_class(config.model_type)
    if not issubclass(model_class, RLPolicyMixin):
        raise NotImplementedError(f"{config.model_type} does not implement the LF RL model protocol")
    return model_class.from_rl_config(config)
