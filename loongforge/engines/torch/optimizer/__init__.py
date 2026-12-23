# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""engines.torch.optimizer - Optimizer, LR scheduler, and gradient management."""

from __future__ import annotations

from importlib import import_module

__all__ = [
    "build_param_groups",
    "build_scheduler",
    "build_optimizer",
    "clip_gradients",
    "clean_nan_gradients",
    "get_grad_norm",
]

_EXPORTS: dict[str, tuple[str, str]] = {
    "build_param_groups": (".lr_scheduler", "build_param_groups"),
    "build_scheduler": (".lr_scheduler", "build_scheduler"),
    "build_optimizer": (".optimizer", "build_optimizer"),
    "clip_gradients": (".clip_gradients", "clip_gradients"),
    "clean_nan_gradients": (".clip_gradients", "clean_nan_gradients"),
    "get_grad_norm": (".clip_gradients", "get_grad_norm"),
}


def __getattr__(name: str) -> object:
    """Resolve optimizer exports lazily so config modules stay torch-free."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    return getattr(import_module(module_name, __name__), attribute)
