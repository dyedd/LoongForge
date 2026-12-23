# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""DDP utilities package: hook resolution and the config-driven DDP wrap."""

from __future__ import annotations

from importlib import import_module

__all__ = ["DDPConfig", "resolve_comm_hook", "wrap_ddp"]

_EXPORTS: dict[str, tuple[str, str]] = {
    "DDPConfig": (".ddp_wrap", "DDPConfig"),
    "resolve_comm_hook": (".ddp_comm_hook", "resolve_comm_hook"),
    "wrap_ddp": (".ddp_wrap", "wrap_ddp"),
}


def __getattr__(name: str) -> object:
    """Resolve DDP helpers lazily so config imports do not pull torch."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    return getattr(import_module(module_name, __name__), attribute)
