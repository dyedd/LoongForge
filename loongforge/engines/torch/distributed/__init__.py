# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Core training infrastructure — pure PyTorch native, no third-party training libs."""

from __future__ import annotations

from importlib import import_module

__all__ = [
    "DDPConfig",
    "DistributedContext",
    "is_rank_zero",
    "register_delta_fp8_allgather",
    "wrap_ddp",
    "wrap_model",
    "unwrap_model",
]

_EXPORTS: dict[str, tuple[str, str]] = {
    "DDPConfig": (".ddp_utils", "DDPConfig"),
    "DistributedContext": (".context", "DistributedContext"),
    "is_rank_zero": (".utils", "is_rank_zero"),
    "register_delta_fp8_allgather": (".delta_fp8_allgather", "register_delta_fp8_allgather"),
    "wrap_ddp": (".ddp_utils", "wrap_ddp"),
    "wrap_model": (".parallel", "wrap_model"),
    "unwrap_model": (".utils", "unwrap_model"),
}


def __getattr__(name: str) -> object:
    """Resolve distributed exports lazily without pulling torch or FSDP2 eagerly."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    return getattr(import_module(module_name, __name__), attribute)
