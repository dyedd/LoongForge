# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for per-class reshard overrides supplied through TrainingArgs."""

from __future__ import annotations

import torch.nn as nn

from loongforge.engines.torch.distributed.fsdp_utils.context import FSDPWrapContext
from loongforge.engines.torch.distributed.fsdp_utils.sharding import resolve_reshard_policy
from loongforge.training.torch_args import TrainingArgs


class Block(nn.Module):
    pass


class Decoder(nn.Module):
    pass


def _wrap_context(training_args: TrainingArgs, reshard_default: bool | int | None) -> FSDPWrapContext:
    return FSDPWrapContext(
        fsdp_kwargs={},
        reshard_default=reshard_default,
        reshard_overrides=training_args.fsdp_reshard_module_overrides or {},
    )


def test_reshard_override_wins_over_default():
    training_args = TrainingArgs(fsdp_reshard_module_overrides={"Block": False})
    wrap_context = _wrap_context(training_args, reshard_default=True)
    assert resolve_reshard_policy(Block(), wrap_context) is False
    assert resolve_reshard_policy(Decoder(), wrap_context) is True


def test_reshard_override_none_falls_back_to_default():
    training_args = TrainingArgs(fsdp_reshard_module_overrides={"Block": None})
    wrap_context = _wrap_context(training_args, reshard_default=2)
    assert resolve_reshard_policy(Block(), wrap_context) == 2
