# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the FP8 entry points used before and around FSDP wrapping."""

import torch
import torch.nn as nn

from loongforge.engines.torch.distributed.fp8_utils.backend import (
    apply_fp8_linear_conversion,
    fp8_forward_context,
)
from loongforge.training.torch_args import TrainingArgs


def test_disabled_fp8_leaves_the_model_untouched() -> None:
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    module_types = [type(module) for module in model.modules()]
    converted_count = apply_fp8_linear_conversion(model, TrainingArgs(fp8=False), torch.device("cpu"))
    assert converted_count == 0
    assert [type(module) for module in model.modules()] == module_types


def test_the_forward_context_is_a_no_op_without_fp8() -> None:
    with fp8_forward_context(None):
        pass
    with fp8_forward_context(TrainingArgs(fp8=False)):
        pass
