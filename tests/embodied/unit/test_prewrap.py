# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the storage dtype cast that runs before FSDP wrapping."""

import torch
import torch.nn as nn

from loongforge.engines.torch.distributed.fsdp_utils.builders import cast_storage_dtype


def test_uses_compute_dtype_without_an_original_dtype() -> None:
    model = nn.Linear(4, 4)
    storage_dtype = cast_storage_dtype(
        model,
        original_param_dtype=None,
        compute_dtype=torch.bfloat16,
    )
    assert storage_dtype == torch.bfloat16
    assert all(parameter.dtype == torch.bfloat16 for parameter in model.parameters())


def test_casts_to_the_original_dtype() -> None:
    model = nn.Linear(4, 4).to(dtype=torch.bfloat16)
    storage_dtype = cast_storage_dtype(
        model,
        original_param_dtype="fp32",
        compute_dtype=torch.bfloat16,
    )
    assert storage_dtype == torch.float32
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())


def test_keeps_authored_mixed_dtypes() -> None:
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4).to(dtype=torch.bfloat16))
    storage_dtype = cast_storage_dtype(
        model,
        original_param_dtype="fp32",
        compute_dtype=torch.bfloat16,
    )
    assert storage_dtype == torch.bfloat16
    assert model[0].weight.dtype == torch.float32
    assert model[1].weight.dtype == torch.bfloat16
