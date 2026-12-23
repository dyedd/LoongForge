# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit test for the FSDP parameter-group lookup used by delta-FP8 registration."""

from __future__ import annotations

from types import SimpleNamespace

from loongforge.engines.torch.distributed import delta_fp8_allgather as delta_mod


def test_collect_fsdp_param_groups_reads_singular_torch_attribute():
    """torch 2.10 stores one parameter group under the singular attribute."""
    param_group = SimpleNamespace(fsdp_params=[object()])
    state = SimpleNamespace(_fsdp_param_group=param_group)
    assert delta_mod._collect_fsdp_param_groups(state) == (param_group,)
    assert delta_mod._collect_fsdp_param_groups(SimpleNamespace()) == ()
