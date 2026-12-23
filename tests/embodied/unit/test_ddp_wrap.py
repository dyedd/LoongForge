# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Field mapping and multi-process behaviour of the standalone DDP wrap."""

from __future__ import annotations

import copy
import dataclasses
import tempfile
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from loongforge.engines.torch.distributed.ddp_utils.ddp_wrap import DDPConfig, wrap_ddp
from loongforge.training.torch_args import TrainingArgs

requires_gloo = pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is unavailable")

MODEL_SEED = 7
INPUT_SEED = 1234
SettingValue = bool | int | float | str | list[int]

FIELD_MAPPINGS: tuple[tuple[str, str, SettingValue], ...] = (
    ("broadcast_buffers", "ddp_broadcast_buffers", False),
    ("init_sync", "ddp_init_sync", False),
    ("bucket_cap_mb", "ddp_bucket_cap_mb", 7),
    ("find_unused_parameters", "ddp_find_unused_parameters", False),
    ("gradient_as_bucket_view", "ddp_gradient_as_bucket_view", True),
    ("static_graph", "ddp_static_graph", True),
    ("skip_all_reduce_unused_params", "ddp_skip_all_reduce_unused_params", True),
    ("bucket_cap_mb_list", "ddp_bucket_cap_mb_list", [1, 2, 3]),
    ("batched_grad_copy", "ddp_batched_grad_copy", True),
    ("comm_hook", "ddp_comm_hook", "fp8_a2a_allgather_hook"),
    ("comm_hook_logging", "ddp_comm_hook_logging", True),
    ("fp8_block", "ddp_comm_hook_fp8_block", 512),
    ("fp8_min_mib", "ddp_comm_hook_fp8_min_mib", 1.5),
    ("fp8_max_scratch_gb", "ddp_comm_hook_fp8_max_scratch_gb", 3.5),
    ("fp8_error_feedback", "ddp_comm_hook_fp8_error_feedback", "both"),
    ("fp8_exempt", "ddp_comm_hook_fp8_exempt", "1d,head"),
    ("dynamo_optimize_ddp", "dynamo_optimize_ddp", False),
)


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(6, 8)
        self.head = nn.Linear(8, 3)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.hidden(inputs)))


def _build_model() -> TinyMLP:
    torch.manual_seed(MODEL_SEED)
    return TinyMLP()


def test_config_covers_every_ddp_setting() -> None:
    assert {field.name for field in dataclasses.fields(DDPConfig)} == {
        config_name for config_name, _, _ in FIELD_MAPPINGS
    }


def test_defaults_match_training_args() -> None:
    for config_name, training_args_name, _ in FIELD_MAPPINGS:
        assert getattr(DDPConfig(), config_name) == getattr(TrainingArgs(), training_args_name), config_name


def test_from_training_args_maps_every_field() -> None:
    default_args = TrainingArgs()
    non_default_settings = {training_args_name: value for _, training_args_name, value in FIELD_MAPPINGS}
    assert all(getattr(default_args, name) != value for name, value in non_default_settings.items())

    config = DDPConfig.from_training_args(dataclasses.replace(default_args, **non_default_settings))
    for config_name, _, value in FIELD_MAPPINGS:
        assert getattr(config, config_name) == value, config_name


def _run_two_rank_backward(rank: int, world_size: int, init_file: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        model = _build_model()
        reference = copy.deepcopy(model)
        subgroup = dist.new_group(ranks=list(range(world_size)))
        wrapped = wrap_ddp(
            model,
            device=torch.device("cpu"),
            backend="cpu:gloo",
            config=DDPConfig(comm_hook="allreduce_hook"),
            process_group=subgroup,
        )
        assert wrapped.process_group is subgroup
        assert wrapped._get_ddp_logging_data()["comm_hook"] == "allreduce_hook"

        torch.manual_seed(INPUT_SEED + rank)
        inputs = torch.randn(4, 6)
        target = torch.randn(4, 3)
        nn.functional.mse_loss(wrapped(inputs), target).backward()
        nn.functional.mse_loss(reference(inputs), target).backward()

        for reference_param, wrapped_param in zip(reference.parameters(), wrapped.parameters()):
            expected = reference_param.grad.clone()
            dist.all_reduce(expected)
            expected /= world_size
            torch.testing.assert_close(wrapped_param.grad, expected, rtol=1e-6, atol=1e-6)
    finally:
        dist.destroy_process_group()


@requires_gloo
def test_two_rank_backward_matches_single_process_reference() -> None:
    """One backward through the wrapped model yields the cross-rank mean gradient."""
    with tempfile.TemporaryDirectory() as tmpdir:
        torch.multiprocessing.spawn(
            _run_two_rank_backward,
            args=(2, f"{tmpdir}/init"),
            nprocs=2,
            join=True,
        )


def run_disjoint_subgroup_backward(rank: int, init_file: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=4, timeout=timedelta(seconds=60)
    )
    try:
        first_group = dist.new_group([0, 1])
        second_group = dist.new_group([2, 3])
        subgroup = first_group if rank < 2 else second_group
        model = _build_model()
        reference = copy.deepcopy(model)
        wrapped = wrap_ddp(
            model,
            device=torch.device("cpu"),
            backend="gloo",
            process_group=subgroup,
            config=DDPConfig(comm_hook="allreduce_hook", gradient_as_bucket_view=True, find_unused_parameters=False),
        )
        inputs = torch.ones(4, 6) * (rank + 1)
        for micro_batch, micro_inputs in enumerate(inputs.chunk(2)):
            with wrapped.no_sync() if micro_batch == 0 else torch.enable_grad():
                wrapped(micro_inputs).square().mean().div(2).backward()
        reference(inputs).square().mean().backward()
        for parameter, reference_parameter in zip(wrapped.parameters(), reference.parameters()):
            expected_gradient = reference_parameter.grad.clone()
            dist.all_reduce(expected_gradient, group=subgroup)
            expected_gradient /= 2
            torch.testing.assert_close(parameter.grad, expected_gradient, rtol=1e-6, atol=1e-6)
    finally:
        dist.destroy_process_group()


@requires_gloo
def test_four_rank_disjoint_subgroups_keep_hook_reductions_separate(tmp_path: Path) -> None:
    """Disjoint DDP groups reduce their own gradients through the registered hook."""
    torch.multiprocessing.start_processes(
        run_disjoint_subgroup_backward,
        args=(str(tmp_path / "rendezvous"),),
        nprocs=4,
        join=True,
        start_method="spawn",
    )


@requires_gloo
def test_fp8_hook_rejects_cpu_runtime() -> None:
    """The fp8 hook needs CUDA and NCCL; the wrap must raise instead of falling back."""
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        with pytest.raises(RuntimeError, match="fp8_a2a_allgather_hook requires a CUDA device"):
            wrap_ddp(
                _build_model(),
                device=torch.device("cpu"),
                backend="cpu:gloo",
                config=DDPConfig(comm_hook="fp8_a2a_allgather_hook"),
            )
    finally:
        dist.destroy_process_group()
