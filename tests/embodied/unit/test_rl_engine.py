# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Real optimizer, distributed accumulation and checkpoint continuation contracts."""

from __future__ import annotations

import copy
import os
import socket
import subprocess
import sys
import textwrap
from datetime import timedelta
from pathlib import Path
from typing import Literal

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as multiprocessing
import torch.nn as nn
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.profiler import ProfilerActivity, profile

from loongforge.engines.torch.runner import TorchEngine
from loongforge.engines.torch.optimizer.dmuon import DMuonOptimizerAdapter
from loongforge.training.torch_args import TrainingArgs


class TrainingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden: nn.Linear = nn.Linear(6, 8)
        self.head: nn.Linear = nn.Linear(8, 3)
        self.finalize_calls: int = 0
        self.register_buffer("output_scale", torch.tensor([1.0, 0.5, 0.75]))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.hidden(inputs))) * self.output_scale

    def post_fsdp_wrap(self, *, device: torch.device, compute_dtype: torch.dtype) -> None:
        self.finalize_calls += 1


class InputPrecisionModel(nn.Module):
    preserve_forward_input_dtype: bool = True

    def __init__(self) -> None:
        super().__init__()
        self.projection: nn.Linear = nn.Linear(2, 2)

    def forward(self, replay_record: torch.Tensor, previous_logprobs: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "prediction": self.projection(replay_record),
            "replay_record": replay_record,
            "previous_logprobs": previous_logprobs,
        }


class BranchedTrainingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.action_head: nn.Linear = nn.Linear(6, 3)
        self.value_head: nn.Linear = nn.Linear(6, 3)

    def forward(self, inputs: torch.Tensor, head_name: Literal["action", "value"]) -> torch.Tensor:
        if head_name == "action":
            return self.action_head(inputs)
        return self.value_head(inputs)


class MetaDropoutModel(nn.Module):
    def __init__(self, dropout_probability: float) -> None:
        super().__init__()
        self.linear: nn.Linear = nn.Linear(4, 4, device="meta")
        self.dropout: nn.Dropout = nn.Dropout(dropout_probability)
        self.finalize_calls: int = 0
        self.observed_autocast: list[bool] = []

    def post_fsdp_wrap(self, *, device: torch.device, compute_dtype: torch.dtype) -> None:
        self.to_empty(device=device)
        with torch.no_grad():
            self.linear.weight.fill_(1)
            self.linear.bias.zero_()
        self.finalize_calls += 1

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        self.observed_autocast.append(torch.is_autocast_enabled(inputs.device.type))
        return self.dropout(self.linear(inputs))


class MetaMaterializedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection: nn.Linear = nn.Linear(4, 4, device="meta")

    def materialize(self, device: torch.device, dtype: str) -> None:
        self.to_empty(device=device)
        self.to(dtype={"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype])
        with torch.no_grad():
            self.projection.weight.fill_(0.25)
            self.projection.bias.zero_()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.projection(inputs)


def make_engine(
    training_args: TrainingArgs, *, rank: int = 0, world_size: int = 1, device: torch.device | None = None
) -> TorchEngine:
    return TorchEngine(
        training_args,
        device=torch.device("cpu") if device is None else device,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )


@pytest.fixture
def rendezvous_port() -> int:
    with socket.socket() as rendezvous_socket:
        rendezvous_socket.bind(("127.0.0.1", 0))
        return rendezvous_socket.getsockname()[1]


def train_update(
    engine: TorchEngine, inputs: torch.Tensor, *, multiple_forwards: bool = False
) -> tuple[float, list[float]]:
    assert engine.optimizer is not None
    engine.optimizer.zero_grad(set_to_none=True)
    for micro_batch, micro_inputs in enumerate(inputs.chunk(2)):
        with engine.before_micro_batch(is_last=micro_batch == 1):
            prediction = engine.forward({"inputs": micro_inputs})
            assert isinstance(prediction, torch.Tensor)
            if multiple_forwards:
                second_prediction = engine.forward({"inputs": micro_inputs})
                assert isinstance(second_prediction, torch.Tensor)
                prediction = (prediction + second_prediction) / 2
            engine.backward(prediction.square().mean() / 2)
    return engine.optimizer_step()


def test_meta_training_needs_no_pretrained_loader() -> None:
    """Random meta initialization requires allocation, without a weight loader."""
    engine = make_engine(
        TrainingArgs(
            distributed_strategy="fsdp",
            init_on_meta=True,
            dtype="float32",
            lr_base=0.01,
            lr_decay_style="constant",
            lr_warmup_iters=0,
        )
    )
    try:
        engine.setup(MetaMaterializedModel())
        initial_weights = {
            name: tensor.detach().clone()
            for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items()
        }
        engine.zero_grad()
        prediction = engine.forward({"inputs": torch.ones(2, 4)})
        assert isinstance(prediction, torch.Tensor)
        engine.backward(prediction.square().mean())
        engine.optimizer_step()
        updated_weights = engine.export_weights(cpu_offload=False, full_state_dict=True)
        assert all(torch.isfinite(tensor).all() for tensor in updated_weights.values())
        assert not torch.equal(updated_weights["projection.weight"], initial_weights["projection.weight"])
    finally:
        engine.close()


def run_distributed_training(
    rank: int,
    world_size: int,
    port: int,
    strategy: str,
    shard_size: int | None,
    checkpoint_directory: str,
    device_type: str = "cpu",
    compile_model: bool = False,
    multiple_forwards: bool = False,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.manual_seed(19)
    model = TrainingModel()
    device = torch.device("cuda", rank) if device_type == "cuda" else torch.device("cpu")
    reference = copy.deepcopy(model).to(device)
    training_args = TrainingArgs(
        dtype="fp32",
        distributed_strategy=strategy,
        hsdp_shard_size=shard_size,
        optimizer="SGD",
        lr_base=0.05,
        weight_decay=0.0,
        clip_grad=0.4,
        lr_decay_style="constant",
        ddp_find_unused_parameters=False,
        ddp_gradient_as_bucket_view=True,
        ddp_comm_hook="allreduce_hook",
        save_format="dcp",
        async_save=True,
    )
    engine = make_engine(training_args, rank=rank, world_size=world_size, device=device)
    try:
        engine.setup(model)
        assert model.finalize_calls == 1
        if compile_model:
            assert engine.compile_model(engine.model) is engine.model
        if multiple_forwards:
            model.output_scale.add_(rank * 0.1)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.05)
        torch.manual_seed(47)
        all_inputs = torch.randn(world_size * 4, 6, device=device)
        local_inputs = all_inputs.chunk(world_size)[rank]
        assert engine.scheduler is not None
        scheduler_epoch = engine.scheduler.last_epoch
        gradient_norm, learning_rates = train_update(engine, local_inputs, multiple_forwards=multiple_forwards)
        reference(all_inputs).square().mean().backward()
        reference_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.4)
        reference_optimizer.step()
        assert gradient_norm == pytest.approx(float(reference_norm), rel=2e-6, abs=2e-6)
        assert learning_rates == [0.05]
        assert engine.scheduler.last_epoch == scheduler_epoch
        assert all(parameter.grad is not None for parameter in engine.model.parameters())
        retained_gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
        with engine.inference_context(engine.model):
            inference_output = engine.forward({"inputs": local_inputs})
            assert isinstance(inference_output, torch.Tensor) and not inference_output.requires_grad
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter.grad, retained_gradients[name], rtol=0, atol=0)
        if strategy == "ddp":
            assert engine.model.broadcast_buffers == training_args.ddp_broadcast_buffers
        weights = engine.export_weights(cpu_offload=False, full_state_dict=True)
        for name, expected in reference.state_dict().items():
            torch.testing.assert_close(weights[name], expected, rtol=2e-6, atol=2e-6)
        engine.load_weights(engine.export_weights(cpu_offload=False, full_state_dict=False))
        assert engine.optimizer is not None
        engine.optimizer.zero_grad(set_to_none=True)
        engine.scheduler.step()
        directory = Path(checkpoint_directory)
        engine.save_checkpoint(
            directory,
            step=1,
            extra_state={"actor_version": 7, "algorithm_state": {"rank_value": rank}},
        )
        assert (directory / "dcp" / ".metadata").is_file()
        assert not (directory / "steps_1").exists()
        expected_random = torch.rand(4)
        second_norm, _ = train_update(engine, local_inputs, multiple_forwards=multiple_forwards)
        expected_second_weights = {
            name: tensor.detach().clone()
            for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items()
        }
        restored_actor = engine.load_checkpoint(directory)
        assert restored_actor["actor_version"] == 7
        assert restored_actor["algorithm_state"]["rank_value"] == rank
        assert engine.completed_steps == 1 and engine.successful_steps == 1
        torch.testing.assert_close(torch.rand(4), expected_random, rtol=0, atol=0)
        engine.offload_model(include_gradients=True)
        engine.offload_optimizer()
        engine.onload_model(include_gradients=True)
        engine.onload_optimizer()
        restored_norm, _ = train_update(engine, local_inputs, multiple_forwards=multiple_forwards)
        assert restored_norm == pytest.approx(second_norm, rel=2e-6, abs=2e-6)
        for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items():
            torch.testing.assert_close(tensor, expected_second_weights[name], rtol=2e-6, atol=2e-6)
    finally:
        engine.close()
    assert not dist.is_initialized()


@pytest.mark.parametrize(
    ("strategy", "world_size", "shard_size"), [("ddp", 2, None), ("fsdp", 2, None), ("fsdp", 4, 2)]
)
def test_distributed_accumulation_and_checkpoint_continuation(
    tmp_path: Path, rendezvous_port: int, strategy: Literal["ddp", "fsdp"], world_size: int, shard_size: int | None
) -> None:
    """Replica/shard reduction matches full-batch training and a resumed next update."""
    multiprocessing.start_processes(
        run_distributed_training,
        args=(world_size, rendezvous_port, strategy, shard_size, str(tmp_path / "checkpoint")),
        nprocs=world_size,
        join=True,
        start_method="spawn",
    )


@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_cuda_training_and_checkpoint_continuation(tmp_path: Path, rendezvous_port: int, strategy: str) -> None:
    """CUDA DDP/FSDP2 resumes the same next update after real CPU storage offload."""
    if torch.cuda.device_count() < 2:
        pytest.skip("Two CUDA devices are required")
    multiprocessing.spawn(
        run_distributed_training,
        args=(2, rendezvous_port, strategy, None, str(tmp_path / "checkpoint"), "cuda"),
        nprocs=2,
        join=True,
    )


def test_two_rank_compiled_ddp_retains_microcontext_and_checkpoint_root(tmp_path: Path, rendezvous_port: int) -> None:
    """Compiled canonical modules retain DDP accumulation and resumed next-step behavior."""
    multiprocessing.spawn(
        run_distributed_training,
        args=(2, rendezvous_port, "ddp", None, str(tmp_path / "checkpoint"), "cpu", True),
        nprocs=2,
        join=True,
    )


def test_two_rank_ddp_multiforward_microbatch_retains_buffer_gradients(tmp_path: Path, rendezvous_port: int) -> None:
    """Multiple forwards share synchronized buffers without invalidating retained graphs."""
    multiprocessing.spawn(
        run_distributed_training,
        args=(2, rendezvous_port, "ddp", None, str(tmp_path / "checkpoint"), "cpu", False, True),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
@pytest.mark.parametrize("training_offloaded", [False, True])
def test_frozen_inference_and_training_residency_restore(strategy: str, training_offloaded: bool) -> None:
    """Frozen inference and nested contexts preserve training modes, gradients and residency."""
    engine = make_engine(TrainingArgs(dtype="bf16", distributed_strategy=strategy, lr_decay_style="constant"))
    try:
        model = TrainingModel()
        engine.setup(model)
        model.hidden.eval()
        inputs = torch.ones(4, 6)
        train_update(engine, inputs)
        retained_gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
        modes = {name: module.training for name, module in model.named_modules()}
        if training_offloaded:
            engine.offload_model(include_gradients=True)
        training_model = engine.model
        with engine.inference_context(training_model):
            with engine.inference_context(training_model):
                output = engine.forward({"inputs": inputs}, model=training_model)
                assert isinstance(output, torch.Tensor) and not output.requires_grad
                assert all(not module.training for module in model.modules())
            assert not engine.model_residency.offloaded
        assert engine.model_residency.offloaded == training_offloaded
        assert {name: module.training for name, module in model.named_modules()} == modes
        if training_offloaded:
            engine.onload_model(include_gradients=True)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter.grad, retained_gradients[name], rtol=0, atol=0)

        reference = TrainingModel().requires_grad_(False)
        prepared_reference = engine.prepare_inference_model(reference)
        assert engine.prepare_inference_model(prepared_reference) is prepared_reference
        assert reference.finalize_calls == 1
        assert all(not parameter.requires_grad for parameter in reference.parameters())
        with pytest.raises(RuntimeError, match="inference model is offloaded"):
            engine.forward({"inputs": inputs}, model=prepared_reference)
        with pytest.raises(ValueError, match="interrupt inference"):
            with engine.inference_context(prepared_reference):
                with engine.inference_context(prepared_reference):
                    output = engine.forward({"inputs": inputs}, model=prepared_reference)
                    assert isinstance(output, torch.Tensor) and not output.requires_grad
                output = engine.forward({"inputs": inputs}, model=prepared_reference)
                assert isinstance(output, torch.Tensor) and torch.isfinite(output).all()
                raise ValueError("interrupt inference")
        with pytest.raises(RuntimeError, match="inference model is offloaded"):
            engine.forward({"inputs": inputs}, model=prepared_reference)
        assert model.hidden.training == modes["hidden"]
        train_update(engine, inputs)
    finally:
        engine.close()


def test_prepared_training_reference_rejects_frozen_role_conversion() -> None:
    """A prepared training root keeps its role and cannot enter a missing inference residency."""
    engine = make_engine(TrainingArgs(dtype="fp32", distributed_strategy="ddp", lr_decay_style="constant"))
    try:
        model = TrainingModel()
        engine.setup(model)
        assert engine.prepare_inference_model(model) is engine.model
        assert all(parameter.requires_grad for parameter in model.parameters())
        reference = TrainingModel()
        prepared_reference = engine.prepare_model(reference)
        with pytest.raises(ValueError, match="prepared for training"):
            engine.prepare_inference_model(prepared_reference)
        with pytest.raises(ValueError, match="prepared for training"):
            with engine.inference_context(reference):
                pytest.fail("A training-prepared reference must not enter frozen inference")
        with pytest.raises(ValueError, match="prepared for training"):
            engine.compile_model(reference)
        assert all(parameter.requires_grad for parameter in reference.parameters())
    finally:
        engine.close()


@pytest.mark.parametrize("model_reference", ["default", "raw", "wrapper", "previous_wrapper"])
def test_weight_load_model_aliases_preserve_master_next_update(
    model_reference: Literal["default", "raw", "wrapper", "previous_wrapper"],
) -> None:
    """Every reference to the training root resumes an update from loaded weights."""
    engine = make_engine(
        TrainingArgs(
            dtype="fp32",
            distributed_strategy="ddp",
            optimizer="SGD",
            lr_base=0.1,
            weight_decay=0.0,
            clip_grad=0.0,
            lr_decay_style="constant",
            ddp_find_unused_parameters=False,
        )
    )
    try:
        model = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(1.0)
        engine.setup(model, use_fp32_master_weights=True)
        previous_wrapper = engine.model
        engine.offload_model(include_gradients=True)
        engine.onload_model(include_gradients=True)
        reference = {
            "default": None,
            "raw": model,
            "wrapper": engine.model,
            "previous_wrapper": previous_wrapper,
        }[model_reference]
        engine.load_weights({"weight": torch.full((1, 2), 3.0)}, model=reference)
        prediction = engine.forward({"input": torch.ones(1, 2)}, model=reference)
        assert isinstance(prediction, torch.Tensor)
        engine.backward(prediction.sum())
        engine.optimizer_step()
        torch.testing.assert_close(model.weight, torch.full((1, 2), 2.9), rtol=0, atol=0)
    finally:
        engine.close()


def test_fsdp_model_input_precision_keeps_records_and_bf16_compute() -> None:
    """FSDP preserves recorded FP32 values while the network computes in BF16."""
    engine = make_engine(
        TrainingArgs(
            dtype="bf16",
            distributed_strategy="fsdp",
            fsdp_original_param_dtype="fp32",
            fsdp_unshard_param_dtype="bf16",
            fsdp_cast_forward_inputs=True,
            lr_decay_style="constant",
        )
    )
    try:
        engine.setup(InputPrecisionModel())
        replay_record = torch.tensor([[1.001, 2.003], [-3.1415927, 0.00012345]])
        previous_logprobs = torch.tensor([[-0.12345, 0.54321], [-7.654321, 3.1415927]])
        output = engine.forward({"replay_record": replay_record, "previous_logprobs": previous_logprobs})
        assert isinstance(output, dict)
        torch.testing.assert_close(output["replay_record"], replay_record, rtol=0, atol=0)
        torch.testing.assert_close(output["previous_logprobs"], previous_logprobs, rtol=0, atol=0)
        prediction = output["prediction"]
        assert isinstance(prediction, torch.Tensor) and prediction.dtype == torch.bfloat16
        engine.backward(prediction.float().square().mean())
        engine.optimizer_step()
    finally:
        engine.close()


def run_fsdp_branch_accumulation(
    rank: int,
    world_size: int,
    rendezvous_port: int,
    execution_pattern: Literal["separate", "switching", "multiple_backward", "nested"],
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(rendezvous_port)
    torch.set_num_threads(1)
    torch.manual_seed(41)
    model = BranchedTrainingModel()
    reference_model = copy.deepcopy(model)
    training_args = TrainingArgs(
        dtype="bf16",
        distributed_strategy="fsdp",
        fsdp_original_param_dtype="fp32",
        fsdp_unshard_param_dtype="bf16",
        fsdp_reduce_dtype="fp32",
        fsdp_wrap_modules=["Linear"],
        lr_base=0.01,
        weight_decay=0.0,
        clip_grad=0.0,
        lr_decay_style="constant",
    )
    reference_optimizer = torch.optim.AdamW(
        reference_model.parameters(),
        lr=training_args.lr_base,
        betas=(training_args.adam_beta1, training_args.adam_beta2),
        eps=training_args.adam_eps,
        weight_decay=training_args.weight_decay,
    )
    engine = make_engine(training_args, rank=rank, world_size=world_size)
    try:
        engine.setup(model)
        assert engine.optimizer is not None
        inputs = torch.randn(6, 6) + rank * 0.25
        for head_name in ("action", "value"):
            engine.optimizer.zero_grad(set_to_none=True)
            reference_optimizer.zero_grad(set_to_none=True)
            for micro_batch_index, micro_inputs in enumerate(inputs.chunk(3)):
                is_last = micro_batch_index == 2
                selected_head = "value" if execution_pattern == "switching" and micro_batch_index == 1 else head_name
                with profile(activities=[ProfilerActivity.CPU]) as profiler:
                    with engine.before_micro_batch(is_last=is_last):
                        if execution_pattern == "nested":
                            with engine.before_micro_batch(is_last=False):
                                prediction = engine.forward({"inputs": micro_inputs, "head_name": selected_head})
                        else:
                            prediction = engine.forward({"inputs": micro_inputs, "head_name": selected_head})
                        assert isinstance(prediction, torch.Tensor)
                        if execution_pattern == "multiple_backward":
                            engine.backward(prediction.float().square().mean() / 6)
                            second_prediction = engine.forward({"inputs": micro_inputs, "head_name": "value"})
                            assert isinstance(second_prediction, torch.Tensor)
                            engine.backward(second_prediction.float().square().mean() / 6)
                        else:
                            engine.backward(prediction.float().square().mean() / 3)
                reduction_count = sum(
                    event.count for event in profiler.key_averages() if event.key == "c10d::_reduce_scatter_base_"
                )
                if is_last:
                    assert reduction_count > 0
                else:
                    assert reduction_count == 0
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    reference_prediction = reference_model(micro_inputs, selected_head)
                    if execution_pattern == "multiple_backward":
                        second_reference = reference_model(micro_inputs, "value")
                        reference_loss = (
                            reference_prediction.float().square().mean() + second_reference.float().square().mean()
                        ) / 6
                    else:
                        reference_loss = reference_prediction.float().square().mean() / 3
                reference_loss.backward()
            for parameter in reference_model.parameters():
                if parameter.grad is not None:
                    dist.all_reduce(parameter.grad)
                    parameter.grad /= world_size
            gradient_norm, _ = engine.optimizer_step()
            assert gradient_norm > 0
            reference_optimizer.step()
            weights = engine.export_weights(cpu_offload=False, full_state_dict=True)
            torch.testing.assert_close(weights, reference_model.state_dict(), rtol=0, atol=0)
        assert engine.completed_steps == engine.successful_steps == 2
    finally:
        engine.close()
    assert not dist.is_initialized()


@pytest.mark.parametrize("execution_pattern", ["separate", "switching", "multiple_backward", "nested"])
def test_fsdp_accumulation_preserves_unvisited_heads_and_later_updates(
    rendezvous_port: int,
    execution_pattern: Literal["separate", "switching", "multiple_backward", "nested"],
) -> None:
    """Accumulation retains unvisited and earlier gradients until the final micro-batch."""
    multiprocessing.start_processes(
        run_fsdp_branch_accumulation,
        args=(2, rendezvous_port, execution_pattern),
        nprocs=2,
        join=True,
        start_method="spawn",
    )


def test_component_optimizer_shares_amp_clipping_and_primary_attempts(tmp_path: Path) -> None:
    """Actor, critic and alpha updates share AMP without advancing unrelated state."""
    engine = make_engine(
        TrainingArgs(
            dtype="fp16",
            distributed_strategy="ddp",
            optimizer="SGD",
            lr_decay_style="constant",
            clip_grad=0.5,
        )
    )
    engine.scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
    try:
        model = TrainingModel()
        engine.setup(model, param_groups=[{"params": list(model.hidden.parameters()), "lr": 0.05}])
        critic_optimizer = engine.build_optimizer(
            engine.model,
            param_groups=[{"params": list(model.head.parameters()), "lr": 0.02}],
        )
        hidden_weights = [parameter.clone() for parameter in model.hidden.parameters()]
        head_weights = [parameter.clone() for parameter in model.head.parameters()]
        scheduler_epoch = engine.scheduler.last_epoch
        engine.backward(sum(parameter.square().sum() for parameter in model.head.parameters()))
        norm, learning_rates = engine.step_optimizer(critic_optimizer, clip_grad=0.25)
        assert norm > 0.25 and learning_rates == [0.02]
        assert engine.completed_steps == 0 and engine.successful_steps == 0
        for actual, expected in zip(model.hidden.parameters(), hidden_weights):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert any(not torch.equal(actual, expected) for actual, expected in zip(model.head.parameters(), head_weights))
        critic_optimizer.zero_grad()
        train_update(engine, torch.ones(4, 6))
        assert engine.completed_steps == 1 and engine.successful_steps == 1

        alpha = nn.ParameterList([nn.Parameter(torch.tensor(1.0))])
        alpha_optimizer = torch.optim.Adam(alpha.parameters(), lr=0.03)
        engine.backward(alpha[0] * float("inf"))
        previous_scale = engine.scaler.get_scale()
        engine.step_optimizer(alpha_optimizer, model=alpha, clip_grad=0.0)
        assert engine.scaler.get_scale() < previous_scale
        torch.testing.assert_close(alpha[0], torch.tensor(1.0), rtol=0, atol=0)
        alpha_optimizer.zero_grad()
        engine.backward(alpha[0].square())
        norm, learning_rates = engine.step_optimizer(alpha_optimizer, model=alpha, clip_grad=1.0)
        assert norm == pytest.approx(2.0) and learning_rates == [0.03]
        assert alpha[0] < 1.0 and alpha[0].grad is not None
        assert engine.completed_steps == 1 and engine.successful_steps == 1
        assert engine.scheduler.last_epoch == scheduler_epoch
        saved_alpha = alpha[0].detach().clone()
        alpha_state = engine.optimizer_checkpoint_state(alpha_optimizer, model=alpha)
        torch.save(alpha_state, tmp_path / "alpha.pt")
        alpha_optimizer.zero_grad()
        engine.backward(alpha[0].square())
        engine.step_optimizer(alpha_optimizer, model=alpha)
        expected_alpha = alpha[0].detach().clone()
        with torch.no_grad():
            alpha[0].copy_(saved_alpha)
        engine.load_optimizer_checkpoint_state(
            alpha_optimizer, torch.load(tmp_path / "alpha.pt", weights_only=False), model=alpha
        )
        alpha_optimizer.zero_grad()
        engine.backward(alpha[0].square())
        engine.step_optimizer(alpha_optimizer, model=alpha)
        torch.testing.assert_close(alpha[0], expected_alpha, rtol=0, atol=0)
        with pytest.raises(ValueError, match="same world size and rank"):
            engine.load_optimizer_checkpoint_state(alpha_optimizer, {**alpha_state, "rank": 1}, model=alpha)
    finally:
        engine.close()


def test_auxiliary_dmuon_adapter_rejected_before_update() -> None:
    """An auxiliary LF DMuon adapter cannot update parameters or consume an attempt."""
    engine = make_engine(TrainingArgs(dtype="fp32", distributed_strategy="ddp", optimizer="SGD"))
    try:
        model = TrainingModel()
        engine.setup(model)
        auxiliary_optimizer = DMuonOptimizerAdapter(
            torch.optim.SGD(model.head.parameters(), lr=0.02),
            engine.model,
            scheduler_peak_lr=0.02,
        )
        engine.backward(engine.forward({"inputs": torch.ones(2, 6)}).square().mean())
        saved_weights = [parameter.clone() for parameter in model.parameters()]
        saved_gradients = [parameter.grad.clone() for parameter in model.parameters()]
        with pytest.raises(ValueError, match="LoongForge DMuon adapter supports only the primary"):
            engine.step_optimizer(auxiliary_optimizer, count_attempt=True)
        assert engine.completed_steps == 0 and engine.successful_steps == 0
        for parameter, weight, gradient in zip(model.parameters(), saved_weights, saved_gradients):
            torch.testing.assert_close(parameter, weight, rtol=0, atol=0)
            torch.testing.assert_close(parameter.grad, gradient, rtol=0, atol=0)
    finally:
        engine.close()


def test_plain_module_and_host_groups_resume(tmp_path: Path) -> None:
    """Host parameter identities, learning rates and FP32 masters survive DCP resume."""
    torch.manual_seed(23)
    model = TrainingModel()
    original_parameters = list(model.parameters())
    engine = make_engine(
        TrainingArgs(
            dtype="bf16",
            distributed_strategy="ddp",
            optimizer="AdamW",
            clip_grad=0.0,
            lr_decay_style="constant",
            save_format="dcp",
            ddp_find_unused_parameters=False,
        )
    )
    try:
        engine.setup(
            model,
            param_groups=[
                {"params": list(model.hidden.parameters()), "lr": 0.03, "weight_decay": 0.0},
                {"params": list(model.head.parameters()), "lr": 0.02, "betas": (0.8, 0.9)},
            ],
            use_fp32_master_weights=True,
        )
        assert engine.optimizer is not None
        assert [
            parameter for group in engine.optimizer.param_groups for parameter in group["params"]
        ] == original_parameters
        inputs = torch.randn(4, 6)
        _, learning_rates = train_update(engine, inputs)
        assert learning_rates == [0.03, 0.02]
        assert all(parameter.grad is not None for parameter in original_parameters)
        engine.save_checkpoint(tmp_path, step=1, extra_state={"actor_version": 2})
        assert (tmp_path / "dcp" / ".metadata").is_file()
        expected_norm, _ = train_update(engine, inputs)
        expected_weights = {
            name: tensor.clone()
            for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items()
        }
        assert engine.load_checkpoint(tmp_path)["actor_version"] == 2
        actual_norm, _ = train_update(engine, inputs)
        assert actual_norm == pytest.approx(expected_norm)
        for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items():
            torch.testing.assert_close(tensor, expected_weights[name], rtol=0, atol=0)
        check_component_optimizer_checkpoint(engine, model, inputs, tmp_path, rank=0)
    finally:
        engine.close()


def test_borrowed_group_and_topology_validation() -> None:
    """Closing an engine keeps the host default group alive and rejects wrong ranks."""
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    host_group = dist.group.WORLD
    try:
        engine = make_engine(TrainingArgs(dtype="fp32", distributed_strategy="ddp"))
        engine.close()
        engine.close()
        assert dist.group.WORLD is host_group
        dist.barrier()
        with pytest.raises(ValueError, match="does not match"):
            make_engine(TrainingArgs(), rank=1, world_size=2)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("precision", ["fp16", "fp32", "bf16"])
def test_cpu_nonfinite_norm_counts_attempts_and_keeps_scheduler_position(precision: str) -> None:
    """Nonfinite gradients count toward warmup attempts without updating weights or scheduler."""
    engine = make_engine(
        TrainingArgs(
            dtype=precision,
            distributed_strategy="ddp",
            lr_decay_style="constant",
            ddp_find_unused_parameters=False,
        )
    )
    try:
        model = nn.Linear(2, 1)
        engine.setup(model)
        weights = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        loss = engine.forward({"input": torch.ones(2, 2)})
        assert isinstance(loss, torch.Tensor)
        engine.backward(loss.sum() * float("inf"))
        assert engine.scheduler is not None
        scheduler_epoch = engine.scheduler.last_epoch
        previous_scale = engine.scaler.get_scale()
        engine.optimizer_step()
        assert engine.completed_steps == 1 and engine.successful_steps == 0
        assert engine.scheduler.last_epoch == scheduler_epoch
        if engine.scaler.is_enabled():
            assert engine.scaler.get_scale() < previous_scale
        assert all(parameter.grad is not None for parameter in model.parameters())
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, weights[name], rtol=0, atol=0)
    finally:
        engine.close()


@pytest.mark.parametrize("dropout_probability", [0.0, 0.5])
def test_meta_finalization_and_fresh_reference_precision(dropout_probability: float) -> None:
    """Meta initialization always runs, and each primary/reference forward restores AMP."""
    engine = make_engine(
        TrainingArgs(
            dtype="bf16",
            distributed_strategy="fsdp",
            lr_decay_style="constant",
        )
    )
    try:
        model = MetaDropoutModel(dropout_probability)
        engine.setup(model)
        reference = MetaDropoutModel(dropout_probability)
        prepared_reference = engine.prepare_model(reference)
        assert model.finalize_calls == 1 and reference.finalize_calls == 1
        assert model.dropout.p == dropout_probability and model.dropout.training
        for selected_model in (engine.model, prepared_reference, engine.model, prepared_reference):
            output = engine.forward({"inputs": torch.ones(2, 4)}, model=selected_model)
            assert isinstance(output, torch.Tensor)
            assert output.dtype == torch.bfloat16 and torch.isfinite(output).all()
            assert not torch.is_autocast_enabled("cpu")
        assert model.observed_autocast == [True, True]
        assert reference.observed_autocast == [True, True]
    finally:
        engine.close()


def test_host_group_clips_only_optimizer_owned_gradients() -> None:
    """An unoptimized trainable branch does not change the optimizer's clipping norm."""
    model = TrainingModel()
    engine = make_engine(
        TrainingArgs(
            dtype="fp32",
            distributed_strategy="ddp",
            optimizer="SGD",
            clip_grad=0.5,
            lr_decay_style="constant",
            ddp_find_unused_parameters=False,
        )
    )
    try:
        engine.setup(model, param_groups=[{"params": list(model.head.parameters()), "lr": 0.05}])
        output = engine.forward({"inputs": torch.ones(2, 6)})
        assert isinstance(output, torch.Tensor)
        engine.backward(output.square().mean())
        expected_norm = torch.nn.utils.get_total_norm([parameter.grad for parameter in model.head.parameters()])
        hidden_gradients = [parameter.grad.clone() for parameter in model.hidden.parameters()]
        actual_norm, _ = engine.optimizer_step()
        assert actual_norm == pytest.approx(float(expected_norm))
        for parameter, expected in zip(model.hidden.parameters(), hidden_gradients):
            torch.testing.assert_close(parameter.grad, expected, rtol=0, atol=0)
    finally:
        engine.close()


def check_component_optimizer_checkpoint(
    engine: TorchEngine, model: TrainingModel, inputs: torch.Tensor, directory: Path, *, rank: int
) -> None:
    critic_optimizer = engine.build_optimizer(
        engine.model,
        param_groups=[{"params": list(model.head.parameters()), "lr": 0.015}],
        use_fp32_master_weights=True,
    )

    def train_critic_update() -> None:
        critic_optimizer.zero_grad()
        with engine.before_micro_batch(is_last=True):
            prediction = engine.forward({"inputs": inputs})
            assert isinstance(prediction, torch.Tensor)
            engine.backward(prediction.square().mean())
        engine.step_optimizer(critic_optimizer)

    attempts = engine.completed_steps
    train_critic_update()
    saved_weights = {
        name: tensor.clone() for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items()
    }
    sidecar_path = directory / f"critic_rank_{rank}.pt"
    torch.save(engine.optimizer_checkpoint_state(critic_optimizer), sidecar_path)
    train_critic_update()
    expected_weights = {
        name: tensor.clone() for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items()
    }
    engine.load_weights(saved_weights)
    engine.load_optimizer_checkpoint_state(critic_optimizer, torch.load(sidecar_path, weights_only=False))
    train_critic_update()
    assert engine.completed_steps == attempts
    for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items():
        torch.testing.assert_close(tensor, expected_weights[name], rtol=0, atol=0)


def run_master_checkpoint(
    rank: int,
    port: int,
    checkpoint_directory: str,
    strategy: str,
    use_zero_optimizer: bool,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.manual_seed(67)
    model = TrainingModel()
    engine = make_engine(
        TrainingArgs(
            dtype="bf16",
            distributed_strategy=strategy,
            zero_optimizer=use_zero_optimizer,
            lr_decay_style="linear",
            train_iters=10,
            clip_grad=0.0,
            save_format="dcp",
            ddp_find_unused_parameters=False,
            ddp_gradient_as_bucket_view=True,
        ),
        rank=rank,
        world_size=2,
    )
    try:
        engine.setup(
            model,
            param_groups=[
                {"params": list(model.hidden.parameters()), "lr": 0.03},
                {"params": list(model.head.parameters()), "lr": 0.02},
            ],
            use_fp32_master_weights=True,
        )
        inputs = torch.randn(4, 6) + rank
        train_update(engine, inputs)
        assert engine.optimizer is not None
        assert engine.scheduler is not None
        engine.scheduler.step()
        scheduled_learning_rates = [float(group["lr"]) for group in engine.optimizer.param_groups]
        assert scheduled_learning_rates != [0.03, 0.02]
        loaded_weights = {
            name: tensor + 0.125
            for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items()
        }
        engine.load_weights(loaded_weights)
        local_optimizer = (
            engine.optimizer.optim if isinstance(engine.optimizer, ZeroRedundancyOptimizer) else engine.optimizer
        )
        master_parameters = local_optimizer.local_checkpoint_state_dict()["master_params"]
        assert all(parameter.dtype == torch.float32 for parameter in master_parameters)
        optimized_parameters = [parameter for group in local_optimizer.param_groups for parameter in group["params"]]
        for parameter, master in zip(optimized_parameters, master_parameters):
            torch.testing.assert_close(master, parameter.float(), rtol=0, atol=0)
        expected_masters = [parameter.clone() for parameter in master_parameters]
        directory = Path(checkpoint_directory)
        engine.offload_model(include_gradients=True)
        engine.offload_optimizer()
        engine.onload_model(include_gradients=True)
        engine.onload_optimizer()
        assert [float(group["lr"]) for group in engine.optimizer.param_groups] == scheduled_learning_rates
        engine.save_checkpoint(directory, step=1, extra_state={"actor_version": 5})
        expected_norm, _ = train_update(engine, inputs)
        expected_weights = {
            name: tensor.clone()
            for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items()
        }
        engine.load_checkpoint(directory)
        assert [float(group["lr"]) for group in engine.optimizer.param_groups] == scheduled_learning_rates
        for actual, expected in zip(local_optimizer.local_checkpoint_state_dict()["master_params"], expected_masters):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        engine.offload_model(include_gradients=True)
        engine.offload_optimizer()
        engine.onload_model(include_gradients=True)
        engine.onload_optimizer()
        actual_norm, learning_rates = train_update(engine, inputs)
        assert learning_rates == scheduled_learning_rates and actual_norm == pytest.approx(expected_norm)
        for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items():
            torch.testing.assert_close(tensor, expected_weights[name], rtol=0, atol=0)
        check_component_optimizer_checkpoint(engine, model, inputs, directory, rank=rank)
    finally:
        engine.close()


@pytest.mark.parametrize(("strategy", "use_zero_optimizer"), [("fsdp", False), ("ddp", True)])
def test_two_rank_fp32_master_checkpoint_continuation(
    tmp_path: Path,
    rendezvous_port: int,
    strategy: str,
    use_zero_optimizer: bool,
) -> None:
    """FSDP2 and ZeRO master weights, scheduler and state restore the exact next update."""
    multiprocessing.spawn(
        run_master_checkpoint,
        args=(rendezvous_port, str(tmp_path / "checkpoint"), strategy, use_zero_optimizer),
        nprocs=2,
        join=True,
    )


def test_cpu_engine_import_and_residency_without_optional_vendors() -> None:
    """CPU training and cache lifecycle work when FP8 and optimizer vendors are absent."""
    program = textwrap.dedent(
        """
        import importlib.abc
        import importlib.util
        import sys
        from datetime import timedelta
        from importlib.machinery import ModuleSpec
        from types import ModuleType

        import torch
        import torch.nn as nn

        vendors = {"triton", "transformer_engine", "apex", "torchao", "dmuon", "rlinf"}
        find_installed_spec = importlib.util.find_spec

        def find_available_spec(name: str, package: str | None = None) -> ModuleSpec | None:
            if name.partition(".")[0] in vendors:
                return None
            return find_installed_spec(name, package)

        class MissingVendors(importlib.abc.MetaPathFinder):
            def find_spec(
                self, fullname: str, path: list[str] | None = None, target: ModuleType | None = None,
            ) -> ModuleSpec | None:
                if fullname.partition(".")[0] in vendors:
                    raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
                return None

        importlib.util.find_spec = find_available_spec
        sys.meta_path.insert(0, MissingVendors())
        from loongforge.engines.torch.runner import TorchEngine
        from loongforge.training.torch_args import TrainingArgs

        delta_module = "loongforge.engines.torch.distributed.delta_fp8_allgather"
        assert delta_module not in sys.modules
        for strategy in ("ddp", "fsdp"):
            engine = TorchEngine(
                TrainingArgs(
                    dtype="fp32", distributed_strategy=strategy, optimizer="SGD",
                    lr_decay_style="constant", ddp_find_unused_parameters=False,
                ),
                device=torch.device("cpu"), rank=0, world_size=1, timeout=timedelta(seconds=30),
            )
            try:
                model = nn.Linear(2, 1)
                engine.setup(model)
                output = engine.forward({"input": torch.ones(2, 2)})
                engine.backward(output.square().mean())
                norm, learning_rates = engine.optimizer_step()
                assert norm > 0 and learning_rates
                assert all(parameter.grad is not None for parameter in engine.model.parameters())
                weights = engine.export_weights(cpu_offload=False, full_state_dict=True)
                engine.load_weights(weights)
                engine.offload_model(include_gradients=True)
                engine.offload_optimizer()
                engine.onload_model(include_gradients=True)
                engine.onload_optimizer()
                engine.optimizer.zero_grad(set_to_none=True)
                engine.backward(engine.forward({"input": torch.ones(2, 2)}).sum())
                engine.optimizer_step()
            finally:
                engine.close()
            assert delta_module not in sys.modules
            assert not torch.distributed.is_initialized()
        """
    )
    completed = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=90, check=False)
    assert completed.returncode == 0, completed.stdout + completed.stderr
