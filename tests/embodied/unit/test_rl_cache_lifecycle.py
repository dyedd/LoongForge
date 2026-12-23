# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Model-local cache release and tensor residency with real model storage."""

from __future__ import annotations

import copy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam

from loongforge.engines.torch.distributed import delta_fp8_allgather
from loongforge.engines.torch.runner import TorchEngine
from loongforge.training.torch_args import TrainingArgs


class BufferModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear: nn.Linear = nn.Linear(4, 4)
        self.register_buffer("offset", torch.arange(4, dtype=torch.float32))
        self.register_buffer("offset_alias", self.offset)
        self.register_buffer("offset_view", self.offset[1:])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear(inputs) + self.offset


def test_legacy_ddp_checkpoint_restores_canonical_weights_and_aliases(tmp_path: Path) -> None:
    """A canonical legacy checkpoint restores DDP weights, aliases and the exact next update."""
    engine = TorchEngine(
        TrainingArgs(dtype="fp32", distributed_strategy="ddp", save_format="pt", lr_decay_style="constant"),
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=60),
    )
    try:
        model = BufferModel()
        engine.setup(model)
        inputs = torch.ones(2, 4)
        engine.backward(engine.forward({"inputs": inputs}).square().mean())
        engine.optimizer_step()
        saved_weights = {
            name: tensor.clone()
            for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items()
        }
        engine.save_checkpoint(tmp_path, step=1, extra_state={"actor_version": 2})
        engine.optimizer.zero_grad()
        engine.backward(engine.forward({"inputs": inputs}).square().mean())
        engine.optimizer_step()
        next_weights = {
            name: tensor.clone()
            for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items()
        }
        engine.load_checkpoint(tmp_path)
        for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items():
            torch.testing.assert_close(tensor, saved_weights[name], rtol=0, atol=0)
        assert model.offset.data_ptr() == model.offset_alias.data_ptr()
        assert model.offset_view.untyped_storage().data_ptr() == model.offset.untyped_storage().data_ptr()
        engine.optimizer.zero_grad()
        engine.backward(engine.forward({"inputs": inputs}).square().mean())
        engine.optimizer_step()
        for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items():
            torch.testing.assert_close(tensor, next_weights[name], rtol=0, atol=0)
        weight_file = tmp_path / "pytorch_model.pt"
        incomplete_weights = torch.load(weight_file, map_location="cpu", weights_only=True)
        incomplete_weights.pop("linear.weight")
        torch.save(incomplete_weights, weight_file)
        with pytest.raises(RuntimeError, match="Missing|missing"):
            engine.load_checkpoint(tmp_path)
    finally:
        engine.close()


@pytest.mark.parametrize("include_gradients", [False, True])
@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_buffers_gradients_and_optimizer_residency(include_gradients: bool, device_type: str) -> None:
    """A residency round trip keeps buffer aliases, retained gradients and the next update."""
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(31)
    model = BufferModel()
    reference = copy.deepcopy(model).to(device_type)
    training_args = TrainingArgs(
        dtype="fp32",
        distributed_strategy="ddp",
        lr_base=0.01,
        lr_decay_style="constant",
        ddp_find_unused_parameters=False,
        ddp_gradient_as_bucket_view=True,
        clip_grad=0.0,
    )
    engine = TorchEngine(
        training_args, device=torch.device(device_type), rank=0, world_size=1, timeout=timedelta(seconds=60)
    )
    try:
        engine.setup(model, use_fp32_master_weights=True)
        reference_optimizer = torch.optim.AdamW(
            reference.parameters(),
            lr=training_args.lr_base,
            weight_decay=training_args.weight_decay,
            betas=(training_args.adam_beta1, training_args.adam_beta2),
            eps=training_args.adam_eps,
        )
        inputs = torch.randn(2, 4, device=device_type)
        output = engine.forward({"inputs": inputs})
        assert isinstance(output, torch.Tensor)
        engine.backward(output.square().mean())
        reference(inputs).square().mean().backward()
        engine.optimizer_step()
        reference_optimizer.step()
        retained_gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, reference.state_dict()[name])
        parameter_identities = [id(parameter) for parameter in model.parameters()]
        engine.offload_model(include_gradients=include_gradients)
        engine.offload_optimizer()
        assert all(parameter.device.type == "cpu" for parameter in model.parameters())
        assert all(buffer.device.type == "cpu" for buffer in model.buffers())
        assert model.offset.data_ptr() == model.offset_alias.data_ptr()
        assert model.offset_view.untyped_storage().data_ptr() == model.offset.untyped_storage().data_ptr()
        assert model.offset_view.storage_offset() == 1
        assert engine.model_residency is not None
        assert {gradient.device.type for gradient in engine.model_residency.gradients.values()} == {
            "cpu" if include_gradients else device_type
        }
        assert engine.optimizer is not None
        for parameter_state in engine.optimizer.state.values():
            for state_tensor in parameter_state.values():
                if isinstance(state_tensor, torch.Tensor):
                    assert state_tensor.device.type == "cpu"
        for master_parameter in engine.optimizer.local_checkpoint_state_dict()["master_params"]:
            assert master_parameter.device.type == "cpu" and master_parameter.dtype == torch.float32
        engine.onload_model(include_gradients=include_gradients)
        engine.onload_optimizer()
        assert [id(parameter) for parameter in model.parameters()] == parameter_identities
        assert model.offset.data_ptr() == model.offset_alias.data_ptr()
        assert model.offset_view.untyped_storage().data_ptr() == model.offset.untyped_storage().data_ptr()
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter.grad, retained_gradients[name], rtol=0, atol=0)
        engine.optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        next_output = engine.forward({"inputs": inputs})
        assert isinstance(next_output, torch.Tensor)
        engine.backward(next_output.square().mean())
        reference(inputs).square().mean().backward()
        engine.optimizer_step()
        reference_optimizer.step()
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, reference.state_dict()[name])
    finally:
        engine.close()


def test_release_delta_cache_is_model_local_and_reprime_allocates_fresh_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Releasing one real FSDP model keeps another model's cache and registration."""
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("fsdp",))
        models = [nn.Linear(4, 4).to(torch.bfloat16) for _ in range(2)]
        parameter_groups = []
        references = []
        stream = torch.cpu.Stream()
        for model in models:
            fully_shard(model, mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16))
            parameter_group = model._get_fsdp_state()._fsdp_param_group
            assert parameter_group is not None
            parameters = parameter_group.fsdp_params
            shard_numels = tuple(parameter.sharded_param.numel() for parameter in parameters)
            reference = delta_fp8_allgather._GroupState(
                sum(shard_numels), 1, torch.device("cpu"), 16, parameters, shard_numels
            )
            reference.reference.fill_(2)
            monkeypatch.setattr(delta_fp8_allgather, "_ORIGINAL_INIT_UNSHARDED_PARAM", FSDPParam.init_unsharded_param)
            for parameter in parameters:
                delta_fp8_allgather._delta_init_unsharded_param(parameter)
                output = parameter.all_gather_outputs[0]
                assert parameter._unsharded_param.storage_offset() == output.storage_offset()
                assert parameter._unsharded_param.untyped_storage().data_ptr() == reference.reference.data_ptr()
            delta_fp8_allgather._STATES[id(parameters[0])] = reference
            delta_fp8_allgather._GROUP_CONFIGS[parameters[0]] = delta_fp8_allgather._GroupConfig(16, 1, 0)
            delta_fp8_allgather._scratch_for(
                stream, sum(shard_numels), 1, reference.num_blocks, torch.device("cpu"), owner=parameters[0]
            )
            parameter_groups.append(parameter_group)
            references.append(reference)
        first_owner = parameter_groups[0].fsdp_params[0]
        second_owner = parameter_groups[1].fsdp_params[0]
        delta_fp8_allgather.release_delta_fp8_cache(models[0])
        assert id(first_owner) not in delta_fp8_allgather._STATES
        assert id(references[0].reference) not in delta_fp8_allgather._ALIASED_RESULTS
        assert delta_fp8_allgather._STATES[id(second_owner)] is references[1]
        assert first_owner in delta_fp8_allgather._GROUP_CONFIGS
        assert second_owner in delta_fp8_allgather._GROUP_CONFIGS
        assert all(not parameter._delta_fp8_persistent_reference for parameter in parameter_groups[0].fsdp_params)
        assert all(scratch_key[3] != id(first_owner) for scratch_key in delta_fp8_allgather._SCRATCH_STATES)
        assert any(scratch_key[3] == id(second_owner) for scratch_key in delta_fp8_allgather._SCRATCH_STATES)
        parameters = parameter_groups[0].fsdp_params
        shard_inputs = [[parameter.sharded_param.detach()] for parameter in parameters]
        fresh_reference = delta_fp8_allgather._state_for(
            parameters,
            shard_inputs,
            [[torch.bfloat16] for _ in parameters],
            [[parameter.sharded_param.numel()] for parameter in parameters],
            sum(parameter.sharded_param.numel() for parameter in parameters),
            1,
            torch.device("cpu"),
            16,
        )
        assert fresh_reference is not references[0] and fresh_reference.gathers == 0
        delta_fp8_allgather.release_delta_fp8_cache(models[0], unregister=True)
        assert first_owner not in delta_fp8_allgather._GROUP_CONFIGS
        assert second_owner in delta_fp8_allgather._GROUP_CONFIGS
        torch.testing.assert_close(references[1].reference, torch.full_like(references[1].reference, 2))
        delta_fp8_allgather.release_delta_fp8_cache(models[1], unregister=True)
    finally:
        dist.destroy_process_group()
