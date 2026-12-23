# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Supervised training and checkpoint continuation through the shared Torch engine."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pytest
import torch
import torch.distributed as distributed
from torch import nn
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torchdata.stateful_dataloader import StatefulDataLoader

from loongforge.data.embodied.transforms.collator import PreparedBatch
from loongforge.models.embodied.gr00t_n1_6.model_configuration_gr00t_n1_6 import GrootN1d6ModelConfig
from loongforge.training.embodied.custom.gr00t_n1_6.gr00t_trainer import GrootN1d6Trainer
from loongforge.training.embodied.custom.gr00t_n1_6.per_microbatch_cuda_graph import (
    GrootN1d6PerMicrobatchCudaGraphRunner,
)
from loongforge.training.embodied.sft import FinetuneTrainer
from loongforge.training.torch_args import TrainingArgs


@dataclass(kw_only=True)
class SupervisedModelConfig:
    model_type: str = "generated"


@dataclass(kw_only=True)
class SupervisedDataConfig:
    batch_count: int = 12


@dataclass(kw_only=True)
class SupervisedBatch(PreparedBatch):
    inputs: torch.Tensor
    targets: torch.Tensor


class SupervisedTrainingModel(nn.Module):
    preserve_forward_input_dtype: bool = True

    def __init__(self) -> None:
        super().__init__()
        self.projection: nn.Linear = nn.Linear(6, 3)
        self.dropout: nn.Dropout = nn.Dropout(0.2)

    def forward(self, batch: SupervisedBatch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        prediction = self.dropout(self.projection(batch.inputs))
        loss = (prediction.float() - batch.targets).square().mean()
        return loss, {"supervised_loss": loss.detach()}


class GeneratedFinetuneTrainer(FinetuneTrainer):
    model_cfg: SupervisedModelConfig
    data_cfg: SupervisedDataConfig

    def _build_model(self) -> SupervisedTrainingModel:
        return SupervisedTrainingModel()

    def _build_dataloaders(self) -> dict[str, StatefulDataLoader]:
        generator = torch.Generator().manual_seed(1234)
        batches = [
            SupervisedBatch(
                inputs=torch.randn(2, 6, generator=generator),
                targets=torch.randn(2, 3, generator=generator),
            )
            for _ in range(self.data_cfg.batch_count)
        ]
        return {"vla": StatefulDataLoader(batches, batch_size=None)}


class GraphBackwardTrainer(GrootN1d6Trainer, GeneratedFinetuneTrainer):
    model_cfg: GrootN1d6ModelConfig

    def _run_forward_backward_block(self) -> dict[str, float]:
        if self._train_step_runner is None:
            self._train_step_runner = GrootN1d6PerMicrobatchCudaGraphRunner(self)
        self._train_step_runner.zero_grad()
        loss, metrics = self._train_forward(self._fetch_batch("vla"))
        self._train_step_runner._backward(loss, 0)
        return {name: tensor.detach().item() for name, tensor in metrics.items()}


def test_graph_backward_retains_unscaled_fp16_training(tmp_path: Path) -> None:
    """Model-managed FP16 backward must retain the supervised update contract."""
    training_args = TrainingArgs(
        output_dir=str(tmp_path / "reference"),
        distributed_strategy="ddp",
        dtype="float16",
        optimizer="SGD",
        lr_base=0.01,
        lr_decay_style="constant",
        lr_warmup_iters=0,
        train_iters=2,
        per_device_batch_size=2,
        gradient_accumulation_steps=1,
        save_interval=0,
        log_interval=1,
        detail_log_interval=0,
        check_for_nan_in_loss_and_grad=False,
    )
    model_configuration = GrootN1d6ModelConfig()
    data_configuration = SupervisedDataConfig()
    reference = GeneratedFinetuneTrainer(training_args, model_configuration, data_configuration)
    reference.train()
    graph = GraphBackwardTrainer(
        replace(
            training_args,
            output_dir=str(tmp_path / "graph"),
            cuda_graph_impl="local",
            cuda_graph_scope="per_microbatch",
        ),
        model_configuration,
        data_configuration,
    )
    graph.train()
    assert not reference.engine.scaler.is_enabled()
    assert not graph.engine.scaler.is_enabled()
    assert graph.engine.completed_steps == graph.engine.successful_steps == 2
    for name, parameter in graph.model.named_parameters():
        assert parameter.dtype == torch.float16
        torch.testing.assert_close(parameter, reference.model.get_parameter(name), rtol=0, atol=0)


@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
@pytest.mark.parametrize("compute_dtype", ["float32", "bfloat16"])
def test_finetune_trainer_resumes_shared_engine_and_rng(tmp_path: Path, strategy: str, compute_dtype: str) -> None:
    """Supervised resume must retain optimizer, data position, and dropout RNG."""
    distributed.init_process_group("gloo", store=distributed.HashStore(), rank=0, world_size=1)
    training_args = TrainingArgs(
        output_dir=str(tmp_path / "reference"),
        distributed_strategy=strategy,
        dtype=compute_dtype,
        train_iters=3,
        per_device_batch_size=2,
        gradient_accumulation_steps=2,
        lr_base=0.01,
        lr_decay_style="linear",
        lr_decay_iters=4,
        lr_warmup_iters=1,
        save_format="dcp",
        save_interval=1,
        log_interval=1,
        detail_log_interval=0,
    )
    model_configuration = SupervisedModelConfig()
    data_configuration = SupervisedDataConfig()
    try:
        reference = GeneratedFinetuneTrainer(training_args, model_configuration, data_configuration)
        reference.train()
        reference_weights = {
            name: tensor.detach().clone()
            for name, tensor in get_model_state_dict(
                reference.model,
                options=StateDictOptions(full_state_dict=True, cpu_offload=False),
            ).items()
        }
        interrupted_args = replace(training_args, output_dir=str(tmp_path / "interrupted"), train_iters=2)
        interrupted = GeneratedFinetuneTrainer(interrupted_args, model_configuration, data_configuration)
        interrupted.train()
        resumed = GeneratedFinetuneTrainer(
            replace(interrupted_args, resume=True, train_iters=3),
            model_configuration,
            data_configuration,
        )
        resumed.train()
        resumed_weights = get_model_state_dict(
            resumed.model,
            options=StateDictOptions(full_state_dict=True, cpu_offload=False),
        )
        assert set(resumed_weights) == set(reference_weights)
        for name, tensor in resumed_weights.items():
            torch.testing.assert_close(tensor, reference_weights[name], rtol=0, atol=0)
        assert resumed.completed_steps == 3
        assert resumed.engine.completed_steps == 3
        assert resumed.engine.successful_steps == 3
        assert resumed.engine.closed
        assert distributed.is_initialized()
    finally:
        distributed.destroy_process_group()
