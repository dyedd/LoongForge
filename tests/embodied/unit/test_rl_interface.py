# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Check model construction, capability declarations and parameter materialization."""

from __future__ import annotations

import importlib
import inspect
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from loongforge.engines.torch.runner import TorchEngine, TorchTrainer
from loongforge.models.catalog import get_config_path
from loongforge.models.embodied.registry import MODEL_REGISTRY, build_rl_model, resolve_model_recipe
from loongforge.models.embodied.rl.interface import (
    RLCapabilities,
    RLModelConfig,
    RLPolicyMixin,
)
from loongforge.training.torch_args import TrainingArgs


@pytest.mark.parametrize("tensor_kind", ["parameter", "buffer"])
def test_finalize_rejects_meta_tensors(tensor_kind: str) -> None:
    policy = RLPolicyMixin()
    if tensor_kind == "parameter":
        policy.register_parameter("unmaterialized", nn.Parameter(torch.ones(1, device="meta")))
    else:
        policy.register_buffer("unmaterialized", torch.ones(1, device="meta"))
    with pytest.raises(RuntimeError, match="unmaterialized"):
        policy.post_fsdp_wrap(device=torch.device("cpu"), compute_dtype=torch.float32)


def test_registered_standalone_model_does_not_claim_rl(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(MODEL_REGISTRY, "Standalone", nn.Linear)
    with pytest.raises(NotImplementedError, match="protocol"):
        build_rl_model(
            RLModelConfig(
                model_type="Standalone",
                checkpoint_path=tmp_path,
                env_action_dim=3,
                output_action_chunks=2,
                embodiment_tag="libero_sim",
                torch_dtype=torch.float32,
            )
        )


def test_recipe_selection_requires_an_unambiguous_embodied_model() -> None:
    assert resolve_model_recipe("Gr00tN1d6") == resolve_model_recipe("gr00t_n1_6")
    assert resolve_model_recipe("cosmos3").model_family == "cosmos3"
    assert resolve_model_recipe("lingbot_va_libero").model_family == "lingbot_va"
    with pytest.raises(ValueError, match="lingbot_va_robotwin"):
        resolve_model_recipe("lingbot_va")


def test_rl_construction_does_not_require_ppo_operations(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class SupervisedOnly(RLPolicyMixin):
        @classmethod
        def from_rl_config(cls, config: RLModelConfig) -> "SupervisedOnly":
            return cls()

        @property
        def rl_capabilities(self) -> RLCapabilities:
            return RLCapabilities(supervised=True)

    monkeypatch.setitem(MODEL_REGISTRY, "SupervisedOnly", SupervisedOnly)
    model = build_rl_model(
        RLModelConfig(
            model_type="SupervisedOnly",
            checkpoint_path=tmp_path,
            env_action_dim=3,
            output_action_chunks=2,
            embodiment_tag="libero_sim",
            torch_dtype=torch.float32,
        )
    )
    assert model.rl_capabilities == RLCapabilities(supervised=True)


@pytest.mark.parametrize("version", ["6", "7"])
def test_model_configuration_does_not_import_rl_execution(version: str) -> None:
    script = """
import importlib
import sys
from pathlib import Path
importlib.import_module(
    f"loongforge.models.embodied.gr00t_n1_{sys.argv[1]}.model_configuration_gr00t_n1_{sys.argv[1]}"
)
for module_name in (
    "loongforge.models.embodied.gr00t.action_head",
    "loongforge.models.embodied.rl.readout",
    "safetensors.torch",
    "transformers.feature_extraction_utils",
):
    assert module_name not in sys.modules, module_name
"""
    subprocess.run([sys.executable, "-c", script, version], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("version", ["6", "7"])
def test_standalone_model_recipe_retains_structured_configuration(version: str) -> None:
    module = importlib.import_module(
        f"loongforge.models.embodied.gr00t_n1_{version}.model_configuration_gr00t_n1_{version}"
    )
    model_class = module.GrootN1d6ModelConfig if version == "6" else module.GrootN1d7Config
    recipe_path = get_config_path(f"gr00t_n1_{version}")
    model_config = OmegaConf.merge(
        OmegaConf.structured(model_class),
        OmegaConf.load(recipe_path)["model"],
        OmegaConf.create({"state_history_length": 2, "diffusion_model_cfg": {"num_layers": 2}}),
    )
    rebuilt = OmegaConf.to_object(model_config)
    assert rebuilt.state_history_length == 2
    assert rebuilt.diffusion_model_cfg["num_layers"] == 2
    assert rebuilt.diffusion_model_cfg["output_dim"] == 1024


def test_optimizer_and_gr00t_package_exports_resolve_cleanly() -> None:
    """Package-level exports resolve to callable APIs without dead module references."""
    optimizer_pkg = importlib.import_module("loongforge.engines.torch.optimizer")
    for export_name in optimizer_pkg.__all__:
        exported = getattr(optimizer_pkg, export_name)
        assert callable(exported), f"{export_name} must be callable, got {type(exported)!r}"
        assert not inspect.ismodule(exported), f"{export_name} was shadowed by a submodule"

    for package_name, removed_name in (
        ("loongforge.models.embodied.gr00t_n1_6", "Gr00tN1d6RLHooks"),
        ("loongforge.models.embodied.gr00t_n1_7", "Gr00tN1d7RLHooks"),
    ):
        package = importlib.import_module(package_name)
        assert removed_name not in package.__all__
        for export_name in package.__all__:
            assert getattr(package, export_name) is not None


def test_torch_trainer_properties_stay_consistent_after_engine_bind() -> None:
    """After TorchEngine binds state, trainer getters and setters operate on engine state."""

    class _MinimalTrainer(TorchTrainer):
        def _build_model(self) -> nn.Module:
            return nn.Linear(2, 2)

        def _build_dataloaders(self) -> dict[str, torch.utils.data.DataLoader]:
            return {}

        def _train_forward(self, batch: object) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            raise NotImplementedError

        def _forward_backward(self) -> dict[str, float]:
            return {}

        def _backward_loss(
            self,
            loss: torch.Tensor,
            log_loss_dict: dict[str, torch.Tensor],
            log_dict: dict[str, float],
            grad_accum: int,
        ) -> None:
            raise NotImplementedError

        def _build_optimizer(self, model: nn.Module | None = None) -> torch.optim.Optimizer:
            return self._ensure_engine().build_optimizer(self._require_model(model))

        def _build_scheduler(
            self, optimizer: torch.optim.Optimizer | None = None
        ) -> torch.optim.lr_scheduler.LRScheduler:
            return self._ensure_engine().build_scheduler(self._require_optimizer(optimizer))

        def _clip_gradients(self, max_norm: float) -> float:
            return 0.0

        def _clean_nan_gradients(self) -> None:
            return None

        def _load_pretrained(self, path: str) -> None:
            return None

        def _handle_resume(self, path: str, step: int, epoch: int) -> None:
            return None

        def _freeze_modules(self, freeze_str: str) -> None:
            return None

        def _save_checkpoint(self) -> str | None:
            return None

        def _init_data_iterator(self, name: str) -> None:
            return None

        def _advance_epoch(self, name: str) -> None:
            return None

        def _fetch_batch(self, dl_name: str) -> object:
            raise NotImplementedError

    args = TrainingArgs(dtype="fp32", distributed_strategy="ddp", lr_decay_style="constant")
    engine = TorchEngine(args, device=torch.device("cpu"), rank=0, world_size=1, timeout=timedelta(seconds=30))
    try:
        trainer = _MinimalTrainer(args, None, None)
        trainer.engine = engine
        trainer.ctx = engine.context
        initial_model = nn.Linear(2, 2)
        engine.setup(initial_model)
        trainer._clear_staged_state()

        assert trainer.model is engine.model
        assert trainer.optimizer is engine.optimizer
        assert trainer.lr_scheduler is engine.scheduler
        assert trainer._staged_model is None
        assert trainer._staged_optimizer is None
        assert trainer._staged_lr_scheduler is None

        replacement_model = nn.Linear(2, 2)
        replacement_optimizer = torch.optim.SGD(replacement_model.parameters(), lr=0.01)
        replacement_scheduler = torch.optim.lr_scheduler.ConstantLR(replacement_optimizer, factor=1.0)
        trainer.model = replacement_model
        trainer.optimizer = replacement_optimizer
        trainer.lr_scheduler = replacement_scheduler
        trainer.completed_steps = 7

        assert trainer.model is replacement_model and engine.model is replacement_model
        assert trainer.optimizer is replacement_optimizer and engine.optimizer is replacement_optimizer
        assert trainer.lr_scheduler is replacement_scheduler and engine.scheduler is replacement_scheduler
        assert trainer.completed_steps == 7 and engine.completed_steps == 7
    finally:
        engine.close()
