# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Check model construction, capability declarations and parameter materialization."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from loongforge.models.catalog import get_config_path
from loongforge.models.embodied.registry import MODEL_REGISTRY, build_rl_model, resolve_model_recipe
from loongforge.models.embodied.rl.interface import (
    RLCapabilities,
    RLModelConfig,
    RLPolicyMixin,
)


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
