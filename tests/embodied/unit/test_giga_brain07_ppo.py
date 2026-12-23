# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from loongforge.data.embodied.giga_brain07.transforms.data_configuration_giga_brain07 import GigaBrain07DataConfig
from loongforge.evaluation.embodied.servers.loongforge_policy import load_dataset_stats
from loongforge.models.catalog import get_config_path
from loongforge.models.embodied.giga_brain07.giga_brain07_processor import validate_and_select_giga_brain_stats
from loongforge.models.embodied.giga_brain07.model_configuration_giga_brain07 import GigaBrain07ModelConfig
from loongforge.models.embodied.registry import resolve_model_recipe


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("missing", "dataset_statistics_path"),
        ("wrong_embodiment", "observation.state and embodiment 1"),
        ("missing_quantile", "action and embodiment 1"),
        ("different_widths", "matching nonempty"),
        ("stationary", "action_dim=16"),
        ("body_moving", "action_dim=20"),
        ("robot_moving", "action_dim=20"),
        ("broadcast_scalar", "32 finite entries"),
        ("nonfinite", "20 finite entries"),
        ("inverted_quantiles", "normalization range"),
    ],
)
def test_giga_brain_rejects_invalid_statistics_before_loading_weights(tmp_path: Path, case: str, error: str) -> None:
    path = tmp_path / "stats.json"
    state = {"q01": [-1.0] * 32, "q99": [1.0] * 32}
    action = {"q01": [-1.0] * 32, "q99": [1.0] * 32}
    if case == "missing_quantile":
        del action["q99"]
    if case == "different_widths":
        action["q01"] = [-1.0] * 20
    if case == "broadcast_scalar":
        action = {"q01": [-1.0], "q99": [1.0]}
    if case == "nonfinite":
        state["q01"][0] = float("nan")
    if case == "inverted_quantiles":
        action["q99"][0] = -2.0
    embodiment = "0" if case == "wrong_embodiment" else "1"
    fields = {"observation.state": {embodiment: state}, "action": {embodiment: action}}
    path.write_text(json.dumps({"norm_stats": fields}), encoding="utf-8")

    recipe = OmegaConf.load(get_config_path(resolve_model_recipe("giga_brain07")))
    model_overrides = {"is_" + case: True} if case in ("body_moving", "robot_moving") else {}
    model_cfg: GigaBrain07ModelConfig = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(GigaBrain07ModelConfig), recipe.model, model_overrides)
    )
    data_cfg: GigaBrain07DataConfig = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(GigaBrain07DataConfig), recipe.data)
    )
    statistics = load_dataset_stats("" if case == "missing" else str(path))

    with pytest.raises(ValueError, match=error):
        validate_and_select_giga_brain_stats(
            statistics,
            delta_mask=data_cfg.delta_mask,
            max_action_dim=model_cfg.max_action_dim,
            embodiment_id=int(data_cfg.embodiment_id),
            use_quantiles=data_cfg.use_quantiles,
            is_robot_moving=model_cfg.is_robot_moving,
            is_body_moving=model_cfg.is_body_moving,
            mask_unsupervised_action_dims_for_noise=data_cfg.mask_unsupervised_action_dims_for_noise,
            action_dim=22,
        )
