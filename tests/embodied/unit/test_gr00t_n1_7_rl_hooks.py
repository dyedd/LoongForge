# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""GR00T-N1.7 honors history, environment width, and VL dropout state."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from gr00t_rl_fixtures import checkpoint_policy, model_inputs
from loongforge.data.embodied.gr00t_n1_7.transforms.gr00t_collator import prepare_gr00t_n1_7_instruction
from loongforge.models.embodied.rl.interface import ObservationBatch, ReplayRequest, VelocityRequest


@pytest.mark.parametrize("frozen_vl", [False, True])
@pytest.mark.parametrize("version", ["6", "7"])
def test_full_head_dropout_and_frozen_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, frozen_vl: bool, version: str
) -> None:
    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version=version, history_length=2, frozen_vl=frozen_vl)
    policy.train()
    inputs = model_inputs(history_length=2)
    with torch.no_grad():
        sample = policy(ObservationBatch(inputs=inputs, mode="train", compute_values=True))
    request = ReplayRequest(inputs=sample.record, compute_values=True)
    torch.manual_seed(11)
    first = policy(request)
    torch.manual_seed(22)
    second = policy(request)
    torch.testing.assert_close(first.logprobs, second.logprobs, rtol=0, atol=0)
    torch.testing.assert_close(first.values, second.values, rtol=0, atol=0)
    assert not any(isinstance(module, nn.Dropout) for module in policy.model.action_head.modules())
    if frozen_vl:
        if version == "7":
            assert not policy.model.action_head.vl_self_attention.training
        assert not policy.model.action_head.vlln.training
    assert policy.config.state_history_length == 2
    assert policy.config.action_horizon == 6
    assert policy.config.max_action_dim == 9
    assert first.logprobs.shape == (2, 3, 4)


def test_dropout_option_does_not_disable_meta_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version="7", disable_dropout=False)
    assert any(isinstance(module, nn.Dropout) for module in policy.model.action_head.vl_self_attention.modules())
    policy.model.action_head.register_buffer("unmaterialized", torch.ones(1, device="meta"))
    with pytest.raises(RuntimeError, match="unmaterialized"):
        policy.post_fsdp_wrap(device=torch.device("cpu"), compute_dtype=torch.float32)


def test_joint_replay_rejects_missing_recorded_step(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version="7", joint_logprob=True)
    inputs = model_inputs()
    sample = policy(ObservationBatch(inputs=inputs, mode="train"))
    with pytest.raises(ValueError, match="density convention"):
        policy(ReplayRequest(inputs={**sample.record, "denoise_inds": sample.record["denoise_inds"][:, :1]}))


def test_nested_checkpoint_flags_and_real_weight_load(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import json

    policy, original_weights = checkpoint_policy(monkeypatch, tmp_path, version="7", history_length=2)
    configuration = json.loads((tmp_path / "config.json").read_text())
    backbone_fields = {
        "model_name",
        "backbone_model_type",
        "backbone_embedding_dim",
        "select_layer",
        "tune_llm",
        "tune_visual",
        "use_flash_attention",
        "load_bf16",
        "tune_top_llm_layers",
        "backbone_trainable_params_fp32",
    }
    native = {
        "model_type": "Gr00tN1d7",
        "backbone_cfg": {name: value for name, value in configuration.items() if name in backbone_fields},
        "action_head_cfg": {
            name: value for name, value in configuration.items() if name not in backbone_fields and name != "model_type"
        },
    }
    native["backbone_cfg"]["_target_"] = "gr00t.model.modules.Qwen3Backbone"
    native["backbone_cfg"]["model_type"] = "qwen3_vl"
    native["backbone_cfg"]["hidden_size"] = 24
    native["backbone_cfg"]["text_config"] = {"rope_theta": 1000000.0}
    native["action_head_cfg"]["_target_"] = "gr00t.model.gr00t_n1d7.Gr00tN1d7ActionHead"
    native["action_head_cfg"]["diffusion_model_cfg"]["cross_attention_dim"] = 8
    native["action_head_cfg"]["apply_sincos_state_encoding"] = True
    native["action_head_cfg"]["use_relative_action"] = False
    native["action_head_cfg"]["formalize_language"] = False
    native["action_head_cfg"]["strict_action_padding_mask"] = True
    native["action_head_cfg"]["rtc_overlap_steps"] = 1
    native["action_head_cfg"]["tune_linear"] = False
    (tmp_path / "config.json").write_text(json.dumps(native))
    rebuilt = type(policy).from_rl_config(policy.rl_model_config)
    assert rebuilt.config.action_horizon == 6
    assert rebuilt.config.state_history_length == 2
    assert rebuilt.config.hidden_size == 8
    assert rebuilt.config.backbone_model_type == "qwen"
    assert rebuilt.config.checkpoint_metadata["backbone"]["hidden_size"] == 24
    assert rebuilt.config.checkpoint_metadata["action_head"]["rtc_overlap_steps"] == 1
    assert rebuilt.config.strict_action_padding_mask
    assert rebuilt.config.processor_config.apply_sincos_state_encoding
    assert not rebuilt.config.processor_config.use_relative_action
    assert (
        prepare_gr00t_n1_7_instruction(
            "Move NOW!", formalize_language=rebuilt.config.processor_config.formalize_language
        )
        == "Move NOW!"
    )
    assert rebuilt.config.checkpoint_metadata["backbone"]["_target_"] == native["backbone_cfg"]["_target_"]
    for name, tensor in original_weights.items():
        torch.testing.assert_close(rebuilt.state_dict()[f"model.{name}"], tensor, rtol=0, atol=0)
    native["action_head_cfg"]["unknown_structure_flag"] = True
    (tmp_path / "config.json").write_text(json.dumps(native))
    with pytest.raises(ValueError, match="unknown_structure_flag"):
        type(policy).from_rl_config(policy.rl_model_config)


def test_strict_rl_masks_exclude_padded_action_and_vl_inputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version="7")
    policy.config.strict_action_padding_mask = True
    policy.config.strict_vl_padding_mask = True
    inputs = model_inputs()
    inputs["attention_mask"][:, -1] = 0
    actions = torch.randn(2, 6, 9)
    first = policy(VelocityRequest(inputs=inputs, x_t=actions, timesteps=torch.tensor([500, 500])))
    changed = {name: tensor.clone() for name, tensor in inputs.items()}
    changed["input_ids"][:, -1] = 12
    changed_actions = actions.clone()
    changed_actions[:, 3:] = 100
    changed_actions[:, :, 4:] = 100
    second = policy(VelocityRequest(inputs=changed, x_t=changed_actions, timesteps=torch.tensor([500, 500])))
    torch.testing.assert_close(first.velocity, second.velocity, rtol=0, atol=0)


def test_checkpoint_rejects_invalid_vl_self_attention_options(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import json

    from pydantic import ValidationError

    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version="7")
    configuration = json.loads((tmp_path / "config.json").read_text())
    configuration["vl_self_attention_cfg"]["num_layers"] = "1"
    (tmp_path / "config.json").write_text(json.dumps(configuration))
    with pytest.raises(ValidationError, match="num_layers"):
        type(policy).from_rl_config(policy.rl_model_config)


def test_gr00t_n1_7_rollout_compile_block_types_zero_graph_breaks_and_parity() -> None:
    import copy

    from loongforge.models.embodied.gr00t_n1_7.modeling_gr00t_n1_7 import GrootN1d7Policy
    from loongforge.models.embodied.gr00t_n1_7.modules.dit import (
        AlternateVLDiT,
        SelfAttentionTransformer,
    )
    from loongforge.models.embodied.rl.interface import RLPolicyMixin

    assert RLPolicyMixin.rollout_compile_block_types == ()
    assert GrootN1d7Policy.rollout_compile_block_types == (
        AlternateVLDiT,
        SelfAttentionTransformer,
    )

    torch.manual_seed(101)
    dit = AlternateVLDiT(
        num_attention_heads=2,
        attention_head_dim=4,
        output_dim=8,
        num_layers=2,
        dropout=0.0,
        final_dropout=False,
        norm_type="ada_norm",
        interleave_self_attention=True,
        cross_attention_dim=8,
    ).eval()
    compiled_dit = copy.deepcopy(dit)
    compiled_dit.forward = torch.compile(compiled_dit.forward, mode="default", dynamic=False)

    hidden_states = torch.randn(2, 6, 8)
    encoder_hidden_states = torch.randn(2, 10, 8)
    timesteps = torch.tensor([10, 20], dtype=torch.long)
    image_mask = torch.zeros(2, 10, dtype=torch.bool)
    image_mask[:, :4] = True
    backbone_attention_mask = torch.ones(2, 10, dtype=torch.bool)

    torch._dynamo.reset()
    dit_explanation = torch._dynamo.explain(dit)(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        timestep=timesteps,
        encoder_attention_mask=backbone_attention_mask,
        return_all_hidden_states=False,
        image_mask=image_mask,
        backbone_attention_mask=backbone_attention_mask,
        attention_mask=None,
        use_encoder_attention_mask=False,
    )
    assert dit_explanation.graph_break_count == 0
    assert dit_explanation.graph_count == 1

    with torch.no_grad():
        eager_dit_out = dit(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timesteps,
            encoder_attention_mask=backbone_attention_mask,
            return_all_hidden_states=False,
            image_mask=image_mask,
            backbone_attention_mask=backbone_attention_mask,
            attention_mask=None,
            use_encoder_attention_mask=False,
        )
        compiled_dit_out = compiled_dit(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timesteps,
            encoder_attention_mask=backbone_attention_mask,
            return_all_hidden_states=False,
            image_mask=image_mask,
            backbone_attention_mask=backbone_attention_mask,
            attention_mask=None,
            use_encoder_attention_mask=False,
        )
    torch.testing.assert_close(compiled_dit_out, eager_dit_out, rtol=1e-4, atol=1e-4)

    sat = SelfAttentionTransformer(
        num_attention_heads=2,
        attention_head_dim=4,
        output_dim=8,
        num_layers=2,
        dropout=0.0,
        final_dropout=False,
    ).eval()
    compiled_sat = copy.deepcopy(sat)
    compiled_sat.forward = torch.compile(compiled_sat.forward, mode="default", dynamic=False)

    torch._dynamo.reset()
    sat_explanation = torch._dynamo.explain(sat)(encoder_hidden_states)
    assert sat_explanation.graph_break_count == 0
    assert sat_explanation.graph_count == 1

    with torch.no_grad():
        eager_sat_out = sat(encoder_hidden_states)
        compiled_sat_out = compiled_sat(encoder_hidden_states)
    torch.testing.assert_close(compiled_sat_out, eager_sat_out, rtol=1e-4, atol=1e-4)


def test_gr00t_n1_7_pure_bf16_forward_preserves_bf16_without_fp32_roundtrip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from dataclasses import replace

    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version="7", dtype=torch.bfloat16)
    pure_bf16_config = replace(
        policy.rl_model_config,
        model_options={
            **policy.rl_model_config.model_options,
            "load_bf16": True,
            "backbone_trainable_params_fp32": False,
        },
        torch_dtype=torch.bfloat16,
    )
    pure_bf16_policy = type(policy).from_rl_config(pure_bf16_config)
    assert not pure_bf16_policy.preserve_param_dtype
    pure_bf16_policy.to(dtype=torch.bfloat16)

    seen_vlln_dtypes: list[torch.dtype] = []

    def record_vlln_input(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        seen_vlln_dtypes.append(inputs[0].dtype)

    hook = pure_bf16_policy.model.action_head.vlln.register_forward_pre_hook(record_vlln_input)
    try:
        inputs = model_inputs()
        with torch.no_grad():
            sample = pure_bf16_policy(ObservationBatch(inputs=inputs, mode="train", compute_values=True))
    finally:
        hook.remove()
    assert seen_vlln_dtypes == [torch.bfloat16]
    assert sample.actions.dtype == torch.bfloat16
