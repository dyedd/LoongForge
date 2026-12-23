# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""GR00T sampling and replay preserve density and module ownership."""

from __future__ import annotations

import json
from datetime import timedelta
from math import isfinite
from pathlib import Path

import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from gr00t_rl_fixtures import checkpoint_policy, model_inputs
from loongforge.engines.torch.runner import TorchEngine
from loongforge.models.embodied.rl.interface import (
    ObservationBatch,
    ReplayRequest,
    ReplayResult,
    SampleResult,
    SupervisedRequest,
    SupervisedResult,
    VelocityRequest,
)
from loongforge.models.embodied.rl.readout import FlowReadoutConfig
from loongforge.training.torch_args import TrainingArgs


@pytest.mark.parametrize("version", ["6", "7"])
@pytest.mark.parametrize("compute_dtype", [torch.float32, torch.bfloat16])
def test_nested_fsdp_outputs_keep_supervised_and_replay_gradients(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str, compute_dtype: torch.dtype
) -> None:
    """Nested model outputs must restore sharded parameters before backward."""
    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version=version, dtype=compute_dtype)
    engine = TorchEngine(
        TrainingArgs(
            distributed_strategy="fsdp",
            dtype="float32" if compute_dtype == torch.float32 else "bfloat16",
            fsdp_wrap_modules=["TinyBackbone", "DiT", "FlowRLReadout"],
            lr_base=0.01,
            lr_decay_style="constant",
            lr_warmup_iters=0,
        ),
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=60),
    )
    try:
        engine.setup(policy)
        inputs = {
            **model_inputs(),
            "action": torch.randn(2, 6, 9),
            "action_mask": torch.ones(2, 6, 9),
        }
        engine.zero_grad()
        for micro_batch in range(2):
            with engine.before_micro_batch(is_last=micro_batch == 1):
                supervised = engine.forward({"batch": SupervisedRequest(inputs=inputs)})
                assert isinstance(supervised, SupervisedResult)
                engine.backward(supervised.loss / 2)
        gradient_norm, _ = engine.optimizer_step()
        assert isfinite(gradient_norm) and gradient_norm > 0
        supervised_weights = {
            name: tensor.detach().clone()
            for name, tensor in engine.export_weights(cpu_offload=False, full_state_dict=True).items()
        }
        engine.zero_grad()
        with torch.no_grad():
            sample = engine.forward(
                {"batch": ObservationBatch(inputs=model_inputs(), mode="train", compute_values=True)}
            )
        assert isinstance(sample, SampleResult)
        replay = engine.forward({"batch": ReplayRequest(inputs=sample.record, compute_values=True)})
        assert isinstance(replay, ReplayResult)
        torch.testing.assert_close(replay.logprobs, sample.logprobs, rtol=0, atol=0)
        engine.backward(-replay.logprobs.mean() + replay.values.float().square().mean())
        gradient_norm, _ = engine.optimizer_step()
        assert isfinite(gradient_norm) and gradient_norm > 0
        updated_weights = engine.export_weights(cpu_offload=False, full_state_dict=True)
        assert any(
            not torch.equal(tensor, supervised_weights[name])
            for name, tensor in updated_weights.items()
            if ".rl_readout.value_head." in name
        )
    finally:
        engine.close()


@pytest.mark.parametrize("version", ["6", "7"])
@pytest.mark.parametrize("joint_logprob", [False, True])
def test_real_sample_matches_replay_and_gradient(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str, joint_logprob: bool
) -> None:
    torch.manual_seed(20)
    policy, original_weights = checkpoint_policy(monkeypatch, tmp_path, version=version, joint_logprob=joint_logprob)
    policy.train()
    inputs = model_inputs()
    with torch.no_grad():
        sample = policy(ObservationBatch(inputs=inputs, mode="train", compute_values=True))
    replay = policy(
        ReplayRequest(
            inputs=sample.record,
            compute_values=True,
        )
    )
    assert sample.actions.shape == (2, 6, 9)
    assert sample.record["chains"].shape == (2, 5, 6, 9)
    assert replay.logprobs.shape == (2, 3, 4)
    assert replay.logprobs.dtype == torch.float32
    torch.testing.assert_close(sample.logprobs, replay.logprobs, rtol=0, atol=0)
    torch.testing.assert_close(sample.values, replay.values, rtol=0, atol=0)
    assert replay.values.shape == (2, 1)
    assert replay.values.dtype == torch.float32
    assert torch.isfinite(replay.logprobs).all()
    loss = replay.logprobs.mean() + replay.values.mean()
    loss.backward()
    assert policy.model.action_head.action_decoder.layer2.W.grad is not None
    assert any(parameter.grad is not None for parameter in policy.model.action_head.rl_readout.value_head.parameters())
    weights = policy.state_dict()
    for name, tensor in original_weights.items():
        torch.testing.assert_close(weights[f"model.{name}"], tensor, rtol=0, atol=0)
    assert len(list(policy.named_parameters(remove_duplicate=False))) == len(list(policy.named_parameters()))
    assert not any("parent_model" in name for name in weights)


@pytest.mark.parametrize("version", ["6", "7"])
def test_rl_uses_checkpoint_wrapped_root_and_action_head(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str
) -> None:
    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version=version)
    inputs = model_inputs()
    with torch.no_grad():
        sample = policy(ObservationBatch(inputs=inputs, mode="train"))
    calls: list[str] = []
    policy.register_forward_pre_hook(lambda module, arguments: calls.append("policy"))
    policy.model.register_forward_pre_hook(lambda module, arguments: calls.append("model"))
    policy.model.action_head = checkpoint_wrapper(policy.model.action_head)
    policy.model.action_head.register_forward_pre_hook(lambda module, arguments: calls.append("action_head"))
    policy.model.backbone = checkpoint_wrapper(policy.model.backbone)
    policy.model.backbone.register_forward_pre_hook(lambda module, arguments: calls.append("backbone"))
    policy.model = checkpoint_wrapper(policy.model)
    policy.model.register_forward_pre_hook(lambda module, arguments: calls.append("checkpoint"))
    replay = policy(ReplayRequest(inputs=sample.record))
    assert calls == ["policy", "checkpoint", "model", "backbone", "action_head"]
    replay.logprobs.mean().backward()
    assert calls.count("model") > 1
    assert calls.count("action_head") > 1


@pytest.mark.parametrize("version", ["6", "7"])
def test_supervised_and_nft_use_existing_action_network(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str
) -> None:
    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version=version)
    inputs = model_inputs()
    actions = torch.randn(2, 6, 9)
    supervised = policy(
        SupervisedRequest(inputs={**inputs, "action": actions, "action_mask": torch.ones_like(actions)})
    )
    assert supervised.loss.ndim == 0
    supervised.loss.backward()
    policy.zero_grad(set_to_none=True)
    velocity = policy(
        VelocityRequest(inputs=inputs, x_t=actions, timesteps=torch.tensor([800, 500]), compute_values=True)
    )
    assert velocity.velocity.shape == (2, 6, 9)
    velocity.velocity.square().mean().backward()
    assert policy.model.action_head.action_decoder.layer2.W.grad is not None


@pytest.mark.parametrize("version", ["6", "7"])
def test_missing_values_and_entropy_are_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str) -> None:
    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version=version, add_value_head=False)
    inputs = model_inputs()
    sample = policy(ObservationBatch(inputs=inputs, mode="train"))
    assert sample.values is None
    assert not policy.rl_capabilities.values
    with pytest.raises(NotImplementedError, match="value head"):
        policy(ObservationBatch(inputs=inputs, mode="train", compute_values=True))
    with pytest.raises(NotImplementedError, match="entropy"):
        policy(
            ReplayRequest(
                inputs=sample.record,
                compute_entropy=True,
            )
        )
    evaluation = policy(ObservationBatch(inputs=inputs, mode="eval"))
    assert evaluation.logprobs is None


@pytest.mark.parametrize("noise_method", ["reinflow", "unknown"])
def test_unsupported_noise_has_no_fabricated_density(noise_method: str) -> None:
    with pytest.raises(ValueError):
        FlowReadoutConfig.model_validate({"noise_method": noise_method})


@pytest.mark.parametrize("version", ["6", "7"])
def test_cpu_autocast_preserves_value_dtype_and_replay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str
) -> None:
    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version=version)
    inputs = model_inputs()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with torch.no_grad():
            sample = policy(ObservationBatch(inputs=inputs, mode="train", compute_values=True))
        replay = policy(ReplayRequest(inputs=sample.record, compute_values=True))
    assert sample.values.dtype == torch.bfloat16
    assert replay.values.dtype == torch.bfloat16
    assert replay.logprobs.dtype == torch.float32
    torch.testing.assert_close(sample.logprobs, replay.logprobs, rtol=0, atol=0)
    torch.testing.assert_close(sample.values, replay.values, rtol=0, atol=0)


@pytest.mark.parametrize("version", ["6", "7"])
def test_joint_replay_uses_recorded_steps_and_initial_density(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str
) -> None:
    from dataclasses import replace

    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version=version, joint_logprob=True)
    sampling_config = replace(
        policy.rl_model_config, model_options={**policy.rl_model_config.model_options, "num_inference_timesteps": 3}
    )
    sampling_policy = type(policy).from_rl_config(sampling_config)
    sampling_policy.post_fsdp_wrap(device=torch.device("cpu"), compute_dtype=torch.float32)
    sample = sampling_policy(ObservationBatch(inputs=model_inputs(), mode="train"))
    replay = policy(ReplayRequest(inputs=sample.record))
    assert sample.record["chains"].shape[1] == 4
    assert sample.record["denoise_inds"].shape[1] == 3
    torch.testing.assert_close(sample.logprobs, replay.logprobs, rtol=0, atol=0)
    single_config = replace(
        policy.rl_model_config, readout_options={**policy.rl_model_config.readout_options, "joint_logprob": False}
    )
    single_policy = type(policy).from_rl_config(single_config)
    single_policy.post_fsdp_wrap(device=torch.device("cpu"), compute_dtype=torch.float32)
    prior = torch.distributions.Normal(0.0, 1.0).log_prob(sample.record["chains"][:, 0, :3, :4])
    density_terms = [prior]
    for step in range(3):
        density_terms.append(
            single_policy(ReplayRequest(inputs={**sample.record, "denoise_inds": torch.full((2, 1), step)})).logprobs
        )
    torch.testing.assert_close(replay.logprobs, torch.stack(density_terms, dim=1).mean(dim=1), rtol=0, atol=1e-6)


@pytest.mark.parametrize("version", ["6", "7"])
@pytest.mark.parametrize("history_length", [1, 2])
def test_standalone_prepared_batch_keeps_sft_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str, history_length: int
) -> None:
    from loongforge.data.embodied.gr00t_n1_6.transforms.gr00t_collator import GrootN1d6PreparedBatch
    from loongforge.data.embodied.gr00t_n1_7.transforms.gr00t_collator import GrootN1d7PreparedBatch

    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version=version, history_length=history_length)
    inputs = model_inputs(history_length=history_length)
    batch_class = GrootN1d6PreparedBatch if version == "6" else GrootN1d7PreparedBatch
    actions = torch.randn(2, 6, 9)
    batch = batch_class(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        state=inputs["state"],
        actions=actions,
        action_mask=torch.ones_like(actions),
        embodiment_id=inputs["embodiment_id"],
    )
    loss, metrics = policy(batch)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert set(metrics) == {"action_loss"}
    loss.backward()
    assert policy.model.action_head.action_decoder.layer2.W.grad is not None


@pytest.mark.parametrize("version", ["6", "7"])
def test_released_checkpoint_metadata_and_dit_flags_load_real_weights(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str
) -> None:
    policy, original_weights = checkpoint_policy(monkeypatch, tmp_path, version=version)
    configuration = json.loads((tmp_path / "config.json").read_text())
    metadata = {
        "caption_file_path": "",
        "distillation_teacher_path": None,
        "random_history_crop": False,
        "rtc_frozen_steps": 0,
        "rtc_overlap_steps": 1,
        "rtc_ramp_rate": 1.0,
        "start_from_pretrained": True,
        "state_gaussian_noise_std": 0.0,
        "tune_linear": False,
        "use_future_tokens": False,
    }
    configuration.update(metadata)
    configuration["diffusion_model_cfg"]["use_mixed_attention"] = False
    configuration["diffusion_model_cfg"]["compute_dtype"] = "float32"
    configuration["diffusion_model_cfg"]["_target_"] = "gr00t.model.modules.DiT"
    (tmp_path / "config.json").write_text(json.dumps(configuration))
    rebuilt = type(policy).from_rl_config(policy.rl_model_config)
    for name, value in metadata.items():
        assert rebuilt.config.checkpoint_metadata[name] == value
    assert (
        rebuilt.config.checkpoint_metadata["diffusion_model_cfg"]["_target_"]
        == configuration["diffusion_model_cfg"]["_target_"]
    )
    for name, tensor in original_weights.items():
        torch.testing.assert_close(rebuilt.state_dict()[f"model.{name}"], tensor, rtol=0, atol=0)
    configuration["diffusion_model_cfg"]["use_mixed_attention"] = True
    (tmp_path / "config.json").write_text(json.dumps(configuration))
    with pytest.raises(ValueError, match="mixed attention"):
        type(policy).from_rl_config(policy.rl_model_config)


@pytest.mark.parametrize("version", ["6", "7"])
@pytest.mark.parametrize(
    "option_name,invalid_value",
    [("num_layers", "2"), ("attention_bias", 1), ("dropout", 1.0), ("unmapped_flag", True)],
)
def test_checkpoint_rejects_invalid_dit_options_before_model_construction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    version: str,
    option_name: str,
    invalid_value: str | int | float | bool,
) -> None:
    import json

    from pydantic import ValidationError

    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version=version)
    configuration = json.loads((tmp_path / "config.json").read_text())
    configuration["diffusion_model_cfg"][option_name] = invalid_value
    (tmp_path / "config.json").write_text(json.dumps(configuration))
    with pytest.raises(ValidationError, match=option_name):
        type(policy).from_rl_config(policy.rl_model_config)
