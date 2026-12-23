# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Real-component integration tests for DreamZero Flow-SDE PPO hooks and TorchEngine export."""

from __future__ import annotations

import copy
import json
import os
import socket
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.multiprocessing as multiprocessing
from torch import nn

from loongforge.data.embodied.dreamzero.builder import (
    DreamZeroQ99Stats,
    decode_dreamzero_q99_actions,
    encode_dreamzero_libero_observation,
    load_dreamzero_q99_stats,
)
from loongforge.engines.torch.distributed.activation_checkpointing import apply_activation_checkpointing
from loongforge.engines.torch.runner import TorchEngine
from loongforge.models.catalog import get_config_path
from loongforge.models.embodied.dreamzero.model_configuration_dreamzero import DreamZeroConfig
from loongforge.models.embodied.dreamzero.modeling_dreamzero import (
    DreamZeroPolicy,
    extract_checkpoint_geometry,
    resolve_recipe_model_dict,
)
from loongforge.models.embodied.dreamzero.modules.causal_wan_model import (
    CausalWanAttentionBlock,
    CausalWanModel,
)
from loongforge.models.embodied.dreamzero.modules.wan_video_text_encoder import WanTextEncoder
from loongforge.models.embodied.dreamzero.rl_readout import build_sigma_schedule
from loongforge.models.embodied.registry import get_model_class
from loongforge.models.embodied.rl.interface import (
    ObservationBatch,
    ReplayRequest,
    ReplayResult,
    RLCapabilities,
    RLModelConfig,
    RLPolicyMixin,
    SampleResult,
)
from loongforge.training.torch_args import TrainingArgs


class SmallClipImageEncoder(nn.Module):
    """Lightweight real vision encoder producing [B, 257, 1280] CLIP features on CPU."""

    def __init__(self) -> None:
        super().__init__()
        self.stem: nn.Conv2d = nn.Conv2d(3, 16, kernel_size=4, stride=4)
        self.proj: nn.Linear = nn.Linear(16, 1280)

    def encode_image(self, videos: torch.Tensor) -> torch.Tensor:
        # videos: [B, 1, C, H, W]
        frames = videos[:, 0]
        feat = self.stem(frames).mean(dim=(2, 3))
        tokens = self.proj(feat).unsqueeze(1).expand(-1, 257, -1)
        return tokens.contiguous()


class SmallVideoVAE(nn.Module):
    """Lightweight real 3D VAE encoder with spatial stride 16 matching WanVideoVAE38 geometry."""

    def __init__(self, z_dim: int = 4) -> None:
        super().__init__()
        self.batch_encode: bool = True
        self.encoder: nn.Conv3d = nn.Conv3d(3, z_dim, kernel_size=(1, 16, 16), stride=(1, 16, 16))

    def encode(
        self,
        videos: torch.Tensor,
        tiled: bool = False,
        tile_size: tuple[int, int] = (34, 34),
        tile_stride: tuple[int, int] = (18, 16),
    ) -> torch.Tensor:
        _ = (tiled, tile_size, tile_stride)
        return self.encoder(videos)


class DeterministicWordTokenizer:
    """Real deterministic tokenizer satisfying PromptTokenizer without external downloads."""

    def __call__(
        self,
        text: list[str],
        *,
        return_tensors: str,
        padding: str,
        truncation: bool,
        max_length: int,
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt" and padding == "max_length" and truncation
        input_ids = torch.zeros((len(text), max_length), dtype=torch.long)
        attention_mask = torch.zeros((len(text), max_length), dtype=torch.long)
        for row_idx, prompt in enumerate(text):
            words = prompt.split()[:max_length]
            for col_idx, word in enumerate(words):
                input_ids[row_idx, col_idx] = (sum(ord(ch) for ch in word) % 61) + 1
                attention_mask[row_idx, col_idx] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def write_test_metadata(directory: Path, *, state_dim: int = 8, action_dim: int = 7) -> Path:
    metadata_dir = directory / "experiment_cfg"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = metadata_dir / "metadata.json"
    metadata = {
        "libero_sim": {
            "statistics": {
                "state": {
                    "state": {
                        "q01": [-1.0] * state_dim,
                        "q99": [1.0] * state_dim,
                    }
                },
                "action": {
                    "actions": {
                        "q01": [-0.5] * action_dim,
                        "q99": [0.5] * action_dim,
                    }
                },
            }
        }
    }
    metadata_path.write_text(json.dumps(metadata))
    return metadata_path


def build_small_dreamzero_policy(
    tmp_path: Path,
    *,
    joint_logprob: bool = False,
    detach_critic_input: bool = True,
    add_value_head: bool = True,
    num_steps: int = 4,
    ignore_last: bool = False,
    seed: int = 17,
) -> DreamZeroPolicy:
    torch.manual_seed(seed)
    metadata_path = write_test_metadata(tmp_path)

    config = DreamZeroConfig(
        backbone_variant="wan22_5b",
        model_dtype="float32",
        num_frames=5,
        action_horizon=4,
        n_action_steps=4,
        num_frame_per_block=2,
        num_action_per_block=4,
        num_state_per_block=1,
        max_chunk_size=4,
        max_state_dim=12,
        max_action_dim=10,
        dit_action_state_hidden_size=16,
        text_len=8,
        attention_backend="torch",
        compile_causal_attention=True,
        compile_causal_attention_block=True,
        prompt_emb_cache="gpu",
        batch_vae_encode=True,
        skip_init_weights=False,
    )
    # Override post-init preset spatial target to compact 32x64 (stride 16 -> 2x4 latent -> frame_seqlen=2).
    config.target_video_height = 32
    config.target_video_width = 64
    config.backbone_frame_seqlen = 2

    text_encoder = WanTextEncoder(
        vocab=64,
        dim=16,
        dim_attn=16,
        dim_ffn=32,
        num_heads=2,
        num_layers=1,
        num_buckets=8,
        shared_pos=False,
        dropout=0.0,
    )
    image_encoder = SmallClipImageEncoder()
    vae = SmallVideoVAE(z_dim=4)
    dit = CausalWanModel(
        model_type="ti2v",
        patch_size=(1, 2, 2),
        frame_seqlen=2,
        text_len=8,
        in_dim=4,
        dim=24,
        ffn_dim=48,
        freq_dim=16,
        text_dim=16,
        out_dim=4,
        num_heads=2,
        num_layers=2,
        max_chunk_size=4,
        num_frame_per_block=2,
        action_dim=10,
        max_state_dim=12,
        max_num_embodiments=1,
        hidden_size=16,
        num_action_per_block=4,
        num_state_per_block=1,
        concat_first_frame_latent=False,
        attention_backend="torch",
        performance_options={"compile_causal_attention_block": True},
    )

    policy = DreamZeroPolicy(
        config=config,
        text_encoder=text_encoder,
        image_encoder=image_encoder,
        vae=vae,
        model=dit,
    )
    rl_config = RLModelConfig(
        model_type="dreamzero",
        checkpoint_path=tmp_path,
        env_action_dim=7,
        output_action_chunks=4,
        embodiment_tag="libero_sim",
        torch_dtype=torch.float32,
        num_steps=num_steps,
        dataset_statistics_path=str(metadata_path),
        readout_options={
            "noise_method": "flow_sde",
            "noise_level": 0.5,
            "sigma_shift": 5.0,
            "ignore_last": ignore_last,
            "joint_logprob": joint_logprob,
            "add_value_head": add_value_head,
            "value_use_state": True,
            "detach_critic_input": detach_critic_input,
        },
    )
    policy.initialize_rl(rl_config)
    return policy


def build_batched_libero_obs_batch(
    policy: DreamZeroPolicy,
    state_stats: DreamZeroQ99Stats,
    *,
    batch_size: int = 2,
) -> ObservationBatch:
    torch.manual_seed(101)
    images = [
        [
            torch.randint(0, 256, (32, 32, 3), dtype=torch.uint8),
            torch.randint(0, 256, (32, 32, 3), dtype=torch.uint8),
        ]
        for _ in range(batch_size)
    ]
    instructions = [
        "pick up the black bowl",
        "put the mug on the plate next to the cabinet",
    ][:batch_size]
    state = torch.linspace(-0.5, 0.5, batch_size * 8, dtype=torch.float32).reshape(batch_size, 8)
    inputs = encode_dreamzero_libero_observation(
        images=images,
        instructions=instructions,
        state=state,
        tokenizer=DeterministicWordTokenizer(),
        text_len=policy.config.text_len,
        target_height=policy.config.target_video_height or 160,
        target_width=policy.config.target_video_width or 320,
        max_state_dim=policy.config.max_state_dim,
        state_stats=state_stats,
    )
    assert policy.rl_readout is not None
    return ObservationBatch(inputs=inputs, mode="train", compute_values=policy.rl_readout.value_head is not None)


def test_sigma_schedule_matches_shifted_flow_contract() -> None:
    sigmas = build_sigma_schedule(4, 5.0, device=torch.device("cpu"))
    expected = torch.tensor([1.0, 0.9375, 5.0 / 6.0, 0.625, 0.0], dtype=torch.float32)
    torch.testing.assert_close(sigmas, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("joint_logprob", [False, True])
@pytest.mark.parametrize("detach_critic_input", [True, False])
def test_dreamzero_flow_sde_rollout_replay_parity_and_gradients(
    tmp_path: Path,
    joint_logprob: bool,
    detach_critic_input: bool,
) -> None:
    policy = build_small_dreamzero_policy(
        tmp_path,
        joint_logprob=joint_logprob,
        detach_critic_input=detach_critic_input,
        num_steps=4,
    )
    assert isinstance(policy, RLPolicyMixin)
    assert policy.compile_block_types == (CausalWanAttentionBlock,)
    assert not policy.config.compile_causal_attention
    assert not policy.config.compile_causal_attention_block
    assert all(not block._dreamzero_compile_block for block in policy.action_head.model.blocks)
    assert policy.rl_capabilities == RLCapabilities(
        sample=True,
        replay=True,
        values=True,
        entropy=False,
        supervised=False,
        velocity=False,
    )

    state_stats, action_stats = load_dreamzero_q99_stats(
        tmp_path / "experiment_cfg" / "metadata.json", "libero_sim"
    )
    obs_batch = build_batched_libero_obs_batch(policy, state_stats, batch_size=2)
    assert obs_batch.inputs["images"].shape == (2, 1, 32, 64, 3)
    assert obs_batch.inputs["state"].shape == (2, 1, 12)
    assert obs_batch.inputs["text"].shape == (2, 8)

    policy.eval()
    torch.manual_seed(2026)
    with torch.no_grad():
        sample = policy(obs_batch)
    assert isinstance(sample, SampleResult)
    assert sample.actions.shape == (2, 4, 10)
    assert sample.logprobs is not None and sample.logprobs.shape == (2, 4, 7)
    assert sample.values is not None and sample.values.shape == (2, 1)
    assert sample.record["chains"].shape == (2, 5, 4, 10)
    assert sample.record["first_frame_latent"].shape == (2, 4, 1, 2, 4)
    assert sample.record["clip_feas"].shape == (2, 257, 1280)
    assert "images" not in sample.record
    if joint_logprob:
        assert sample.record["denoise_inds"].shape == (2, 4)
        assert sample.record["video_noise_0"].shape == (2, 2, 4, 2, 4)
    else:
        assert sample.record["denoise_inds"].shape == (2, 1)
        assert sample.record["video_x_t"].shape == (2, 1, 2, 4, 2, 4)

    decoded = decode_dreamzero_q99_actions(
        sample.actions, output_action_chunks=4, env_action_dim=7, action_stats=action_stats
    )
    assert decoded.shape == (2, 4, 7)
    assert torch.isfinite(decoded).all()

    # Replay must match rollout prev_logprobs and prev_values tightly and hit prompt cache.
    policy.train()
    hits_before = policy.action_head._dreamzero_prompt_emb_cache_hits
    replay = policy(
        ReplayRequest(
            inputs=sample.record,
            compute_logprobs=True,
            compute_values=True,
        )
    )
    assert isinstance(replay, ReplayResult)
    assert replay.logprobs is not None and replay.values is not None
    assert policy.action_head._dreamzero_prompt_emb_cache_hits >= hits_before + 2
    torch.testing.assert_close(replay.logprobs, sample.logprobs, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(replay.values, sample.values, rtol=1e-5, atol=1e-5)

    # Full PPO loss backward flows to DiT, action/state encoders, and value head, not frozen encoders.
    policy.zero_grad(set_to_none=True)
    loss = -replay.logprobs.mean() + 0.5 * replay.values.square().mean()
    loss.backward()

    assert policy.action_head.model.blocks[0].self_attn.q.weight.grad is not None
    assert policy.action_head.model.blocks[0].self_attn.q.weight.grad.abs().sum() > 0
    assert policy.action_head.model.action_encoder.W1.W.grad is not None
    assert policy.action_head.model.action_decoder.layer2.W.grad is not None
    assert policy.action_head.model.state_encoder.layer1.W.grad is not None
    assert policy.rl_readout is not None and policy.rl_readout.value_head is not None
    assert next(policy.rl_readout.value_head.parameters()).grad is not None

    for frozen in (
        policy.action_head.text_encoder,
        policy.action_head.image_encoder,
        policy.action_head.vae,
    ):
        assert not frozen.training
        assert all(parameter.grad is None for parameter in frozen.parameters())

    # Value-only backward checks detach_critic_input exact behavior.
    policy.zero_grad(set_to_none=True)
    value_only = policy(ReplayRequest(inputs=sample.record, compute_logprobs=False, compute_values=True))
    assert isinstance(value_only, ReplayResult) and value_only.values is not None
    value_only.values.mean().backward()
    block_grad = policy.action_head.model.blocks[0].self_attn.q.weight.grad
    state_grad = policy.action_head.model.state_encoder.layer1.W.grad
    if detach_critic_input:
        assert block_grad is None
        assert state_grad is None
    else:
        assert block_grad is not None and block_grad.abs().sum() > 0
        assert state_grad is not None and state_grad.abs().sum() > 0


def test_dreamzero_replay_falls_back_to_raw_images_when_cache_missing(tmp_path: Path) -> None:
    policy = build_small_dreamzero_policy(tmp_path, joint_logprob=False)
    state_stats, _ = load_dreamzero_q99_stats(tmp_path / "experiment_cfg" / "metadata.json", "libero_sim")
    obs_batch = build_batched_libero_obs_batch(policy, state_stats, batch_size=2)

    torch.manual_seed(77)
    with torch.no_grad():
        sample = policy(obs_batch)
    assert isinstance(sample, SampleResult) and sample.logprobs is not None

    uncached_inputs = {
        key: value
        for key, value in sample.record.items()
        if key not in ("first_frame_latent", "clip_feas")
    }
    uncached_inputs["images"] = obs_batch.inputs["images"]
    replay = policy(ReplayRequest(inputs=uncached_inputs, compute_logprobs=True, compute_values=True))
    assert isinstance(replay, ReplayResult) and replay.logprobs is not None and replay.values is not None
    torch.testing.assert_close(replay.logprobs, sample.logprobs, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(replay.values, sample.values, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("joint_logprob", [False, True])
def test_causal_wan_model_two_stage_kv_cache_with_activation_checkpointing(
    tmp_path: Path,
    joint_logprob: bool,
) -> None:
    reference_policy = build_small_dreamzero_policy(tmp_path, joint_logprob=joint_logprob, seed=31)
    checkpointed_policy = copy.deepcopy(reference_policy)
    apply_activation_checkpointing(checkpointed_policy, "action_head.model.blocks.*", None)

    state_stats, _ = load_dreamzero_q99_stats(tmp_path / "experiment_cfg" / "metadata.json", "libero_sim")
    obs_batch = build_batched_libero_obs_batch(reference_policy, state_stats, batch_size=2)

    torch.manual_seed(99)
    with torch.no_grad():
        sample = reference_policy(obs_batch)
    assert isinstance(sample, SampleResult)

    reference_policy.train()
    checkpointed_policy.train()

    ref_replay = reference_policy(ReplayRequest(inputs=sample.record, compute_logprobs=True, compute_values=True))
    ckpt_replay = checkpointed_policy(ReplayRequest(inputs=sample.record, compute_logprobs=True, compute_values=True))
    assert isinstance(ref_replay, ReplayResult) and isinstance(ckpt_replay, ReplayResult)
    assert ref_replay.logprobs is not None and ckpt_replay.logprobs is not None
    assert ref_replay.values is not None and ckpt_replay.values is not None
    torch.testing.assert_close(ckpt_replay.logprobs, ref_replay.logprobs, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ckpt_replay.values, ref_replay.values, rtol=1e-5, atol=1e-5)

    (-ref_replay.logprobs.mean() + ref_replay.values.mean()).backward()
    (-ckpt_replay.logprobs.mean() + ckpt_replay.values.mean()).backward()

    for name, ref_param in reference_policy.named_parameters():
        if not ref_param.requires_grad:
            continue
        ckpt_name = name.replace("action_head.model.blocks.", "action_head.model.blocks.")
        # Compare gradients by matching parameter tail after removing checkpoint wrapper prefix.
        matched = [
            param
            for candidate_name, param in checkpointed_policy.named_parameters()
            if candidate_name.replace("._checkpoint_wrapped_module", "") == ckpt_name
        ]
        assert len(matched) == 1
        if ref_param.grad is None:
            assert matched[0].grad is None
        else:
            assert matched[0].grad is not None
            torch.testing.assert_close(matched[0].grad, ref_param.grad, rtol=1e-4, atol=1e-4)


def test_resolve_recipe_model_dict_loads_real_libero_yaml(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    recipe_path = Path(get_config_path("dreamzero_libero_wan22_5b"))
    assert recipe_path.is_file()

    # 1. With env vars set and no overrides, scalars, lists, and env interpolations all resolve.
    monkeypatch.setenv("WAN22_CKPT_DIR", "/weights/wan22")
    monkeypatch.setenv("WAN21_CKPT_DIR", "/weights/wan21")
    resolved_with_env = resolve_recipe_model_dict(recipe_path, overrides={})
    assert resolved_with_env["model_type"] == "dreamzero"
    assert resolved_with_env["backbone_variant"] == "wan22_5b"
    assert resolved_with_env["num_frames"] == 33
    assert resolved_with_env["action_horizon"] == 16
    assert resolved_with_env["n_action_steps"] == 16
    assert resolved_with_env["num_frame_per_block"] == 2
    assert resolved_with_env["num_action_per_block"] == 16
    assert resolved_with_env["max_chunk_size"] == 4
    assert resolved_with_env["max_state_dim"] == 64
    assert resolved_with_env["action_loss_embodiment_ids"] == [21]
    assert resolved_with_env["text_encoder_pretrained_path"] == "/weights/wan22/models_t5_umt5-xxl-enc-bf16.pth"
    assert (
        resolved_with_env["image_encoder_pretrained_path"]
        == "/weights/wan21/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
    )
    assert resolved_with_env["vae_pretrained_path"] == "/weights/wan22/Wan2.2_VAE.pth"
    assert resolved_with_env["dit_pretrained_path"] == "/weights/wan22"

    # 2. Without env vars and with model_options overrides, excluded keys do not raise and scalars remain intact.
    monkeypatch.delenv("WAN22_CKPT_DIR", raising=False)
    monkeypatch.delenv("WAN21_CKPT_DIR", raising=False)
    overrides = {
        "text_encoder_pretrained_path": "/override/t5.pth",
        "image_encoder_pretrained_path": "/override/clip.pth",
        "vae_pretrained_path": "/override/vae.pth",
        "dit_pretrained_path": "",
    }
    resolved_with_overrides = resolve_recipe_model_dict(recipe_path, overrides=overrides)
    assert resolved_with_overrides["model_type"] == "dreamzero"
    assert resolved_with_overrides["num_frames"] == 33
    assert resolved_with_overrides["action_loss_embodiment_ids"] == [21]
    for overridden_key in overrides:
        assert overridden_key not in resolved_with_overrides

    # 3. Without env vars and without overrides, unresolved interpolations raise explicitly.
    with pytest.raises(ValueError, match="Unresolved interpolation"):
        resolve_recipe_model_dict(recipe_path, overrides={})

    # 4. Nested DictConfig and ListConfig resolve when overridden keys exclude missing envs, and raise otherwise.
    nested_yaml = tmp_path / "nested_recipe.yaml"
    nested_yaml.write_text(
        "model:\n"
        "  model_type: dreamzero\n"
        "  nested_ok:\n"
        "    enabled: true\n"
        "    items: [1, 2]\n"
        "  nested_missing_env:\n"
        "    path: ${oc.env:UNSET_DREAMZERO_TEST_ENV}\n"
    )
    with pytest.raises(ValueError, match="Unresolved interpolation"):
        resolve_recipe_model_dict(nested_yaml, overrides={})
    resolved_nested = resolve_recipe_model_dict(nested_yaml, overrides={"nested_missing_env": {"path": "/ok"}})
    assert resolved_nested["model_type"] == "dreamzero"
    assert resolved_nested["nested_ok"] == {"enabled": True, "items": [1, 2]}
    assert "nested_missing_env" not in resolved_nested


def test_dreamzero_checkpoint_path_isolation_and_native_rl_registration(tmp_path: Path) -> None:
    stale_config = {
        "action_horizon": 16,
        "max_action_dim": 32,
        "diffusion_model_pretrained_path": "/stale/cluster/Wan2.2-TI2V-5B",
        "image_encoder_pretrained_path": "/stale/cluster/Wan2.1/clip.pth",
        "action_head_cfg": {
            "config": {
                "num_frames": 33,
                "num_frame_per_block": 2,
                "max_state_dim": 64,
                "target_video_height": 160,
                "target_video_width": 320,
                "text_encoder_cfg": {"text_encoder_pretrained_path": "/stale/cluster/t5.pth"},
                "vae_cfg": {"vae_pretrained_path": "/stale/cluster/vae.pth"},
            }
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(stale_config))
    metadata_path = write_test_metadata(tmp_path)

    geometry = extract_checkpoint_geometry(tmp_path)
    assert geometry["action_horizon"] == 16
    assert geometry["max_state_dim"] == 64
    assert geometry["target_video_height"] == 160
    assert not any("pretrained_path" in key for key in geometry)

    state_stats, action_stats = load_dreamzero_q99_stats(metadata_path, "libero_sim")
    assert isinstance(state_stats, DreamZeroQ99Stats)
    assert isinstance(action_stats, DreamZeroQ99Stats)
    sample_state = torch.tensor([[0.0] * 8], dtype=torch.float32)
    torch.testing.assert_close(state_stats.unnormalize(state_stats.normalize(sample_state)), sample_state)

    model_class = get_model_class("dreamzero")
    assert model_class is DreamZeroPolicy
    assert issubclass(model_class, RLPolicyMixin)
    assert model_class.compile_block_types == (CausalWanAttentionBlock,)

    rl_config = RLModelConfig(
        model_type="dreamzero",
        checkpoint_path=tmp_path,
        env_action_dim=7,
        output_action_chunks=16,
        embodiment_tag="libero_sim",
        torch_dtype=torch.bfloat16,
        num_steps=4,
        tokenizer_path="/custom/umt5",
        dataset_statistics_path=str(metadata_path),
        recipe_path="configs/models/dreamzero/dreamzero_libero_wan22_5b.yaml",
    )
    assert rl_config.tokenizer_path == "/custom/umt5"
    assert rl_config.dataset_statistics_path == str(metadata_path)
    assert rl_config.recipe_path == "configs/models/dreamzero/dreamzero_libero_wan22_5b.yaml"


def test_torch_engine_export_weights_trainable_only(tmp_path: Path) -> None:
    policy = build_small_dreamzero_policy(tmp_path, joint_logprob=False)
    engine = TorchEngine(
        TrainingArgs(
            distributed_strategy="ddp",
            dtype="float32",
            lr_base=1e-4,
            lr_decay_style="constant",
            lr_warmup_iters=0,
        ),
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=30),
    )
    try:
        engine.setup(policy)
        all_weights = engine.export_weights(cpu_offload=False, full_state_dict=True, trainable_only=False)
        trainable_weights = engine.export_weights(cpu_offload=False, full_state_dict=True, trainable_only=True)
        sharded_trainable = engine.export_weights(cpu_offload=False, full_state_dict=False, trainable_only=True)

        assert any(name.startswith("action_head.text_encoder.") for name in all_weights)
        assert any(name.startswith("action_head.image_encoder.") for name in all_weights)
        assert any(name.startswith("action_head.vae.") for name in all_weights)

        for exported in (trainable_weights, sharded_trainable):
            assert not any(name.startswith("action_head.text_encoder.") for name in exported)
            assert not any(name.startswith("action_head.image_encoder.") for name in exported)
            assert not any(name.startswith("action_head.vae.") for name in exported)
            assert any(name.startswith("action_head.model.blocks.") for name in exported)
            assert any(name.startswith("rl_readout.value_head.") for name in exported)
            for name, tensor in exported.items():
                torch.testing.assert_close(tensor, all_weights[name], rtol=0, atol=0)
    finally:
        engine.close()


def _run_two_rank_fsdp_trainable_export(rank: int, port: int, tmp_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    policy = build_small_dreamzero_policy(Path(tmp_dir), joint_logprob=False, seed=41)
    engine = TorchEngine(
        TrainingArgs(
            distributed_strategy="fsdp",
            dtype="float32",
            fsdp_wrap_modules=["CausalWanAttentionBlock"],
            lr_base=1e-4,
            lr_decay_style="constant",
            lr_warmup_iters=0,
        ),
        device=torch.device("cpu"),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        engine.setup(policy)
        full_trainable = engine.export_weights(cpu_offload=False, full_state_dict=True, trainable_only=True)
        sharded_trainable = engine.export_weights(cpu_offload=False, full_state_dict=False, trainable_only=True)
        for exported in (full_trainable, sharded_trainable):
            assert not any(name.startswith("action_head.text_encoder.") for name in exported)
            assert not any(name.startswith("action_head.image_encoder.") for name in exported)
            assert not any(name.startswith("action_head.vae.") for name in exported)
            assert any(name.startswith("action_head.model.blocks.") for name in exported)
            assert any(name.startswith("rl_readout.value_head.") for name in exported)
    finally:
        engine.close()


def test_fsdp2_two_rank_export_weights_trainable_only(tmp_path: Path) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    multiprocessing.start_processes(
        _run_two_rank_fsdp_trainable_export,
        args=(port, str(tmp_path)),
        nprocs=2,
        join=True,
        start_method="spawn",
    )


@pytest.mark.parametrize("wrap_order", ["ac_before_compile", "compile_before_ac"])
def test_causal_wan_attention_block_compile_zero_graph_breaks_and_ac_parity(
    tmp_path: Path,
    wrap_order: str,
) -> None:
    reference_policy = build_small_dreamzero_policy(tmp_path, joint_logprob=False, seed=53)
    compiled_policy = copy.deepcopy(reference_policy)

    # Verify zero Dynamo graph breaks on both Frame-0 warmup and denoising-step paths.
    block = reference_policy.action_head.model.blocks[0]
    batch_size = 2
    hidden_dim = reference_policy.action_head.model.dim
    num_heads = reference_policy.action_head.model.num_heads
    head_dim = hidden_dim // num_heads
    context = torch.randn(batch_size, 257 + 8, hidden_dim)
    freqs_action = reference_policy.action_head.model.freqs_action
    freqs_state = reference_policy.action_head.model.freqs_state

    torch._dynamo.reset()
    stage0_explanation = torch._dynamo.explain(block)(
        x=torch.randn(batch_size, 2, hidden_dim, requires_grad=True),
        e=torch.randn(batch_size, 2, 6, hidden_dim),
        freqs=reference_policy.action_head.model._create_freqs((1, 1, 2), start_frame=0),
        freqs_action=freqs_action,
        freqs_state=freqs_state,
        action_register_length=None,
        context=context,
        kv_cache=torch.zeros(2, batch_size, 0, num_heads, head_dim),
        current_start_frame=0,
    )
    assert stage0_explanation.graph_break_count == 0
    assert stage0_explanation.graph_count == 1

    stage1_explanation = torch._dynamo.explain(block)(
        x=torch.randn(batch_size, 9, hidden_dim, requires_grad=True),
        e=torch.randn(batch_size, 9, 6, hidden_dim),
        freqs=reference_policy.action_head.model._create_freqs((2, 1, 2), start_frame=1),
        freqs_action=freqs_action,
        freqs_state=freqs_state,
        action_register_length=5,
        context=context,
        kv_cache=torch.randn(2, batch_size, 2, num_heads, head_dim),
        current_start_frame=1,
    )
    assert stage1_explanation.graph_break_count == 0
    assert stage1_explanation.graph_count == 1

    # Verify compiled + CheckpointWrapper parity under both wrapping orders.
    torch._dynamo.reset()
    if wrap_order == "ac_before_compile":
        apply_activation_checkpointing(compiled_policy, "action_head.model.blocks.*", None)
        for module in compiled_policy.modules():
            if isinstance(module, CausalWanAttentionBlock):
                module.forward = torch.compile(module.forward, mode="default", dynamic=False)
    else:
        for module in compiled_policy.modules():
            if isinstance(module, CausalWanAttentionBlock):
                module.forward = torch.compile(module.forward, mode="default", dynamic=False)
        apply_activation_checkpointing(compiled_policy, "action_head.model.blocks.*", None)

    state_stats, _ = load_dreamzero_q99_stats(tmp_path / "experiment_cfg" / "metadata.json", "libero_sim")
    obs_batch = build_batched_libero_obs_batch(reference_policy, state_stats, batch_size=2)

    torch.manual_seed(2027)
    with torch.no_grad():
        sample = reference_policy(obs_batch)
    assert isinstance(sample, SampleResult)

    reference_policy.train()
    compiled_policy.train()

    ref_replay = reference_policy(ReplayRequest(inputs=sample.record, compute_logprobs=True, compute_values=True))
    comp_replay = compiled_policy(ReplayRequest(inputs=sample.record, compute_logprobs=True, compute_values=True))
    assert isinstance(ref_replay, ReplayResult) and isinstance(comp_replay, ReplayResult)
    assert ref_replay.logprobs is not None and comp_replay.logprobs is not None
    assert ref_replay.values is not None and comp_replay.values is not None
    torch.testing.assert_close(comp_replay.logprobs, ref_replay.logprobs, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(comp_replay.values, ref_replay.values, rtol=1e-4, atol=1e-4)

    (-ref_replay.logprobs.mean() + ref_replay.values.mean()).backward()
    (-comp_replay.logprobs.mean() + comp_replay.values.mean()).backward()

    for name, ref_param in reference_policy.named_parameters():
        if not ref_param.requires_grad:
            continue
        matched = [
            param
            for candidate_name, param in compiled_policy.named_parameters()
            if candidate_name.replace("._checkpoint_wrapped_module", "") == name
        ]
        assert len(matched) == 1
        if ref_param.grad is None:
            assert matched[0].grad is None
        else:
            assert matched[0].grad is not None
            torch.testing.assert_close(matched[0].grad, ref_param.grad, rtol=1e-4, atol=1e-4)


def test_encode_rl_prompt_deduplicates_and_encodes_only_missing_entries(tmp_path: Path) -> None:
    policy = build_small_dreamzero_policy(tmp_path, joint_logprob=False, seed=61)
    action_head = policy.action_head
    tokenizer = DeterministicWordTokenizer()
    device = torch.device("cpu")
    dtype = torch.float32

    recorded_row_counts: list[int] = []

    def record_rows(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        recorded_row_counts.append(int(inputs[0].shape[0]))

    hook = action_head.text_encoder.register_forward_pre_hook(record_rows)
    try:
        def uncached_reference(ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                raw = action_head.text_encoder(ids, mask).to(dtype=dtype)
            return action_head._mask_rl_prompt_embeddings(raw, action_head._prompt_seq_lens(mask), dtype=dtype)

        # Batch 1: 4 rows with only 2 unique prompts -> must encode exactly 2 rows.
        batch1 = tokenizer(
            ["pick bowl", "open drawer", "pick bowl", "open drawer"],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=8,
        )
        out1 = action_head.encode_rl_prompt(batch1["input_ids"], batch1["attention_mask"], device=device, dtype=dtype)
        assert recorded_row_counts == [2]
        ref1 = uncached_reference(batch1["input_ids"], batch1["attention_mask"])
        torch.testing.assert_close(out1, ref1, rtol=1e-5, atol=1e-5)

        # Batch 2: 1 new unique prompt repeated twice + 2 cached prompts -> must encode exactly 1 row.
        recorded_row_counts.clear()
        batch2 = tokenizer(
            ["pick bowl", "close microwave", "open drawer", "close microwave"],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=8,
        )
        out2 = action_head.encode_rl_prompt(batch2["input_ids"], batch2["attention_mask"], device=device, dtype=dtype)
        assert recorded_row_counts == [1]
        ref2 = uncached_reference(batch2["input_ids"], batch2["attention_mask"])
        torch.testing.assert_close(out2, ref2, rtol=1e-5, atol=1e-5)

        # Batch 3: all cached -> zero text_encoder calls.
        recorded_row_counts.clear()
        batch3 = tokenizer(
            ["close microwave", "pick bowl", "open drawer", "pick bowl"],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=8,
        )
        out3 = action_head.encode_rl_prompt(batch3["input_ids"], batch3["attention_mask"], device=device, dtype=dtype)
        assert recorded_row_counts == []
        ref3 = uncached_reference(batch3["input_ids"], batch3["attention_mask"])
        torch.testing.assert_close(out3, ref3, rtol=1e-5, atol=1e-5)
    finally:
        hook.remove()


def _run_two_rank_fsdp_incremental_prompt_cache(rank: int, port: int, tmp_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    policy = build_small_dreamzero_policy(Path(tmp_dir), joint_logprob=False, seed=71)
    # Build an identical unwrapped copy to verify exact uncached numerical parity.
    reference_encoder = copy.deepcopy(policy.action_head.text_encoder).eval()

    engine = TorchEngine(
        TrainingArgs(
            distributed_strategy="fsdp",
            dtype="float32",
            fsdp_wrap_modules=["WanTextEncoder", "CausalWanAttentionBlock"],
            lr_base=1e-4,
            lr_decay_style="constant",
            lr_warmup_iters=0,
        ),
        device=torch.device("cpu"),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    tokenizer = DeterministicWordTokenizer()
    device = torch.device("cpu")
    dtype = torch.float32
    try:
        engine.setup(policy)
        action_head = policy.action_head
        assert action_head._text_encoder_uses_fsdp()

        recorded_row_counts: list[int] = []

        def record_rows(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            recorded_row_counts.append(int(inputs[0].shape[0]))

        hook = action_head.text_encoder.register_forward_pre_hook(record_rows)
        try:
            def reference_encode(prompts: list[str]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
                tok = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=8,
                )
                with torch.no_grad():
                    raw = reference_encoder(tok["input_ids"], tok["attention_mask"]).to(dtype=dtype)
                masked = action_head._mask_rl_prompt_embeddings(
                    raw,
                    action_head._prompt_seq_lens(tok["attention_mask"]),
                    dtype=dtype,
                )
                return tok, masked

            # Step 1: seed shared prompt P0 on both ranks (deduplicated 2 -> 1 row).
            tok_seed, ref_seed = reference_encode(["pick bowl", "pick bowl"])
            out_seed = action_head.encode_rl_prompt(
                tok_seed["input_ids"], tok_seed["attention_mask"], device=device, dtype=dtype
            )
            torch.testing.assert_close(out_seed, ref_seed, rtol=1e-5, atol=1e-5)
            assert recorded_row_counts == [1]
            assert len(action_head._dreamzero_prompt_emb_cache) == 1

            # Step 2: rank 0 all-hit (placeholder 1 row, no cache pollution) vs rank 1 misses 1 prompt.
            recorded_row_counts.clear()
            prompts_step2 = ["pick bowl", "pick bowl"] if rank == 0 else ["pick bowl", "open drawer"]
            tok2, ref2 = reference_encode(prompts_step2)
            out2 = action_head.encode_rl_prompt(tok2["input_ids"], tok2["attention_mask"], device=device, dtype=dtype)
            torch.testing.assert_close(out2, ref2, rtol=1e-5, atol=1e-5)
            assert recorded_row_counts == [1]
            assert len(action_head._dreamzero_prompt_emb_cache) == (1 if rank == 0 else 2)

            # Step 3: asymmetric miss batch sizes across ranks under FSDP2 (rank 0: 2 rows vs rank 1: 1 row).
            recorded_row_counts.clear()
            prompts_step3 = (
                ["close microwave", "push mug", "close microwave"]
                if rank == 0
                else ["pick bowl", "stack cube", "stack cube"]
            )
            tok3, ref3 = reference_encode(prompts_step3)
            out3 = action_head.encode_rl_prompt(tok3["input_ids"], tok3["attention_mask"], device=device, dtype=dtype)
            torch.testing.assert_close(out3, ref3, rtol=1e-5, atol=1e-5)
            assert recorded_row_counts == ([2] if rank == 0 else [1])
            assert len(action_head._dreamzero_prompt_emb_cache) == 3

            # Step 4: both ranks all-hit -> zero text_encoder invocations.
            recorded_row_counts.clear()
            prompts_step4 = (
                ["pick bowl", "close microwave", "push mug"]
                if rank == 0
                else ["pick bowl", "open drawer", "stack cube"]
            )
            tok4, ref4 = reference_encode(prompts_step4)
            out4 = action_head.encode_rl_prompt(tok4["input_ids"], tok4["attention_mask"], device=device, dtype=dtype)
            torch.testing.assert_close(out4, ref4, rtol=1e-5, atol=1e-5)
            assert recorded_row_counts == []
        finally:
            hook.remove()
    finally:
        engine.close()


def test_fsdp2_two_rank_encode_rl_prompt_incremental_cache_no_deadlock(tmp_path: Path) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    multiprocessing.start_processes(
        _run_two_rank_fsdp_incremental_prompt_cache,
        args=(port, str(tmp_path)),
        nprocs=2,
        join=True,
        start_method="spawn",
    )


def test_agibot_recipe_resolves_without_init_checkpoint_env_when_safetensors_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checkpoint-supplied paths are excluded before resolving recipe env interpolations."""
    monkeypatch.setenv("WAN21_CKPT_DIR", "/wan21")
    monkeypatch.delenv("DREAMZERO_AGIBOT_CKPT_DIR", raising=False)
    recipe_path = Path(get_config_path("dreamzero_agibot_wan21_14b"))
    with pytest.raises(ValueError, match="DREAMZERO_AGIBOT_CKPT_DIR"):
        resolve_recipe_model_dict(recipe_path, {})
    resolved = resolve_recipe_model_dict(
        recipe_path,
        {
            "dit_init_checkpoint_path": "/checkpoint",
            "action_state_init_checkpoint_path": "/checkpoint",
            "dit_pretrained_path": "",
        },
    )
    assert resolved["model_type"] == "dreamzero"
    assert "dit_init_checkpoint_path" not in resolved


def test_dreamzero_eval_factory_imports_without_torchdata() -> None:
    """DreamZero evaluation factories must stay decoupled from training data dependencies."""
    script = """
import importlib
import sys

class _BlockTorchdata:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torchdata" or fullname.startswith("torchdata."):
            raise ModuleNotFoundError("No module named 'torchdata'")
        return None

sys.meta_path.insert(0, _BlockTorchdata())
factory_mod = importlib.import_module("loongforge.evaluation.embodied.factories.dreamzero_factory")
robodojo_mod = importlib.import_module("loongforge.evaluation.embodied.factories.dreamzero_robodojo")
assert factory_mod.DreamZeroModelFactory is not None
assert robodojo_mod.DreamZeroRoboDojoEvalModel is not None
assert "loongforge.data.embodied.dreamzero.builder" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


def test_dreamzero_eval_mode_switch_predict_action_then_chunk() -> None:
    """Calling predict_action_chunk after predict_action always returns a full fresh horizon."""
    from loongforge.evaluation.embodied.factories.dreamzero_factory import (
        DreamZeroLiberoEvalModel,
        _Q99Stats,
    )
    from loongforge.evaluation.embodied.factories.dreamzero_robodojo import (
        AGIBOT_ACTION_KEYS,
        AGIBOT_STATE_KEYS,
        AgibotQ99,
        DreamZeroRoboDojoEvalModel,
    )

    class _CountingPredictor:
        def __init__(self, horizon: int, width: int) -> None:
            self.horizon: int = horizon
            self.width: int = width
            self.calls: int = 0
            self.model: nn.Module = nn.Identity()

        def reset(self) -> None:
            return None

        def predict(self, **kwargs: object) -> np.ndarray:
            del kwargs
            self.calls += 1
            base = np.full((self.horizon, self.width), float(self.calls) * 0.1, dtype=np.float32)
            return base

    libero_predictor = _CountingPredictor(horizon=4, width=7)
    libero_stats_state = _Q99Stats(np.full(8, -1.0, dtype=np.float32), np.full(8, 1.0, dtype=np.float32))
    libero_stats_action = _Q99Stats(np.full(7, -1.0, dtype=np.float32), np.full(7, 1.0, dtype=np.float32))
    libero_eval = DreamZeroLiberoEvalModel(
        infer_model=libero_predictor,
        state_stats=libero_stats_state,
        action_stats=libero_stats_action,
        num_frames=5,
        action_horizon=4,
        action_dim=7,
        max_state_dim=16,
        binarize_gripper=False,
    )
    ext = np.zeros((16, 16, 3), dtype=np.uint8)
    wrist = np.zeros((16, 16, 3), dtype=np.uint8)
    state8 = np.zeros(8, dtype=np.float32)

    step1 = libero_eval.predict_action([ext, wrist], ["pick bowl"], state=state8, episode_id="ep1")
    assert step1.shape == (1, 7)
    assert libero_predictor.calls == 1
    chunk = libero_eval.predict_action_chunk([ext, wrist], ["pick bowl"], state=state8, episode_id="ep1")
    assert chunk.shape == (4, 7)
    assert libero_predictor.calls == 2
    step2 = libero_eval.predict_action([ext, wrist], ["pick bowl"], state=state8, episode_id="ep1")
    assert step2.shape == (1, 7)
    assert libero_predictor.calls == 3

    action_width = sum(dim for _, dim in AGIBOT_ACTION_KEYS)
    agibot_stats = AgibotQ99(
        {
            "state": {name: {"q01": [-1.0] * dim, "q99": [1.0] * dim} for name, dim in AGIBOT_STATE_KEYS},
            "action": {name: {"q01": [-1.0] * dim, "q99": [1.0] * dim} for name, dim in AGIBOT_ACTION_KEYS},
        }
    )
    robodojo_predictor = _CountingPredictor(horizon=6, width=action_width)
    robodojo_eval = DreamZeroRoboDojoEvalModel(
        infer_model=robodojo_predictor,
        stats=agibot_stats,
        negative_prompt="",
        action_horizon=6,
        video_history=2,
        max_state_dim=32,
    )
    views3 = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(3)]
    state14 = np.zeros(14, dtype=np.float32)

    rd_step1 = robodojo_eval.predict_action(views3, ["pack box"], state=state14, episode_id="ep2")
    assert rd_step1.shape == (1, 14)
    assert robodojo_predictor.calls == 1
    rd_chunk = robodojo_eval.predict_action_chunk(views3, ["pack box"], state=state14, episode_id="ep2")
    assert rd_chunk.shape == (6, 14)
    assert robodojo_predictor.calls == 2
    rd_step2 = robodojo_eval.predict_action(views3, ["pack box"], state=state14, episode_id="ep2")
    assert rd_step2.shape == (1, 14)
    assert robodojo_predictor.calls == 3
