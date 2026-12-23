# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for LingBot-VA chunk prediction and causal VAE stream boundaries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
import torch
import torch.nn as nn

from loongforge.models.embodied.lingbot_va.modeling_lingbot_va_infer import (
    LingBotVAInferenceConfig,
    LingBotVAPredictActionModel,
)


@dataclass
class _TinyVAEConfig:
    patch_size: None = None
    latents_mean: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    latents_std: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)


class _TinyVAEEncoder(nn.Module):
    def __init__(self, out_channels: int) -> None:
        super().__init__()
        self.conv: nn.Conv3d = nn.Conv3d(3, out_channels, kernel_size=(1, 16, 16), stride=(1, 16, 16))

    def forward(
        self,
        x: torch.Tensor,
        *,
        feat_cache: list[object],
        feat_idx: list[int],
    ) -> torch.Tensor:
        del feat_cache, feat_idx
        return self.conv(x)


class _TinyVAE(nn.Module):
    def __init__(self, z_dim: int = 4) -> None:
        super().__init__()
        self.config: _TinyVAEConfig = _TinyVAEConfig()
        self.encoder: _TinyVAEEncoder = _TinyVAEEncoder(z_dim * 2)
        self.quant_conv: nn.Identity = nn.Identity()


@dataclass
class _TokenOutput:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor


class _TinyTokenizer:
    def __call__(
        self,
        prompts: list[str],
        *,
        padding: str,
        max_length: int,
        truncation: bool,
        add_special_tokens: bool,
        return_attention_mask: bool,
        return_tensors: str,
    ) -> _TokenOutput:
        del padding, truncation, add_special_tokens, return_attention_mask, return_tensors
        ids = torch.ones((len(prompts), max_length), dtype=torch.long)
        mask = torch.zeros((len(prompts), max_length), dtype=torch.long)
        mask[:, :2] = 1
        return _TokenOutput(input_ids=ids, attention_mask=mask)


@dataclass
class _TextEncoderOutput:
    last_hidden_state: torch.Tensor


class _TinyTextEncoder(nn.Module):
    def __init__(self, text_dim: int) -> None:
        super().__init__()
        self.embedding: nn.Embedding = nn.Embedding(8, text_dim)
        nn.init.ones_(self.embedding.weight)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> _TextEncoderOutput:
        del attention_mask
        return _TextEncoderOutput(last_hidden_state=self.embedding(input_ids))


def _build_tiny_lingbot_va_model(device: str) -> LingBotVAPredictActionModel:
    config = LingBotVAInferenceConfig(
        num_layers=1,
        hidden_size=48,
        ffn_hidden_size=64,
        num_attention_heads=2,
        latent_in_channels=4,
        latent_out_channels=4,
        latent_patch_size=(1, 2, 2),
        action_dim=8,
        text_dim=16,
        freq_dim=16,
        num_inference_steps=1,
        action_num_inference_steps=1,
        guidance_scale=1.0,
        action_guidance_scale=1.0,
        frame_chunk_size=2,
        action_per_frame=4,
        attn_window=6,
        height=32,
        width=32,
        obs_cam_keys=["primary", "wrist"],
        used_action_channel_ids=[0, 1, 2, 3, 4, 5, 6],
        norm_q01=[-1.0] * 8,
        norm_q99=[1.0] * 8,
        max_sequence_length=4,
        device=device,
        dtype="float32",
    )
    model = LingBotVAPredictActionModel(config).to(device)
    model._frozen = {
        "vae": _TinyVAE(z_dim=4).to(device),
        "text_encoder": _TinyTextEncoder(text_dim=16).to(device),
        "tokenizer": _TinyTokenizer(),
    }
    return model


def test_lingbot_va_predict_action_chunk_consecutive_calls_and_step_guard() -> None:
    """Consecutive stateless chunk calls succeed through WanVAEStreamingWrapper and reject streaming steps."""
    if not torch.cuda.is_available():
        pytest.skip("LingBot-VA streaming RoPE kernel requires CUDA")
    torch.manual_seed(0)
    model = _build_tiny_lingbot_va_model("cuda")
    views = [np.zeros((32, 32, 3), dtype=np.uint8), np.ones((32, 32, 3), dtype=np.uint8) * 127]

    first_chunk = model.predict_action_chunk(views, ["pick cube"], episode_id="ep0", episode_step=0)
    second_chunk = model.predict_action_chunk(views, ["pick cube"], episode_id="ep0", episode_step=0)

    # First chunk drops frame 0 (conditioning frame): (frame_chunk_size - 1) * action_per_frame = 4 steps.
    assert first_chunk.shape == (4, 7)
    assert second_chunk.shape == (4, 7)
    assert np.isfinite(first_chunk).all()
    assert np.isfinite(second_chunk).all()

    with pytest.raises(ValueError, match="predict_action\\(\\)"):
        model.predict_action_chunk(views, ["pick cube"], episode_id="ep0", episode_step=1)
