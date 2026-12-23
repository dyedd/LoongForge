# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared GR00T observation, supervised-target, and action transforms for RL runtimes."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as functional
from pydantic import JsonValue, TypeAdapter


class GrootProcessorConfigProtocol(Protocol):
    """Processor configuration attributes shared across GR00T versions."""

    exclude_state: bool
    formalize_language: bool | None


class GrootConfigProtocol(Protocol):
    """Model configuration attributes shared across GR00T versions."""

    state_history_length: int
    max_state_dim: int
    processor_config: GrootProcessorConfigProtocol


class GrootActionProcessorProtocol(Protocol):
    """Runtime action processor interface owned by a GR00T policy."""

    def apply_action(
        self,
        action_groups: dict[str, np.ndarray],
        embodiment_tag: str,
        *,
        state: dict[str, np.ndarray],
    ) -> Mapping[str, np.ndarray]:
        """Normalize grouped action arrays using checkpoint statistics."""
        ...


class GrootRLPolicyProtocol(Protocol):
    """Common policy surface shared by GR00T-N1.6 and GR00T-N1.7 RL transforms."""

    config: GrootConfigProtocol
    embodiment_id: int
    embodiment_tag: str
    action_keys: Sequence[str]
    modality_meta: Mapping[str, Mapping[str, Mapping[str, int]]]
    _predict_action_initialized: bool

    def _normalize_image_batch(
        self, images: list[list[torch.Tensor]], instructions: list[str]
    ) -> list[list[object]]:
        ...

    def _apply_eval_image_transform(self, image_batch: list[list[object]]) -> list[list[object]]:
        ...

    def _get_predict_action_processor(
        self, processor_kwargs: dict[str, JsonValue] | None
    ) -> GrootActionProcessorProtocol:
        ...

    def _normalize_state_batch(
        self, processor: GrootActionProcessorProtocol, raw_state: np.ndarray
    ) -> np.ndarray:
        ...

    def _slice_state_batch(self, state_history: np.ndarray) -> dict[str, np.ndarray]:
        ...

    def _build_vlm_content(
        self, views: list[object], instruction: str, *, formalize_language: bool
    ) -> dict[str, object]:
        ...

    def _ensure_predict_action_collator(self) -> None:
        ...

    def _decode_action_batch(
        self,
        processor: GrootActionProcessorProtocol,
        actions: np.ndarray,
        latest_state: np.ndarray,
    ) -> np.ndarray:
        ...


def load_gr00t_processor_options(processor_directory: Path) -> dict[str, JsonValue] | None:
    """Read optional GR00T ``processor_kwargs`` from ``processor_config.json``."""
    processor_path = processor_directory / "processor_config.json"
    if not processor_path.exists():
        return None
    processor_config = TypeAdapter(dict[str, JsonValue]).validate_json(processor_path.read_text())
    processor_options = processor_config["processor_kwargs"]
    if not isinstance(processor_options, dict):
        raise ValueError("GR00T processor_kwargs must be a mapping")
    return processor_options


def formalize_gr00t_instruction(
    instruction: str,
    *,
    formalize_language: bool | None,
    default: bool,
) -> str:
    """Normalize a GR00T instruction when language formalization is enabled."""
    should_formalize = default if formalize_language is None else formalize_language
    if should_formalize:
        return re.sub(r"[^\w\s]", "", instruction.lower())
    return instruction


def encode_gr00t_observation(
    policy: GrootRLPolicyProtocol,
    *,
    images: list[list[torch.Tensor]],
    instructions: list[str],
    state: torch.Tensor,
    collate_vlm_inputs: Callable[[list[dict[str, object]]], Mapping[str, object]],
    default_formalize_language: bool,
    padding_length: int = 0,
) -> dict[str, torch.Tensor]:
    """Encode raw camera views, instructions, and state into GR00T model tensors."""
    image_batch = policy._normalize_image_batch(images, instructions)
    image_batch = policy._apply_eval_image_transform(image_batch)
    processor = policy._get_predict_action_processor(None)
    if state.ndim == 2:
        state = state[:, None]
    if state.shape[1] != policy.config.state_history_length:
        raise ValueError("Environment state history must match the checkpoint state_history_length")
    raw_state = state.detach().float().cpu().numpy()
    normalized_state = policy._normalize_state_batch(processor, raw_state.reshape(-1, raw_state.shape[-1]))
    normalized_state = normalized_state.reshape(state.shape[0], state.shape[1], -1)
    if policy.config.processor_config.exclude_state:
        normalized_state.fill(0)
    formalize = policy.config.processor_config.formalize_language
    content = [
        policy._build_vlm_content(
            views,
            formalize_gr00t_instruction(
                instruction,
                formalize_language=formalize,
                default=default_formalize_language,
            ),
            formalize_language=False,
        )
        for views, instruction in zip(image_batch, instructions, strict=True)
    ]
    policy._ensure_predict_action_collator()
    collated = collate_vlm_inputs(content)
    inputs: dict[str, torch.Tensor] = {}
    for name, tensor in collated.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"GR00T observation encoder must return a tensor for {name}")
        inputs[name] = tensor
    for name in ("input_ids", "attention_mask"):
        token_count = inputs[name].shape[-1]
        if padding_length and token_count > padding_length:
            raise ValueError(f"{name} exceeds the configured RL padding_value")
        if padding_length:
            inputs[name] = functional.pad(inputs[name], (0, padding_length - token_count))
    inputs["state"] = torch.as_tensor(normalized_state, dtype=torch.float32)
    inputs["embodiment_id"] = torch.full((len(content),), policy.embodiment_id, dtype=torch.long)
    return inputs


def encode_gr00t_supervised_targets(
    policy: GrootRLPolicyProtocol,
    *,
    observation_inputs: dict[str, torch.Tensor],
    state: torch.Tensor,
    actions: torch.Tensor,
    actions_is_pad: torch.Tensor | None,
    action_horizon: int,
    model_action_dim: int,
    env_action_dim: int,
) -> dict[str, torch.Tensor]:
    """Normalize and pad GR00T action targets and masks using the configured processor."""
    if not policy._predict_action_initialized:
        raise NotImplementedError("GR00T LeRobot preprocessing requires configured model-owned processors")
    if actions.ndim not in (2, 3):
        raise ValueError("LeRobot actions must be [batch, width] or [batch, target timesteps, width]")
    if actions.ndim == 2:
        actions = actions[:, None]
    batch_size, target_timesteps, target_width = actions.shape
    if (
        batch_size != state.shape[0]
        or not 0 < target_timesteps <= action_horizon
        or target_width != env_action_dim
    ):
        raise ValueError("LeRobot targets must match the environment width and fit the trained action horizon")
    processor = policy._get_predict_action_processor(None)
    if state.ndim == 2:
        state = state[:, None]
    raw_states = state.detach().float().cpu().numpy()
    raw_actions = actions.detach().float().cpu().numpy()
    normalized_chunks: list[torch.Tensor] = []
    for action_chunk, state_history in zip(raw_actions, raw_states, strict=True):
        action_groups = {
            name: action_chunk[
                :, policy.modality_meta["action"][name]["start"] : policy.modality_meta["action"][name]["end"]
            ]
            for name in policy.action_keys
        }
        normalized = processor.apply_action(
            action_groups,
            policy.embodiment_tag,
            state=policy._slice_state_batch(state_history),
        )
        normalized_chunks.append(
            torch.from_numpy(np.concatenate([normalized[name] for name in policy.action_keys], axis=-1)).float()
        )
    normalized_actions = torch.stack(normalized_chunks)
    valid_timesteps = torch.ones(batch_size, target_timesteps, dtype=torch.bool)
    if actions_is_pad is not None:
        padding = actions_is_pad.detach().cpu()
        if padding.ndim == 1 and target_timesteps == 1:
            padding = padding[:, None]
        if padding.dtype != torch.bool or padding.shape != valid_timesteps.shape:
            raise ValueError("LeRobot actions_is_pad must be a bool [batch, target timesteps] mask")
        valid_timesteps = ~padding
    normalized_actions = normalized_actions * valid_timesteps[:, :, None]
    padded_actions = functional.pad(
        normalized_actions,
        (0, model_action_dim - target_width, 0, action_horizon - target_timesteps),
    )
    mask = torch.zeros_like(padded_actions)
    mask[:, :target_timesteps, :target_width] = valid_timesteps[:, :, None]
    return {
        **observation_inputs,
        "state": functional.pad(
            observation_inputs["state"],
            (0, policy.config.max_state_dim - observation_inputs["state"].shape[-1]),
        ),
        "action": padded_actions,
        "action_mask": mask,
    }


def decode_gr00t_actions(
    policy: GrootRLPolicyProtocol,
    actions: torch.Tensor,
    state: torch.Tensor,
    *,
    output_action_chunks: int,
    env_action_dim: int,
) -> torch.Tensor:
    """Decode normalized GR00T model actions back to physical environment units."""
    processor = policy._get_predict_action_processor(None)
    latest_state = state[:, -1] if state.ndim == 3 else state
    decoded = policy._decode_action_batch(
        processor,
        actions.detach().float().cpu().numpy(),
        latest_state.detach().float().cpu().numpy(),
    )
    if decoded.shape[1] < output_action_chunks or decoded.shape[-1] != env_action_dim:
        raise ValueError("Decoded action dimensions do not match the RL output contract")
    return torch.from_numpy(decoded[:, :output_action_chunks]).to(
        device=actions.device, dtype=torch.float32
    )
