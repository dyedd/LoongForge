# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""GR00T-N1.6 batch collator for the embodied trainer."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as functional
from pydantic import JsonValue, TypeAdapter

from loongforge.data.embodied.transforms.collator import (
    BasePreprocessor,
    PreparedBatch,
    register_preprocessor,
)
from loongforge.data.embodied.gr00t_n1_6.transforms.processor_gr00t_n1_6 import (
    Gr00tN1d6DataCollator,
)


@dataclass
class GrootN1d6PreparedBatch(PreparedBatch):
    """Model-ready batch for GR00T-N1.6."""

    input_ids: torch.Tensor = None
    attention_mask: torch.Tensor = None
    pixel_values: Any = None
    state: torch.Tensor = None
    actions: torch.Tensor = None
    action_mask: torch.Tensor = None
    embodiment_id: torch.Tensor = None
    action_is_pad: Optional[torch.Tensor] = None

    def to_model_inputs(self) -> Dict[str, Any]:
        """Convert to the GR00T-N1.6 model input dictionary."""
        inputs = {
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "pixel_values": self.pixel_values,
            "state": self.state,
            "action": self.actions,
            "action_mask": self.action_mask,
            "embodiment_id": self.embodiment_id,
        }
        if self.action_is_pad is not None:
            inputs["action_is_pad"] = self.action_is_pad
        return {k: v for k, v in inputs.items() if v is not None}


def _vlm_tokenizer_path(model_cfg: Any) -> str:
    return (
        os.environ.get("EAGLE_LOCAL_PATH")
        or model_cfg.vlm_tokenizer_path
        or "aravindhs-NV/eagle3-processor-groot-n1d6"
    )


@register_preprocessor("Gr00tN1d6")
class GrootN1d6Preprocessor(BasePreprocessor):
    """Batch-level GR00T preprocessor.

    Per-sample transforms are expected to produce ``vlm_content``, normalized
    ``state``/``action`` arrays, masks, and embodiment IDs. This collator only
    tokenizes/pads text+images and stacks already prepared numeric fields.
    """

    def __init__(
        self,
        model_cfg: Any,
        data_cfg: Any,
        dataset_stats: Optional[Dict[str, Any]] = None,
        dataset: Any = None,
        max_length: Optional[int] = None,
    ):
        self.model_cfg = model_cfg
        self.data_cfg = data_cfg
        self.dataset_stats = dataset_stats
        self.dataset = dataset
        self.max_length = max_length
        self.preprocess_mode = data_cfg.groot_preprocess_mode
        self._collator = None

    @classmethod
    def from_config(
        cls,
        model_cfg,
        data_cfg,
        training_args=None,
        dataset_stats: Optional[Dict[str, Any]] = None,
        dataset: Any = None,
    ) -> "GrootN1d6Preprocessor":
        """Construct GrootN1d6Preprocessor from typed ModelConfig + DataConfig."""
        max_length = training_args.cuda_graph_pad_length if training_args is not None else None
        if max_length == 0:
            max_length = None
        if max_length is None:
            max_length = data_cfg.max_token_len
        return cls(
            model_cfg=model_cfg,
            data_cfg=data_cfg,
            dataset_stats=dataset_stats,
            dataset=dataset,
            max_length=max_length,
        )

    @property
    def collator(self):
        """Return the Gr00tN1d6DataCollator instance, initializing it on first access."""
        if self._collator is None:
            kwargs = {"local_files_only": True, "trust_remote_code": True}
            self._collator = Gr00tN1d6DataCollator(
                model_name=self.model_cfg.model_name,
                vlm_tokenizer_path=_vlm_tokenizer_path(self.model_cfg),
                model_type=self.model_cfg.backbone_model_type,
                transformers_loading_kwargs=kwargs,
                max_length=self.max_length,
            )
        return self._collator

    def __call__(self, examples: List[Dict[str, Any]]) -> GrootN1d6PreparedBatch:
        """Collate a list of sample dicts into a batched GrootN1d6PreparedBatch."""
        if not examples:
            raise ValueError("GrootN1d6Preprocessor received an empty batch")
        if self.preprocess_mode != "sample":
            raise ValueError(
                "groot_preprocess_mode must be 'sample' after GR00T preprocessing "
                "was moved into per-sample transforms; "
                f"got {self.preprocess_mode!r}"
            )
        processed = self._call_sample_preprocessed(examples)

        return self._to_prepared_batch(processed)

    def _call_sample_preprocessed(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        if "vlm_content" not in examples[0]:
            raise KeyError(
                "GR00T examples must contain 'vlm_content'. "
                "Ensure GrootN1d6FeatureTransform is registered in the per-sample pipeline."
            )
        return dict(self.collator(examples).data["inputs"])

    def _to_prepared_batch(self, processed: Dict[str, Any]) -> GrootN1d6PreparedBatch:
        action = processed.get("action")
        if action is None:
            raise KeyError("GR00T preprocessor did not produce required 'action' tensor")

        action_mask = processed.get("action_mask")
        if action_mask is None:
            action_mask = torch.ones_like(action, dtype=torch.float32)

        embodiment_id = processed.get("embodiment_id")
        if not isinstance(embodiment_id, torch.Tensor):
            batch_size = action.shape[0]
            embodiment_id = torch.full(
                (batch_size,),
                int(embodiment_id if embodiment_id is not None else 0),
                dtype=torch.long,
            )
        else:
            embodiment_id = embodiment_id.long().flatten()

        return GrootN1d6PreparedBatch(
            input_ids=processed.get("input_ids"),
            attention_mask=processed.get("attention_mask"),
            pixel_values=processed.get("pixel_values"),
            state=processed.get("state"),
            actions=action,
            action_mask=action_mask,
            embodiment_id=embodiment_id,
            action_is_pad=processed.get("action_is_pad"),
        )


def load_gr00t_n1_6_processor_options(checkpoint_path: Path) -> dict[str, JsonValue] | None:
    """Read optional GR00T-N1.6 processor_kwargs from checkpoint processor_config.json."""
    processor_path = checkpoint_path / "processor_config.json"
    if not processor_path.exists():
        return None
    processor_config = TypeAdapter(dict[str, JsonValue]).validate_json(processor_path.read_text())
    processor_options = processor_config["processor_kwargs"]
    if not isinstance(processor_options, dict):
        raise ValueError("GR00T processor_kwargs must be a mapping")
    return processor_options


def load_gr00t_n1_6_statistics(checkpoint_path: Path) -> dict[str, JsonValue]:
    """Read GR00T-N1.6 statistics from checkpoint root or experiment_cfg."""
    statistics_path = checkpoint_path / "statistics.json"
    if not statistics_path.exists():
        statistics_path = checkpoint_path / "experiment_cfg" / "statistics.json"
    return TypeAdapter(dict[str, JsonValue]).validate_json(statistics_path.read_text())


def configure_gr00t_n1_6_observation_processor(
    policy: Any,
    checkpoint_path: Path,
    *,
    embodiment_tag: str,
    use_bf16: bool,
) -> None:
    """Configure GR00T-N1.6 checkpoint statistics, image transforms, and Eagle collator."""
    statistics = load_gr00t_n1_6_statistics(checkpoint_path)
    policy.configure_predict_action(
        checkpoint_statistics=statistics,
        eagle_assets_path=policy.config.model_name,
        embodiment_tag=embodiment_tag,
        use_bf16=use_bf16,
    )


def collate_gr00t_n1_6_vlm_inputs(
    collator: Any, content: list[dict[str, Any]]
) -> dict[str, torch.Tensor]:
    """Collate Eagle visual-language inputs with a leading environment batch axis."""
    inputs = collator([{"vlm_content": sample} for sample in content])["inputs"]
    # Eagle returns one BCHW tensor per view; stack to [batch, views, C, H, W].
    pixels = inputs["pixel_values"]
    if isinstance(pixels, list):
        inputs["pixel_values"] = torch.stack(pixels).unflatten(0, (len(content), -1))
    inputs.pop("image_sizes", None)
    return inputs


def prepare_gr00t_n1_6_instruction(instruction: str, *, formalize_language: bool | None) -> str:
    """Format a GR00T-N1.6 language instruction using the configured formalization flag."""
    if formalize_language:
        return re.sub(r"[^\w\s]", "", instruction.lower())
    return instruction


def encode_gr00t_n1_6_observation(
    policy: Any,
    *,
    images: list[list[torch.Tensor]],
    instructions: list[str],
    state: torch.Tensor,
    padding_length: int = 0,
) -> dict[str, torch.Tensor]:
    """Encode raw camera views, instructions, and state into GR00T-N1.6 model tensors."""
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
            prepare_gr00t_n1_6_instruction(instruction, formalize_language=formalize),
            formalize_language=False,
        )
        for views, instruction in zip(image_batch, instructions, strict=True)
    ]
    policy._ensure_predict_action_collator()
    collated = collate_gr00t_n1_6_vlm_inputs(policy.model.collator, content)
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
    policy: Any,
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
    policy: Any,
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
