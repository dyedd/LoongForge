# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from NVIDIA GR00T under the Apache-2.0 License.

"""GR00T-N1.7 collator for the embodied trainer."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as functional
from pydantic import JsonValue, TypeAdapter
from transformers.feature_extraction_utils import BatchFeature

from loongforge.data.embodied.transforms.collator import (
    BasePreprocessor,
    PreparedBatch,
    register_preprocessor,
)
from loongforge.data.embodied.gr00t_n1_7.transforms.data_configuration_gr00t_n1_7 import (
    GrootN1d7DataConfig,
)
from loongforge.models.embodied.gr00t_n1_7.model_configuration_gr00t_n1_7 import GrootN1d7Config


@dataclass
class GrootN1d7PreparedBatch(PreparedBatch):
    """Model-ready batch for GR00T-N1.7."""

    input_ids: torch.Tensor = None
    attention_mask: torch.Tensor = None
    pixel_values: Any = None
    image_grid_thw: torch.Tensor = None
    mm_token_type_ids: Optional[torch.Tensor] = None
    position_ids: Optional[torch.Tensor] = None
    state: torch.Tensor = None
    actions: torch.Tensor = None
    action_mask: torch.Tensor = None
    embodiment_id: torch.Tensor = None
    action_is_pad: Optional[torch.Tensor] = None
    _loongforge_host_grid_signature: Optional[tuple] = None
    _loongforge_host_image_token_count: Optional[int] = None
    _loongforge_host_visual_indices: Optional[torch.Tensor] = None
    _loongforge_host_visual_index_signature: Optional[tuple] = None
    _loongforge_host_visual_mask: Optional[torch.Tensor] = None
    _loongforge_host_attention_mask_all_valid: Optional[bool] = None

    def to_model_inputs(self) -> Dict[str, Any]:
        """Convert to model input dictionary."""
        inputs = {
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "pixel_values": self.pixel_values,
            "image_grid_thw": self.image_grid_thw,
            "mm_token_type_ids": self.mm_token_type_ids,
            "position_ids": self.position_ids,
            "state": self.state,
            "action": self.actions,
            "action_mask": self.action_mask,
            "embodiment_id": self.embodiment_id,
            "action_is_pad": self.action_is_pad,
        }
        return {key: value for key, value in inputs.items() if value is not None}


class Gr00tN1d7DataCollator:
    """Tokenize/pad Qwen3-VL text+images and stack numeric fields."""

    def __init__(
        self,
        model_name: str,
        model_type: str = "qwen",
        transformers_loading_kwargs: dict | None = None,
        max_length: int | None = None,
    ):
        loading_kwargs = dict(transformers_loading_kwargs or {})
        from transformers import Qwen3VLProcessor

        self.processor = Qwen3VLProcessor.from_pretrained(model_name, **loading_kwargs)
        self.processor.tokenizer.padding_side = "left"
        self.model_type = model_type
        self.model_name = model_name
        self.max_length = max_length

    def __call__(self, features: list[dict[str, Any]]) -> BatchFeature:
        """Collate sample-preprocessed features."""
        batch = {}
        keys = list(set().union(*(elem.keys() for elem in features)))

        for key in keys:
            values = [elem[key] for elem in features if key in elem]
            if key == "vlm_content":
                text_list = []
                image_inputs = []
                for value in values:
                    text = value.get("text")
                    if text is None:
                        text = self.processor.apply_chat_template(
                            value["conversation"],
                            tokenize=False,
                            add_generation_prompt=False,
                        )
                    text_list.append(text)
                    image_inputs.extend(value["images"])
                vlm_inputs = self.processor(
                    text=text_list,
                    images=image_inputs,
                    return_tensors="pt",
                    padding="max_length" if self.max_length else True,
                    max_length=self.max_length,
                    truncation=self.max_length is not None,
                    add_special_tokens=False,
                )
                for vlm_key, vlm_value in vlm_inputs.items():
                    batch[vlm_key] = vlm_value
            else:
                batch[key] = torch.from_numpy(np.stack(values))

        return BatchFeature(data={"inputs": batch})


@register_preprocessor("Gr00tN1d7")
class GrootN1d7Preprocessor(BasePreprocessor):
    """Batch-level preprocessor for GR00T-N1.7."""

    def __init__(
        self,
        policy_cfg: GrootN1d7Config,
        data_cfg: Any,
        max_length: Optional[int] = None,
    ):
        self.policy_cfg = policy_cfg
        self.data_cfg = data_cfg
        self.max_length = max_length
        self._collator = None

    @classmethod
    def from_config(
        cls,
        model_cfg,
        data_cfg,
        training_args=None,
        dataset_stats=None,
        dataset=None,
    ) -> "GrootN1d7Preprocessor":
        """Construct from LoongForge model config."""
        policy_cfg = GrootN1d7Config.from_config(model_cfg)
        data_cfg = GrootN1d7DataConfig() if data_cfg is None else data_cfg
        max_length = None
        if training_args is not None:
            graph_pad_length = training_args.cuda_graph_pad_length
            graph_requested = training_args.cuda_graph_impl == "local"
            if graph_requested and graph_pad_length is not None and graph_pad_length > 0:
                # Padding is opt-in because it changes the attention surface
                # and can change training numerics. With zero/unset, preserve
                # native lengths and let the graph runner fall back to eager
                # if a later batch has an incompatible signature.
                max_length = graph_pad_length
            elif not graph_requested:
                max_length = data_cfg.max_token_len
        else:
            max_length = data_cfg.max_token_len
        return cls(policy_cfg=policy_cfg, data_cfg=data_cfg, max_length=max_length)

    @property
    def collator(self) -> Gr00tN1d7DataCollator:
        """Create Qwen3-VL collator lazily."""
        if self._collator is None:
            self._collator = Gr00tN1d7DataCollator(
                model_name=self.policy_cfg.model_name,
                model_type=self.policy_cfg.backbone_model_type,
                transformers_loading_kwargs={
                    "trust_remote_code": True,
                    "local_files_only": True,
                },
                max_length=self.max_length,
            )
        return self._collator

    def __call__(self, examples: List[Dict[str, Any]]) -> GrootN1d7PreparedBatch:
        """Collate sample-preprocessed examples."""
        if not examples:
            raise ValueError("GrootN1d7Preprocessor received an empty batch")
        if "vlm_content" not in examples[0]:
            raise KeyError("GR00T-N1.7 examples must contain 'vlm_content'")
        processed = dict(self.collator(examples).data["inputs"])
        return self._to_prepared_batch(processed)

    def _to_prepared_batch(self, processed: Dict[str, Any]) -> GrootN1d7PreparedBatch:
        action = processed.get("action")
        if action is None:
            raise KeyError("GR00T-N1.7 preprocessor did not produce required 'action' tensor")

        action_mask = processed.get("action_mask")
        if action_mask is None:
            action_mask = torch.ones_like(action, dtype=torch.float32)

        embodiment_id = processed.get("embodiment_id")
        if not isinstance(embodiment_id, torch.Tensor):
            embodiment_id = torch.full(
                (action.shape[0],),
                int(embodiment_id if embodiment_id is not None else 0),
                dtype=torch.long,
            )
        else:
            embodiment_id = embodiment_id.long().flatten()

        return GrootN1d7PreparedBatch(
            input_ids=processed.get("input_ids"),
            attention_mask=processed.get("attention_mask"),
            pixel_values=processed.get("pixel_values"),
            image_grid_thw=processed.get("image_grid_thw"),
            mm_token_type_ids=processed.get("mm_token_type_ids"),
            position_ids=processed.get("position_ids"),
            state=processed.get("state"),
            actions=action,
            action_mask=action_mask,
            embodiment_id=embodiment_id,
            action_is_pad=processed.get("action_is_pad"),
        )


def resolve_gr00t_n1_7_processor_directory(checkpoint_path: Path) -> Path:
    """Locate the processor directory inside a GR00T-N1.7 checkpoint."""
    nested = checkpoint_path / "processor"
    return nested if nested.is_dir() else checkpoint_path


def load_gr00t_n1_7_processor_options(checkpoint_path: Path) -> dict[str, JsonValue] | None:
    """Read optional GR00T-N1.7 processor_kwargs from processor_config.json."""
    processor_path = resolve_gr00t_n1_7_processor_directory(checkpoint_path) / "processor_config.json"
    if not processor_path.exists():
        return None
    processor_config = TypeAdapter(dict[str, JsonValue]).validate_json(processor_path.read_text())
    processor_options = processor_config["processor_kwargs"]
    if not isinstance(processor_options, dict):
        raise ValueError("GR00T processor_kwargs must be a mapping")
    return processor_options


def configure_gr00t_n1_7_observation_processor(
    policy: Any,
    checkpoint_path: Path,
    *,
    embodiment_tag: str,
    use_bf16: bool,
) -> None:
    """Configure GR00T-N1.7 checkpoint statistics, image transforms, and Qwen3 collator."""
    processor_directory = resolve_gr00t_n1_7_processor_directory(checkpoint_path)
    statistics = TypeAdapter(dict[str, JsonValue]).validate_json(
        (processor_directory / "statistics.json").read_text()
    )
    processor_options = load_gr00t_n1_7_processor_options(checkpoint_path)
    if processor_options is None:
        raise FileNotFoundError(f"Missing GR00T-N1.7 processor_config.json in {processor_directory}")
    merged_options = {
        **processor_options,
        **{name: value for name, value in asdict(policy.config.processor_config).items() if value is not None},
    }
    policy.configure_predict_action(
        checkpoint_statistics=statistics,
        embodiment_tag=embodiment_tag,
        use_bf16=use_bf16,
        processor_kwargs=merged_options,
    )


def collate_gr00t_n1_7_vlm_inputs(
    collator: Any, content: list[dict[str, Any]]
) -> dict[str, torch.Tensor]:
    """Collate Qwen3-VL inputs and restore the environment batch axis on visual tensors."""
    inputs = dict(collator([{"vlm_content": sample} for sample in content])["inputs"])
    for name in ("pixel_values", "image_grid_thw", "image_sizes"):
        if name in inputs:
            visual = inputs[name]
            if visual.shape[0] % len(content):
                raise ValueError(f"{name} cannot be stored with an environment batch axis")
            inputs[name] = visual.reshape(len(content), -1, *visual.shape[1:])
    return inputs


def prepare_gr00t_n1_7_instruction(instruction: str, *, formalize_language: bool | None) -> str:
    """Format a GR00T-N1.7 language instruction (defaults to formalized text)."""
    formalize = True if formalize_language is None else formalize_language
    if formalize:
        return re.sub(r"[^\w\s]", "", instruction.lower())
    return instruction


def encode_gr00t_n1_7_observation(
    policy: Any,
    *,
    images: list[list[torch.Tensor]],
    instructions: list[str],
    state: torch.Tensor,
    padding_length: int = 0,
) -> dict[str, torch.Tensor]:
    """Encode raw camera views, instructions, and state into GR00T-N1.7 model tensors."""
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
            prepare_gr00t_n1_7_instruction(instruction, formalize_language=formalize),
            formalize_language=False,
        )
        for views, instruction in zip(image_batch, instructions, strict=True)
    ]
    policy._ensure_predict_action_collator()
    collated = collate_gr00t_n1_7_vlm_inputs(policy.collator, content)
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
