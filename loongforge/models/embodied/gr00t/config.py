# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""GR00T checkpoint structure and processing configuration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Annotated, Literal, TypeAlias

from pydantic import ConfigDict, Field, JsonValue, TypeAdapter
from typing_extensions import TypedDict

Gr00tNetworkValue: TypeAlias = int | float | bool | str | None


class Gr00tAttentionOptions(TypedDict, total=False):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)

    num_attention_heads: Annotated[int, Field(gt=0)]
    attention_head_dim: Annotated[int, Field(gt=0)]
    output_dim: Annotated[int, Field(gt=0)]
    num_layers: Annotated[int, Field(ge=0)]
    dropout: Annotated[float, Field(ge=0, lt=1)]
    attention_bias: bool
    activation_fn: str
    num_embeds_ada_norm: Annotated[int, Field(gt=0)] | None
    upcast_attention: bool
    max_num_positional_embeddings: Annotated[int, Field(gt=0)]
    compute_dtype: Literal["float32", "float16", "bfloat16"]
    final_dropout: bool
    positional_embeddings: Literal["sinusoidal"] | None
    interleave_self_attention: bool


class Gr00tDiTOptions(Gr00tAttentionOptions, total=False):
    num_layers: Annotated[int, Field(gt=0)]
    norm_type: str
    norm_elementwise_affine: bool
    norm_eps: Annotated[float, Field(gt=0)]
    cross_attention_dim: Annotated[int, Field(gt=0)] | None
    use_mixed_attention: Literal[False]


@dataclass(kw_only=True)
class Gr00tProcessingConfig:
    image_crop_size: list[int] | None = None
    """Crop dimensions in pixels when crop_fraction is unspecified."""
    image_target_size: list[int] | None = None
    """Resize dimensions in pixels when shortest_image_edge is unspecified."""
    shortest_image_edge: int | None = None
    """Shortest image edge after resizing, in pixels."""
    crop_fraction: float | None = None
    """Fraction of the resized image retained by the evaluation center crop."""
    random_rotation_angle: int | None = None
    """Training augmentation rotation limit, in degrees."""
    color_jitter_params: dict[str, float] | None = None
    """Training augmentation color jitter parameters."""
    use_albumentations_transforms: bool | None = None
    """Select the supported Albumentations observation pipeline."""
    letter_box_transform: bool | None = None
    """Pad images to a square before resizing."""
    extra_augmentation_config: dict[str, JsonValue] | None = None
    """Checkpoint training augmentation configuration."""
    formalize_language: bool | None = None
    """Lowercase instructions and remove punctuation before VL encoding."""
    apply_sincos_state_encoding: bool | None = None
    """Apply sine and cosine encoding to the embodiment's declared state groups."""
    use_percentiles: bool | None = None
    """Use q01 and q99 as the normalization bounds."""
    clip_outliers: bool | None = None
    """Clip normalized observations to the normalization bounds."""
    use_relative_action: bool | None = None
    """Resolve relative action groups using the observation state."""
    use_mean_std: bool | None = None
    """Global mean/std processing selector; True requires an unsupported processor."""
    exclude_state: bool | None = None
    """Replace normalized state inputs with zeros."""


def checkpoint_model_options(
    path: Path,
    *,
    field_names: set[str],
    overrides: Mapping[str, JsonValue],
    num_steps: int | None,
    processor_options: Mapping[str, JsonValue] | None = None,
) -> dict[str, JsonValue]:
    overrides_dict = dict(overrides)
    if num_steps is not None:
        overrides_dict.setdefault("num_inference_timesteps", num_steps)
    checkpoint = TypeAdapter(dict[str, JsonValue]).validate_json((path / "config.json").read_text())
    processing_fields = {configuration_field.name for configuration_field in fields(Gr00tProcessingConfig)}
    metadata_fields = {
        "architectures",
        "auto_map",
        "_name_or_path",
        "transformers_version",
        "torch_dtype",
        "dtype",
        "return_dict",
        "output_hidden_states",
        "output_attentions",
        "tie_word_embeddings",
        "is_encoder_decoder",
        "_target_",
        "_recursive_",
        "attn_dropout",
        "caption_file_path",
        "distillation_teacher_path",
        "lora_alpha",
        "lora_rank",
        "lora_target_modules",
        "model_dtype",
        "random_history_crop",
        "rtc_frozen_steps",
        "rtc_overlap_steps",
        "rtc_ramp_rate",
        "start_from_pretrained",
        "state_gaussian_noise_std",
        "tune_linear",
        "use_future_tokens",
    }
    # Preserve inactive options from released checkpoints without accepting unsupported modes.
    inactive: dict[str, JsonValue] = {"attn_implementation": None}
    if checkpoint.get("model_type") == "Gr00tN1d6":
        inactive.update(collator_overwrite_image_inputs=False, eagle_collator=True, gemma_collator=False)
    elif checkpoint.get("model_type") == "Gr00tN1d7":
        inactive.update(action_space_prompt=False, do_human_interpolation=False, language_dropout_prob=0.0)
        if not checkpoint.get("do_human_interpolation"):
            metadata_fields.update(("human_embodiment_tags", "interpolation_steps"))
        if "use_albumentations" in checkpoint:
            enabled = checkpoint.pop("use_albumentations")
            if checkpoint.setdefault("use_albumentations_transforms", enabled) != enabled:
                raise ValueError("Conflicting GR00T Albumentations settings")
    metadata_fields.update(name for name, value in inactive.items() if checkpoint.get(name) == value)
    metadata: dict[str, JsonValue] = {}
    backbone_metadata_fields = {
        "attention_bias",
        "attention_dropout",
        "hidden_act",
        "hidden_size",
        "initializer_range",
        "intermediate_size",
        "max_position_embeddings",
        "num_attention_heads",
        "num_hidden_layers",
        "num_key_value_heads",
        "rms_norm_eps",
        "rope_scaling",
        "rope_theta",
        "text_config",
        "vision_config",
        "vocab_size",
    }
    for component, aliases in (
        ("backbone", ("backbone", "backbone_cfg")),
        ("action_head", ("action_head", "action_head_cfg")),
    ):
        present = [name for name in aliases if name in checkpoint]
        if len(present) > 1:
            raise ValueError(f"GR00T checkpoint declares multiple {component} configurations")
        if not present:
            continue
        nested = checkpoint.pop(present[0])
        if not isinstance(nested, dict):
            raise ValueError(f"GR00T checkpoint {component} configuration must be a mapping")
        component_metadata: dict[str, JsonValue] = {}
        for name, value in nested.items():
            if name == "use_future_tokens" and value:
                raise ValueError("GR00T RL does not support future action tokens")
            if name == "model_type" or component == "backbone" and name in backbone_metadata_fields:
                component_metadata[name] = value
            elif name in metadata_fields and name not in field_names:
                component_metadata[name] = value
            elif name in field_names | processing_fields and name != "model_type":
                if name in checkpoint and checkpoint[name] != value:
                    raise ValueError(f"Conflicting flat and {component} checkpoint field: {name}")
                checkpoint[name] = value
            else:
                raise ValueError(f"Unmapped GR00T {component} checkpoint field: {name}")
        metadata[component] = component_metadata
    for name in metadata_fields:
        if name in checkpoint and name not in field_names:
            metadata[name] = checkpoint.pop(name)
    if metadata.get("use_future_tokens"):
        raise ValueError("GR00T RL does not support future action tokens")
    for name in ("diffusion_model_cfg", "vl_self_attention_cfg"):
        component_options = checkpoint.get(name)
        if isinstance(component_options, dict):
            component_metadata = {
                option: component_options.pop(option)
                for option in ("_target_", "_recursive_")
                if option in component_options
            }
            if component_metadata:
                metadata[name] = component_metadata
    merged_processing = checkpoint.pop("processor_config", {})
    if not isinstance(merged_processing, dict):
        raise ValueError("GR00T processor_config must be a mapping")
    for name in processing_fields:
        if name in checkpoint:
            merged_processing[name] = checkpoint.pop(name)
    if processor_options is not None:
        merged_processing.update(
            {name: value for name, value in processor_options.items() if name in processing_fields}
        )
    checkpoint["processor_config"] = merged_processing
    unknown = set(checkpoint) - field_names
    if unknown:
        raise ValueError(f"Unmapped GR00T checkpoint fields: {sorted(unknown)}")
    unknown_overrides = set(overrides_dict) - field_names - processing_fields
    if unknown_overrides:
        raise ValueError(f"Unknown GR00T model options: {sorted(unknown_overrides)}")
    existing_metadata = checkpoint.get("checkpoint_metadata", {})
    if not isinstance(existing_metadata, dict):
        raise ValueError("GR00T checkpoint_metadata must be a mapping")
    checkpoint["checkpoint_metadata"] = {**existing_metadata, **metadata}
    for name, value in overrides_dict.items():
        if name in processing_fields:
            current_processing = checkpoint["processor_config"]
            assert isinstance(current_processing, dict)
            current_processing[name] = value
        elif name in {"diffusion_model_cfg", "vl_self_attention_cfg", "processor_config"} and isinstance(value, dict):
            existing = checkpoint.get(name, {})
            if existing is None:
                existing = {}
            if not isinstance(existing, dict):
                raise ValueError(f"GR00T {name} must be a mapping")
            checkpoint[name] = {**existing, **value}
        else:
            checkpoint[name] = value
    checkpoint["base_model_path"] = str(path)
    final_processing = checkpoint["processor_config"]
    assert isinstance(final_processing, dict)
    unknown_processing = set(final_processing) - processing_fields
    if unknown_processing:
        raise ValueError(f"Unknown GR00T processor fields: {sorted(unknown_processing)}")
    if "diffusion_model_cfg" in checkpoint:
        diffusion_options = checkpoint["diffusion_model_cfg"]
        if isinstance(diffusion_options, dict) and diffusion_options.get("use_mixed_attention") is True:
            raise ValueError("GR00T DiT does not support mixed attention")
        checkpoint["diffusion_model_cfg"] = dict(TypeAdapter(Gr00tDiTOptions).validate_python(diffusion_options))
    if checkpoint.get("vl_self_attention_cfg") is not None:
        checkpoint["vl_self_attention_cfg"] = dict(
            TypeAdapter(Gr00tAttentionOptions).validate_python(checkpoint["vl_self_attention_cfg"])
        )
    return checkpoint
