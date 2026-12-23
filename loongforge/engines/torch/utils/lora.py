# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Model-independent LoRA support for embodied training."""

from __future__ import annotations

import logging
import os
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Literal, Optional

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from peft import LoraConfig

logger = logging.getLogger(__name__)

_PEFT_BASE_MODEL_PREFIX = "base_model.model."


def _require_peft():
    """Import PEFT lazily so full fine-tuning does not require it."""
    try:
        import peft
    except ImportError as exc:
        raise ImportError(
            "LoRA training requires the optional dependency 'peft'. Install "
            "LoongForge with the gpu extra or install 'peft>=0.18.0'."
        ) from exc
    return peft


def is_lora_enabled(training_args) -> bool:
    """Return whether generic LoRA fine-tuning is enabled."""
    return bool(training_args.use_lora)


def _split_csv(value: Optional[str]) -> Optional[list[str]]:
    """Parse a comma-separated CLI value into non-empty items."""
    if value is None:
        return None
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or None


def _parse_init_lora_weights(value: str):
    """Convert boolean-like CLI values to PEFT initializer values."""
    normalized = (value or "true").strip().lower()
    if normalized in {"true", "t", "kaiming"}:
        return True
    if normalized in {"false", "f"}:
        return False
    return value


def get_default_lora_targets(model: nn.Module) -> Optional[dict[str, Any]]:
    """Return the model-provided LoRA target specification, if available."""
    provider = getattr(model, "default_lora_targets", None)
    return provider() if callable(provider) else None


def build_lora_config(training_args, default_targets: Optional[dict[str, Any]]):
    """Build a PEFT ``LoraConfig`` from model defaults and CLI overrides."""
    peft = _require_peft()
    defaults = dict(default_targets or {})

    cli_targets = _split_csv(training_args.lora_target_modules)
    target_modules = cli_targets if cli_targets is not None else defaults.get("target_modules")
    if not target_modules:
        raise ValueError(
            "LoRA is enabled but no target modules were resolved. Define "
            "model.default_lora_targets() or pass --lora-target-modules."
        )

    cli_modules_to_save = _split_csv(training_args.lora_modules_to_save)
    modules_to_save = cli_modules_to_save if cli_modules_to_save is not None else defaults.get("modules_to_save")

    return peft.LoraConfig(
        r=training_args.lora_r,
        lora_alpha=training_args.lora_alpha,
        lora_dropout=training_args.lora_dropout,
        bias=training_args.lora_bias,
        target_modules=(target_modules if isinstance(target_modules, str) else list(target_modules)),
        modules_to_save=list(modules_to_save) if modules_to_save else None,
        init_lora_weights=_parse_init_lora_weights(training_args.lora_init),
    )


def _requires_pretrained_checkpoint(model: nn.Module) -> bool:
    """Return whether the model expects one consolidated base checkpoint."""
    provider = getattr(model, "lora_requires_pretrained_checkpoint", None)
    return bool(provider()) if callable(provider) else True


def inject_lora_adapter(
    model: nn.Module,
    configuration: LoraConfig,
    *,
    expected_target_modules: Literal["all-linear"] | None = None,
) -> nn.Module:
    """Validate resolved targets and inject an adapter into the existing model root."""
    from peft.tuners.tuners_utils import _maybe_include_all_linear_layers, check_target_module_exists

    if expected_target_modules is not None:
        peer_configuration = deepcopy(configuration)
        peer_configuration.target_modules = expected_target_modules
        _maybe_include_all_linear_layers(configuration, model)
        _maybe_include_all_linear_layers(peer_configuration, model)
        adapter_targets = {name for name, _ in model.named_modules() if check_target_module_exists(configuration, name)}
        peer_targets = {
            name for name, _ in model.named_modules() if check_target_module_exists(peer_configuration, name)
        }
        if adapter_targets != peer_targets:
            raise ValueError("Target modules must resolve to the same effective LoRA configuration.")
    injected_model = _require_peft().inject_adapter_in_model(configuration, model)
    if injected_model is not model:
        raise RuntimeError("Owned LoRA must preserve the model root")
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.to(torch.float32)
    return model


def apply_lora(
    model: nn.Module,
    training_args,
    *,
    require_base: bool = True,
    adapter_path: Optional[str] = None,
) -> nn.Module:
    """Freeze the base model and inject PEFT adapters before parallel wrapping."""
    if require_base and _requires_pretrained_checkpoint(model) and not training_args.pretrained_checkpoint:
        raise ValueError("LoRA fine-tuning requires --pretrained-checkpoint for this model.")

    peft = _require_peft()
    if adapter_path is None:
        lora_config = build_lora_config(training_args, get_default_lora_targets(model))
    else:
        lora_config = peft.LoraConfig.from_pretrained(adapter_path)
        lora_config.inference_mode = False

    model.requires_grad_(False)
    model = inject_lora_adapter(model, lora_config)

    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    total = sum(param.numel() for param in model.parameters())
    logger.info(
        "LoRA injected: r=%d alpha=%d targets=%s modules_to_save=%s; trainable=%d/%d (%.4f%%)",
        lora_config.r,
        lora_config.lora_alpha,
        lora_config.target_modules,
        lora_config.modules_to_save,
        trainable,
        total,
        100.0 * trainable / max(total, 1),
    )
    return model


def get_adapter_state_dict(
    state_dict: dict[str, torch.Tensor],
    model: nn.Module,
) -> dict[str, torch.Tensor]:
    """Return a canonical PEFT adapter state dict from distributed model state."""
    from peft.utils.save_and_load import get_peft_model_state_dict

    normalized_state = {key.replace("_checkpoint_wrapped_module.", ""): value for key, value in state_dict.items()}
    adapter_state = get_peft_model_state_dict(model, state_dict=normalized_state)
    if not adapter_state:
        raise RuntimeError("PEFT produced an empty adapter state dict")
    return {
        key if key.startswith(_PEFT_BASE_MODEL_PREFIX) else f"{_PEFT_BASE_MODEL_PREFIX}{key}": value
        for key, value in adapter_state.items()
    }


def save_adapter_config(model: nn.Module, output_dir: str) -> None:
    """Write the active adapter's standard PEFT ``adapter_config.json``."""
    peft_config = getattr(model, "peft_config", {}).get("default")
    if peft_config is None:
        raise RuntimeError("Model has no default PEFT adapter configuration")

    inference_mode = peft_config.inference_mode
    peft_config.inference_mode = True
    try:
        peft_config.save_pretrained(output_dir)
    finally:
        peft_config.inference_mode = inference_mode


def load_adapter_into_model(
    model: nn.Module,
    adapter_path: str,
) -> nn.Module:
    """Load one standard PEFT adapter into an injected, unwrapped model."""
    from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict

    if not os.path.isdir(adapter_path):
        raise ValueError(f"PEFT adapter path must be a directory: {adapter_path}")
    config_path = os.path.join(adapter_path, "adapter_config.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Missing PEFT adapter config: {config_path}")
    if not any(
        os.path.isfile(os.path.join(adapter_path, filename))
        for filename in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise FileNotFoundError(f"Missing PEFT adapter weights in {adapter_path}")
    state_dict = {
        name.removeprefix(_PEFT_BASE_MODEL_PREFIX): tensor
        for name, tensor in load_peft_weights(adapter_path, device="cpu").items()
    }
    expected_state = {
        name.removeprefix(_PEFT_BASE_MODEL_PREFIX): tensor
        for name, tensor in get_adapter_state_dict(model.state_dict(), model).items()
    }
    missing_keys = set(expected_state).difference(state_dict)
    unexpected_keys = set(state_dict).difference(expected_state)
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            "PEFT adapter tensors do not match the injected model: "
            f"missing={len(missing_keys)} unexpected={len(unexpected_keys)} "
            f"missing_first={sorted(missing_keys)[:5]} "
            f"unexpected_first={sorted(unexpected_keys)[:5]}"
        )

    mismatched_shapes = {
        key: (tuple(state_dict[key].shape), tuple(expected_state[key].shape))
        for key in state_dict
        if state_dict[key].shape != expected_state[key].shape
    }
    if mismatched_shapes:
        raise RuntimeError(
            "PEFT adapter tensor shapes do not match the injected model: "
            f"count={len(mismatched_shapes)} first={list(mismatched_shapes.items())[:5]}"
        )

    load_result = set_peft_model_state_dict(model, state_dict)
    unexpected = getattr(load_result, "unexpected_keys", [])
    if unexpected:
        raise RuntimeError(f"Unexpected PEFT adapter keys: {unexpected[:5]}")
    logger.info(
        "Loaded PEFT adapter from %s: %d tensors applied",
        adapter_path,
        len(state_dict),
    )
    return model


def adapter_meta(training_args, model_cfg) -> dict[str, Any]:
    """Build LoongForge metadata accompanying a standard PEFT adapter."""
    return {
        "format": "peft",
        "format_version": 1,
        "base_checkpoint": training_args.pretrained_checkpoint,
        "model_name": training_args.model_name,
        "model_type": getattr(model_cfg, "model_type", None),
    }


__all__ = [
    "adapter_meta",
    "apply_lora",
    "build_lora_config",
    "get_adapter_state_dict",
    "get_default_lora_targets",
    "is_lora_enabled",
    "inject_lora_adapter",
    "load_adapter_into_model",
    "save_adapter_config",
]
