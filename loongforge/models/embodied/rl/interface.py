# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Typed tensor requests and capabilities for embodied reinforcement learning."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal, TypeAlias, TypedDict

import torch
from pydantic import JsonValue
from torch import nn

TensorBatch: TypeAlias = dict[str, torch.Tensor]
ConfigValue: TypeAlias = JsonValue
PolicyMode: TypeAlias = Literal["train", "eval"]


class FP8Targets(TypedDict):
    module_patterns: list[str]
    skip_modules: list[str]


@dataclass(kw_only=True, frozen=True)
class ObservationBatch:
    inputs: TensorBatch
    """Model-encoded observations with a leading environment batch axis."""
    mode: PolicyMode
    """Train selects the model's sampling distribution; eval selects its evaluation behavior."""
    compute_values: bool = False
    """Request a value prediction when the model declares value support."""
    global_step: int = 0
    """Training step used by model-owned sampling schedules."""


@dataclass(kw_only=True, frozen=True)
class ReplayRequest:
    inputs: TensorBatch
    """Complete model-owned sample records, including encoded observations."""
    compute_logprobs: bool = True
    """Recompute the density of the recorded sample."""
    compute_values: bool = False
    """Request a value prediction from the same observation."""
    compute_entropy: bool = False
    """Request entropy when the model declares entropy support."""
    global_step: int = 0
    """Training step used by model-owned replay schedules."""


@dataclass(kw_only=True, frozen=True)
class SupervisedRequest:
    inputs: TensorBatch
    """Prepared observations, targets, and masks in the model's training space."""


@dataclass(kw_only=True, frozen=True)
class VelocityRequest:
    inputs: TensorBatch
    """Encoded observations and any model-owned trajectory context."""
    x_t: torch.Tensor
    """Full-width model action tensor at the requested model timesteps."""
    timesteps: torch.Tensor
    """Model-space diffusion timestep indices with a leading batch axis."""
    compute_values: bool = False
    """Request a value prediction alongside the velocity."""


@dataclass(kw_only=True, frozen=True)
class SampleResult:
    actions: torch.Tensor
    """Sampled actions in model space, before environment decoding."""
    record: TensorBatch
    """Detached records that can be passed directly to ReplayRequest."""
    logprobs: torch.Tensor | None
    """Recorded density in the model's declared reduction shape."""
    values: torch.Tensor | None
    """Requested observation values, or None when values were not requested."""


@dataclass(kw_only=True, frozen=True)
class ReplayResult:
    logprobs: torch.Tensor | None
    """Recomputed sample density, or None when density was not requested."""
    values: torch.Tensor | None
    """Requested observation values, or None when values were not requested."""
    entropy: torch.Tensor | None = None
    """Requested sample entropy, or None when entropy was not requested."""


@dataclass(kw_only=True, frozen=True)
class SupervisedResult:
    loss: torch.Tensor
    """Scalar training loss retaining its autograd graph."""
    metrics: TensorBatch
    """Model-owned training metrics."""


@dataclass(kw_only=True, frozen=True)
class VelocityResult:
    velocity: torch.Tensor
    """Raw predicted model velocity across the full model action width."""
    x_t: torch.Tensor
    """Action state supplied to the velocity prediction."""
    timesteps: torch.Tensor
    """Model-space diffusion timesteps used for the velocity prediction."""
    values: torch.Tensor | None
    """Requested observation values, or None when values were not requested."""


@dataclass(kw_only=True, frozen=True)
class RLCapabilities:
    sample: bool = False
    """The model implements ObservationBatch sampling."""
    replay: bool = False
    """The model implements ReplayRequest density evaluation."""
    values: bool = False
    """The model owns a trained or trainable value predictor."""
    entropy: bool = False
    """The model can compute the declared sampling entropy."""
    supervised: bool = False
    """The model implements SupervisedRequest training."""
    velocity: bool = False
    """The model implements VelocityRequest velocity prediction."""


@dataclass(kw_only=True, frozen=True)
class RLModelConfig:
    model_type: str
    """Name in the LF embodied model registry."""
    checkpoint_path: Path
    """Model-owned checkpoint directory."""
    model_options: dict[str, ConfigValue] = field(default_factory=dict)
    """Explicit model configuration overrides applied after checkpoint parsing."""
    readout_options: dict[str, ConfigValue] = field(default_factory=dict)
    """Model-owned options for the RL readout."""
    env_action_dim: int
    """Decoded environment action width."""
    output_action_chunks: int
    """Number of action timesteps returned to the environment."""
    embodiment_tag: str
    """Model-owned embodiment registration used for configuration and tensor shapes."""
    torch_dtype: torch.dtype
    """Requested compute dtype; models may preserve their parameter dtype hierarchy."""
    num_steps: int | None = None
    """Requested inference steps; constructed policies expose their resolved count."""
    tokenizer_path: str | None = None
    """Optional tokenizer directory supplied by the caller or model config."""
    dataset_statistics_path: str | None = None
    """Optional dataset statistics file path."""
    recipe_path: str | None = None
    """Optional YAML recipe path resolved from the embodied model catalog."""


RLRequest: TypeAlias = ObservationBatch | ReplayRequest | SupervisedRequest | VelocityRequest
RLResult: TypeAlias = SampleResult | ReplayResult | SupervisedResult | VelocityResult


class RLPolicyMixin(nn.Module):
    """Model-owned RL construction, tensor dispatch, and post-wrap finalization."""

    rl_model_config: RLModelConfig
    compile_block_types: tuple[type[nn.Module], ...] = ()
    rollout_compile_block_types: tuple[type[nn.Module], ...] = ()
    preserve_param_dtype: bool = False
    pytree_types_registered: ClassVar[bool] = False

    @property
    def preserve_forward_input_dtype(self) -> bool:
        """Preserve authored floating-point input dtypes across FSDP boundaries."""
        return False

    @staticmethod
    def default_fp8_targets() -> FP8Targets | None:
        return None

    def fp8_unsupported_reason(self) -> str | None:
        return None

    @classmethod
    def from_rl_config(cls, config: RLModelConfig) -> RLPolicyMixin:
        raise NotImplementedError(f"{cls.__name__} has no RL constructor")

    @property
    def rl_capabilities(self) -> RLCapabilities:
        return RLCapabilities()

    def prepare_supervised(self, inputs: TensorBatch) -> SupervisedRequest:
        if not self.rl_capabilities.supervised:
            raise NotImplementedError(f"{type(self).__name__} does not support supervised requests")
        return SupervisedRequest(inputs=inputs)

    def lora_trainable_parameters(self) -> list[nn.Parameter]:
        return []

    def post_fsdp_wrap(self, *, device: torch.device, compute_dtype: torch.dtype) -> None:
        if not RLPolicyMixin.pytree_types_registered:
            for request_type in (
                ObservationBatch,
                ReplayRequest,
                SupervisedRequest,
                VelocityRequest,
                SampleResult,
                ReplayResult,
                SupervisedResult,
                VelocityResult,
            ):
                torch.export.register_dataclass(request_type)
            RLPolicyMixin.pytree_types_registered = True
        for name, tensor in itertools.chain(self.named_parameters(), self.named_buffers()):
            if tensor.is_meta:
                raise RuntimeError(f"{type(self).__name__} has an unmaterialized meta tensor: {name}")
