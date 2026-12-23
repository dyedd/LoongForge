# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Flow-SDE sampling, replay density, velocity dispatch, and value readout in model space."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Protocol

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import nn

from loongforge.models.embodied.rl.interface import (
    ObservationBatch,
    ReplayRequest,
    ReplayResult,
    SampleResult,
    VelocityRequest,
    VelocityResult,
)


class FlowReadoutConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    noise_method: Literal["flow_sde"] = "flow_sde"
    """Flow-SDE defines the stochastic transition density."""
    noise_level: float = Field(default=0.5, gt=0)
    """Positive noise scale applied to the diffusion schedule."""
    ignore_last: bool = True
    """Exclude the last transition from single-step density sampling."""
    safe_get_logprob: bool = False
    """Evaluate Gaussian density through torch.distributions.Normal."""
    chunk_critic_input: Literal[False] = False
    """The value predictor consumes observation features."""
    padding_value: int = Field(default=0, ge=0)
    """Fixed token length for encoded observations; zero preserves their length."""
    joint_logprob: bool = False
    """Average every transition density and the initial Gaussian density."""
    add_value_head: bool = False
    """Create a trainable observation value predictor."""
    value_vlm_mode: Literal["mean_token", "first_token", "last_token"] = "mean_token"
    """Token pooling used for the value predictor."""
    use_vlm_value: bool = False
    """Use only VL features for the value predictor."""
    detach_critic_input: bool = False
    """Stop value gradients at the observation features."""
    disable_dropout: bool = True
    """Replace dropout modules across the model tree during finalize."""
    noise_anneal: bool = False
    """Interpolate the noise scale according to noise_params."""
    noise_params: tuple[float, float, int] = (0.5, 0.5, 100)
    """Start scale, end scale, and interpolation duration in training steps."""

    @model_validator(mode="after")
    def validate_noise_schedule(self) -> FlowReadoutConfig:
        start, end, steps = self.noise_params
        if self.noise_anneal and (start <= 0 or end <= 0 or steps <= 0):
            raise ValueError("Flow-SDE density requires positive noise levels and anneal steps")
        return self


@dataclass(kw_only=True, frozen=True)
class FlowDimensions:
    model_action_dim: int
    """Full action width learned by the checkpoint."""
    env_action_dim: int
    """Leading coordinates used by the environment and density reduction."""
    action_horizon: int
    """Full action sequence length learned by the checkpoint."""
    output_action_chunks: int
    """Leading timesteps decoded for the environment."""
    num_inference_timesteps: int
    """Denoising transition count used for new samples."""
    num_timestep_buckets: int
    """Embedding bucket count for continuous diffusion times."""

    def __post_init__(self) -> None:
        if not 0 < self.env_action_dim <= self.model_action_dim:
            raise ValueError("env_action_dim must fit the model action width")
        if not 0 < self.output_action_chunks <= self.action_horizon:
            raise ValueError("output_action_chunks must fit the trained action horizon")
        if self.num_inference_timesteps < 1 or self.num_timestep_buckets <= 0:
            raise ValueError("Flow-SDE sampling requires positive denoising steps and time buckets")


class VelocityPrediction(Protocol):
    def __call__(self, actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor: ...


def gaussian_logprobs(sample: torch.Tensor, mean: torch.Tensor, standard_deviation: torch.Tensor) -> torch.Tensor:
    return (
        -standard_deviation.log() - 0.5 * math.log(2 * math.pi) - 0.5 * ((sample - mean) / standard_deviation).square()
    )


class FlowRLReadout(nn.Module):
    def __init__(
        self,
        config: FlowReadoutConfig,
        dimensions: FlowDimensions,
        *,
        backbone_embedding_dim: int,
        input_embedding_dim: int,
    ) -> None:
        super().__init__()
        self.config = config
        self.dimensions = dimensions
        self.value_head: nn.Sequential | None = None
        if config.add_value_head:
            input_width = backbone_embedding_dim + (0 if config.use_vlm_value else input_embedding_dim)
            layers: list[nn.Module] = []
            for output_width in (1024, 512, 256):
                linear = nn.Linear(input_width, output_width)
                nn.init.kaiming_normal_(linear.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(linear.bias)
                layers.extend((linear, nn.ReLU()))
                input_width = output_width
            output = nn.Linear(input_width, 1)
            nn.init.normal_(output.weight, mean=0.0, std=0.02)
            nn.init.zeros_(output.bias)
            self.value_head = nn.Sequential(*layers, output)

    def resolve_noise_level(self, global_step: int) -> float:
        """Resolve the current Flow-SDE noise scale for the given training step."""
        if not self.config.noise_anneal:
            return self.config.noise_level
        start, end, anneal_steps = self.config.noise_params
        return start + (end - start) * min(global_step, anneal_steps) / anneal_steps

    def values(self, backbone_features: torch.Tensor, state_features: torch.Tensor) -> torch.Tensor:
        if self.value_head is None:
            raise NotImplementedError("This flow readout has no value head")
        if self.config.value_vlm_mode == "mean_token":
            features = backbone_features.mean(dim=1)
        elif self.config.value_vlm_mode == "first_token":
            features = backbone_features[:, 0]
        else:
            features = backbone_features[:, -1]
        if not self.config.use_vlm_value:
            features = torch.cat((features, state_features.flatten(1)), dim=1)
        if self.config.detach_critic_input:
            features = features.detach()
        return self.value_head(features)

    def transition(
        self,
        actions: torch.Tensor,
        step_indices: torch.Tensor,
        *,
        velocity_prediction: VelocityPrediction,
        global_step: int,
        stochastic: torch.Tensor,
        denoising_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dimensions = self.dimensions
        continuous_time = step_indices.float() / denoising_steps
        timesteps = (continuous_time * dimensions.num_timestep_buckets).long()
        velocity = velocity_prediction(actions, timesteps)
        schedule = torch.linspace(0, 1, denoising_steps + 1, device=actions.device, dtype=actions.dtype)
        time = schedule[step_indices][:, None, None]
        delta = (schedule[step_indices + 1] - schedule[step_indices])[:, None, None]
        noise_level = self.resolve_noise_level(global_step)
        sigma = noise_level * ((1 - schedule[:-1]) / torch.where(schedule[:-1] == 0, schedule[1], schedule[:-1])).sqrt()
        sigma = sigma[step_indices][:, None, None] * stochastic[:, None, None]
        noise_prediction = actions - velocity * time
        target_prediction = actions + velocity * (1 - time)
        noise_weight = 1 - (time + delta) - sigma.square() * delta / (2 * (1 - time))
        mean = noise_prediction * noise_weight + target_prediction * (time + delta)
        return mean, delta.sqrt() * sigma, velocity

    def reduce_logprobs(self, logprobs: torch.Tensor) -> torch.Tensor:
        dimensions = self.dimensions
        return logprobs[..., : dimensions.output_action_chunks, : dimensions.env_action_dim].mean(dim=1).float()

    def density(self, sample: torch.Tensor, mean: torch.Tensor, standard_deviation: torch.Tensor) -> torch.Tensor:
        if self.config.safe_get_logprob:
            return torch.distributions.Normal(mean.float(), standard_deviation.float()).log_prob(sample.float())
        return gaussian_logprobs(sample.float(), mean.float(), standard_deviation.float())

    def forward(
        self,
        request: ObservationBatch | ReplayRequest | VelocityRequest,
        *,
        backbone_features: torch.Tensor,
        state_features: torch.Tensor,
        velocity_prediction: VelocityPrediction,
    ) -> SampleResult | ReplayResult | VelocityResult:
        dimensions = self.dimensions
        batch_size = backbone_features.shape[0]
        device = backbone_features.device
        if request.compute_values and self.value_head is None:
            raise NotImplementedError("Values were requested from a policy without a value head")
        values = self.values(backbone_features, state_features) if request.compute_values else None
        if isinstance(request, VelocityRequest):
            actions = request.x_t.to(backbone_features)
            if actions.shape != (batch_size, dimensions.action_horizon, dimensions.model_action_dim):
                raise ValueError("VelocityRequest x_t must match the full model action shape")
            timesteps = request.timesteps.to(device=device, dtype=torch.long).reshape(batch_size, -1)[:, 0]
            velocity = velocity_prediction(actions, timesteps)
            return VelocityResult(
                velocity=velocity,
                x_t=request.x_t,
                timesteps=timesteps,
                values=values,
            )
        if isinstance(request, ObservationBatch):
            actions = torch.randn(
                (batch_size, dimensions.action_horizon, dimensions.model_action_dim),
                device=device,
                dtype=backbone_features.dtype,
            )
            chains = [actions]
            densities: list[torch.Tensor] = []
            velocities: list[torch.Tensor] = []
            if self.config.joint_logprob:
                initial = actions.float()
                densities.append(self.density(initial, torch.zeros_like(initial), torch.ones_like(initial)))
                indices = torch.arange(dimensions.num_inference_timesteps, device=device)[None].expand(batch_size, -1)
            else:
                index_count = dimensions.num_inference_timesteps - int(self.config.ignore_last)
                indices = torch.randint(max(1, index_count), (batch_size, 1), device=device)
            for step in range(dimensions.num_inference_timesteps):
                step_indices = torch.full((batch_size,), step, device=device, dtype=torch.long)
                stochastic = (indices == step).any(dim=1) & (request.mode == "train")
                mean, standard_deviation, velocity = self.transition(
                    actions,
                    step_indices,
                    velocity_prediction=velocity_prediction,
                    global_step=request.global_step,
                    stochastic=stochastic,
                    denoising_steps=dimensions.num_inference_timesteps,
                )
                velocities.append(velocity)
                actions = mean + torch.randn_like(actions) * standard_deviation
                chains.append(actions)
                if request.mode == "train":
                    if self.config.joint_logprob:
                        densities.append(self.density(actions.float(), mean.float(), standard_deviation.float()))
                    else:
                        selected = stochastic[:, None, None]
                        safe_standard_deviation = torch.where(
                            selected, standard_deviation, torch.ones_like(standard_deviation)
                        )
                        density = self.density(actions.float(), mean.float(), safe_standard_deviation.float())
                        densities.append(torch.where(selected, density, torch.zeros_like(density)))
            batch_indices = torch.arange(batch_size, device=device)
            selected_indices = indices[:, 0]
            record = {
                **{name: tensor.detach().clone() for name, tensor in request.inputs.items()},
                "chains": torch.stack(chains, dim=1).detach(),
                "denoise_inds": indices.detach(),
                "selected_velocity": torch.stack(velocities, dim=1)[batch_indices, selected_indices].detach(),
            }
            logprobs = None
            if request.mode == "train":
                raw_logprobs = torch.stack(densities, dim=1)
                if not self.config.joint_logprob:
                    raw_logprobs = raw_logprobs[batch_indices, selected_indices][:, None]
                logprobs = self.reduce_logprobs(raw_logprobs)
            return SampleResult(actions=actions, record=record, logprobs=logprobs, values=values)
        if request.compute_entropy:
            raise NotImplementedError("Flow-SDE replay does not expose an action entropy")
        chains = request.inputs["chains"].to(backbone_features)
        indices = request.inputs["denoise_inds"].to(device=device, dtype=torch.long)
        if (
            chains.ndim != 4
            or chains.shape[0] != batch_size
            or chains.shape[1] < 2
            or chains.shape[2:] != (dimensions.action_horizon, dimensions.model_action_dim)
        ):
            raise ValueError("Replay chains must include the initial noise and every full-width denoising state")
        denoising_steps = chains.shape[1] - 1
        if indices.ndim != 2 or indices.shape[0] != batch_size:
            raise ValueError("Replay denoise_inds must be valid per-batch step indices")
        expected_count = denoising_steps if self.config.joint_logprob else 1
        if indices.shape[1] != expected_count:
            raise ValueError("Replay denoise_inds do not match the policy density convention")
        # Avoid CUDA->CPU stream synchronization on the GPU training hot path.
        if indices.device.type == "cpu":
            if (indices < 0).any() or (indices >= denoising_steps).any():
                raise ValueError("Replay denoise_inds must be valid per-batch step indices")
            if self.config.joint_logprob and not torch.equal(
                indices, torch.arange(denoising_steps, device=device)[None].expand(batch_size, -1)
            ):
                raise ValueError("Joint replay must record each denoising step exactly once")
        logprobs = None
        if request.compute_logprobs:
            densities = []
            if self.config.joint_logprob:
                initial = chains[:, 0].float()
                densities.append(self.density(initial, torch.zeros_like(initial), torch.ones_like(initial)))
            batch_indices = torch.arange(batch_size, device=device)
            for step in range(indices.shape[1]):
                step_indices = indices[:, step]
                mean, standard_deviation, _ = self.transition(
                    chains[batch_indices, step_indices],
                    step_indices,
                    velocity_prediction=velocity_prediction,
                    global_step=request.global_step,
                    stochastic=torch.ones(batch_size, device=device, dtype=torch.bool),
                    denoising_steps=denoising_steps,
                )
                densities.append(
                    self.density(
                        chains[batch_indices, step_indices + 1].float(), mean.float(), standard_deviation.float()
                    )
                )
            logprobs = self.reduce_logprobs(torch.stack(densities, dim=1))
        return ReplayResult(logprobs=logprobs, values=values)
