# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Flow-SDE sampling, replay density, and value readout for DreamZero."""

from __future__ import annotations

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
    TensorBatch,
)
from loongforge.models.embodied.rl.readout import gaussian_logprobs

__all__ = [
    "DreamZeroFlowDimensions",
    "DreamZeroFlowRLReadout",
    "DreamZeroFlowReadoutConfig",
    "DreamZeroVelocityPrediction",
    "build_sigma_schedule",
]


class DreamZeroFlowReadoutConfig(BaseModel):
    """Validated RL readout options for DreamZero Flow-SDE PPO."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    noise_method: Literal["flow_sde"] = "flow_sde"
    noise_level: float = Field(default=0.5, gt=0)
    sigma_shift: float = Field(default=5.0, gt=0)
    num_inference_steps: int = Field(default=4, ge=1)
    ignore_last: bool = False
    safe_get_logprob: bool = False
    joint_logprob: bool = False
    add_value_head: bool = True
    value_use_state: bool = True
    detach_critic_input: bool = True
    noise_anneal: bool = False
    noise_params: tuple[float, float, int] = (0.5, 0.5, 100)

    @model_validator(mode="after")
    def validate_noise_schedule(self) -> "DreamZeroFlowReadoutConfig":
        start, end, steps = self.noise_params
        if self.noise_anneal and (start <= 0 or end <= 0 or steps <= 0):
            raise ValueError("DreamZero Flow-SDE requires positive noise levels and anneal steps")
        return self


@dataclass(kw_only=True, frozen=True)
class DreamZeroFlowDimensions:
    """Tensor geometry shared by DreamZero Flow-SDE sampling and replay."""

    model_action_dim: int
    env_action_dim: int
    action_horizon: int
    output_action_chunks: int
    num_inference_steps: int
    num_timestep_buckets: int
    num_frame_per_block: int
    video_latent_channels: int
    video_latent_height: int
    video_latent_width: int

    def __post_init__(self) -> None:
        if not 0 < self.env_action_dim <= self.model_action_dim:
            raise ValueError("env_action_dim must fit within model_action_dim")
        if not 0 < self.output_action_chunks <= self.action_horizon:
            raise ValueError("output_action_chunks must fit within action_horizon")
        if self.num_inference_steps < 1 or self.num_timestep_buckets <= 0:
            raise ValueError("Flow-SDE requires positive denoising steps and timestep buckets")
        if self.num_frame_per_block < 1:
            raise ValueError("num_frame_per_block must be positive")
        if self.video_latent_channels < 1 or self.video_latent_height < 2 or self.video_latent_width < 2:
            raise ValueError("Video latent dimensions must be positive and patchable")


class DreamZeroVelocityPrediction(Protocol):
    """Joint video and action velocity predictor for a single DiT step."""

    def __call__(
        self,
        noisy_video: torch.Tensor,
        noisy_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


def build_sigma_schedule(
    num_steps: int,
    sigma_shift: float,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Build DreamZero's shifted flow schedule decreasing from 1.0 to 0.0."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if sigma_shift <= 0:
        raise ValueError(f"sigma_shift must be > 0, got {sigma_shift}")
    linear_u = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float32)
    return (sigma_shift * linear_u) / (1.0 + (sigma_shift - 1.0) * linear_u)


class DreamZeroFlowRLReadout(nn.Module):
    """Flow-SDE action sampler, replay density evaluator, and Frame-0 value head."""

    def __init__(
        self,
        config: DreamZeroFlowReadoutConfig,
        dimensions: DreamZeroFlowDimensions,
        *,
        hidden_dim: int,
        state_dim: int,
    ) -> None:
        super().__init__()
        self.config: DreamZeroFlowReadoutConfig = config
        self.dimensions: DreamZeroFlowDimensions = dimensions
        self.value_head: nn.Sequential | None = None
        if config.add_value_head:
            input_width = hidden_dim + (state_dim if config.value_use_state else 0)
            layers: list[nn.Module] = []
            for output_width in (1024, 512, 256):
                linear = nn.Linear(input_width, output_width)
                nn.init.kaiming_normal_(linear.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(linear.bias)
                layers.extend((linear, nn.ReLU()))
                input_width = output_width
            output_layer = nn.Linear(input_width, 1)
            nn.init.normal_(output_layer.weight, mean=0.0, std=0.02)
            nn.init.zeros_(output_layer.bias)
            self.value_head = nn.Sequential(*layers, output_layer)

    def resolve_noise_level(self, global_step: int) -> float:
        """Resolve the current Flow-SDE noise scale for the given training step."""
        if not self.config.noise_anneal:
            return self.config.noise_level
        start, end, anneal_steps = self.config.noise_params
        progress = min(max(global_step, 0), anneal_steps) / anneal_steps
        return start + (end - start) * progress

    def compute_values(self, frame0_hidden: torch.Tensor, state_features: torch.Tensor) -> torch.Tensor:
        """Predict scalar state values from Frame-0 DiT features and encoded state."""
        if self.value_head is None:
            raise NotImplementedError("This DreamZero readout has no value head")
        pooled_visual = frame0_hidden.mean(dim=1)
        if self.config.value_use_state:
            flattened_state = state_features.reshape(state_features.shape[0], -1)
            features = torch.cat((pooled_visual, flattened_state), dim=1)
        else:
            features = pooled_visual
        if self.config.detach_critic_input:
            features = features.detach()
        first_weight = next(self.value_head.parameters())
        if not torch.is_autocast_enabled(features.device.type) and features.dtype != first_weight.dtype:
            features = features.to(dtype=first_weight.dtype)
        return self.value_head(features)

    def transition(
        self,
        noisy_video: torch.Tensor,
        noisy_action: torch.Tensor,
        step_indices: torch.Tensor,
        *,
        velocity_prediction: DreamZeroVelocityPrediction,
        global_step: int,
        stochastic: torch.Tensor,
        denoising_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance video deterministically (Euler ODE) and compute action Flow-SDE moments."""
        dimensions = self.dimensions
        batch_size = noisy_action.shape[0]
        device = noisy_action.device

        sigmas = build_sigma_schedule(denoising_steps, self.config.sigma_shift, device=device)
        sigma_current = sigmas[step_indices]
        sigma_next = sigmas[step_indices + 1]
        delta_sigma = sigma_current - sigma_next

        timestep_scalar = torch.round(sigma_current * dimensions.num_timestep_buckets).to(dtype=torch.int64)
        timestep_video = timestep_scalar[:, None].expand(batch_size, dimensions.num_frame_per_block)
        timestep_action = timestep_scalar[:, None].expand(batch_size, dimensions.action_horizon)

        video_velocity, action_velocity = velocity_prediction(
            noisy_video,
            noisy_action,
            timestep_video,
            timestep_action,
        )

        delta_video = delta_sigma.to(dtype=noisy_video.dtype)[:, None, None, None, None]
        next_video = noisy_video - delta_video * video_velocity

        # Compute Flow-SDE coefficients in fp32 to keep rollout and replay densities tightly aligned.
        sigma_cur_f32 = sigma_current[:, None, None]
        sigma_next_f32 = sigma_next[:, None, None]
        delta_f32 = delta_sigma[:, None, None]
        action_f32 = noisy_action.float()
        velocity_f32 = action_velocity.float()

        noise_level = self.resolve_noise_level(global_step)
        sigma_safe = torch.where(step_indices == 0, sigmas[1].expand_as(sigma_current), sigma_current)
        eta = noise_level * torch.sqrt(sigma_current / (1.0 - sigma_safe))
        eta = (eta * stochastic.to(dtype=torch.float32))[:, None, None]

        clean_prediction = action_f32 - sigma_cur_f32 * velocity_f32
        noise_prediction = action_f32 + (1.0 - sigma_cur_f32) * velocity_f32
        noise_weight = sigma_next_f32 - (eta.square() * delta_f32) / (2.0 * sigma_cur_f32)
        mean = clean_prediction * (1.0 - sigma_next_f32) + noise_prediction * noise_weight
        standard_deviation = torch.sqrt(delta_f32) * eta
        return next_video, mean, standard_deviation

    def density(
        self,
        sample: torch.Tensor,
        mean: torch.Tensor,
        standard_deviation: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate diagonal Gaussian log-density in fp32."""
        if self.config.safe_get_logprob:
            return torch.distributions.Normal(mean.float(), standard_deviation.float()).log_prob(sample.float())
        return gaussian_logprobs(sample.float(), mean.float(), standard_deviation.float())

    def reduce_logprobs(self, logprobs: torch.Tensor) -> torch.Tensor:
        """Slice effective environment action dimensions and average across recorded steps."""
        dimensions = self.dimensions
        return logprobs[..., : dimensions.output_action_chunks, : dimensions.env_action_dim].mean(dim=1).float()

    def forward(
        self,
        request: ObservationBatch | ReplayRequest,
        *,
        frame0_hidden: torch.Tensor,
        state_features: torch.Tensor,
        velocity_prediction: DreamZeroVelocityPrediction,
    ) -> SampleResult | ReplayResult:
        """Run Flow-SDE sampling for ObservationBatch or density recomputation for ReplayRequest."""
        batch_size = frame0_hidden.shape[0]
        device = frame0_hidden.device
        compute_dtype = frame0_hidden.dtype
        if request.compute_values and self.value_head is None:
            raise NotImplementedError("Values were requested from a DreamZero policy without a value head")
        values = self.compute_values(frame0_hidden, state_features) if request.compute_values else None
        if isinstance(request, ObservationBatch):
            return self.sample_batch(
                request,
                batch_size=batch_size,
                device=device,
                compute_dtype=compute_dtype,
                values=values,
                velocity_prediction=velocity_prediction,
            )
        return self.replay_batch(
            request,
            batch_size=batch_size,
            device=device,
            compute_dtype=compute_dtype,
            values=values,
            velocity_prediction=velocity_prediction,
        )

    def sample_batch(
        self,
        request: ObservationBatch,
        *,
        batch_size: int,
        device: torch.device,
        compute_dtype: torch.dtype,
        values: torch.Tensor | None,
        velocity_prediction: DreamZeroVelocityPrediction,
    ) -> SampleResult:
        """Sample action chunks with deterministic video Euler steps and Flow-SDE action steps."""
        dimensions = self.dimensions
        denoising_steps = dimensions.num_inference_steps

        noisy_video = torch.randn(
            (
                batch_size,
                dimensions.num_frame_per_block,
                dimensions.video_latent_channels,
                dimensions.video_latent_height,
                dimensions.video_latent_width,
            ),
            device=device,
            dtype=compute_dtype,
        )
        actions = torch.randn(
            (batch_size, dimensions.action_horizon, dimensions.model_action_dim),
            device=device,
            dtype=compute_dtype,
        )

        initial_video = noisy_video.detach().clone() if self.config.joint_logprob else None
        selected_video: torch.Tensor | None = None
        if not self.config.joint_logprob:
            selected_video = torch.empty(
                (
                    batch_size,
                    1,
                    dimensions.num_frame_per_block,
                    dimensions.video_latent_channels,
                    dimensions.video_latent_height,
                    dimensions.video_latent_width,
                ),
                device=device,
                dtype=compute_dtype,
            )

        chains: list[torch.Tensor] = [actions]
        densities: list[torch.Tensor] = []
        if self.config.joint_logprob:
            initial_actions = actions.float()
            densities.append(
                self.density(
                    initial_actions,
                    torch.zeros_like(initial_actions),
                    torch.ones_like(initial_actions),
                )
            )
            indices = torch.arange(denoising_steps, device=device, dtype=torch.long)[None].expand(batch_size, -1)
        else:
            index_count = max(1, denoising_steps - int(self.config.ignore_last))
            indices = torch.randint(index_count, (batch_size, 1), device=device, dtype=torch.long)

        for step in range(denoising_steps):
            if selected_video is not None:
                selected_mask = indices[:, 0] == step
                if selected_mask.any():
                    selected_video[selected_mask, 0] = noisy_video[selected_mask]
            step_indices = torch.full((batch_size,), step, device=device, dtype=torch.long)
            stochastic = (indices == step).any(dim=1) & (request.mode == "train")
            noisy_video, mean, standard_deviation = self.transition(
                noisy_video,
                actions,
                step_indices,
                velocity_prediction=velocity_prediction,
                global_step=request.global_step,
                stochastic=stochastic,
                denoising_steps=denoising_steps,
            )
            sampled_next = mean + torch.randn_like(mean) * standard_deviation
            actions = sampled_next.to(dtype=compute_dtype)
            chains.append(actions)
            if request.mode == "train":
                if self.config.joint_logprob:
                    densities.append(self.density(actions.float(), mean, standard_deviation))
                else:
                    selected_flag = stochastic[:, None, None]
                    safe_std = torch.where(selected_flag, standard_deviation, torch.ones_like(standard_deviation))
                    step_density = self.density(actions.float(), mean, safe_std)
                    densities.append(torch.where(selected_flag, step_density, torch.zeros_like(step_density)))

        record: TensorBatch = {
            "chains": torch.stack(chains, dim=1).detach(),
            "denoise_inds": indices.detach(),
        }
        if self.config.joint_logprob:
            assert initial_video is not None
            record["video_noise_0"] = initial_video
        else:
            assert selected_video is not None
            record["video_x_t"] = selected_video.detach()

        logprobs: torch.Tensor | None = None
        if request.mode == "train":
            raw_logprobs = torch.stack(densities, dim=1)
            if not self.config.joint_logprob:
                batch_indices = torch.arange(batch_size, device=device)
                raw_logprobs = raw_logprobs[batch_indices, indices[:, 0]][:, None]
            logprobs = self.reduce_logprobs(raw_logprobs)

        return SampleResult(actions=actions, record=record, logprobs=logprobs, values=values)

    def replay_batch(
        self,
        request: ReplayRequest,
        *,
        batch_size: int,
        device: torch.device,
        compute_dtype: torch.dtype,
        values: torch.Tensor | None,
        velocity_prediction: DreamZeroVelocityPrediction,
    ) -> ReplayResult:
        """Recompute Flow-SDE action log-probabilities along recorded denoising chains."""
        if request.compute_entropy:
            raise NotImplementedError("DreamZero Flow-SDE replay does not expose an action entropy")

        dimensions = self.dimensions
        chains = request.inputs["chains"].to(device=device, dtype=compute_dtype)
        indices = request.inputs["denoise_inds"].to(device=device, dtype=torch.long)

        if (
            chains.ndim != 4
            or chains.shape[0] != batch_size
            or chains.shape[1] < 2
            or chains.shape[2:] != (dimensions.action_horizon, dimensions.model_action_dim)
        ):
            raise ValueError("Replay chains must include initial noise and full-width denoising states")
        denoising_steps = chains.shape[1] - 1
        if indices.ndim != 2 or indices.shape[0] != batch_size:
            raise ValueError("Replay denoise_inds must contain valid per-batch step indices")
        expected_steps = denoising_steps if self.config.joint_logprob else 1
        if indices.shape[1] != expected_steps:
            raise ValueError("Replay denoise_inds do not match the policy density convention")
        # Avoid CUDA->CPU stream synchronization on the GPU training hot path.
        if indices.device.type == "cpu":
            if (indices < 0).any() or (indices >= denoising_steps).any():
                raise ValueError("Replay denoise_inds must contain valid per-batch step indices")
            if self.config.joint_logprob and not torch.equal(
                indices,
                torch.arange(denoising_steps, device=device, dtype=torch.long)[None].expand(batch_size, -1),
            ):
                raise ValueError("Joint replay must record each denoising step exactly once")

        logprobs: torch.Tensor | None = None
        if request.compute_logprobs:
            batch_indices = torch.arange(batch_size, device=device)
            all_stochastic = torch.ones(batch_size, device=device, dtype=torch.bool)
            if self.config.joint_logprob:
                noisy_video = request.inputs["video_noise_0"].to(device=device, dtype=compute_dtype)
                densities: list[torch.Tensor] = [
                    self.density(
                        chains[:, 0].float(),
                        torch.zeros_like(chains[:, 0], dtype=torch.float32),
                        torch.ones_like(chains[:, 0], dtype=torch.float32),
                    )
                ]
                for step in range(denoising_steps):
                    step_indices = indices[:, step]
                    next_video, mean, standard_deviation = self.transition(
                        noisy_video,
                        chains[:, step],
                        step_indices,
                        velocity_prediction=velocity_prediction,
                        global_step=request.global_step,
                        stochastic=all_stochastic,
                        denoising_steps=denoising_steps,
                    )
                    noisy_video = next_video.detach()
                    densities.append(self.density(chains[:, step + 1].float(), mean, standard_deviation))
                logprobs = self.reduce_logprobs(torch.stack(densities, dim=1))
            else:
                video_x_t = request.inputs["video_x_t"].to(device=device, dtype=compute_dtype)
                if video_x_t.ndim == 6:
                    video_step_input = video_x_t[:, 0]
                elif video_x_t.ndim == 5:
                    video_step_input = video_x_t
                else:
                    raise ValueError(f"Replay video_x_t must be 5D or 6D, got shape {tuple(video_x_t.shape)}")
                step_indices = indices[:, 0]
                _, mean, standard_deviation = self.transition(
                    video_step_input,
                    chains[batch_indices, step_indices],
                    step_indices,
                    velocity_prediction=velocity_prediction,
                    global_step=request.global_step,
                    stochastic=all_stochastic,
                    denoising_steps=denoising_steps,
                )
                step_density = self.density(chains[batch_indices, step_indices + 1].float(), mean, standard_deviation)
                logprobs = self.reduce_logprobs(step_density[:, None])

        return ReplayResult(logprobs=logprobs, values=values)
