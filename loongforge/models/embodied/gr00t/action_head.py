# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared GR00T model-level RL action head, weight checks, and tensor dispatch."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Protocol

import torch
import torch.nn.functional as functional
from pydantic import JsonValue, TypeAdapter
from safetensors import safe_open
from torch import nn
from torch.utils._pytree import register_pytree_node
from transformers.feature_extraction_utils import BatchFeature

from loongforge.models.embodied.gr00t.config import (
    Gr00tNetworkValue,
    Gr00tProcessingConfig,
    checkpoint_model_options,
)
from loongforge.models.embodied.rl.interface import (
    ObservationBatch,
    RLCapabilities,
    RLModelConfig,
    RLPolicyMixin,
    ReplayRequest,
    ReplayResult,
    SampleResult,
    SupervisedRequest,
    SupervisedResult,
    TensorBatch,
    VelocityRequest,
    VelocityResult,
)
from loongforge.models.embodied.rl.readout import FlowDimensions, FlowRLReadout, FlowReadoutConfig

if TYPE_CHECKING:
    from loongforge.models.embodied.gr00t_n1_6.model_configuration_gr00t_n1_6 import GrootN1d6ModelConfig
    from loongforge.models.embodied.gr00t_n1_6.modeling_gr00t_n1_6 import Gr00tN1d6
    from loongforge.models.embodied.gr00t_n1_7.model_configuration_gr00t_n1_7 import GrootN1d7Config
    from loongforge.models.embodied.gr00t_n1_7.modeling_gr00t_n1_7 import Gr00tN1d7


class Gr00tActionConfig(Protocol):
    add_pos_embed: bool
    use_alternate_vl_dit: bool
    backbone_embedding_dim: int
    input_embedding_dim: int
    max_state_dim: int
    state_history_length: int
    processor_config: Gr00tProcessingConfig
    strict_action_padding_mask: bool | None
    strict_vl_padding_mask: bool | None


def replace_dropout_with_identity(module: nn.Module) -> None:
    for parent in module.modules():
        for name, child in tuple(parent.named_children()):
            if isinstance(child, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
                parent.set_submodule(name, nn.Identity())


def gr00t_network_options(
    options: Mapping[str, Gr00tNetworkValue | torch.dtype],
) -> dict[str, Gr00tNetworkValue | torch.dtype]:
    network_options: dict[str, Gr00tNetworkValue | torch.dtype] = dict(options)
    if "compute_dtype" in options:
        compute_dtype = options["compute_dtype"]
        if isinstance(compute_dtype, torch.dtype):
            return network_options
        if compute_dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError("GR00T network compute_dtype must name float32, float16, or bfloat16")
        network_options["compute_dtype"] = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[compute_dtype]
    return network_options


def load_rl_model_weights(model: Gr00tRLHooks, path: Path) -> None:
    """Require a complete checkpoint before using the model's SFT weight loader."""
    index_path = path / "model.safetensors.index.json"
    if index_path.exists():
        index = TypeAdapter(dict[str, JsonValue]).validate_json(index_path.read_text())
        weight_map = index["weight_map"]
        if not isinstance(weight_map, dict) or not all(isinstance(shard, str) for shard in weight_map.values()):
            raise ValueError("Checkpoint weight_map must map parameter names to shard filenames")
        checkpoint_files = [path / shard_name for shard_name in sorted(set(weight_map.values()))]
    elif (path / "model.safetensors").exists():
        checkpoint_files = [path / "model.safetensors"]
    else:
        checkpoint_files = []
    weight_shapes: dict[str, tuple[int, ...]] = {}
    if checkpoint_files:
        for checkpoint_file in checkpoint_files:
            with safe_open(checkpoint_file, framework="pt", device="cpu") as checkpoint:
                weight_shapes.update(
                    {name: tuple(checkpoint.get_slice(name).get_shape()) for name in checkpoint.keys()}
                )
    else:
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            weight_shapes = {
                name: tuple(tensor.shape)
                for name, tensor in torch.load(path / "pytorch_model.pt", map_location="cpu", weights_only=True).items()
            }
    model_shapes = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}
    if set(weight_shapes) == set(model_shapes):
        canonical_shapes = weight_shapes
    elif set(weight_shapes) == {name.removeprefix("model.") for name in model_shapes}:
        canonical_shapes = {f"model.{name}": shape for name, shape in weight_shapes.items()}
    else:
        missing = set(model_shapes) - set(weight_shapes)
        unexpected = set(weight_shapes) - set(model_shapes)
        raise ValueError(
            f"GR00T checkpoint keys do not match the model: missing={sorted(missing)[:8]}, unexpected={sorted(unexpected)[:8]}"
        )
    mismatched_shapes = {
        name: (shape, model_shapes[name]) for name, shape in canonical_shapes.items() if shape != model_shapes[name]
    }
    if mismatched_shapes:
        raise RuntimeError(f"GR00T checkpoint tensor shapes do not match the model: {mismatched_shapes}")
    model.load_pretrained(str(path), device=torch.device("cpu"), remember_path=False)


class Gr00tRLActionHead(nn.Module):
    config: Gr00tActionConfig
    rl_readout: FlowRLReadout | None
    state_encoder: nn.Module
    action_encoder: nn.Module
    action_decoder: nn.Module
    position_embedding: nn.Embedding
    model: nn.Module
    action_dim: int
    action_horizon: int
    num_inference_timesteps: int
    num_timestep_buckets: int

    def __init__(self) -> None:
        super().__init__()
        self.rl_readout = None

    def train(self, mode: bool = True) -> Gr00tRLActionHead:
        super().train(mode)
        self.set_frozen_modules_to_eval_mode()
        return self

    def enable_rl(self, config: RLModelConfig) -> None:
        if self.rl_readout is not None:
            raise RuntimeError("GR00T RL readout is already installed")
        self.rl_readout = FlowRLReadout(
            FlowReadoutConfig.model_validate(config.readout_options),
            FlowDimensions(
                model_action_dim=self.action_dim,
                env_action_dim=config.env_action_dim,
                action_horizon=self.action_horizon,
                output_action_chunks=config.output_action_chunks,
                num_inference_timesteps=self.num_inference_timesteps,
                num_timestep_buckets=self.num_timestep_buckets,
            ),
            backbone_embedding_dim=self.config.backbone_embedding_dim,
            input_embedding_dim=self.config.input_embedding_dim,
        )

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        raise NotImplementedError

    def process_rl_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        return self.process_backbone_output(backbone_output)

    def set_frozen_modules_to_eval_mode(self) -> None:
        raise NotImplementedError

    def forward_rl(
        self,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        request: ObservationBatch | ReplayRequest | VelocityRequest,
    ) -> SampleResult | ReplayResult | VelocityResult:
        if self.rl_readout is None:
            raise RuntimeError("GR00T model was constructed without RL capabilities")
        self.set_frozen_modules_to_eval_mode()
        head_dtype = next(self.state_encoder.parameters()).dtype
        raw_backbone_features = backbone_output.backbone_features
        if raw_backbone_features.dtype != head_dtype:
            raw_backbone_features = raw_backbone_features.to(head_dtype)
        raw_attention_mask = backbone_output.backbone_attention_mask
        if raw_attention_mask.dtype != torch.bool:
            raw_attention_mask = raw_attention_mask.bool()
        backbone_output = BatchFeature(
            data={
                **backbone_output,
                "backbone_features": raw_backbone_features,
                "backbone_attention_mask": raw_attention_mask,
            }
        )
        backbone_output = self.process_rl_backbone_output(backbone_output)
        state = action_input.state
        if state.ndim == 2:
            state = state[:, None]
        if state.shape[1:] != (self.config.state_history_length, self.config.max_state_dim):
            raise ValueError("GR00T state must match the configured history and padded state width")
        flat_state = state.flatten(1)[:, None]
        if flat_state.dtype != head_dtype:
            flat_state = flat_state.to(head_dtype)
        state_features = self.state_encoder(flat_state, action_input.embodiment_id)
        backbone_features = backbone_output.backbone_features

        def predict_velocity(actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
            attention_mask = None
            if self.config.strict_action_padding_mask:
                dimensions = self.rl_readout.dimensions
                action_mask = torch.zeros_like(actions)
                action_mask[:, : dimensions.output_action_chunks, : dimensions.env_action_dim] = 1
                actions = actions * action_mask
                attention_mask = torch.ones(
                    actions.shape[0],
                    state_features.shape[1] + actions.shape[1],
                    device=actions.device,
                    dtype=torch.bool,
                )
                attention_mask[:, state_features.shape[1] + dimensions.output_action_chunks :] = False
            action_features = self.action_encoder(actions, timesteps, action_input.embodiment_id)
            if self.config.add_pos_embed:
                positions = torch.arange(actions.shape[1], device=actions.device)
                action_features = action_features + self.position_embedding(positions)[None]
            hidden_states = torch.cat((state_features, action_features), dim=1)
            if self.config.use_alternate_vl_dit:
                hidden_states = self.model(
                    hidden_states=hidden_states,
                    encoder_hidden_states=backbone_features,
                    encoder_attention_mask=backbone_output.backbone_attention_mask,
                    timestep=timesteps,
                    return_all_hidden_states=False,
                    image_mask=backbone_output.image_mask,
                    backbone_attention_mask=backbone_output.backbone_attention_mask,
                    attention_mask=attention_mask,
                    use_encoder_attention_mask=bool(self.config.strict_vl_padding_mask),
                )
            else:
                hidden_states = self.model(
                    hidden_states=hidden_states,
                    encoder_hidden_states=backbone_features,
                    encoder_attention_mask=backbone_output.backbone_attention_mask,
                    timestep=timesteps,
                    return_all_hidden_states=False,
                    attention_mask=attention_mask,
                    use_encoder_attention_mask=bool(self.config.strict_vl_padding_mask),
                )
            return self.action_decoder(hidden_states[:, -actions.shape[1] :], action_input.embodiment_id)

        return self.rl_readout(
            request,
            backbone_features=backbone_features,
            state_features=state_features,
            velocity_prediction=predict_velocity,
        )


class Gr00tRLHooks(RLPolicyMixin):
    model_configuration_type: ClassVar[type[GrootN1d6ModelConfig] | type[GrootN1d7Config]]
    config: GrootN1d6ModelConfig | GrootN1d7Config
    model: Gr00tN1d6 | Gr00tN1d7
    preserve_param_dtype = True
    batch_feature_pytree_registered: ClassVar[bool] = False

    @classmethod
    def load_rl_processor_options(cls, checkpoint_path: Path) -> dict[str, JsonValue] | None:
        """Read optional checkpoint processor metadata before building the model config."""
        return None

    @classmethod
    def from_rl_config(cls, config: RLModelConfig) -> Gr00tRLHooks:
        """Build the registered SFT model before adding the requested RL readout."""
        from loongforge.models.embodied.registry import build_model

        options = checkpoint_model_options(
            config.checkpoint_path,
            field_names={configuration_field.name for configuration_field in fields(cls.model_configuration_type)},
            overrides=config.model_options,
            num_steps=config.num_steps,
            processor_options=cls.load_rl_processor_options(config.checkpoint_path),
        )
        model_config = TypeAdapter(cls.model_configuration_type).validate_python(options)
        for name in ("model_name", "base_model_path", "vlm_tokenizer_path"):
            if name in options and getattr(model_config, name, None) != options[name]:
                object.__setattr__(model_config, name, options[name])
        if model_config.model_type != config.model_type:
            raise ValueError("Checkpoint model_type does not match the requested LF model registration")
        policy = build_model(model_config)
        if not isinstance(policy, cls):
            raise TypeError("The embodied registration must construct the requested GR00T policy")
        load_rl_model_weights(policy, config.checkpoint_path)
        policy.initialize_rl(config)
        policy.configure_rl_processing()
        return policy

    @property
    def preserve_forward_input_dtype(self) -> bool:
        return self.model.action_head.rl_readout is not None

    def configure_rl_processing(self) -> None:
        processing = self.config.processor_config
        if processing.use_albumentations_transforms is False:
            raise ValueError("GR00T RL observation encoding requires Albumentations transforms")
        if processing.use_mean_std:
            raise ValueError("GR00T mean/std processing is not supported by the configured LF processor")
        if processing.apply_sincos_state_encoding is not None:
            self._predict_action_apply_sincos_state_encoding = processing.apply_sincos_state_encoding
        if processing.use_relative_action is not None:
            self._predict_action_use_relative_action = processing.use_relative_action
        if processing.use_percentiles is not None:
            self._predict_action_use_percentiles = processing.use_percentiles
        if processing.clip_outliers is not None:
            self._predict_action_clip_outliers = processing.clip_outliers

    @property
    def rl_capabilities(self) -> RLCapabilities:
        readout = self.model.action_head.rl_readout
        if readout is None:
            return RLCapabilities(supervised=True)
        return RLCapabilities(
            sample=True,
            replay=True,
            values=readout.config.add_value_head,
            supervised=True,
            velocity=True,
        )

    def initialize_rl(self, config: RLModelConfig) -> None:
        self.model.action_head.enable_rl(config)
        self._predict_action_use_bf16 = config.torch_dtype == torch.bfloat16
        self.rl_model_config = replace(config, num_steps=self.model.action_head.num_inference_timesteps)

    def lora_trainable_parameters(self) -> list[nn.Parameter]:
        value_head = self.model.action_head.rl_readout.value_head
        return list(value_head.parameters()) if value_head is not None else []

    def prepare_supervised(self, inputs: TensorBatch) -> SupervisedRequest:
        actions = inputs["model_action"] if "model_action" in inputs else inputs["action"]
        dimensions = self.model.action_head.rl_readout.dimensions
        if actions.shape[1] > dimensions.action_horizon or actions.shape[-1] > dimensions.model_action_dim:
            raise ValueError("Supervised actions exceed the trained GR00T dimensions")
        actions = functional.pad(
            actions,
            (0, dimensions.model_action_dim - actions.shape[-1], 0, dimensions.action_horizon - actions.shape[1]),
        )
        mask = torch.zeros_like(actions)
        mask[:, : dimensions.output_action_chunks, : dimensions.env_action_dim] = 1
        state = inputs["state"]
        state = functional.pad(state, (0, self.config.max_state_dim - state.shape[-1]))
        return SupervisedRequest(inputs={**inputs, "state": state, "action": actions, "action_mask": mask})

    def forward_request(
        self, request: ObservationBatch | ReplayRequest | SupervisedRequest | VelocityRequest
    ) -> SampleResult | ReplayResult | SupervisedResult | VelocityResult:
        if isinstance(request, SupervisedRequest):
            outputs = self.model(request)
            return SupervisedResult(loss=outputs["loss"], metrics={"action_loss": outputs["loss"].detach()})
        inputs = dict(request.inputs)
        state = inputs["state"]
        if state.shape[-1] > self.config.max_state_dim:
            raise ValueError("Observation state width exceeds checkpoint max_state_dim")
        inputs["state"] = functional.pad(state, (0, self.config.max_state_dim - state.shape[-1]))
        request = replace(request, inputs=inputs)
        return self.model(request)

    def post_fsdp_wrap(self, *, device: torch.device, compute_dtype: torch.dtype) -> None:
        super().post_fsdp_wrap(device=device, compute_dtype=compute_dtype)
        if not Gr00tRLHooks.batch_feature_pytree_registered:

            def flatten_batch_feature(
                features: BatchFeature,
            ) -> tuple[list[torch.Tensor | JsonValue], list[str]]:
                return list(features.data.values()), list(features.data)

            def unflatten_batch_feature(
                values: Iterable[torch.Tensor | JsonValue],
                names: list[str],
            ) -> BatchFeature:
                return BatchFeature(data=dict(zip(names, values, strict=True)))

            register_pytree_node(
                BatchFeature,
                flatten_batch_feature,
                unflatten_batch_feature,
                serialized_type_name="transformers.feature_extraction_utils.BatchFeature",
            )
            Gr00tRLHooks.batch_feature_pytree_registered = True
        readout = self.model.action_head.rl_readout
        if readout is not None and readout.config.disable_dropout:
            replace_dropout_with_identity(self.model)
        self.model.action_head.set_frozen_modules_to_eval_mode()
