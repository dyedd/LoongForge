# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unified Torch execution runner: TorchEngine and TorchTrainer."""

from __future__ import annotations

import gc
import logging
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from datetime import timedelta
from enum import Enum
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Protocol, TypeVar

import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from loongforge.engines.torch.distributed.checkpoint import (
    CheckpointConfiguration,
    CheckpointValue,
    detect_checkpoint_format,
    export_model_weights,
    flush_pending_save,
    get_latest_checkpoint,
    load_model_weights,
    load_optimizer_checkpoint_state,
    load_pretrained,
    maybe_finalize_pending_save,
    optimizer_checkpoint_state,
    restore_rank_rng_state,
    resume_training_state,
    save_checkpoint_directory,
)
from loongforge.engines.torch.distributed.context import DistributedContext
from loongforge.engines.torch.distributed.deepspeed import (
    export_deepspeed_checkpoint,
    get_latest_deepspeed_checkpoint,
    initialize_deepspeed,
    is_deepspeed_engine,
    resolve_deepspeed_export_format,
    resume_deepspeed_checkpoint,
    save_deepspeed_checkpoint,
)
from loongforge.engines.torch.distributed.fp8_utils.backend import fp8_forward_context
from loongforge.engines.torch.distributed.parallel import (
    ModelFinalizer,
    ModelResidency,
    prepare_model,
    prepare_tensor_wise_module,
    release_model_cache,
)
from loongforge.engines.torch.distributed.utils import is_dmuon_model, unwrap_model
from loongforge.engines.torch.optimizer.grad_clip import clip_gradients, get_grad_norm
from loongforge.engines.torch.optimizer.dmuon import DMuonOptimizerAdapter
from loongforge.engines.torch.optimizer.lr_scheduler import build_param_groups, build_scheduler
from loongforge.engines.torch.optimizer.muon_builder import DEFAULT_MUON_NDIMS
from loongforge.engines.torch.optimizer.optimizer import (
    OptimizerParamGroup,
    build_optimizer,
    move_optimizer_state,
    synchronize_optimizer_master_weights,
)
from loongforge.engines.torch.optimizer.tensor_wise_optimizer.config import (
    TensorWiseConfig,
    validate_tensor_wise_backend_args,
)
from loongforge.engines.torch.optimizer.tensor_wise_optimizer.precision_policy import DefaultParameterPolicy
from loongforge.engines.torch.optimizer.tensor_wise_optimizer.tensor_wise_optimizer import (
    CollectiveConfig,
    TensorWiseOptimizer,
)
from loongforge.engines.torch.utils.logging import StageTimers, TrainingLogger, log_effective_config
from loongforge.engines.torch.utils.lora import (
    apply_lora,
    is_lora_enabled,
    load_adapter_into_model,
)
from loongforge.engines.torch.utils.runtime import (
    Profiler,
    configure_runtime,
    log_stage,
    parse_dtype_from_str,
    setup_logging,
)

if TYPE_CHECKING:
    from loongforge.training.torch_args import TrainingArgs

logger = logging.getLogger(__name__)

class StructuredPayload(Protocol):
    """Structural protocol for dataclass batches, requests, and model results."""

    __dataclass_fields__: ClassVar[Mapping[str, object]]


ModelArgument = (
    torch.Tensor
    | str
    | int
    | float
    | bool
    | None
    | Enum
    | StructuredPayload
    | list["ModelArgument"]
    | tuple["ModelArgument", ...]
    | dict[str, "ModelArgument"]
)
ModelResult = torch.Tensor | StructuredPayload | dict[str, ModelArgument] | tuple[ModelArgument, ...]
StepPayloadT = TypeVar("StepPayloadT")


class TorchEngine:
    """Own parallel model preparation, precision, optimizer, residency and checkpoint state."""

    def __init__(
        self,
        training_args: TrainingArgs,
        *,
        device: torch.device,
        rank: int,
        world_size: int,
        timeout: timedelta | None = None,
        context: DistributedContext | None = None,
        use_gradient_scaling: bool = True,
        tensor_wise_config: TensorWiseConfig | None = None,
    ) -> None:
        if device.type not in {"cpu", "cuda"}:
            raise ValueError(f"Unsupported training device {device}")
        if world_size < 1 or not 0 <= rank < world_size or (timeout is not None and timeout.total_seconds() <= 0):
            raise ValueError("rank, world_size and timeout must describe a valid process group")
        if training_args.distributed_strategy not in {"ddp", "fsdp", "deepspeed"}:
            raise ValueError(f"Unsupported distributed strategy {training_args.distributed_strategy!r}")
        self.training_args: TrainingArgs = training_args
        self.tensor_wise_config: TensorWiseConfig | None = tensor_wise_config
        self.device: torch.device = (
            torch.device("cuda", torch.cuda.current_device())
            if device.type == "cuda" and device.index is None
            else device
        )
        self.compute_dtype: torch.dtype = parse_dtype_from_str(training_args.dtype)
        if training_args.optimizer.lower() == "dmuon" and self.compute_dtype == torch.float16:
            raise ValueError("DMuon supports BF16 or FP32 training; FP16 GradScaler cannot unscale dedicated gradients")
        self.owns_context: bool = context is None
        if context is None:
            self.context: DistributedContext = DistributedContext(
                "cpu:gloo,cuda:nccl" if device.type == "cuda" else "gloo"
            )
            self.context.init(device=self.device, rank=rank, world_size=world_size, timeout=timeout)
        else:
            self.context = context
        self.model: nn.Module | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
        scaler_type = (
            ShardedGradScaler
            if training_args.use_tensor_wise_optimizer and world_size > 1
            else torch.amp.GradScaler
        )
        self.scaler: torch.amp.GradScaler = scaler_type(
            device.type,
            enabled=use_gradient_scaling
            and self.compute_dtype == torch.float16
            and training_args.distributed_strategy != "deepspeed",
        )
        self.profiler: Profiler | None = None
        self.restore_gc: bool = False
        self.manages_runtime: bool = False
        self.deepspeed_config: dict[str, object] | None = None
        self.deepspeed_manages_scheduler: bool = False
        self.graph_step: int | None = None
        self.completed_steps: int = 0
        self.successful_steps: int = 0
        self.restored_epoch: int | None = None
        self.pending_rng_state: list[dict[str, CheckpointValue]] | None = None
        self.prepared_models: list[nn.Module] = []
        self.inference_residencies: dict[nn.Module, ModelResidency] = {}
        self.compiled_models: set[nn.Module] = set()
        self.model_residency: ModelResidency | None = None
        self.optimizer_offloaded: bool = False
        self.static_graph_bootstrapped: set[int] = set()
        self.fsdp_forward_modules: set[FSDPModule] = set()
        self.fsdp_accumulation_roots: set[nn.Module] = set()
        self.closed: bool = False

    @property
    def model_offloaded(self) -> bool:
        return self.model_residency is not None and self.model_residency.offloaded

    def _resolve_model(self, model: nn.Module | None) -> nn.Module:
        selected_model = self.model if model is None else model
        if selected_model is None:
            raise RuntimeError("No model is set up")
        raw_model = unwrap_model(selected_model)
        if self.model is not None and raw_model is unwrap_model(self.model):
            return self.model
        if raw_model in self.inference_residencies:
            return self.inference_residencies[raw_model].model
        for prepared_model in self.prepared_models:
            if raw_model is unwrap_model(prepared_model):
                return prepared_model
        return selected_model

    def initialize_runtime(self) -> None:
        configure_runtime(self.training_args)
        if self.training_args.manual_gc:
            if self.training_args.manual_gc_interval < 0:
                raise ValueError("manual_gc_interval must be non-negative")
            self.restore_gc = gc.isenabled()
            gc.disable()
            gc.collect()

    def prepare_model(self, model: nn.Module) -> nn.Module:
        """Apply the shared parallel preparation and finalize model initialization."""
        if self.closed:
            raise RuntimeError("The training engine is closed")
        for prepared_model in self.prepared_models:
            if model is prepared_model or model is unwrap_model(prepared_model):
                return prepared_model
        if self.training_args.optimizer.lower() == "dmuon" and self.training_args.distributed_strategy != "fsdp":
            raise ValueError("DMuon requires distributed_strategy=fsdp")
        if self.training_args.use_tensor_wise_optimizer:
            validate_tensor_wise_backend_args(self.training_args)
            prepared_model = prepare_tensor_wise_module(model, self.training_args, self.device)
            if isinstance(prepared_model, ModelFinalizer):
                prepared_model.post_fsdp_wrap(device=self.device, compute_dtype=self.compute_dtype)
        else:
            prepared_model = prepare_model(
                model,
                self.training_args,
                self.context,
                compute_dtype=self.compute_dtype,
                for_inference=False,
                use_gradient_scaling=self.scaler.is_enabled(),
            )
        self.prepared_models.append(prepared_model)
        return prepared_model

    def prepare_inference_model(self, model: nn.Module) -> nn.Module:
        """Prepare a frozen model and retain its storage on CPU between contexts."""
        if self.closed:
            raise RuntimeError("The training engine is closed")
        model = self._resolve_model(model)
        if model is self.model or unwrap_model(model) in self.inference_residencies:
            return model
        if any(model is prepared_model for prepared_model in self.prepared_models):
            raise ValueError(
                "A model prepared for training cannot be converted to a frozen reference. "
                "Prepare a separate reference with prepare_inference_model()."
            )
        model.requires_grad_(False)
        prepared_model = prepare_model(
            model,
            self.training_args,
            self.context,
            compute_dtype=self.compute_dtype,
            for_inference=True,
            use_gradient_scaling=self.scaler.is_enabled(),
        )
        prepared_model.eval()
        residency = ModelResidency(prepared_model, device=self.device, training_args=self.training_args)
        residency.offload(include_gradients=True)
        self.prepared_models.append(prepared_model)
        self.inference_residencies[unwrap_model(prepared_model)] = residency
        return prepared_model

    @contextmanager
    def inference_context(self, model: nn.Module) -> Iterator[nn.Module]:
        """Yield the resident model for inference, then restore its previous placement."""
        if self.closed:
            raise RuntimeError("The training engine is closed")
        model = self._resolve_model(model)
        raw_model = unwrap_model(model)
        is_training_model = self.model is not None and raw_model is unwrap_model(self.model)
        if is_training_model:
            assert self.model_residency is not None
            residency = self.model_residency
        else:
            if raw_model not in self.inference_residencies:
                model = self.prepare_inference_model(model)
                raw_model = unwrap_model(model)
            residency = self.inference_residencies[raw_model]
        try:
            with residency.inference_context():
                if is_training_model:
                    self._replace_model_wrapper(residency.model)
                yield residency.model
        finally:
            if is_training_model:
                self._replace_model_wrapper(residency.model)

    def compile_model(self, model: nn.Module) -> nn.Module:
        """Compile the canonical module in place while retaining its parallel wrapper."""
        if self.closed:
            raise RuntimeError("The training engine is closed")
        model = self._resolve_model(model)
        raw_model = unwrap_model(model)
        if model is not self.model:
            model = self.prepare_inference_model(model)
            raw_model = unwrap_model(model)
        if raw_model not in self.compiled_models:
            if self.training_args.cuda_graph_impl == "local" and model is self.model:
                raw_model.compile(backend="cudagraphs", dynamic=False, fullgraph=True)
            else:
                raw_model.compile(mode="default")
            self.compiled_models.add(raw_model)
        return model

    def setup(
        self,
        model: nn.Module,
        *,
        param_groups: list[OptimizerParamGroup] | None = None,
        use_fp32_master_weights: bool = False,
        prepare_model_fn: Callable[[nn.Module], nn.Module] | None = None,
        build_optimizer_fn: Callable[[nn.Module], torch.optim.Optimizer] | None = None,
        build_scheduler_fn: Callable[[torch.optim.Optimizer], torch.optim.lr_scheduler.LRScheduler] | None = None,
        manage_runtime: bool = True,
        deepspeed_manages_scheduler: bool = False,
    ) -> None:
        """Prepare the model, build its optimizer and scheduler, and bind state once."""
        if self.model is not None:
            raise RuntimeError("The training model is already set up")
        if manage_runtime and self.training_args.cuda_graph_impl == "local":
            if self.device.type != "cuda" or self.training_args.cuda_graph_scope != "per_microbatch":
                raise ValueError("Host-controlled updates require CUDA and cuda_graph_scope=per_microbatch")
            if self.training_args.cuda_graph_warmup_steps < 1:
                raise ValueError("cuda_graph_warmup_steps must be positive")
        parameter_names = {parameter: name for name, parameter in unwrap_model(model).named_parameters()}
        grouped_names: list[list[str]] = []
        if param_groups is not None:
            seen_parameters: set[nn.Parameter] = set()
            for parameter_group in param_groups:
                names: list[str] = []
                for parameter in parameter_group["params"]:
                    if parameter not in parameter_names or parameter in seen_parameters:
                        raise ValueError("Host optimizer groups must contain distinct parameters from this model")
                    names.append(parameter_names[parameter])
                    seen_parameters.add(parameter)
                grouped_names.append(names)
        prepared_model = self.prepare_model(model) if prepare_model_fn is None else prepare_model_fn(model)
        if param_groups is not None:
            raw_model = unwrap_model(prepared_model)
            param_groups = [
                {**parameter_group, "params": [raw_model.get_parameter(name) for name in names]}
                for parameter_group, names in zip(param_groups, grouped_names)
            ]
        optimizer = (
            self.build_optimizer(
                prepared_model, param_groups=param_groups, use_fp32_master_weights=use_fp32_master_weights
            )
            if build_optimizer_fn is None
            else build_optimizer_fn(prepared_model)
        )
        scheduler = self.build_scheduler(optimizer) if build_scheduler_fn is None else build_scheduler_fn(optimizer)
        self.deepspeed_manages_scheduler = False
        if self.training_args.distributed_strategy == "deepspeed":
            ds_scheduler_arg = scheduler if deepspeed_manages_scheduler else None
            prepared_model, optimizer, ds_scheduler, ds_config = initialize_deepspeed(
                prepared_model, optimizer, ds_scheduler_arg, self.training_args, self.context
            )
            if deepspeed_manages_scheduler:
                scheduler = ds_scheduler
            self.deepspeed_config = ds_config
            self.deepspeed_manages_scheduler = deepspeed_manages_scheduler
        self.bind_training_state(prepared_model, optimizer, scheduler)
        self.manages_runtime = manage_runtime
        if manage_runtime and (self.training_args.use_pytorch_profiler or self.training_args.use_nsys_profiler):
            self.profiler = Profiler(self.training_args, self.context, self.training_args.output_dir)
            self.profiler.start()

    def bind_training_state(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
    ) -> None:
        """Adopt prepared model and optimizer state, including caller-owned construction hooks."""
        if self.closed:
            raise RuntimeError("The training engine is closed")
        if self.model is not None:
            raise RuntimeError("The training model is already set up")
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        if model not in self.prepared_models:
            self.prepared_models.append(model)
        self.model_residency = ModelResidency(model, device=self.device, training_args=self.training_args)

    def build_optimizer(
        self,
        model: nn.Module,
        *,
        param_groups: list[OptimizerParamGroup] | None = None,
        use_fp32_master_weights: bool = False,
        training_args: TrainingArgs | None = None,
    ) -> torch.optim.Optimizer:
        """Build a shared LoongForge optimizer over the supplied parameter groups."""
        if self.training_args.use_tensor_wise_optimizer:
            if training_args is not None:
                raise ValueError("TensorWise requires a single optimizer for the full model")
            return self._build_tensor_wise_optimizer(model, param_groups)
        return build_optimizer(
            model,
            self.training_args if training_args is None else training_args,
            param_groups=param_groups,
            use_fp32_master_weights=use_fp32_master_weights,
        )

    def _build_tensor_wise_optimizer(
        self, model: nn.Module, param_groups: list[OptimizerParamGroup] | None
    ) -> TensorWiseOptimizer:
        args = self.training_args
        groups = build_param_groups(model, args) if param_groups is None else param_groups
        names = {parameter: name for name, parameter in model.named_parameters() if parameter.requires_grad}
        if {parameter for group in groups for parameter in group["params"]} != names.keys():
            raise ValueError("TensorWise requires all trainable parameters in the primary optimizer")

        def create_inner_optimizer(tensor_wise: TensorWiseOptimizer) -> torch.optim.Optimizer:
            masters = tensor_wise.master
            local_groups: list[OptimizerParamGroup] = [
                {**group, "params": [masters[names[p]] for p in group["params"] if names[p] in masters]}
                for group in groups
            ]
            return build_optimizer(tensor_wise.optimizer_view(), args, param_groups=local_groups)

        if isinstance(self.optimizer, TensorWiseOptimizer):
            self.optimizer.set_inner_optimizer(create_inner_optimizer(self.optimizer))
            return self.optimizer
        ndims = DEFAULT_MUON_NDIMS if args.optimizer.lower() == "muon" else ()
        return TensorWiseOptimizer(
            model,
            DefaultParameterPolicy(muon_ndims=ndims),
            create_inner_optimizer,
            rank=self.context.rank,
            world_size=self.context.world_size,
            collective_config=CollectiveConfig.from_config(self.tensor_wise_config),
        )

    def build_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        training_args: TrainingArgs | None = None,
    ) -> torch.optim.lr_scheduler.LRScheduler:
        """Build the configured scheduler over primary or component optimizer state."""
        return build_scheduler(optimizer, self.training_args if training_args is None else training_args)

    def reset_optimizer(self, *, param_groups: list[OptimizerParamGroup], use_fp32_master_weights: bool) -> None:
        """Start a new optimization phase on the prepared model, keeping global step counters."""
        if self.closed or self.model is None:
            raise RuntimeError("An active training model is required to reset the optimizer")
        if self.model_offloaded or self.optimizer_offloaded:
            raise RuntimeError("Model and optimizer must be resident to reset the optimizer")
        optimizer = self.build_optimizer(
            self.model, param_groups=param_groups, use_fp32_master_weights=use_fp32_master_weights
        )
        scheduler = self.build_scheduler(optimizer)
        self.optimizer, self.scheduler = optimizer, scheduler

    def zero_grad(self, *, optimizer: torch.optim.Optimizer | None = None, set_to_none: bool = True) -> None:
        """Clear the selected optimizer's gradients when its caller advances the loop."""
        selected_optimizer = self.optimizer if optimizer is None else optimizer
        if selected_optimizer is None:
            raise RuntimeError("No training optimizer is set up")
        selected_optimizer.zero_grad(set_to_none=set_to_none)

    def scheduler_step(self, scheduler: torch.optim.lr_scheduler.LRScheduler | None = None) -> None:
        """Advance the selected scheduler at the caller's configured frequency."""
        selected_scheduler = self.scheduler if scheduler is None else scheduler
        if selected_scheduler is None:
            raise RuntimeError("No training scheduler is set up")
        selected_scheduler.step()

    def move_optimizer_state(self, optimizer: torch.optim.Optimizer, *, device: torch.device) -> None:
        """Move complete optimizer state, including FP32 master parameters."""
        move_optimizer_state(optimizer, device)

    @contextmanager
    def forward_context(
        self,
        *,
        enable_autocast: bool = True,
        fp8_context: AbstractContextManager[None] | None = None,
    ) -> Iterator[None]:
        """Create precision contexts around the caller's parallel model forward."""
        if self.closed:
            raise RuntimeError("The training engine is closed")
        with torch.autocast(
            self.device.type,
            dtype=self.compute_dtype,
            enabled=enable_autocast and self.compute_dtype != torch.float32,
        ):
            with fp8_forward_context(self.training_args) if fp8_context is None else fp8_context:
                yield

    def forward(
        self,
        arguments: Mapping[str, ModelArgument],
        *,
        model: nn.Module | None = None,
    ) -> ModelResult:
        """Run a keyword forward with a fresh AMP and FP8 context."""
        if self.closed:
            raise RuntimeError("The training engine is closed")
        selected_model = self._resolve_model(model)
        if selected_model is self.model and self.model_offloaded:
            raise RuntimeError("The training model is offloaded")
        residency = self.inference_residencies.get(unwrap_model(selected_model))
        if residency is not None and residency.offloaded:
            raise RuntimeError("The inference model is offloaded")
        with self.forward_context():
            return selected_model(**arguments)

    @contextmanager
    def before_micro_batch(self, *, is_last: bool, model: nn.Module | None = None) -> Iterator[None]:
        """Gate gradient communication around a complete forward/backward micro-batch."""
        selected_model = self._resolve_model(model)
        if (
            self.manages_runtime
            and self.training_args.cuda_graph_impl == "local"
            and selected_model is self.model
            and self.completed_steps >= self.training_args.cuda_graph_warmup_steps
            and self.graph_step != self.completed_steps
        ):
            if self.graph_step is None:
                self.compile_model(selected_model)
            # Accumulated gradients must stay live across replays within one optimizer step.
            torch.compiler.cudagraph_mark_step_begin()
            self.graph_step = self.completed_steps
        if is_deepspeed_engine(selected_model):
            selected_model.set_gradient_accumulation_boundary(is_last)
            yield
            return
        if isinstance(self.optimizer, TensorWiseOptimizer) and selected_model is self.model and is_last:
            self.optimizer.prepare_for_backward()
        if isinstance(selected_model, DistributedDataParallel):
            broadcast_buffers = selected_model.broadcast_buffers

            def retain_micro_batch_buffers(
                module: DistributedDataParallel,
                inputs: tuple[object, ...],
                output: object,
            ) -> None:
                module.broadcast_buffers = False

            broadcast_hook = selected_model.register_forward_hook(retain_micro_batch_buffers)
            try:
                if is_last:
                    yield
                elif selected_model.static_graph and id(selected_model) not in self.static_graph_bootstrapped:
                    yield
                    self.static_graph_bootstrapped.add(id(selected_model))
                else:
                    with selected_model.no_sync():
                        yield
            finally:
                broadcast_hook.remove()
                selected_model.broadcast_buffers = broadcast_buffers
        elif is_last or selected_model in self.fsdp_accumulation_roots:
            yield
        elif is_dmuon_model(selected_model):
            import dmuon

            with dmuon.no_sync(selected_model):
                if self.manages_runtime and isinstance(selected_model, FSDPModule):
                    # DMuon also disables FSDP sync for unused heads that have never been unsharded.
                    selected_model.set_requires_gradient_sync(True)
                    with self._accumulate_fsdp_gradients(selected_model):
                        yield
                else:
                    yield
        elif isinstance(selected_model, FSDPModule):
            with self._accumulate_fsdp_gradients(selected_model):
                yield
        else:
            yield

    @contextmanager
    def _accumulate_fsdp_gradients(self, selected_model: nn.Module) -> Iterator[None]:
        fsdp_modules = [module for module in selected_model.modules() if isinstance(module, FSDPModule)]
        accumulated_modules = self.fsdp_forward_modules.intersection(fsdp_modules)
        for module in accumulated_modules:
            module.set_requires_gradient_sync(False, recurse=False)
        self.fsdp_accumulation_roots.add(selected_model)

        def disable_forward_gradient_sync(
            module: FSDPModule, inputs: tuple[object, ...]
        ) -> None:
            module.set_requires_gradient_sync(False, recurse=False)
            accumulated_modules.add(module)
            self.fsdp_forward_modules.add(module)

        forward_hooks = [
            module.register_forward_pre_hook(disable_forward_gradient_sync)
            for module in fsdp_modules
            if module not in accumulated_modules
        ]
        try:
            yield
        finally:
            for forward_hook in forward_hooks:
                forward_hook.remove()
            for module in accumulated_modules:
                module.set_requires_gradient_sync(True, recurse=False)
            self.fsdp_accumulation_roots.remove(selected_model)

    def backward(self, loss: torch.Tensor) -> None:
        """Backpropagate the caller's already-reduced micro-batch loss."""
        if is_deepspeed_engine(self.model):
            self.model.backward(loss, scale_wrt_gas=False)
            return
        self.scaler.scale(loss).backward()

    def unscale_gradients(self, optimizer: torch.optim.Optimizer | None = None) -> None:
        """Unscale once before a caller's optimizer-specific gradient operations."""
        selected_optimizer = self.optimizer if optimizer is None else optimizer
        if selected_optimizer is None:
            raise RuntimeError("No training optimizer is set up")
        if self.scaler.is_enabled():
            self.scaler.unscale_(selected_optimizer)

    def record_update(self, *, succeeded: bool) -> None:
        """Record one attempted training step and run runtime post-step hooks."""
        self.completed_steps += 1
        if succeeded:
            self.successful_steps += 1
        if self.manages_runtime:
            self._after_update()

    def run_captured_step(
        self,
        step_fn: Callable[[], tuple[StepPayloadT, float]],
    ) -> tuple[StepPayloadT, float]:
        """Execute a caller-captured full-iteration update and record one completion."""
        if self.closed:
            raise RuntimeError("The training engine is closed")
        if self.model is None or self.optimizer is None:
            raise RuntimeError("No training optimizer is set up")
        payload, gradient_norm = step_fn()
        self.record_update(succeeded=isfinite(gradient_norm))
        return payload, gradient_norm

    def optimizer_step(
        self, *, gradient_norm: float | None = None, active_group: str | None = None
    ) -> tuple[float, list[float]]:
        """Attempt an update while preserving gradients and scheduler position.

        Supply a precomputed norm for a full update, or select a named group
        to discard other gradients before unscaling and clipping.
        """
        if self.model is None or self.optimizer is None:
            raise RuntimeError("No training optimizer is set up")
        if is_deepspeed_engine(self.model):
            if active_group is not None or gradient_norm is not None:
                raise ValueError("DeepSpeed owns the full gradient update and clipping")
            self.model.step()
            assert self.model.optimizer is not None
            self.record_update(succeeded=not self.model.optimizer.overflow)
            return float(self.model.get_global_grad_norm()), [
                float(group["lr"]) for group in self.optimizer.param_groups
            ]
        return self.step_optimizer(
            self.optimizer, count_attempt=True, gradient_norm=gradient_norm, active_group=active_group
        )

    def step_optimizer(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        model: nn.Module | None = None,
        clip_grad: float | None = None,
        count_attempt: bool = False,
        gradient_norm: float | None = None,
        active_group: str | None = None,
    ) -> tuple[float, list[float]]:
        """Attempt a component update with the shared AMP scaler.

        Before supplying gradient_norm, unscale gradients and compute their norm.
        """
        if self.closed:
            raise RuntimeError("The training engine is closed")
        if isinstance(optimizer, DMuonOptimizerAdapter) and optimizer is not self.optimizer:
            raise ValueError("The LoongForge DMuon adapter supports only the primary full-model optimizer")
        selected_model = self._resolve_model(model)
        is_training_model = self.model is not None and unwrap_model(selected_model) is unwrap_model(self.model)
        if (optimizer is self.optimizer and self.optimizer_offloaded) or (is_training_model and self.model_offloaded):
            raise RuntimeError("Model and optimizer must be resident for an update")
        if isinstance(optimizer, TensorWiseOptimizer):
            optimizer.finish_gradient_reduction()
        if active_group is not None:
            if gradient_norm is not None or isinstance(optimizer, DMuonOptimizerAdapter):
                raise ValueError("A named group update requires per-parameter gradients before clipping")
            if not any(group.get("name") == active_group for group in optimizer.param_groups):
                raise ValueError(f"Unknown optimizer parameter group {active_group!r}")
            for group in optimizer.param_groups:
                if group.get("name") != active_group:
                    for parameter in group["params"]:
                        parameter.grad = None
        if gradient_norm is None:
            self.unscale_gradients(optimizer)
            threshold = self.training_args.clip_grad if clip_grad is None else clip_grad
            optimized_parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
            if isinstance(optimizer, TensorWiseOptimizer):
                gradient_norm = optimizer.clip_grad_norm_(threshold)
            elif isinstance(optimizer, DMuonOptimizerAdapter):
                gradient_norm = optimizer.clip_grad_norm(threshold if threshold > 0 else float("inf"))
            elif threshold > 0:
                gradient_norm = clip_gradients(selected_model, threshold, parameters=optimized_parameters)
            else:
                gradient_norm = get_grad_norm(selected_model, parameters=optimized_parameters)
        has_finite_norm = isfinite(gradient_norm)
        previous_scale = self.scaler.get_scale()
        if has_finite_norm:
            self.scaler.step(optimizer)
        self.scaler.update()
        if count_attempt:
            self.record_update(succeeded=has_finite_norm and self.scaler.get_scale() >= previous_scale)
        return gradient_norm, [float(group["lr"]) for group in optimizer.param_groups]

    def _after_update(self) -> None:
        if self.training_args.async_save:
            maybe_finalize_pending_save(self.context, self.completed_steps)
        if self.profiler is not None and self.profiler.is_active:
            self.profiler.step(self.completed_steps)
            if self.profiler.should_stop(self.completed_steps):
                self.profiler.stop()
                self.profiler = None
        interval = self.training_args.manual_gc_interval
        if self.training_args.manual_gc and interval > 0 and self.completed_steps % interval == 0:
            gc.collect()

    def export_weights(
        self,
        *,
        cpu_offload: bool,
        full_state_dict: bool | None = None,
        model: nn.Module | None = None,
        trainable_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Keep distributed weights sharded by default when the model supports it."""
        selected_model = self._resolve_model(model)
        return export_model_weights(
            selected_model,
            cpu_offload=cpu_offload,
            full_state_dict=full_state_dict,
            trainable_only=trainable_only,
        )

    def load_weights(self, weights: dict[str, torch.Tensor], *, model: nn.Module | None = None) -> None:
        """Load canonical synchronization weights and invalidate model-local FP8 caches."""
        selected_model = self._resolve_model(model)
        release_model_cache(selected_model, self.training_args)
        load_model_weights(selected_model, weights)
        if is_deepspeed_engine(selected_model):
            assert selected_model.optimizer is not None
            selected_model.optimizer.refresh_fp32_params()
        elif selected_model is self.model and self.optimizer is not None:
            synchronize_optimizer_master_weights(self.optimizer)

    def offload_model(self, *, include_gradients: bool = False) -> None:
        """Offload model storage and optionally its retained gradients."""
        if self.model_residency is None:
            raise RuntimeError("No model is set up")
        self._replace_model_wrapper(self.model_residency.offload(include_gradients=include_gradients))

    def onload_model(self, *, include_gradients: bool = False) -> None:
        """Restore model storage and retained gradients on the training device."""
        if self.model_residency is None:
            raise RuntimeError("No model is set up")
        self._replace_model_wrapper(self.model_residency.onload(include_gradients=include_gradients))

    def _replace_model_wrapper(self, model: nn.Module) -> None:
        previous_model = self.model
        self.model = model
        if previous_model in self.prepared_models:
            self.prepared_models[self.prepared_models.index(previous_model)] = self.model

    def offload_optimizer(self) -> None:
        """Offload optimizer state and FP32 masters."""
        if self.optimizer is None:
            raise RuntimeError("No optimizer is set up")
        self.move_optimizer_state(self.optimizer, device=torch.device("cpu"))
        self.optimizer_offloaded = True

    def onload_optimizer(self) -> None:
        """Restore optimizer state and FP32 masters."""
        if self.optimizer is None:
            raise RuntimeError("No optimizer is set up")
        self.move_optimizer_state(self.optimizer, device=self.device)
        self.optimizer_offloaded = False

    def optimizer_checkpoint_state(
        self, optimizer: torch.optim.Optimizer, *, model: nn.Module | None = None
    ) -> dict[str, CheckpointValue]:
        """Snapshot a component's complete rank-local optimizer and master state."""
        selected_model = self.model if model is None else model
        if selected_model is None:
            raise RuntimeError("No model is supplied for the optimizer")
        return optimizer_checkpoint_state(selected_model, optimizer, self.context)

    def load_optimizer_checkpoint_state(
        self,
        optimizer: torch.optim.Optimizer,
        state: dict[str, CheckpointValue],
        *,
        model: nn.Module | None = None,
    ) -> None:
        """Restore a component's complete optimizer state under the same topology."""
        selected_model = self.model if model is None else model
        if selected_model is None:
            raise RuntimeError("No model is supplied for the optimizer")
        load_optimizer_checkpoint_state(selected_model, optimizer, state, self.context)

    def save_checkpoint(
        self,
        directory: Path,
        *,
        step: int,
        extra_state: dict[str, CheckpointValue],
        epoch: int = 0,
        training_args: TrainingArgs | None = None,
        model_cfg: CheckpointConfiguration | dict[str, CheckpointValue] | None = None,
        data_cfg: CheckpointConfiguration | dict[str, CheckpointValue] | None = None,
        wait: bool = True,
        export_deepspeed: bool = True,
    ) -> str | None:
        """Save engine state and caller state in the caller's exact checkpoint directory."""
        if self.model is None or self.optimizer is None:
            raise RuntimeError("No training model is set up")
        checkpoint_args = self.training_args if training_args is None else training_args
        payload: dict[str, CheckpointValue] = {
            "torch_engine": {
                "scaler": dict(self.scaler.state_dict()),
                "completed_steps": self.completed_steps,
                "successful_steps": self.successful_steps,
            },
            "extra_state": dict(extra_state),
        }
        if is_deepspeed_engine(self.model) and checkpoint_args.save_training_state:
            if not self.deepspeed_manages_scheduler:
                assert self.scheduler is not None
                payload["scheduler"] = dict(self.scheduler.state_dict())
            saved_path = save_deepspeed_checkpoint(
                self.model,
                checkpoint_dir=str(directory),
                step=step,
                epoch=epoch,
                dataloader_state=payload,
                ctx=self.context,
                exact_directory=True,
            )
            if export_deepspeed:
                export_format = resolve_deepspeed_export_format(checkpoint_args)
                if export_format:
                    export_deepspeed_checkpoint(str(directory), export_format, self.context)
            return saved_path
        if is_dmuon_model(self.model):
            checkpoint_args = replace(checkpoint_args, save_format="pt", async_save=False)
        elif hasattr(self.optimizer, "local_checkpoint_state_dict"):
            checkpoint_args = replace(checkpoint_args, save_format="dcp")
        save_checkpoint_directory(
            unwrap_model(self.model) if is_deepspeed_engine(self.model) else self.model,
            self.optimizer,
            self.scheduler,
            step,
            directory,
            self.context,
            checkpoint_args,
            dataloader_state=payload,
            epoch=epoch,
            model_cfg=model_cfg,
            data_cfg=data_cfg,
        )
        if wait:
            flush_pending_save(self.context)
        return str(directory)

    def load_checkpoint(
        self, directory: Path, *, restore_rng: bool = True, load_model: bool = True
    ) -> dict[str, CheckpointValue]:
        """Restore training state and return caller state, optionally deferring rank RNG."""
        if self.model is None or self.optimizer is None:
            raise RuntimeError("No training model is set up")
        flush_pending_save(self.context)
        release_model_cache(self.model, self.training_args)
        if is_deepspeed_engine(self.model):
            self.restored_epoch, checkpoint_payload, self.pending_rng_state = resume_deepspeed_checkpoint(
                self.model, str(directory), self.context
            )
            if "scheduler" in checkpoint_payload:
                assert self.scheduler is not None
                self.scheduler.load_state_dict(checkpoint_payload["scheduler"])
            if restore_rng:
                self.restore_rng_state()
        else:
            if load_model and detect_checkpoint_format(str(directory)) != "dcp" and not is_dmuon_model(self.model):
                load_pretrained(self.model, str(directory), self.context, strict=True)
            self.restored_epoch, checkpoint_payload, self.pending_rng_state = resume_training_state(
                self.model, self.optimizer, self.scheduler, str(directory), self.context, restore_rng=restore_rng
            )
        if "torch_engine" not in checkpoint_payload:
            return checkpoint_payload
        engine_payload = checkpoint_payload["torch_engine"]
        self.scaler.load_state_dict(engine_payload["scaler"])
        self.graph_step = None
        self.completed_steps = engine_payload["completed_steps"]
        self.successful_steps = engine_payload["successful_steps"]
        return checkpoint_payload["extra_state"]

    def restore_rng_state(self) -> None:
        """Restore a deferred rank RNG stream once after caller initialization."""
        if self.pending_rng_state is not None:
            restore_rank_rng_state(self.pending_rng_state, self.context)
            self.pending_rng_state = None

    def close(self) -> None:
        """Await saves and release model-local caches and owned process groups."""
        if self.closed:
            return
        flush_pending_save(self.context)
        if self.profiler is not None:
            self.profiler.stop()
        if self.restore_gc:
            gc.enable()
        if self.manages_runtime and isinstance(self.optimizer, TensorWiseOptimizer):
            self.optimizer.close()
        for model in self.prepared_models:
            release_model_cache(model, self.training_args, unregister=True)
        if is_deepspeed_engine(self.model):
            self.model.destroy()
            # DeepSpeedEngine.__del__ calls destroy() again; clear the optimizer
            # after the explicit, collective-safe teardown to make it idempotent.
            self.model.optimizer = None
        self.prepared_models.clear()
        self.inference_residencies.clear()
        self.compiled_models.clear()
        self.fsdp_forward_modules.clear()
        self.fsdp_accumulation_roots.clear()
        self.model = None
        self.model_residency = None
        self.optimizer = None
        self.scheduler = None
        self.pending_rng_state = None
        if self.owns_context:
            self.context.destroy()
        self.closed = True


class TorchTrainer(ABC):
    """Native PyTorch distributed training loop built on a single TorchEngine instance.

    Lifecycle: ``__init__(training_args, model_cfg, data_cfg) -> train() -> [_setup -> _training_loop -> _finalize]``.

    ``TorchEngine`` owns model, optimizer, scheduler, scaler, residency, and step counters
    once setup completes. The trainer owns loop orchestration, data iterators, epoch
    tracking, metrics, logging, and task-specific extension hooks.
    """

    def __init__(self, training_args: TrainingArgs, model_cfg: object, data_cfg: object) -> None:
        self.training_args: TrainingArgs = training_args
        self.model_cfg: object = model_cfg
        self.data_cfg: object = data_cfg

        # Initialized in _setup() or injected by step-by-step callers; cleared
        # once TorchEngine binds active training state.
        self.ctx: DistributedContext | None = None
        self.engine: TorchEngine | None = None
        self._staged_model: nn.Module | None = None
        self._staged_optimizer: torch.optim.Optimizer | None = None
        self._staged_lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
        self._staged_completed_steps: int = 0
        self.dataloaders: dict[str, DataLoader] = {}
        self.logger: TrainingLogger | None = None

        # Training loop counters
        self.current_epoch: int = 0
        self.train_iters: int = training_args.train_iters
        self.nan_iterations: int = 0
        self.skipped_iterations: int = 0

        # Data iterators (managed by _fetch_batch for epoch cycling)
        self._data_iters: dict[str, Iterator[object]] = {}
        self._resume_dataloader_state: dict[str, dict[str, object]] = {}
        self._lora_resume_adapter_path: str | None = None
        self._epochs: dict[str, int] = {}
        self._stage_timers: StageTimers | None = None

    @property
    def model(self) -> nn.Module | None:
        if self.engine is not None and not self.engine.closed and self.engine.model is not None:
            return self.engine.model
        return self._staged_model

    @model.setter
    def model(self, value: nn.Module | None) -> None:
        if self.engine is not None and not self.engine.closed and self.engine.model is not None:
            self.engine.model = value
            self._staged_model = None
            return
        self._staged_model = value

    @property
    def optimizer(self) -> torch.optim.Optimizer | None:
        if self.engine is not None and not self.engine.closed and self.engine.optimizer is not None:
            return self.engine.optimizer
        return self._staged_optimizer

    @optimizer.setter
    def optimizer(self, value: torch.optim.Optimizer | None) -> None:
        if self.engine is not None and not self.engine.closed and self.engine.optimizer is not None:
            self.engine.optimizer = value
            self._staged_optimizer = None
            return
        self._staged_optimizer = value

    @property
    def lr_scheduler(self) -> torch.optim.lr_scheduler.LRScheduler | None:
        if self.engine is not None and not self.engine.closed and self.engine.scheduler is not None:
            return self.engine.scheduler
        return self._staged_lr_scheduler

    @lr_scheduler.setter
    def lr_scheduler(self, value: torch.optim.lr_scheduler.LRScheduler | None) -> None:
        if self.engine is not None and not self.engine.closed and self.engine.scheduler is not None:
            self.engine.scheduler = value
            self._staged_lr_scheduler = None
            return
        self._staged_lr_scheduler = value

    @property
    def completed_steps(self) -> int:
        if self.engine is not None:
            return self.engine.completed_steps
        return self._staged_completed_steps

    @completed_steps.setter
    def completed_steps(self, value: int) -> None:
        if self.engine is not None:
            self.engine.completed_steps = value
        else:
            self._staged_completed_steps = value

    def _clear_staged_state(self) -> None:
        """Drop pre-bind staging references once TorchEngine owns active state."""
        self._staged_model = None
        self._staged_optimizer = None
        self._staged_lr_scheduler = None

    def _require_model(self, model: nn.Module | None) -> nn.Module:
        """Resolve an explicit model argument or fall back for standalone test callers."""
        target = self.model if model is None else model
        if target is None:
            raise RuntimeError("No model is available on the trainer")
        return target

    def _require_optimizer(self, optimizer: torch.optim.Optimizer | None) -> torch.optim.Optimizer:
        """Resolve an explicit optimizer argument or fall back for standalone test callers."""
        target = self.optimizer if optimizer is None else optimizer
        if target is None:
            raise RuntimeError("No optimizer is available on the trainer")
        return target

    # ═══════════════════════════════════════════════
    # Public interface
    # ═══════════════════════════════════════════════

    def train(self) -> None:
        """Main entry point."""
        self._setup()
        try:
            self._training_loop()
        except BaseException:
            self._on_train_exception()
            raise
        self._finalize()

    # ═══════════════════════════════════════════════
    # Setup
    # ═══════════════════════════════════════════════

    def _ensure_engine(self) -> TorchEngine:
        """Create the trainer's single TorchEngine from the initialized distributed context."""
        if self.engine is None:
            if self.ctx is None:
                raise RuntimeError("DistributedContext must be initialized before creating TorchEngine")
            self.engine = TorchEngine(
                self.training_args,
                device=self.ctx.device,
                rank=self.ctx.rank,
                world_size=self.ctx.world_size,
                context=self.ctx,
                use_gradient_scaling=False,
            )
            self.engine.completed_steps = self._staged_completed_steps
        return self.engine

    def _ensure_engine_bound(self) -> TorchEngine:
        """Ensure step-by-step callers have bound model, optimizer, and scheduler onto the engine."""
        engine = self._ensure_engine()
        if engine.model is None:
            if self._staged_model is None or self._staged_optimizer is None:
                raise RuntimeError("Model and optimizer must be configured before binding TorchEngine")
            engine.bind_training_state(self._staged_model, self._staged_optimizer, self._staged_lr_scheduler)
            self._clear_staged_state()
        return engine

    def _setup(self) -> None:
        """One-shot initialization of all training resources."""
        training_args = self.training_args

        # 1. Distributed context and single TorchEngine instance for all strategies.
        self.ctx = DistributedContext()
        self.ctx.init()
        engine = self._ensure_engine()

        # 2. Seed — use the same seed on all ranks.
        configure_runtime(training_args)

        # 3. Output directories + logging
        self.output_dir = training_args.output_dir
        self.checkpoint_dir = os.path.join(self.output_dir, "checkpoints")
        if self.ctx.is_main:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.ctx.barrier()
        setup_logging(self.output_dir, self.ctx.rank)
        self._configure_backend_precision()

        log_effective_config(training_args, self.model_cfg, self.data_cfg)
        self._configure_manual_gc()

        # 4. TrainingLogger (initialize early for logging during setup)
        self.logger = TrainingLogger(
            output_dir=self.output_dir,
            wandb_project=training_args.wandb_project,
            wandb_mode=training_args.wandb_mode,
            is_main=self.ctx.is_main,
            model_cfg=self.model_cfg,
            tensorboard_dir=training_args.tensorboard_dir,
            tensorboard_queue_size=training_args.tensorboard_queue_size,
            run_name=os.path.basename(self.output_dir),
        )

        # 5. Build model
        with log_stage(
            "model",
            start_msg=(
                f"start building model: model_type={self.model_cfg.model_type}, "
                f"class={self.model_cfg.__class__.__name__}"
            ),
            end_msg="model built in {elapsed}",
        ):
            raw_model = self._build_model()
            self.model = raw_model

        # 6. Pretrained weights / Resume (before wrapping)
        latest_path: str | None = None
        if training_args.resume:
            if training_args.distributed_strategy == "deepspeed":
                latest_path, latest_step, latest_epoch = get_latest_deepspeed_checkpoint(self.checkpoint_dir)
            else:
                latest_path, latest_step, latest_epoch = get_latest_checkpoint(self.checkpoint_dir)
            assert latest_path, (
                f"--resume set but no checkpoint was found in {self.checkpoint_dir}. "
                f"Point --output-dir to a run whose checkpoints/ directory contains "
                f"a checkpoint, or drop --resume to start from scratch."
            )
            with log_stage(
                "ckpt",
                start_msg=f"resume requested: dir=={latest_path}",
                end_msg="resume done in {elapsed}",
            ):
                self._handle_resume(latest_path, latest_step, latest_epoch)
                engine.completed_steps = latest_step
                self.current_epoch = latest_epoch
                self.logger.log_resume(latest_step)
        elif training_args.pretrained_checkpoint:
            if not training_args.init_on_meta:
                with log_stage(
                    "ckpt",
                    start_msg=f"loading pretrained: {training_args.pretrained_checkpoint}",
                    end_msg="pretrained loaded in {elapsed}",
                ):
                    self._load_pretrained(training_args.pretrained_checkpoint)
        else:
            logger.info("No pretrained weights or resume checkpoint found. Using random initialization.")

        raw_model = self._apply_lora_before_wrap(raw_model)
        self.model = raw_model
        self._freeze_modules(training_args.freeze_modules)

        # 7 & 8. Unified model preparation, optimizer, scheduler, and DeepSpeed wrapping via TorchEngine.setup().
        def prepare_wrapped_model(unwrapped: nn.Module) -> nn.Module:
            if training_args.distributed_strategy == "deepspeed":
                return unwrapped
            with log_stage(
                "wrap_model",
                start_msg=f"wrap_model: strategy={training_args.distributed_strategy}, dtype={training_args.dtype}",
                end_msg="done in {elapsed}",
            ):
                wrapped = self._wrap_model_for_training(unwrapped)
                self.model = wrapped
                return wrapped

        def create_optimizer(prepared: nn.Module) -> torch.optim.Optimizer:
            with log_stage("optimizer", start_msg="building optimizer", end_msg="optimizer built in {elapsed}"):
                return self._build_optimizer(prepared)

        engine.setup(
            raw_model,
            prepare_model_fn=prepare_wrapped_model,
            build_optimizer_fn=create_optimizer,
            build_scheduler_fn=self._build_scheduler,
            manage_runtime=False,
            deepspeed_manages_scheduler=True,
        )
        self._clear_staged_state()

        # 9. Resume optimizer/scheduler/RNG state after wrapping + optimizer creation.
        if training_args.resume and latest_path:
            with log_stage(
                "ckpt",
                start_msg=f"restoring optimizer/scheduler/RNG state from {latest_path}",
                end_msg="optimizer/scheduler/RNG state restored in {elapsed}",
            ):
                dataloader_state = engine.load_checkpoint(Path(latest_path), restore_rng=False, load_model=False)
                if engine.restored_epoch is not None:
                    self.current_epoch = engine.restored_epoch
                self._resume_dataloader_state = dataloader_state or {}

        # 10. Data
        with log_stage("data", start_msg="building dataloaders"):
            self.dataloaders = self._build_dataloaders()
            self._restore_dataloader_states()

        # 11. Print stats
        self.logger.log_param_stats(self.model)

        # Hook
        self._on_train_begin()

    # ═══════════════════════════════════════════════
    # Training loop — Layer 1 (fixed orchestration, shared)
    # ═══════════════════════════════════════════════

    def _training_loop(self) -> None:
        training_args = self.training_args
        log_interval = training_args.log_interval
        detail_log_interval = training_args.detail_log_interval
        save_interval = training_args.save_interval

        prof = Profiler(training_args, self.ctx, self.output_dir)
        prof.start()

        self._stage_timers = StageTimers()

        for name in self.dataloaders:
            self._init_data_iterator(name)
        self._on_after_data_iterators_initialized()

        while self.completed_steps < self.train_iters:
            prof.step(self.completed_steps)
            enable_detail = (
                detail_log_interval > 0
                and (self.completed_steps + 1) % detail_log_interval == 0
            )
            self._stage_timers.set_enabled(enable_detail)

            t0 = time.perf_counter()

            # ── One optimizer step (normal or captured full-iteration update) ──
            log_dict, grad_norm = self._train_step()

            # ── Cross-rank loss aggregation ──
            loss_log_ranks = training_args.loss_log_rank
            if any(r < 0 for r in loss_log_ranks):
                for key in list(log_dict.keys()):
                    if "loss" in key:
                        log_dict[key] = self.ctx.all_reduce_mean(log_dict[key])
            elif self.ctx.rank in loss_log_ranks and self.completed_steps % log_interval == 0:
                self._log_local_loss(log_dict)

            # ── Metrics ──
            step_time = time.perf_counter() - t0
            local_batch_size = training_args.gradient_accumulation_steps * training_args.per_device_batch_size
            global_batch_size = local_batch_size * self.ctx.world_size
            consumed_samples = self.completed_steps * global_batch_size
            metrics = self.logger.collect_metrics(
                log_dict,
                step_time,
                self.completed_steps,
                self.lr_scheduler,
                consumed_samples,
                self.model,
                local_batch_size,
                grad_norm,
            )
            metrics["nan_iterations"] = self.nan_iterations
            metrics["skipped_iterations"] = self.skipped_iterations

            # ── Step-end hook ──
            self._on_step_end(metrics)
            self._maybe_collect_manual_gc()

            # ── Profiler stop ──
            if prof.should_stop(self.completed_steps):
                prof.stop()

            # ── Logging ──
            if self.completed_steps % log_interval == 0:
                self.logger.log_metrics(
                    metrics,
                    self.completed_steps,
                    self.train_iters,
                    training_args.per_device_batch_size,
                    self.ctx.world_size,
                    self.ctx.is_distributed,
                    gradient_accumulation_steps=training_args.gradient_accumulation_steps,
                )

            # ── Per-stage timing log ──
            if enable_detail:
                self.logger.log_stage_times(
                    self._stage_timers,
                    self.ctx,
                    log_level=training_args.timing_log_level,
                    process_group=self.ctx.stage_timing_group,
                )
                self._stage_timers.reset()

            # ── Async checkpoint finalization ──
            maybe_finalize_pending_save(self.ctx, self.completed_steps)

            # ── Checkpoint ──
            if save_interval and self.completed_steps % save_interval == 0:
                self._save_checkpoint()

        prof.stop()

    def _log_local_loss(self, log_dict: dict[str, float]) -> None:
        """Print this rank's own local loss without cross-rank communication."""
        loss_str = " ".join(
            f"{k}={v:.6f}" for k, v in log_dict.items()
            if "loss" in k and isinstance(v, (int, float))
        )
        logger.warning("[rank %d][step %d] %s", self.ctx.rank, self.completed_steps, loss_str)

    # ═══════════════════════════════════════════════
    # Training loop — Layer 2 (one optimizer step, shared)
    # ═══════════════════════════════════════════════

    def _train_step(self) -> tuple[dict[str, float], float]:
        """Run one optimizer step through either a captured update or the shared path."""
        engine = self._ensure_engine_bound()
        captured_step = self._captured_train_step()
        if captured_step is not None:
            return engine.run_captured_step(captured_step)

        st = self._stage_timers
        grad_clip = self.training_args.clip_grad
        uses_deepspeed = is_deepspeed_engine(engine.model)

        self._step_loss_is_nan = False
        self._step_loss_spiked = False

        log_dict = self._run_forward_backward_block()

        if self._step_loss_is_nan:
            self.nan_iterations += 1
        if self._step_loss_spiked:
            self.skipped_iterations += 1

        if uses_deepspeed:
            with st("optimizer"):
                grad_norm, _ = engine.optimizer_step()
            return log_dict, grad_norm

        engine.unscale_gradients()

        if self.training_args.check_for_nan_in_loss_and_grad:
            with st("nan-grad-cleanup"):
                self._clean_nan_gradients()

        with st("grad-clip"):
            if grad_clip > 0:
                grad_norm = self._clip_gradients(grad_clip)
            else:
                grad_norm = self._compute_grad_norm()

        self._after_grad_norm(grad_norm)

        with st("optimizer"):
            with st("optimizer-inner-step"):
                engine.optimizer_step(gradient_norm=grad_norm)
            with st("optimizer-scheduler-step"):
                engine.scheduler_step()

        return log_dict, grad_norm

    # ═══════════════════════════════════════════════
    # Shared helpers
    # ═══════════════════════════════════════════════

    def _should_sync_grads(self, micro: int, grad_accum: int) -> bool:
        """Whether cross-rank gradient synchronization runs on this micro-step."""
        return micro == grad_accum - 1

    @contextmanager
    def _grad_sync_ctx(self, sync_grads: bool) -> Iterator[None]:
        """Gate cross-rank gradient sync around one complete forward/backward micro-step."""
        with self._ensure_engine_bound().before_micro_batch(is_last=sync_grads):
            yield

    # ═══════════════════════════════════════════════
    # Abstract methods — subclass must implement
    # ═══════════════════════════════════════════════

    @abstractmethod
    def _build_model(self) -> nn.Module:
        """Build and return the unwrapped model."""
        ...

    @abstractmethod
    def _build_dataloaders(self) -> dict[str, DataLoader]:
        """Build training dataloaders."""
        ...

    @abstractmethod
    def _train_forward(self, batch: object) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Single forward pass returning ``(loss, log_loss_dict)``."""
        ...

    @abstractmethod
    def _forward_backward(self) -> dict[str, float]:
        """Run one optimizer step's gradient-accumulation loop and return reporting scalars."""
        ...

    @abstractmethod
    def _backward_loss(
        self,
        loss: torch.Tensor,
        log_loss_dict: dict[str, torch.Tensor],
        log_dict: dict[str, float],
        grad_accum: int,
    ) -> None:
        """Scale, guard, and backpropagate one micro-batch loss."""
        ...

    @abstractmethod
    def _build_optimizer(self, model: nn.Module | None = None) -> torch.optim.Optimizer:
        """Build the optimizer for the prepared model."""
        ...

    @abstractmethod
    def _build_scheduler(
        self, optimizer: torch.optim.Optimizer | None = None
    ) -> torch.optim.lr_scheduler.LRScheduler:
        """Build the LR scheduler for the optimizer."""
        ...

    @abstractmethod
    def _clip_gradients(self, max_norm: float) -> float:
        """Clip gradients and return the pre-clip global norm."""
        ...

    @abstractmethod
    def _clean_nan_gradients(self) -> None:
        """Replace NaN/Inf gradients with zero."""
        ...

    def _compute_grad_norm(self) -> float:
        """Return the pre-clip global gradient norm when gradient clipping is off."""
        return get_grad_norm(self.model)

    @abstractmethod
    def _load_pretrained(self, path: str) -> None:
        """Load pretrained weights before wrapping."""
        ...

    @abstractmethod
    def _handle_resume(self, path: str, step: int, epoch: int) -> None:
        """Prepare model weights and assets for resuming from a checkpoint."""
        ...

    @abstractmethod
    def _freeze_modules(self, freeze_str: str) -> None:
        """Freeze specified modules before wrapping."""
        ...

    @abstractmethod
    def _save_checkpoint(self) -> str | None:
        """Persist model, optimizer, scheduler, and caller state to a checkpoint."""
        ...

    @abstractmethod
    def _init_data_iterator(self, name: str) -> None:
        """Initialize the iterator for the named dataloader."""
        ...

    @abstractmethod
    def _advance_epoch(self, name: str) -> None:
        """Advance the named dataloader to its next epoch and reset its iterator."""
        ...

    @abstractmethod
    def _fetch_batch(self, dl_name: str) -> object:
        """Fetch the next batch, cycling the iterator at epoch boundaries."""
        ...

    # ═══════════════════════════════════════════════
    # Optional extension hooks
    # ═══════════════════════════════════════════════

    def _wrap_model_for_training(self, model: nn.Module | None = None) -> nn.Module:
        """Prepare the model through TorchEngine before optimizer construction."""
        standalone = model is None
        wrapped = self._ensure_engine().prepare_model(self._require_model(model))
        if standalone:
            self.model = wrapped
        return wrapped

    def _captured_train_step(self) -> Callable[[], tuple[dict[str, float], float]] | None:
        """Return a captured full-iteration update callable when active, else ``None``."""
        return None

    def _run_forward_backward_block(self) -> dict[str, float]:
        """Run zero_grad + one optimizer step's forward/backward block."""
        with self._stage_timers("optimizer-zero-grad"):
            if not is_deepspeed_engine(self.model):
                self._ensure_engine_bound().zero_grad()
        return self._forward_backward()

    def _after_grad_norm(self, grad_norm: float) -> None:
        """Hook after gradient norm/clipping and before the optimizer step."""

    def _configure_backend_precision(self) -> None:
        """Hook for model-specific backend precision controls."""

    def _fp8_forward_ctx(self) -> AbstractContextManager[None]:
        """Return the FP8 forward context, or a no-op when ``--fp8`` is off."""
        return fp8_forward_context(self.training_args)

    def _apply_lora_before_wrap(self, model: nn.Module) -> nn.Module:
        """Apply generic LoRA injection before distributed wrapping."""
        if not is_lora_enabled(self.training_args):
            return model

        resuming_adapter = self._lora_resume_adapter_path is not None
        with log_stage(
            "lora",
            start_msg="applying LoRA" + (" (resume)" if resuming_adapter else ""),
            end_msg="LoRA applied in {elapsed}",
        ):
            model = apply_lora(
                model,
                self.training_args,
                require_base=not resuming_adapter,
                adapter_path=self._lora_resume_adapter_path,
            )
            if resuming_adapter:
                load_adapter_into_model(model, self._lora_resume_adapter_path)
        return model

    def _on_after_data_iterators_initialized(self) -> None:
        """Hook after dataloader iterators are initialized."""

    def _on_train_begin(self) -> None:
        """Hook before training loop starts."""

    def _on_step_end(self, metrics: dict[str, float]) -> None:
        """Hook after each training step."""

    def _on_train_exception(self) -> None:
        """Cleanup hook invoked when the training loop exits via an exception."""

    # ═══════════════════════════════════════════════
    # Shared helpers (model-independent, reused by subclasses)
    # ═══════════════════════════════════════════════

    def _maybe_restore_rng_once(self) -> None:
        """Restore per-rank RNG state once after the first dataloader iterator starts."""
        if self.engine is not None and self.engine.pending_rng_state is not None:
            self.engine.restore_rng_state()
            if self.ctx is not None and self.ctx.is_main:
                logger.info("RNG state resumed successfully after dataloader iterator init")

    def _restore_dataloader_states(self) -> None:
        """Restore full dataloader states when checkpoints provide them."""
        if not self._resume_dataloader_state:
            return
        for name, state in self._resume_dataloader_state.items():
            dl = self.dataloaders.get(name)
            if dl is None:
                if self.ctx.is_main:
                    logger.warning(f"Checkpoint has dataloader state for unknown loader: {name}")
                continue
            if hasattr(dl, "load_state_dict"):
                dl.load_state_dict(state)
                if self.ctx.is_main:
                    logger.info(f"Restored dataloader state: {name}")
            elif self.ctx.is_main:
                logger.warning(
                    f"Dataloader '{name}' does not support load_state_dict(); "
                    "dataloader state in checkpoint will be ignored."
                )

    def _get_dataloader_state(self) -> dict[str, dict[str, object]]:
        """Return full dataloader states for exact checkpoint resume when supported."""
        states: dict[str, dict[str, object]] = {}
        for name, dl in self.dataloaders.items():
            if name in self._data_iters and hasattr(dl, "state_dict"):
                states[name] = dl.state_dict()
            elif self.ctx.is_main:
                logger.warning(
                    f"Dataloader '{name}' has not been iterated or does not support state_dict(); "
                    "dataloader state will not be saved in this checkpoint."
                )
        return states

    def _configure_manual_gc(self) -> None:
        """Configure optional explicit Python GC cadence."""
        if not self.training_args.manual_gc:
            return
        interval = int(self.training_args.manual_gc_interval)
        if interval < 0:
            raise ValueError("--manual-gc-interval must be >= 0")
        gc.disable()
        gc.collect()
        if self.ctx.is_main:
            cadence = "startup only" if interval == 0 else f"every {interval} steps"
            logger.info("Manual Python GC enabled (%s)", cadence)

    def _maybe_collect_manual_gc(self) -> None:
        if not self.training_args.manual_gc:
            return
        interval = int(self.training_args.manual_gc_interval)
        if interval > 0 and self.completed_steps % interval == 0:
            with self._stage_timers("manual-gc"):
                gc.collect()

    def _shutdown_dataloaders(self) -> None:
        """Explicitly stop persistent DataLoader workers before process teardown."""
        seen: set[int] = set()

        def shutdown_iterator(name: str, iterator: object) -> None:
            if iterator is None:
                return
            iterator_id = id(iterator)
            if iterator_id in seen:
                return
            seen.add(iterator_id)
            shutdown = getattr(iterator, "_shutdown_workers", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception as exc:  # pragma: no cover - best-effort cleanup
                    logger.warning("DataLoader iterator shutdown failed for %s: %s", name, exc)

        for name, iterator in list(self._data_iters.items()):
            shutdown_iterator(name, iterator)
        self._data_iters.clear()

        for name, dataloader in list(self.dataloaders.items()):
            iterator = getattr(dataloader, "_iterator", None)
            shutdown_iterator(name, iterator)
            if hasattr(dataloader, "_iterator"):
                dataloader._iterator = None

    # ═══════════════════════════════════════════════
    # Finalize
    # ═══════════════════════════════════════════════

    def _finalize(self) -> None:
        """End of training: save final checkpoint, export DeepSpeed weights, release engine."""
        save_interval = self.training_args.save_interval
        final_checkpoint_path: str | None = None
        if save_interval and self.completed_steps % save_interval != 0:
            final_checkpoint_path = self._save_checkpoint()

        if self.training_args.distributed_strategy == "deepspeed":
            export_format = resolve_deepspeed_export_format(self.training_args)
            if export_format is not None:
                if final_checkpoint_path is None:
                    candidate = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")
                    if not (
                        os.path.isfile(os.path.join(candidate, "resume_meta.json"))
                        and os.path.isdir(os.path.join(candidate, "deepspeed"))
                    ):
                        final_checkpoint_path = self._save_checkpoint()
                    else:
                        final_checkpoint_path = candidate
                export_deepspeed_checkpoint(final_checkpoint_path, export_format, self.ctx)

        flush_pending_save(self.ctx)
        self.logger.finish()
        self._shutdown_dataloaders()

        if self.training_args.manual_gc:
            gc.enable()

        self.ctx.barrier()
        if self.engine is not None:
            # Retain the trained module reference on the trainer for post-train inspection
            # while closing and marking the engine unavailable for further mutations.
            if self.engine.model is not None and not is_deepspeed_engine(self.engine.model):
                self._staged_model = self.engine.model
            self.engine.close()
        self.ctx.destroy()


__all__ = [
    "ModelArgument",
    "ModelResult",
    "TorchEngine",
    "TorchTrainer",
]
