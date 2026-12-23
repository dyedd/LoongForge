# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""DDP/FSDP wrapping with mixed precision managed by the parallel strategy."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from itertools import chain
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import torch
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import FSDPModule
from torch.nn.parallel import DistributedDataParallel

from loongforge.engines.torch.utils.runtime import parse_dtype_from_str

from .activation_checkpointing import apply_activation_checkpointing
from .context import DistributedContext
from .ddp_utils import DDPConfig, wrap_ddp
from .fp8_utils import apply_fp8_linear_conversion
from .fsdp_utils import FSDPWrapContext, build_mp_policy
from .fsdp_utils.builders import build_ignored_params, cast_storage_dtype
from .fsdp_utils.sharding import shard_model_units
from .utils import is_dmuon_model, is_mixed_param_dtype, should_preserve_param_dtype, unwrap_model

if TYPE_CHECKING:
    from loongforge.training.torch_args import TrainingArgs


logger = logging.getLogger(__name__)


def wrap_model(
    model: nn.Module, training_args: TrainingArgs, ctx: DistributedContext, *, for_inference: bool = False
) -> nn.Module:
    """Wrap model with DDP or FSDP based on CLI training_args; mixed precision included."""
    dtype = parse_dtype_from_str(training_args.dtype)
    # FP8 conversion must precede activation checkpointing: the checkpoint
    # wrapper has to wrap already-converted modules, otherwise the set of
    # tensors saved by the original forward and by recompute diverge.
    apply_fp8_linear_conversion(model, training_args, ctx.device)
    apply_activation_checkpointing(
        model,
        training_args.activation_checkpoint_module_patterns,
        training_args.activation_checkpoint_skip_modules,
        fp8_backend=training_args.fp8_backend if training_args.fp8 else None,
    )

    if training_args.distributed_strategy == "deepspeed" and not for_inference:
        return model
    if not ctx.is_distributed or (for_inference and training_args.distributed_strategy in {"ddp", "deepspeed"}):
        if should_preserve_param_dtype(model):
            return model.to(device=ctx.device)
        return model.to(dtype=dtype, device=ctx.device)

    strategy = training_args.distributed_strategy
    if strategy == "fsdp":
        return _wrap_fsdp(model, training_args, ctx, dtype, for_inference=for_inference)
    if strategy == "ddp":
        return _wrap_ddp(model, training_args, ctx, dtype)
    raise ValueError(f"unsupported distributed strategy {strategy!r}; expected ddp or fsdp")


def _wrap_fsdp(
    model: nn.Module,
    training_args,
    ctx: DistributedContext,
    dtype: torch.dtype,
    *,
    for_inference: bool = False,
) -> nn.Module:
    """Apply FSDP2 wrapping to the model.

    FSDP units are created bottom-up, then the root is wrapped as a catch-all
    group for every parameter not owned by an inner unit (FSDP2 automatically
    skips parameters already assigned to a nested group).

    Unit selection priority:
    1. ``--fsdp-wrap-modules`` explicitly names the inner FSDP units, one unit
       per matched module.
    2. Otherwise consecutive same-class children of ordered containers are
       stacked into one unit until that unit reaches ``--fsdp-min-param-num``,
       plus any ``model._no_split_modules`` class (HuggingFace convention) that
       lives outside such a container.

    ``--fsdp-no-wrap-modules`` classes are never used as units; their
    parameters are still sharded by the closest enclosing group.

    Each step lives in ``fsdp_utils``: unit selection in ``units``, group
    creation in ``sharding``, prefetch edges in ``prefetch``.

    DMuon must claim dedicated parameters before the first shard group.
    """
    use_dmuon = not for_inference and training_args.optimizer.lower() == "dmuon"
    if use_dmuon and hasattr(model, "convert_to_fsdp"):
        model = _wrap_dmuon_fsdp(model, training_args, ctx, dtype)
        _register_delta_fp8_allgather(model, training_args)
        return model

    mesh = build_runtime_device_mesh(training_args, ctx)
    cast_storage_dtype(
        model,
        original_param_dtype=training_args.fsdp_original_param_dtype,
        compute_dtype=torch.float32 if use_dmuon else dtype,
    )
    mp_policy = build_mp_policy(training_args, model)
    if use_dmuon:
        import dmuon

        from loongforge.engines.torch.optimizer.muon_builder import muon_route

        def use_matrix_optimizer(name: str, parameter: nn.Parameter) -> bool:
            return parameter.requires_grad and muon_route(name, parameter) == "muon"

        model.to(device=ctx.device)
        dmuon.dedicate_params(
            model,
            mesh["shard"] if mesh.ndim == 2 else mesh,
            replicate_mesh=mesh["replica"] if mesh.ndim == 2 else None,
            predicate=use_matrix_optimizer,
            param_policy={
                "defaults": {
                    "param_dtype": mp_policy.param_dtype,
                    # Muon initializes momentum from the gradient and restores it in optim_dtype.
                    "grad_dtype": torch.float32,
                    "optim_dtype": torch.float32,
                }
            },
            reshard_after_forward=training_args.fsdp_reshard_default is not False,
        )

    wrap_ctx = FSDPWrapContext(
        fsdp_kwargs={
            "mesh": mesh,
            "mp_policy": mp_policy,
            "ignored_params": build_ignored_params(training_args, model, ctx),
        },
        reshard_default=training_args.fsdp_reshard_default,
        reshard_overrides=training_args.fsdp_reshard_module_overrides or {},
        no_wrap_classes=set(training_args.fsdp_no_wrap_modules or []),
    )

    shard_model_units(model, wrap_ctx, training_args)
    _register_delta_fp8_allgather(model, training_args)
    return model


def _register_delta_fp8_allgather(model: nn.Module, training_args) -> None:
    """Register Delta-FP8 communication for this model's FSDP groups."""
    if not training_args.fsdp_delta_fp8_allgather:
        return

    from .delta_fp8_allgather import register_delta_fp8_allgather

    register_delta_fp8_allgather(
        model,
        block=training_args.fsdp_delta_fp8_block,
        prime_steps=training_args.fsdp_delta_fp8_prime_steps,
        reprime_interval=training_args.fsdp_delta_fp8_reprime_interval,
    )


def release_model_cache(model: nn.Module, training_args: TrainingArgs, *, unregister: bool = False) -> None:
    """Release model-local communication storage when Delta-FP8 is enabled."""
    if not training_args.fsdp_delta_fp8_allgather:
        return
    from loongforge.engines.torch.distributed.delta_fp8_allgather import release_delta_fp8_cache

    release_delta_fp8_cache(model, unregister=unregister)


def _wrap_dmuon_fsdp(
    model: nn.Module,
    training_args,
    ctx: DistributedContext,
    dtype: torch.dtype,
) -> nn.Module:
    """Apply the model-owned FSDP2 + DMuon wrap path.

    Models with a custom wrapping plan choose their own DMuon hook boundaries.
    """
    storage_dtype = (
        parse_dtype_from_str(training_args.fsdp_original_param_dtype)
        if training_args.fsdp_original_param_dtype is not None
        else torch.float32
    )
    model.to(dtype=storage_dtype)

    mp_policy = build_mp_policy(training_args, model=model)
    # FSDP2's own default; ``fsdp_reshard_default`` unset means "leave it alone".
    reshard_after_forward = True if training_args.fsdp_reshard_default is None else training_args.fsdp_reshard_default
    logger.info(
        "DMuon FSDP2: storage_dtype=%s training_dtype=%s reshard_after_forward=%s",
        storage_dtype,
        dtype,
        reshard_after_forward,
    )

    wrapped = model.convert_to_fsdp(
        mesh=build_runtime_device_mesh(training_args, ctx),
        mp_policy=mp_policy,
        offload_policy=None,
        reshard_after_forward=reshard_after_forward,
        use_dmuon=True,
    )
    # The fp32 cast plus per-group sharding leaves the pre-shard full parameters
    # behind in the caching allocator; reclaim before the first forward.
    torch.cuda.empty_cache()
    return wrapped


def _wrap_ddp(model: nn.Module, training_args, ctx: DistributedContext, dtype: torch.dtype) -> nn.Module:
    if should_preserve_param_dtype(model):
        model = model.to(device=ctx.device)
    else:
        model = model.to(dtype=dtype, device=ctx.device)
    return wrap_ddp(
        model,
        device=ctx.device,
        backend=torch.distributed.get_backend_config(),
        config=DDPConfig.from_training_args(training_args),
    )


def build_runtime_device_mesh(training_args: TrainingArgs, context: DistributedContext) -> DeviceMesh:
    """Build a shard or replica/shard mesh on the context device."""
    shard_size = training_args.hsdp_shard_size
    if shard_size is None:
        return init_device_mesh(context.device.type, (context.world_size,), mesh_dim_names=("fsdp",))
    if shard_size < 1 or context.world_size % shard_size:
        raise ValueError(
            f"HSDP requires a positive shard size dividing world_size, got {shard_size} and {context.world_size}"
        )
    mesh = init_device_mesh(
        context.device.type,
        (context.world_size // shard_size, shard_size),
        mesh_dim_names=("replica", "shard"),
    )
    for process_group in mesh.get_all_groups():
        if process_group is not torch.distributed.group.WORLD and process_group not in context.owned_mesh_groups:
            context.owned_mesh_groups.append(process_group)
    return mesh


def prepare_tensor_wise_module(model: nn.Module, training_args: TrainingArgs, device: torch.device) -> nn.Module:
    """Apply activation checkpointing and place a compute replica for TensorWise."""
    apply_activation_checkpointing(
        model, training_args.activation_checkpoint_module_patterns, training_args.activation_checkpoint_skip_modules
    )
    if is_mixed_param_dtype(model, trainable_only=False):
        return model.to(device=device)
    return model.to(dtype=parse_dtype_from_str(training_args.dtype), device=device)


@runtime_checkable
class ModelFinalizer(Protocol):
    """Model initialization performed after parallel wrapping."""

    def post_fsdp_wrap(self, *, device: torch.device, compute_dtype: torch.dtype) -> None: ...


@runtime_checkable
class MetaModelInitializer(Protocol):
    """Allocate meta model parameters after sharding."""

    def materialize(self, device: torch.device, dtype: str) -> None: ...


@runtime_checkable
class ModelPretrainedLoader(Protocol):
    """Load model-owned weights after deferred parameter allocation."""

    def load_pretrained(self, path: str, *, device: torch.device) -> None: ...


def _allocate_parameters(model: nn.Module, device: torch.device) -> None:
    replacements: dict[nn.Parameter, nn.Parameter] = {}
    for name, parameter in list(model.named_parameters(remove_duplicate=False)):
        if parameter not in replacements:
            replacements[parameter] = nn.Parameter(
                torch.empty_like(parameter, device=device), requires_grad=parameter.requires_grad
            )
        path, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(path), leaf, replacements[parameter])


def prepare_model(
    model: nn.Module,
    training_args: TrainingArgs,
    context: DistributedContext,
    *,
    compute_dtype: torch.dtype,
    for_inference: bool,
    use_gradient_scaling: bool,
) -> nn.Module:
    """Apply shared wrapping, retain buffer aliases and finalize model storage."""
    buffer_aliases: dict[tuple[torch.device, torch.dtype, int], list[tuple[str, torch.Tensor]]] = {}
    for name, buffer in model.named_buffers(remove_duplicate=False):
        if not buffer.is_meta and buffer.layout == torch.strided:
            reference_key = (buffer.device, buffer.dtype, buffer.untyped_storage().data_ptr())
            buffer_aliases.setdefault(reference_key, []).append((name, buffer))
    if compute_dtype == torch.float16 and use_gradient_scaling:
        if training_args.distributed_strategy == "ddp":
            training_args = replace(training_args, dtype="fp32")
        elif training_args.fsdp_original_param_dtype is None:
            training_args = replace(training_args, fsdp_original_param_dtype="fp32")
    staged_weights: dict[str, torch.Tensor] | None = None
    if training_args.init_on_meta and not for_inference and not isinstance(model, MetaModelInitializer):
        if training_args.distributed_strategy != "fsdp" or any(p.is_meta for p in model.parameters()):
            raise ValueError("Staging an initialized model on meta requires FSDP and materialized weights")
        # Preserve factory-loaded tensors, including non-persistent buffers and shared parameters.
        staged_weights = {name: value.cpu() for name, value in model.state_dict().items()}
        _allocate_parameters(model, torch.device("meta"))
    prepared_model = wrap_model(model, training_args, context, for_inference=for_inference)
    raw_model = unwrap_model(prepared_model)
    if staged_weights is not None:
        _allocate_parameters(raw_model, context.device)
        set_model_state_dict(
            raw_model, dict(staged_weights), options=StateDictOptions(full_state_dict=True, strict=True)
        )
    elif training_args.init_on_meta and not training_args.resume and not for_inference:
        if not isinstance(raw_model, MetaModelInitializer):
            raise ValueError("Meta initialization requires a model materialize operation")
        raw_model.materialize(context.device, training_args.dtype)
        if training_args.pretrained_checkpoint:
            if not isinstance(raw_model, ModelPretrainedLoader):
                raise ValueError("Deferred pretrained loading requires a model load_pretrained operation")
            raw_model.load_pretrained(training_args.pretrained_checkpoint, device=context.device)
    for aliases in buffer_aliases.values():
        if len(aliases) < 2:
            continue
        name, buffer = aliases[0]
        target_buffer = raw_model.get_buffer(name)
        backing_storage = buffer.as_strided(
            (buffer.untyped_storage().nbytes() // buffer.element_size(),), (1,), storage_offset=0
        ).to(device=target_buffer.device, dtype=target_buffer.dtype)
        restored_buffers: dict[int, torch.Tensor] = {}
        for name, original_buffer in aliases:
            if id(original_buffer) not in restored_buffers:
                restored_buffers[id(original_buffer)] = backing_storage.as_strided(
                    original_buffer.shape, original_buffer.stride(), storage_offset=original_buffer.storage_offset()
                )
                restored_buffers[id(original_buffer)].copy_(raw_model.get_buffer(name))
            module_name, _, buffer_name = name.rpartition(".")
            raw_model.get_submodule(module_name)._buffers[buffer_name] = restored_buffers[id(original_buffer)]
    if isinstance(raw_model, ModelFinalizer):
        raw_model.post_fsdp_wrap(device=context.device, compute_dtype=compute_dtype)
    if not (training_args.init_on_meta and training_args.resume):
        for name, tensor in chain(raw_model.named_parameters(), raw_model.named_buffers()):
            if tensor.is_meta:
                raise RuntimeError(f"Model finalization left {name} on the meta device")
    return prepared_model


class ModelResidency:
    """Retain model identities, tensor aliases and gradients across storage moves."""

    def __init__(self, model: nn.Module, *, device: torch.device, training_args: TrainingArgs) -> None:
        self.model: nn.Module = model
        self.device: torch.device = device
        self.training_args: TrainingArgs = training_args
        self.offloaded: bool = False
        self.gradients_offloaded: bool = False
        self.gradients: dict[str, torch.Tensor] = {}
        self.process_group: torch.distributed.ProcessGroup | None = (
            model.process_group if isinstance(model, DistributedDataParallel) else None
        )
        self.uses_ddp: bool = isinstance(model, DistributedDataParallel)

    @contextmanager
    def inference_context(self) -> Iterator[None]:
        """Restore storage for eval and reinstate every module's mode and residency."""
        was_offloaded = self.offloaded
        gradients_were_offloaded = self.gradients_offloaded
        module_modes = {module: module.training for module in self.model.modules()}
        if was_offloaded:
            self.onload(include_gradients=True)
        self.model.eval()
        try:
            with torch.no_grad():
                yield
        finally:
            for module in self.model.modules():
                if isinstance(module, FSDPModule):
                    module.reshard()
            for module, training in module_modes.items():
                module.training = training
            if isinstance(self.model, DistributedDataParallel):
                self.model.training = self.model.module.training
            if was_offloaded:
                self.offload(include_gradients=gradients_were_offloaded)

    def offload(self, *, include_gradients: bool) -> nn.Module:
        """Move model storage to CPU, retaining gradients on the requested device."""
        if self.offloaded:
            return self.model
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        release_model_cache(self.model, self.training_args)
        if isinstance(self.model, DistributedDataParallel):
            self.model.reducer._remove_autograd_hooks()
        raw_model = unwrap_model(self.model)
        for name, parameter in raw_model.named_parameters():
            if parameter.grad is not None:
                self.gradients[name] = parameter.grad.detach()
                parameter.grad = None
        self.model = raw_model
        self.move_storage(torch.device("cpu"), include_gradients=include_gradients)
        self.gradients_offloaded = include_gradients
        self.offloaded = True
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self.model

    def onload(self, *, include_gradients: bool) -> nn.Module:
        """Restore model storage and gradients, then rebuild the DDP reducer."""
        if not self.offloaded:
            return self.model
        self.move_storage(self.device, include_gradients=include_gradients or self.gradients_offloaded)
        for name, gradient in self.gradients.items():
            self.model.get_parameter(name).grad = gradient.to(self.device)
        self.gradients.clear()
        if self.uses_ddp:
            self.model = wrap_ddp(
                self.model,
                device=self.device,
                backend=torch.distributed.get_backend(self.process_group),
                process_group=self.process_group,
                config=replace(DDPConfig.from_training_args(self.training_args), init_sync=False),
            )
            self.model.training = self.model.module.training
        self.offloaded = False
        return self.model

    def move_storage(self, device: torch.device, *, include_gradients: bool) -> None:
        """Relocate each storage once so registered and dedicated views retain aliases."""
        tensor_cache: dict[int, torch.Tensor] = {}
        storage_cache: dict[tuple[torch.device, torch.dtype, int], torch.Tensor] = {}

        def move_tensor(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.device == device:
                return tensor
            if id(tensor) in tensor_cache:
                return tensor_cache[id(tensor)]
            if isinstance(tensor, torch.distributed.tensor.DTensor):
                moved_tensor = tensor.to(device)
            else:
                storage = tensor.untyped_storage()
                if storage.nbytes() == 0 and tensor.numel() > 0:
                    return tensor
                reference_key = (tensor.device, tensor.dtype, storage.data_ptr())
                if reference_key not in storage_cache:
                    flat_tensor = tensor.as_strided(
                        (storage.nbytes() // tensor.element_size(),), (1,), storage_offset=0
                    )
                    storage_cache[reference_key] = flat_tensor.to(device)
                moved_tensor = storage_cache[reference_key].as_strided(
                    tensor.shape, tensor.stride(), storage_offset=tensor.storage_offset()
                )
            tensor_cache[id(tensor)] = moved_tensor
            return moved_tensor

        if is_dmuon_model(self.model):
            import dmuon

            dmuon.wait_all_reduces(self.model)
            dmuon.wait_all_post_step_broadcasts(self.model)
            communication_context = dmuon.get_comm_ctx(self.model)
            for state in communication_context.all_states:
                state.group.reshard()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            gradient_fields = {"_reduced_grad", "_accumulated_grad", "_sharded_adamw_grad", "_tp_full_grad"}
            for dedicated_parameter in dmuon.get_dedicated_params(self.model):
                for name, tensor in tuple(vars(dedicated_parameter).items()):
                    if isinstance(tensor, torch.Tensor) and (include_gradients or name not in gradient_fields):
                        if isinstance(tensor, nn.Parameter):
                            tensor.data = move_tensor(tensor)
                        else:
                            setattr(dedicated_parameter, name, move_tensor(tensor))
            for state in communication_context.all_states:
                for name, buffers in tuple(vars(state.group).items()):
                    if isinstance(buffers, torch.Tensor):
                        setattr(state.group, name, move_tensor(buffers))
                    elif (
                        isinstance(buffers, dict)
                        and buffers
                        and all(isinstance(buffer, torch.Tensor) for buffer in buffers.values())
                    ):
                        for reference_key, buffer in tuple(buffers.items()):
                            buffers[reference_key] = move_tensor(buffer)
        self.model._apply(move_tensor)
        if include_gradients:
            self.gradients = {name: move_tensor(gradient) for name, gradient in self.gradients.items()}
