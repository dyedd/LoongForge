# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""DistributedDataParallel wrapping from an explicit training configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    import torch.nn as nn
    from torch.distributed import ProcessGroup
    from torch.nn.parallel import DistributedDataParallel as DDP

    from loongforge.training.torch_args import TrainingArgs


@dataclass(frozen=True)
class DDPConfig:
    """Every setting the DDP wrap reads, one field per --ddp-* training argument.

    The fp8_* fields apply only when comm_hook is fp8_a2a_allgather_hook. That hook needs a CUDA device, the NCCL backend and Triton with tl.float8e4nv; wrap_ddp validates these before registering it and raises RuntimeError when one is missing.

    Attributes:
        broadcast_buffers: Broadcast rank-0 buffers at every forward.
        init_sync: Synchronize parameters and buffers when the wrapper is built.
        bucket_cap_mb: All-reduce bucket size in MiB; None keeps the torch default.
        find_unused_parameters: Traverse the autograd graph for parameters that received no gradient, which models with data-dependent branches need.
        gradient_as_bucket_view: Expose gradients as views into the communication buckets instead of separate storage.
        static_graph: Assume every iteration uses the same parameters so the reducer can plan ahead; the first backward of the first iteration still synchronizes.
        skip_all_reduce_unused_params: Skip the all-reduce of parameters detected as unused.
        bucket_cap_mb_list: Per-bucket sizes in MiB for fine-grained bucketing.
        batched_grad_copy: Batch gradient copies into buckets to cut kernel launches.
        comm_hook: Bucket hook name: allreduce_hook, fp16_compress_hook, bf16_compress_hook or fp8_a2a_allgather_hook; None keeps the stock all-reduce.
        comm_hook_logging: Log bucket index, element count and dtype on rank 0 around each hook call.
        fp8_block: Elements per fp8 quantization block; configure rejects a value that is not a positive power of two.
        fp8_min_mib: Buckets below this size in MiB use plain all-reduce.
        fp8_max_scratch_gb: Resident communication scratch budget in GiB; a bucket that does not fit falls back to plain all-reduce.
        fp8_error_feedback: Quantization residual carried into the next step: none, allgather or both.
        fp8_exempt: Comma list of parameter classes kept at the exact fp32 mean: 1d, embed, head; an empty string disables the exemption.
        dynamo_optimize_ddp: Value assigned to torch._dynamo.config.optimize_ddp when the wrapper is built.
    """

    broadcast_buffers: bool = True
    init_sync: bool = True
    bucket_cap_mb: int | None = None
    find_unused_parameters: bool = True
    gradient_as_bucket_view: bool = False
    static_graph: bool = False
    skip_all_reduce_unused_params: bool = False
    bucket_cap_mb_list: list[int] | None = None
    batched_grad_copy: bool = False
    comm_hook: str | None = None
    comm_hook_logging: bool = False
    fp8_block: int = 256
    fp8_min_mib: float = 8.0
    fp8_max_scratch_gb: float = 24.0
    fp8_error_feedback: str = "none"
    fp8_exempt: str = "1d,embed"
    dynamo_optimize_ddp: bool = True

    @classmethod
    def from_training_args(cls, training_args: TrainingArgs) -> DDPConfig:
        """Copy the DDP settings out of a TrainingArgs instance."""
        return cls(
            broadcast_buffers=training_args.ddp_broadcast_buffers,
            init_sync=training_args.ddp_init_sync,
            bucket_cap_mb=training_args.ddp_bucket_cap_mb,
            find_unused_parameters=training_args.ddp_find_unused_parameters,
            gradient_as_bucket_view=training_args.ddp_gradient_as_bucket_view,
            static_graph=training_args.ddp_static_graph,
            skip_all_reduce_unused_params=training_args.ddp_skip_all_reduce_unused_params,
            bucket_cap_mb_list=training_args.ddp_bucket_cap_mb_list,
            batched_grad_copy=training_args.ddp_batched_grad_copy,
            comm_hook=training_args.ddp_comm_hook,
            comm_hook_logging=training_args.ddp_comm_hook_logging,
            fp8_block=training_args.ddp_comm_hook_fp8_block,
            fp8_min_mib=training_args.ddp_comm_hook_fp8_min_mib,
            fp8_max_scratch_gb=training_args.ddp_comm_hook_fp8_max_scratch_gb,
            fp8_error_feedback=training_args.ddp_comm_hook_fp8_error_feedback,
            fp8_exempt=training_args.ddp_comm_hook_fp8_exempt,
            dynamo_optimize_ddp=training_args.dynamo_optimize_ddp,
        )


def wrap_ddp(
    model: nn.Module,
    *,
    device: torch.device,
    backend: str,
    config: DDPConfig,
    process_group: ProcessGroup | None = None,
) -> DDP:
    """Wrap a model in DistributedDataParallel under the given config.

    The caller owns dtype selection and activation checkpointing; this function moves the model to device and leaves every parameter dtype unchanged. A process_group of None means the default group. The optimize_ddp assignment is process-global.
    """
    import torch._dynamo
    from torch.nn.parallel import DistributedDataParallel as DDP

    from ..utils import filter_kwargs
    from . import fp8_a2a_comm
    from .ddp_comm_hook import resolve_comm_hook

    model = model.to(device=device)
    torch._dynamo.config.optimize_ddp = config.dynamo_optimize_ddp

    ddp_kwargs = {
        "broadcast_buffers": config.broadcast_buffers,
        "init_sync": config.init_sync,
        "bucket_cap_mb": config.bucket_cap_mb,
        "find_unused_parameters": config.find_unused_parameters,
        "gradient_as_bucket_view": config.gradient_as_bucket_view,
        "static_graph": config.static_graph,
        "skip_all_reduce_unused_params": config.skip_all_reduce_unused_params,
        "bucket_cap_mb_list": config.bucket_cap_mb_list,
        "batched_grad_copy": config.batched_grad_copy,
        "process_group": process_group,
    }

    ddp_model = DDP(model, **filter_kwargs(DDP, ddp_kwargs))
    if not config.comm_hook:
        return ddp_model

    if config.comm_hook == "fp8_a2a_allgather_hook":
        # Preflight here, not in the hook: an unsupported device, backend or
        # compute capability would otherwise only surface as a Triton
        # compile error inside the reducer at the first backward.
        fp8_a2a_comm.validate_runtime(device, backend)
        # DDP fixes the comm-hook signature at (state, bucket), so the hook's
        # tunables are applied to the module before it is registered.
        fp8_a2a_comm.configure(
            block=config.fp8_block,
            min_mib=config.fp8_min_mib,
            max_scratch_gb=config.fp8_max_scratch_gb,
            error_feedback=config.fp8_error_feedback,
            exempt=config.fp8_exempt,
        )
        # Selective-precision exemption (ddp_comm_hook_fp8_exempt) attributes
        # bucket slices back to their owning module to decide per-element
        # exemption; the comm hook only sees (state, bucket), so record the
        # param-name / embedding / head maps now while the model is in hand.
        fp8_a2a_comm.set_param_names(model)
    ddp_model.register_comm_hook(
        state=ddp_model.process_group,
        hook=resolve_comm_hook(config.comm_hook, use_logging=config.comm_hook_logging),
    )
    return ddp_model
