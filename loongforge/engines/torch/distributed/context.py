# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Distributed environment context, replacing HuggingFace Accelerator."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist


class DistributedContext:
    """Global distributed context — single instance throughout training lifetime."""

    def __init__(self, backend: str = "cpu:gloo,cuda:nccl") -> None:
        self.backend = backend
        self.rank: int = 0
        self.local_rank: int = 0
        self.world_size: int = 1
        self.device: torch.device = torch.device("cpu")
        self.stage_timing_group: dist.ProcessGroup | None = None
        self.owned_mesh_groups: list[dist.ProcessGroup] = []
        self._initialized: bool = False
        self.owns_process_group: bool = False

    def init(
        self,
        *,
        device: torch.device | None = None,
        rank: int | None = None,
        world_size: int | None = None,
        timeout: timedelta | None = None,
    ) -> None:
        """Create or reuse the default distributed process group."""
        if self._initialized:
            return
        elif dist.is_available() and dist.is_initialized():
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            if rank is not None and rank != self.rank:
                raise ValueError(f"Default group rank {self.rank} does not match rank {rank}")
            if world_size is not None and world_size != self.world_size:
                raise ValueError(f"Default group size {self.world_size} does not match world_size {world_size}")
            if device is not None:
                backend_configuration = dist.get_backend_config()
                if f"{device.type}:" not in backend_configuration:
                    raise ValueError(f"Default group does not support the requested device {device}")
                self.device = device
                self.local_rank = device.index or 0
                if device.type == "cuda":
                    torch.cuda.set_device(device)
            elif "nccl" in dist.get_backend_config():
                self.local_rank = torch.cuda.current_device()
                self.device = torch.device("cuda", self.local_rank)
            else:
                self.device = torch.device("cpu")
            self.backend = dist.get_backend()
            self.stage_timing_group = dist.new_group(backend="gloo")
            self._initialized = True
            return
        elif "RANK" not in os.environ and rank is None:
            # Single-card mode
            if torch.cuda.is_available():
                self.device = torch.device("cuda:0")
                torch.cuda.set_device(self.device)
            return

        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if device is not None:
            self.device = device
        elif torch.cuda.is_available():
            self.device = torch.device("cuda", self.local_rank)
        else:
            self.device = torch.device("cpu")
        if self.device.type == "cuda":
            self.local_rank = self.device.index or 0
            torch.cuda.set_device(self.device)
        elif self.backend == "cpu:gloo,cuda:nccl":
            self.backend = "gloo"
        initialization_options = {}
        if rank is not None:
            initialization_options["rank"] = rank
        if world_size is not None:
            initialization_options["world_size"] = world_size
        if timeout is not None:
            initialization_options["timeout"] = timeout
        if self.device.type == "cuda":
            initialization_options["device_id"] = self.device
        if world_size == 1 and "MASTER_ADDR" not in os.environ:
            initialization_options["store"] = dist.HashStore()
        dist.init_process_group(backend=self.backend, **initialization_options)
        self.owns_process_group = True
        try:
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            self.stage_timing_group = dist.new_group(backend="gloo")
        except Exception:
            dist.destroy_process_group()
            self.owns_process_group = False
            raise
        self._initialized = True

    @property
    def is_main(self) -> bool:
        """Whether current process is rank 0."""
        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        """Whether distributed training is active."""
        return self._initialized

    def barrier(self) -> None:
        """Synchronize all processes."""
        if self._initialized:
            dist.barrier()

    def destroy(self) -> None:
        """Release the process groups created by this context."""
        if not self._initialized:
            return
        for process_group in reversed(self.owned_mesh_groups):
            dist.destroy_process_group(process_group)
        self.owned_mesh_groups.clear()
        if self.stage_timing_group is not None:
            dist.destroy_process_group(self.stage_timing_group)
            self.stage_timing_group = None
        else:
            pass
        if self.owns_process_group:
            dist.destroy_process_group()
            self.owns_process_group = False
        else:
            pass
        self._initialized = False

    def all_reduce_mean(self, value):
        """Average a scalar across all ranks.

        Collective op — EVERY rank must call this, otherwise NCCL will hang.
        On single-card / non-distributed runs it is a pass-through.

        Args:
            value: A python number or a 0-dim / single-element tensor.

        Returns:
            The cross-rank mean as a python float.
        """
        if not self._initialized or self.world_size == 1:
            return float(value.item()) if isinstance(value, torch.Tensor) else float(value)

        if isinstance(value, torch.Tensor):
            t = value.detach().to(self.device, dtype=torch.float32)
        else:
            t = torch.tensor(float(value), dtype=torch.float32, device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t /= self.world_size
        return t.item()
