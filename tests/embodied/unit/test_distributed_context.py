# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Check process group ownership across initialization, failure and cleanup."""

from collections.abc import Iterator
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from loongforge.engines.torch.distributed.context import DistributedContext

pytestmark = pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is unavailable")


@pytest.fixture
def host_group() -> Iterator[dist.ProcessGroup]:
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        yield dist.group.WORLD
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        else:
            pass


def test_single_process_without_default_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    context = DistributedContext()
    context.init()
    context.barrier()
    assert context.all_reduce_mean(2) == 2.0
    context.destroy()
    assert not dist.is_initialized()


def test_borrowed_group_survives_context_destroy(
    monkeypatch: pytest.MonkeyPatch, host_group: dist.ProcessGroup
) -> None:
    monkeypatch.delenv("RANK", raising=False)
    context = DistributedContext()
    context.init()
    timing_group = context.stage_timing_group
    context.init()
    assert context.stage_timing_group is timing_group
    assert timing_group is not host_group and dist.get_backend(timing_group) == "gloo"
    assert context.device.type == "cpu" and context.rank == 0 and context.world_size == 1
    context.destroy()
    context.destroy()
    assert not context.is_distributed and context.stage_timing_group is None
    assert dist.group.WORLD is host_group
    dist.barrier()


def test_timing_group_failure_keeps_host_group(monkeypatch: pytest.MonkeyPatch, host_group: dist.ProcessGroup) -> None:
    error = RuntimeError("timing group could not start")
    monkeypatch.setattr(dist, "new_group", Mock(side_effect=error))
    with pytest.raises(RuntimeError) as failure:
        DistributedContext().init()
    assert failure.value is error
    assert dist.group.WORLD is host_group
    dist.barrier()


def test_timing_group_failure_releases_owned_group(monkeypatch: pytest.MonkeyPatch) -> None:
    init_process_group = dist.init_process_group
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    monkeypatch.setattr(dist, "new_group", Mock(side_effect=RuntimeError("timing group could not start")))
    monkeypatch.setattr(
        dist,
        "init_process_group",
        lambda **_: init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1),
    )
    context = DistributedContext()
    try:
        with pytest.raises(RuntimeError, match="timing group could not start"):
            context.init()
        assert not context.is_distributed and not dist.is_initialized()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        else:
            pass
