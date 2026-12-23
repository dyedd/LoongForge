# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""DreamZero dataset strategy and sampler construction."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Protocol

import torch
import torch.nn.functional as functional
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler
from torchvision.transforms.v2 import functional as tvf

from loongforge.data.embodied.dreamzero.transforms.dreamzero_collator import (
    DreamTransform,
)
from loongforge.data.embodied.dreamzero.dataset.datasets import (
    DreamZeroLeRobotMixtureDataset,
    DreamZeroLeRobotDataset,
)
from loongforge.data.embodied.dreamzero.dataset.modality_configs import (
    EMBODIMENT_BUILDERS,
    EMBODIMENT_TAG_TO_ID,
)
from loongforge.data.embodied.dreamzero.sampler import (
    DreamZeroShardedSampler,
)
from loongforge.data.embodied.dreamzero.transforms.base import (
    ComposedModalityTransform,
)
from loongforge.data.embodied.dreamzero.transforms.concat import (
    ConcatTransform,
)
from loongforge.data.embodied.dreamzero.transforms.state_action import (
    StateActionToTensor,
    StateActionTransform,
)
from loongforge.data.embodied.dreamzero.transforms.video import (
    VideoColorJitter,
    VideoCrop,
    VideoResize,
    VideoToNumpy,
    VideoToTensor,
)
from loongforge.engines.torch.distributed import DistributedContext
from loongforge.models.embodied.dreamzero.precomputed_cache import (
    DreamZeroPrecomputedCacheConfig,
    build_precomputed_cache_config,
)

logger = logging.getLogger(__name__)


class _StatefulIndexIterator(Iterator[int]):
    """Iterator state used by torchdata's StatefulDataLoader."""

    def __init__(self, sampler: "GlobalBatchShardSampler") -> None:
        self._sampler = sampler
        self._yielded = 0

    def __iter__(self) -> "_StatefulIndexIterator":
        return self

    def __next__(self) -> int:
        if self._yielded >= len(self._sampler._indices):
            raise StopIteration
        value = self._sampler._indices[self._yielded]
        self._yielded += 1
        return value

    def state_dict(self) -> dict[str, int]:
        """Return the iterator state for checkpointing."""
        return {"yielded": self._yielded}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore the iterator position from a checkpoint."""
        yielded = int(state_dict.get("yielded", 0))
        if yielded < 0 or yielded > len(self._sampler._indices):
            raise ValueError(
                f"Cannot restore DreamZero sampler iterator yielded={yielded}; "
                f"current sampler only has {len(self._sampler._indices)} indices"
            )
        self._yielded = yielded


class GlobalBatchShardSampler(Sampler[int]):
    """Shard a global index order by whole local batches across DP ranks."""

    def __init__(
        self,
        dataset: Dataset,
        *,
        batch_size: int,
        num_replicas: int,
        rank: int,
        shuffle: bool,
        seed: int,
        drop_last: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if num_replicas <= 0:
            raise ValueError(f"num_replicas must be positive, got {num_replicas}")
        if rank < 0 or rank >= num_replicas:
            raise ValueError(f"Invalid rank {rank} for world_size {num_replicas}")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self._indices = self._build_indices()

    def _build_indices(self) -> list[int]:
        length = len(self.dataset)
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            indices = torch.randperm(length, generator=generator).tolist()
        else:
            indices = list(range(length))

        if self.drop_last:
            usable = (len(indices) // self.batch_size) * self.batch_size
            indices = indices[:usable]

        out: list[int] = []
        global_batch = self.batch_size * self.num_replicas
        local_start = self.rank * self.batch_size
        for start in range(local_start, len(indices), global_batch):
            batch = indices[start : start + self.batch_size]
            if len(batch) == self.batch_size or not self.drop_last:
                out.extend(batch)
        return out

    def __iter__(self) -> Iterator[int]:
        return _StatefulIndexIterator(self)

    def __len__(self) -> int:
        return len(self._indices)

    def set_epoch(self, epoch: int) -> None:
        """Rebuild this rank's indices for a new epoch."""
        self.epoch = int(epoch)
        self._indices = self._build_indices()

    def state_dict(self) -> dict[str, Any]:
        """Return sampler state for checkpointing."""
        return {"version": 1, "epoch": self.epoch}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore sampler state from a checkpoint."""
        self.set_epoch(int(state_dict.get("epoch", 0)))


def build_dreamzero_transforms(
    *,
    modality_configs,
    image_height: int,
    image_width: int,
    crop_scale: float,
    enable_color_jitter: bool,
    max_state_dim: int,
    max_action_dim: int,
    state_horizon: int,
    action_horizon: int,
    max_text_length: int,
    tokenizer_path: str,
    precomputed_cache_config: DreamZeroPrecomputedCacheConfig,
) -> ComposedModalityTransform:
    video_keys = modality_configs["video"].modality_keys
    state_keys = modality_configs["state"].modality_keys
    action_keys = modality_configs["action"].modality_keys

    pipeline = [
        VideoToTensor(apply_to=video_keys),
        VideoCrop(apply_to=video_keys, scale=crop_scale),
        VideoResize(
            apply_to=video_keys,
            height=image_height,
            width=image_width,
            interpolation="linear",
        ),
    ]
    if enable_color_jitter:
        pipeline.append(
            VideoColorJitter(
                apply_to=video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            )
        )
    pipeline += [
        VideoToNumpy(apply_to=video_keys),
        StateActionToTensor(apply_to=state_keys + action_keys),
        StateActionTransform(
            apply_to=state_keys + action_keys,
            normalization_modes={k: "q99" for k in state_keys + action_keys},
        ),
        ConcatTransform(
            video_concat_order=video_keys,
            state_concat_order=state_keys,
            action_concat_order=action_keys,
        ),
        DreamTransform(
            default_instruction="Perform the default behavior.",
            max_state_dim=max_state_dim,
            max_action_dim=max_action_dim,
            max_length=max_text_length,
            state_horizon=state_horizon,
            action_horizon=action_horizon,
            embodiment_tag_mapping=EMBODIMENT_TAG_TO_ID,
            tokenizer_path=tokenizer_path,
            precomputed_video_latents=precomputed_cache_config.video_latents.enabled,
            precomputed_video_latents_key=precomputed_cache_config.video_latents.batch_key,
            precomputed_first_frame_latents=(
                precomputed_cache_config.first_frame_latents.enabled
            ),
            precomputed_first_frame_latents_key=(
                precomputed_cache_config.first_frame_latents.batch_key
            ),
        ),
    ]
    return ComposedModalityTransform(transforms=pipeline)


def build_dreamzero_sampler(
    *,
    train_dataset,
    base_dataset,
    sampler_type: str,
    ctx: DistributedContext,
    batch_size: int,
    num_workers: int,
    sampler_seed: int,
    data_cfg,
) -> tuple[Sampler | None, bool]:
    """Select the DreamZero sampler for ``sampler_type``.

    This is the model-specific implementation behind the framework sampler
    registry. It returns ``(sampler, shuffle)`` for compatibility with the
    original DreamZero sampler semantics.

    Naming convention (aligned with the generic framework samplers):
    * ``<Descriptor>Sampler`` PascalCase; model prefix only when the sampler is
      genuinely model-specific.
    * ``global_batch_shard`` -> ``GlobalBatchShardSampler`` (dataset-agnostic DP
      index layout; no prefix, mirrors the framework's ``_BlockShardSampler``).
    * ``sharded`` -> ``DreamZeroShardedSampler`` (LeRobot-trajectory specific, so
      it keeps the ``DreamZero`` prefix).
    * ``distributed`` -> torchdata ``StatefulDistributedSampler``.

    Cross-axis note: DreamZero ``sampler_type`` values map onto the generic
    ``distributed_sampler_mode`` vocabulary as ``distributed`` == ``cyclic`` and
    ``global_batch_shard`` ~= ``block`` (near-equivalent; differs only at the
    tail/remainder and resume-state handling).
    """
    ddp_active = ctx.is_distributed and ctx.world_size > 1
    replicas = ctx.world_size if ddp_active else 1
    rank = ctx.rank if ddp_active else 0
    sampler_type = str(sampler_type or "distributed").strip().lower()
    require_full_language_chunks = bool(data_cfg.require_full_language_chunks)
    sampler_worker_batching = str(data_cfg.sampler_worker_batching or "none").strip().lower()
    sampler_num_workers = (
        num_workers
        if data_cfg.sampler_num_workers is None
        else int(data_cfg.sampler_num_workers)
    )

    if sampler_type == "global_batch_shard":
        sampler = GlobalBatchShardSampler(
            train_dataset,
            batch_size=batch_size,
            num_replicas=replicas,
            rank=rank,
            seed=sampler_seed,
            shuffle=True,
            drop_last=False,
        )
        if rank == 0:
            logger.info(
                "[dreamzero-data] using global batch-shard sampler "
                "seed=%s micro_batch=%s replicas=%s dataset_len=%s",
                sampler_seed,
                batch_size,
                replicas,
                len(train_dataset),
            )
        return sampler, False
    if sampler_type == "sharded":
        sampler = DreamZeroShardedSampler(
            base_dataset,
            num_replicas=replicas,
            rank=rank,
            seed=sampler_seed,
            shard_sampling_rate=float(data_cfg.shard_sampling_rate),
            num_steps_per_shard=int(data_cfg.num_steps_per_shard),
            num_shards_to_sample=int(data_cfg.num_shards_to_sample),
            training=True,
            allow_padding_at_end=bool(data_cfg.allow_padding_at_end),
            require_full_language_chunks=require_full_language_chunks,
            worker_batching_mode=sampler_worker_batching,
            dataloader_num_workers=sampler_num_workers,
            micro_batch_size=batch_size,
        )
        return sampler, False
    if sampler_type == "distributed":
        if ddp_active:
            sampler = StatefulDistributedSampler(
                train_dataset,
                num_replicas=replicas,
                rank=rank,
                shuffle=True,
                seed=sampler_seed,
                drop_last=False,
            )
            return sampler, False
        return None, True
    raise ValueError(
        "Unknown DreamZero sampler_type="
        f"{sampler_type!r}; expected distributed, sharded, or global_batch_shard"
    )


def build_dreamzero_dataset(model_cfg, data_cfg, training_args):
    """Build the DreamZero LeRobot dataset (single or mixture).

    The framework selects this through ``--dataset-strategy dreamzero``. Sampler
    configuration is retained on the returned dataset for the model sampler
    registry; modality transforms remain dataset-owned to preserve deterministic
    per-sample augmentation.
    """
    dataset_path = training_args.dataset_path
    if dataset_path is None:
        raise ValueError("DreamZero requires --dataset-path to point to a LeRobot dataset root")

    embodiment_tag = data_cfg.embodiment_tag
    if embodiment_tag not in EMBODIMENT_BUILDERS:
        raise ValueError(
            f"unknown embodiment_tag={embodiment_tag!r}; supported: {sorted(EMBODIMENT_BUILDERS)}"
        )

    language_chunk_sampling = bool(data_cfg.language_chunk_sampling)
    modality_video_frames = 25 if language_chunk_sampling else int(model_cfg.num_frames)
    modality_chunk_size = 1 if language_chunk_sampling else int(model_cfg.max_chunk_size)
    modality_configs = EMBODIMENT_BUILDERS[embodiment_tag](
        num_video_frames=modality_video_frames,
        action_horizon=int(model_cfg.action_horizon),
        state_horizon=int(model_cfg.state_horizon),
        max_chunk_size=modality_chunk_size,
    )

    tokenizer_path = training_args.tokenizer_path
    if not tokenizer_path:
        raise ValueError("DreamZero requires --tokenizer-path for text tokenization")
    video_backend = training_args.video_backend or "decord"
    precomputed_cache_config = build_precomputed_cache_config(model_cfg)
    transforms = build_dreamzero_transforms(
        modality_configs=modality_configs,
        image_height=int(data_cfg.image_height),
        image_width=int(data_cfg.image_width),
        crop_scale=float(data_cfg.crop_scale),
        enable_color_jitter=bool(data_cfg.enable_color_jitter),
        max_state_dim=int(model_cfg.max_state_dim),
        max_action_dim=int(model_cfg.max_action_dim),
        state_horizon=int(model_cfg.state_horizon),
        action_horizon=int(model_cfg.action_horizon),
        max_text_length=int(data_cfg.max_text_length),
        tokenizer_path=tokenizer_path,
        precomputed_cache_config=precomputed_cache_config,
    )
    use_sample_transform_seed = bool(data_cfg.use_sample_transform_seed)
    sample_transform_seed = int(data_cfg.sample_transform_seed)

    base_dataset = DreamZeroLeRobotDataset(
        dataset_path=dataset_path,
        modality_configs=modality_configs,
        embodiment_tag=embodiment_tag,
        use_global_metadata=bool(data_cfg.use_global_metadata),
        metadata_version=data_cfg.metadata_version,
        video_backend=video_backend,
        transforms=transforms,
        max_chunk_size=int(model_cfg.max_chunk_size),
        relative_action=bool(data_cfg.relative_action),
        relative_action_keys=data_cfg.relative_action_keys,
        relative_action_per_horizon=bool(data_cfg.relative_action_per_horizon),
        language_chunk_sampling=language_chunk_sampling,
        use_sample_transform_seed=use_sample_transform_seed,
        sample_transform_seed=sample_transform_seed,
        precomputed_cache_config=precomputed_cache_config,
    )

    run_seed = int(training_args.seed or 0)
    use_mixture_dataset = bool(data_cfg.use_mixture_dataset)
    mixture_sampling_seed_cfg = data_cfg.mixture_sampling_seed
    mixture_sampling_seed = (
        run_seed if mixture_sampling_seed_cfg is None else int(mixture_sampling_seed_cfg)
    )
    if use_mixture_dataset:
        train_dataset = DreamZeroLeRobotMixtureDataset(
            data_mixture=[(base_dataset, 1.0)],
            training=True,
            balance_dataset_weights=bool(data_cfg.balance_dataset_weights),
            balance_trajectory_weights=bool(data_cfg.balance_trajectory_weights),
            seed=mixture_sampling_seed,
            allow_padding_at_end=bool(data_cfg.allow_padding_at_end),
            use_sample_transform_seed=use_sample_transform_seed,
            sample_transform_seed=sample_transform_seed,
        )
    else:
        train_dataset = base_dataset

    # The sampler registry receives the dataset but not the typed data config.
    train_dataset._dreamzero_sampler_cfg = data_cfg
    train_dataset._dreamzero_base_dataset = base_dataset
    return train_dataset


# ---------------------------------------------------------------------------
# Shared DreamZero LIBERO observation & Q99 preprocessing (data + eval + RL)
# ---------------------------------------------------------------------------

LIBERO_PROMPT_TEMPLATE: str = (
    "A multi-view video shows that a robot {instruction} "
    "The video is split into two horizontal views: the left view shows the "
    "exterior camera and the right view shows the wrist camera. The robot {instruction}"
)
DREAMZERO_RUNTIME_EMBODIMENT_ID: int = 0


class DreamZeroPromptTokenizer(Protocol):
    """Minimal tokenizer protocol satisfied by Hugging Face AutoTokenizer."""

    def __call__(
        self,
        text: list[str],
        *,
        return_tensors: str,
        padding: str,
        truncation: bool,
        max_length: int,
    ) -> dict[str, torch.Tensor]: ...


@dataclass(kw_only=True, frozen=True)
class DreamZeroQ99Stats:
    """Per-dimension q01/q99 statistics for DreamZero state and action scaling."""

    q01: torch.Tensor
    q99: torch.Tensor

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        """Map raw values into [-1, 1] using q01/q99 bounds."""
        q01 = self.q01.to(device=values.device, dtype=torch.float32)
        q99 = self.q99.to(device=values.device, dtype=torch.float32)
        if values.shape[-1] != q01.numel():
            raise ValueError(f"q99 normalize expected width {q01.numel()}, got {values.shape[-1]}")
        span = q99 - q01
        raw = values.to(dtype=torch.float32)
        safe_span = torch.where(span != 0, span, torch.ones_like(span))
        scaled = 2.0 * (raw - q01) / safe_span - 1.0
        return torch.where(span != 0, scaled, raw)

    def unnormalize(self, values: torch.Tensor) -> torch.Tensor:
        """Invert normalize back to raw environment units."""
        q01 = self.q01.to(device=values.device, dtype=torch.float32)
        q99 = self.q99.to(device=values.device, dtype=torch.float32)
        if values.shape[-1] != q01.numel():
            raise ValueError(f"q99 unnormalize expected width {q01.numel()}, got {values.shape[-1]}")
        span = q99 - q01
        raw = values.to(dtype=torch.float32)
        restored = (raw + 1.0) / 2.0 * span + q01
        return torch.where(span != 0, restored, raw)


def _as_float_vector(raw: object, *, label: str) -> torch.Tensor:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"DreamZero metadata {label} must be a non-empty list of numbers")
    values: list[float] = []
    for item in raw:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise ValueError(f"DreamZero metadata {label} entries must be numeric")
        values.append(float(item))
    return torch.tensor(values, dtype=torch.float32)


def load_dreamzero_q99_stats(
    metadata_path: Path,
    embodiment_tag: str,
) -> tuple[DreamZeroQ99Stats, DreamZeroQ99Stats]:
    """Load state and action q01/q99 statistics from DreamZero metadata.json."""
    decoded: object = json.loads(metadata_path.read_text())
    if not isinstance(decoded, dict):
        raise ValueError(f"DreamZero metadata at {metadata_path} must be a JSON object")
    entry = decoded.get(embodiment_tag)
    if not isinstance(entry, dict):
        raise ValueError(f"DreamZero metadata at {metadata_path} has no entry for {embodiment_tag!r}")
    statistics = entry.get("statistics")
    if not isinstance(statistics, dict):
        raise ValueError(f"DreamZero metadata at {metadata_path} is missing statistics")
    state_group = statistics.get("state")
    action_group = statistics.get("action")
    if not isinstance(state_group, dict) or not isinstance(action_group, dict):
        raise ValueError(f"DreamZero metadata at {metadata_path} must define state and action statistics")
    state_stats = state_group.get("state")
    action_stats = action_group.get("actions")
    if not isinstance(state_stats, dict) or not isinstance(action_stats, dict):
        raise ValueError(f"DreamZero metadata at {metadata_path} must define state.state and action.actions")
    return (
        DreamZeroQ99Stats(
            q01=_as_float_vector(state_stats.get("q01"), label="state.q01"),
            q99=_as_float_vector(state_stats.get("q99"), label="state.q99"),
        ),
        DreamZeroQ99Stats(
            q01=_as_float_vector(action_stats.get("q01"), label="action.q01"),
            q99=_as_float_vector(action_stats.get("q99"), label="action.q99"),
        ),
    )


def _normalize_camera_to_chw_float(image: torch.Tensor) -> torch.Tensor:
    tensor = image.detach()
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D camera tensor [H,W,C] or [C,H,W], got shape {tuple(tensor.shape)}")
    if tensor.shape[-1] == 3:
        chw = tensor.permute(2, 0, 1)
    elif tensor.shape[0] == 3:
        chw = tensor
    else:
        raise ValueError(f"Camera tensor must have 3 channels, got shape {tuple(tensor.shape)}")
    result = chw.to(dtype=torch.float32)
    if not torch.is_floating_point(tensor) or float(result.max().item()) > 1.5:
        return result.clamp(0.0, 255.0)
    return (result * 255.0).clamp(0.0, 255.0)


def _crop_and_resize_libero_view(view_chw: torch.Tensor) -> torch.Tensor:
    _, height, width = view_chw.shape
    cropped = tvf.center_crop(view_chw, [int(height * 0.95), int(width * 0.95)])
    return tvf.resize(
        cropped,
        [height, width],
        interpolation=tvf.InterpolationMode.BILINEAR,
        antialias=True,
    )


def format_dreamzero_libero_prompt(instruction: str) -> str:
    """Format a LIBERO instruction using the DreamZero exterior|wrist prompt template."""
    return LIBERO_PROMPT_TEMPLATE.format(instruction=" ".join(instruction.strip().split()))


@torch.no_grad()
def encode_dreamzero_libero_observation(
    *,
    images: list[list[torch.Tensor]],
    instructions: list[str],
    state: torch.Tensor,
    tokenizer: DreamZeroPromptTokenizer,
    text_len: int,
    target_height: int,
    target_width: int,
    max_state_dim: int,
    state_stats: DreamZeroQ99Stats | None = None,
) -> dict[str, torch.Tensor]:
    """Batch-encode LIBERO views (95% crop + exterior|wrist mosaic), prompts, and q99 state."""
    batch_size = len(instructions)
    if batch_size == 0 or len(images) != batch_size or state.shape[0] != batch_size:
        raise ValueError("Observation images, instructions, and state must share a non-empty batch axis")

    grids: list[torch.Tensor] = []
    for views in images:
        if len(views) < 2:
            raise ValueError("DreamZero LIBERO observation requires exterior and wrist camera views")
        exterior = _crop_and_resize_libero_view(_normalize_camera_to_chw_float(views[0]))
        wrist = _crop_and_resize_libero_view(_normalize_camera_to_chw_float(views[1]))
        if exterior.shape != wrist.shape:
            raise ValueError(f"Exterior/wrist camera shape mismatch: {tuple(exterior.shape)} vs {tuple(wrist.shape)}")
        grid = torch.cat((exterior, wrist), dim=2)
        resized = functional.interpolate(
            grid.unsqueeze(0),
            size=(target_height, target_width),
            mode="bilinear",
            align_corners=False,
        )[0]
        grids.append(resized.permute(1, 2, 0).clamp(0.0, 255.0).to(dtype=torch.uint8))
    video = torch.stack(grids, dim=0).unsqueeze(1)

    prompts = [format_dreamzero_libero_prompt(instruction) for instruction in instructions]
    tokenized = tokenizer(
        prompts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=text_len,
    )

    raw_state = state.detach().to(dtype=torch.float32)
    if raw_state.ndim == 3:
        raw_state = raw_state[:, -1]
    if raw_state.ndim != 2:
        raise ValueError(f"Expected 2D or 3D observation state, got shape {tuple(state.shape)}")
    if state_stats is not None:
        normalized_state = state_stats.normalize(raw_state).clamp(-1.0, 1.0)
    else:
        normalized_state = raw_state
    if normalized_state.shape[-1] > max_state_dim:
        raise ValueError(f"Observation state width {normalized_state.shape[-1]} exceeds max_state_dim {max_state_dim}")
    if normalized_state.shape[-1] < max_state_dim:
        normalized_state = functional.pad(normalized_state, (0, max_state_dim - normalized_state.shape[-1]))

    return {
        "images": video,
        "text": tokenized["input_ids"].to(dtype=torch.long),
        "text_attention_mask": tokenized["attention_mask"].to(dtype=torch.long),
        "state": normalized_state.unsqueeze(1),
        "embodiment_id": torch.full((batch_size,), DREAMZERO_RUNTIME_EMBODIMENT_ID, dtype=torch.long),
    }


def decode_dreamzero_q99_actions(
    actions: torch.Tensor,
    *,
    output_action_chunks: int,
    env_action_dim: int,
    action_stats: DreamZeroQ99Stats | None = None,
) -> torch.Tensor:
    """Slice active DreamZero action dimensions and invert q99 normalization."""
    sliced = actions[:, :output_action_chunks, :env_action_dim].detach().float()
    decoded = action_stats.unnormalize(sliced) if action_stats is not None else sliced.clone()
    return decoded.to(device=actions.device, dtype=torch.float32)
