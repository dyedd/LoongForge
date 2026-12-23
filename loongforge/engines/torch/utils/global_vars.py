# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""
global_vars.py - Embodied training global state (three typed singletons).

  - set_training_args() / get_training_args(): generic CLI args (TrainingArgs).
  - set_model_config()  / get_model_config():  model-structure config (ModelConfig).
  - set_data_config()   / get_data_config():   data-processing config (DataConfig).

All three are frozen dataclass instances produced by parse_train_args().
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from loongforge.training.torch_args import TrainingArgs

_BUILD_ARGS: ContextVar["TrainingArgs | None"] = ContextVar("model_build_args", default=None)
_EMBODIED_TRAINING_ARGS = None
_EMBODIED_MODEL_CONFIG = None
_EMBODIED_DATA_CONFIG = None


def set_training_args(training_args):
    """Store generic training args globally. Call exactly once per process."""
    global _EMBODIED_TRAINING_ARGS
    assert _EMBODIED_TRAINING_ARGS is None, (
        "training args already set; set_training_args() should only be called once per process"
    )
    _EMBODIED_TRAINING_ARGS = training_args


@contextmanager
def model_build_args(args: "TrainingArgs") -> Iterator[None]:
    """Expose constructor settings for one role without changing the trainer singleton."""
    token = _BUILD_ARGS.set(args)
    try:
        yield
    finally:
        _BUILD_ARGS.reset(token)


def get_training_args():
    """Retrieve the globally stored training args (TrainingArgs)."""
    build_args = _BUILD_ARGS.get()
    if build_args is not None:
        return build_args
    assert _EMBODIED_TRAINING_ARGS is not None, (
        "training args not initialized; call parse_train_args() first"
    )
    return _EMBODIED_TRAINING_ARGS


def set_model_config(model_cfg):
    """Store model-structure config globally. Call exactly once per process."""
    global _EMBODIED_MODEL_CONFIG
    assert _EMBODIED_MODEL_CONFIG is None, (
        "model config already set; set_model_config() should only be called once per process"
    )
    _EMBODIED_MODEL_CONFIG = model_cfg


def get_model_config():
    """Retrieve the globally stored model-structure config (ModelConfig)."""
    assert _EMBODIED_MODEL_CONFIG is not None, (
        "model config not initialized; call parse_train_args() first"
    )
    return _EMBODIED_MODEL_CONFIG


def set_data_config(data_cfg):
    """Store data-processing config globally. Call exactly once per process."""
    global _EMBODIED_DATA_CONFIG
    assert _EMBODIED_DATA_CONFIG is None, (
        "data config already set; set_data_config() should only be called once per process"
    )
    _EMBODIED_DATA_CONFIG = data_cfg


def get_data_config():
    """Retrieve the globally stored data-processing config (DataConfig)."""
    assert _EMBODIED_DATA_CONFIG is not None, (
        "data config not initialized; call parse_train_args() first"
    )
    return _EMBODIED_DATA_CONFIG
