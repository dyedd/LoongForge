# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Single-stream embodied supervised finetuning on top of TorchEngine."""

from __future__ import annotations

import gc
import inspect
import logging
import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from loongforge.data.embodied import build_dataloader
from loongforge.engines.torch.distributed.checkpoint import (
    detect_checkpoint_format,
    flush_pending_save,
    get_latest_checkpoint,
    is_lora_adapter_checkpoint,
    load_pretrained,
    read_adapter_meta,
)
from loongforge.engines.torch.distributed.context import DistributedContext
from loongforge.engines.torch.distributed.deepspeed import (
    export_deepspeed_checkpoint,
    get_latest_deepspeed_checkpoint,
    is_deepspeed_engine,
    resolve_deepspeed_export_format,
)
from loongforge.engines.torch.distributed.fp8_utils.backend import fp8_forward_context
from loongforge.engines.torch.distributed.parallel import prepare_tensor_wise_module
from loongforge.engines.torch.distributed.utils import freeze_modules, unwrap_model
from loongforge.engines.torch.optimizer.grad_clip import (
    clean_nan_gradients,
    clip_gradients,
    get_grad_norm,
)
from loongforge.engines.torch.optimizer.muon_builder import (
    DEFAULT_MUON_NDIMS,
    build_muon_optimizer_from_args,
)
from loongforge.engines.torch.optimizer.optimizer import build_optimizer
from loongforge.engines.torch.optimizer.tensor_wise_optimizer.precision_policy import (
    DefaultParameterPolicy,
    ParameterClassPolicy,
)
from loongforge.engines.torch.optimizer.tensor_wise_optimizer.tensor_wise_optimizer import (
    CollectiveConfig,
    TensorWiseOptimizer,
)
from loongforge.engines.torch.runner import TorchEngine, run_training_loop
from loongforge.engines.torch.utils.logging import (
    StageTimers,
    TrainingLogger,
    log_effective_config,
)
from loongforge.engines.torch.utils.lora import (
    apply_lora,
    is_lora_enabled,
    load_adapter_into_model,
)
from loongforge.engines.torch.utils.runtime import (
    configure_runtime,
    log_stage,
    setup_logging,
)
from loongforge.models.catalog import EmbodiedModelFamilies, TrainingEngine
from loongforge.models.embodied import build_model
from loongforge.training import TrainingPhase
from loongforge.training.torch_args import (
    TrainingArgs,
    validate_tensor_wise_args,
    validate_tensor_wise_checkpoint_args,
)
from loongforge.training.trainer_builder import register_model_trainer

logger = logging.getLogger(__name__)


@register_model_trainer(
    EmbodiedModelFamilies.names(), TrainingPhase.SFT, engine=TrainingEngine.TORCH
)
class FinetuneTrainer:
    """Single-stream embodied SFT trainer composing ``TorchEngine`` and ``run_training_loop``.

    Lifecycle: ``__init__(training_args, model_cfg, data_cfg) -> train() -> [_setup -> _training_loop -> _finalize]``.

    ``TorchEngine`` owns model, optimizer, scheduler, scaler, residency, and step counters
    once setup completes. ``FinetuneTrainer`` owns embodied model/data wiring, SFT step
    execution, optional TensorWise optimization, and model-specific extension hooks.
    """

    _tensor_wise: TensorWiseOptimizer | None = None

    def __init__(self, training_args: TrainingArgs, model_cfg: object, data_cfg: object) -> None:
        model_type = model_cfg.model_type if model_cfg is not None else ""
        validate_tensor_wise_args(training_args, model_type)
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
        self.output_dir: str = ""
        self.checkpoint_dir: str = ""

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

    # ═══════════════════════════════════════════════
    # Engine-backed state properties
    # ═══════════════════════════════════════════════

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
    # Public interface & lifecycle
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

    def _training_loop(self) -> None:
        """Initialize dataloader iterators and delegate iteration cadence to ``run_training_loop``."""
        self._stage_timers = StageTimers()
        for name in self.dataloaders:
            self._init_data_iterator(name)
        self._on_after_data_iterators_initialized()
        assert self.logger is not None
        run_training_loop(
            engine=self._ensure_engine_bound(),
            training_args=self.training_args,
            train_iters=self.train_iters,
            training_logger=self.logger,
            stage_timers=self._stage_timers,
            output_dir=self.output_dir,
            train_step=self._train_step,
            save_checkpoint=self._save_checkpoint,
            on_step_end=self._on_step_end,
            get_extra_metrics=lambda: {
                "nan_iterations": self.nan_iterations,
                "skipped_iterations": self.skipped_iterations,
            },
            maybe_collect_gc=self._maybe_collect_manual_gc,
        )

    def _train_step(self) -> tuple[dict[str, float], float]:
        """Run one optimizer step through either a captured update or the shared SFT path."""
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

    def _should_sync_grads(self, micro: int, grad_accum: int) -> bool:
        """Whether cross-rank gradient synchronization runs on this micro-step."""
        return micro == grad_accum - 1

    @contextmanager
    def _grad_sync_ctx(self, sync_grads: bool) -> Iterator[None]:
        """Gate cross-rank gradient sync around one complete forward/backward micro-step."""
        with self._ensure_engine_bound().before_micro_batch(is_last=sync_grads):
            yield

    # ═══════════════════════════════════════════════
    # Compute — model / data / paradigm
    # ═══════════════════════════════════════════════

    def _build_model(self) -> nn.Module:
        return build_model(self.model_cfg)

    def _build_dataloaders(self) -> Dict[str, DataLoader]:
        dl = build_dataloader(self.model_cfg, self.data_cfg, self.training_args, self.ctx)
        return {"vla": dl}

    def _train_forward(self, batch) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Single forward: call model(batch).

        Returns (loss, log_loss_dict). ``loss`` is the single scalar that needs
        backward; ``log_loss_dict`` carries extra scalars used only for
        printing/reporting.
        """
        fwd_kwargs = self._select_forward_kwargs(
            iteration=self.completed_steps,
        )

        with self._ensure_engine().forward_context(
            enable_autocast=not self._cfg_bool("disable_train_autocast", False),
            fp8_context=self._fp8_forward_ctx(),
        ):
            loss, log_loss_dict = self.model(batch, **fwd_kwargs)

        return loss, log_loss_dict

    def _select_forward_kwargs(self, **candidates) -> Dict[str, object]:
        """Keep the candidate kwargs the model ``forward`` can actually accept.

        The trainer offers optional training-context values (``iteration`` today,
        more later); a model opts in either by naming the parameter in its
        ``forward`` signature or by declaring ``**kwargs``. The unwrapped forward
        signature is introspected once and cached. ``*args`` is ignored -- these are
        always passed by keyword.

        Silently dropping a value is the dangerous outcome: ``iteration`` seeds the
        deterministic noise/timestep generators, so losing it downgrades a run to the
        global-RNG path without any error. Hence a ``**kwargs`` model gets everything.
        """
        if getattr(self, "_fwd_param_names", None) is None:
            core = self.model
            for attr in ("_orig_mod", "module"):
                core = getattr(core, attr, core)
            params = list(inspect.signature(core.forward).parameters.values())
            self._fwd_param_names = {
                param.name
                for param in params
                if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            }
            self._fwd_accepts_var_kw = any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params)
        if self._fwd_accepts_var_kw:
            # **kwargs absorbs whatever is not declared by name.
            return dict(candidates)
        return {name: value for name, value in candidates.items() if name in self._fwd_param_names}

    def _run_forward_backward_block(self) -> dict[str, float]:
        """Run zero_grad + one optimizer step's forward/backward block."""
        with self._stage_timers("optimizer-zero-grad"):
            if not is_deepspeed_engine(self.model):
                self._ensure_engine_bound().zero_grad()
        return self._forward_backward()

    def _forward_backward(self) -> dict:
        """Single-stream gradient-accumulation loop.

        Returns log_dict — a per-step accumulator of model-provided reporting
        losses; the loop feeds it straight to collect_metrics.
        """
        st = self._stage_timers
        grad_accum = self.training_args.gradient_accumulation_steps
        log_dict: Dict[str, float] = {}
        with st("forward-backward"):
            for micro in range(grad_accum):
                with self._stage_timers("batch-generator"):
                    batch = self._fetch_batch("vla")
                self._on_after_train_batch_fetch(batch, micro)
                self._prepare_model_for_train_step()
                sync_grads = self._should_sync_grads(micro, grad_accum)
                # The gate has to cover the forward, not just the backward —
                # see FinetuneTrainer._grad_sync_ctx.
                with self._grad_sync_ctx(sync_grads):
                    with st("forward-compute"):
                        loss, log_loss_dict = self._train_forward(batch)
                    self._backward_loss(loss, log_loss_dict, log_dict, grad_accum)
        return log_dict

    def _backward_loss(
        self, loss: torch.Tensor, log_loss_dict: Dict[str, torch.Tensor], log_dict: Dict[str, float], grad_accum: int
    ) -> None:
        """Scale + spike-guard + backward, accumulating losses into log_dict.

        ``loss`` is the single scalar to backpropagate; it is scaled by
        1/grad_accum, spike-protected, and backwarded. Cross-rank gradient sync is
        gated by the caller's ``_grad_sync_ctx``, which also wraps the forward.

        ``log_loss_dict`` contains model-provided reporting losses, which are
        accumulated into ``log_dict`` across micro-steps.
        """
        threshold = self.training_args.loss_spike_threshold
        with self._stage_timers("backward-compute"):
            # Scale + loss spike protection (zero out to prevent NaN propagation).
            raw_loss = loss
            loss = raw_loss / grad_accum
            loss_val = loss.detach().item()
            is_nan = bool(torch.isnan(loss) or torch.isinf(loss))
            if is_nan or loss_val > threshold:
                self.logger.log_loss_spike(self.completed_steps, loss_val)
                if is_nan:
                    self._step_loss_is_nan = True
                self._step_loss_spiked = True
                loss = loss * 0.0

            self._ensure_engine_bound().backward(loss)

        # Print-only losses (summed across micro-steps).
        for key, value in log_loss_dict.items():
            v = value.detach().item() if isinstance(value, torch.Tensor) else float(value)
            log_dict[key] = log_dict.get(key, 0.0) + v / grad_accum

    def _cfg_bool(self, key: str, default: bool = False) -> bool:
        value = getattr(self.model_cfg, key, default)
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def _configure_backend_precision(self) -> None:
        """Apply optional CUDA backend precision policy from model config."""
        if not self._cfg_bool("disable_reduced_precision_reduction", False):
            return

        matmul = torch.backends.cuda.matmul
        if hasattr(matmul, "allow_bf16_reduced_precision_reduction"):
            matmul.allow_bf16_reduced_precision_reduction = False
        if hasattr(matmul, "allow_fp16_reduced_precision_reduction"):
            matmul.allow_fp16_reduced_precision_reduction = False

    def _fp8_forward_ctx(self) -> AbstractContextManager[None]:
        """Return the FP8 forward context, or a no-op when ``--fp8`` is off."""
        return fp8_forward_context(self.training_args)

    def _captured_train_step(self) -> Callable[[], tuple[dict[str, float], float]] | None:
        """Return a captured full-iteration update callable when active, else ``None``."""
        return None

    def _after_grad_norm(self, grad_norm: float) -> None:
        """Hook after gradient norm/clipping and before the optimizer step."""

    def _on_after_data_iterators_initialized(self) -> None:
        raw = unwrap_model(self.model)
        hook = getattr(raw, "on_after_data_iterators_initialized", None)
        if callable(hook):
            hook(
                args=self.training_args,
                completed_steps=self.completed_steps,
                optimizer=self.optimizer,
                ctx=self.ctx,
            )

    def _on_after_train_batch_fetch(self, batch, micro_step: int) -> None:
        raw = unwrap_model(self.model)
        hook = getattr(raw, "on_after_train_batch_fetch", None)
        if callable(hook):
            hook(
                args=self.training_args,
                completed_steps=self.completed_steps,
                micro_step=micro_step,
                batch=batch,
            )

    def _prepare_model_for_train_step(self) -> None:
        """Put model in train mode and let policies re-freeze eval-only modules."""
        self.model.train()
        raw = unwrap_model(self.model)
        if hasattr(raw, "set_frozen_modules_to_eval_mode"):
            raw.set_frozen_modules_to_eval_mode()

    def _on_train_begin(self) -> None:
        model = unwrap_model(self.model)
        hook = getattr(model, "on_train_begin", None)
        if callable(hook):
            hook(ctx=self.ctx)
        if self.ctx.is_main:
            logger.info(f"Model: {model.__class__.__name__}")

    def _on_step_end(self, metrics: dict[str, float]) -> None:
        """Hook after each training step."""

    def _on_train_exception(self) -> None:
        """Cleanup hook invoked when the training loop exits via an exception."""

    # ═══════════════════════════════════════════════
    # Infrastructure — wrapping, LoRA, optimizer, checkpointing
    # ═══════════════════════════════════════════════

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

    def _wrap_model_for_training(self, model: nn.Module | None = None) -> nn.Module:
        standalone = model is None
        target = self._require_model(model)
        if not self.training_args.use_tensor_wise_optimizer:
            wrapped = self._ensure_engine().prepare_model(target)
            if standalone:
                self.model = wrapped
            return wrapped

        parameter_policy = self._build_parameter_policy()
        module = self._prepare_module(target)
        tensor_wise = TensorWiseOptimizer(
            module,
            parameter_policy,
            self._create_inner_optimizer,
            rank=self.ctx.rank,
            world_size=self.ctx.world_size,
            collective_config=CollectiveConfig.from_model_config(self.model_cfg),
        )
        self._tensor_wise = tensor_wise
        if self.ctx.is_main:
            self._log_precision_summary(tensor_wise)
        self._after_optimizer_built()
        return target

    def _build_parameter_policy(self) -> DefaultParameterPolicy | ParameterClassPolicy:
        """Preserve compute dtype and route eligible matrices to Muon when selected."""
        if self.training_args.optimizer.lower() == "muon":
            return DefaultParameterPolicy(muon_ndims=DEFAULT_MUON_NDIMS)
        return DefaultParameterPolicy()

    def _prepare_module(self, model: nn.Module) -> nn.Module:
        """Prepare the compute replica for TensorWise and preserve mixed parameter dtypes."""
        return prepare_tensor_wise_module(model, self.training_args, self.ctx.device)

    def _create_inner_optimizer(self, tensor_wise: TensorWiseOptimizer) -> torch.optim.Optimizer:
        """Build the optimizer over the FP32 masters owned by this rank."""
        training_args = self.training_args
        if training_args.optimizer.lower() != "muon":
            return build_optimizer(tensor_wise.optimizer_view(), training_args)
        muon_parameters, adamw_parameters = tensor_wise.parameter_plan.split_masters_by_optimizer()
        return build_muon_optimizer_from_args(
            muon_parameters,
            adamw_parameters,
            training_args,
            lr_scale_for=self._muon_lr_scale_for(),
        )

    def _muon_lr_scale_for(self) -> Callable[[str], float] | None:
        """Return an optional learning-rate multiplier by parameter name."""
        return None

    def _after_optimizer_built(self) -> None:
        """Run model hooks that need the TensorWise parameter plan in place."""

    def _log_precision_summary(self, tensor_wise: TensorWiseOptimizer) -> None:
        logger.info(
            f"tensor_wise collective precision: grad_reduce={tensor_wise.grad_reduce_mode} "
            f"parameter_sync={tensor_wise.param_sync_precision} (precision-critical tensors stay fp32)"
        )
        for row in tensor_wise.precision_summary():
            logger.info(
                f"  {row['parameter_class']:<16s} compute={row['compute']:<4s} "
                f"grad_reduce={row['grad_reduce']:<14s} param_sync={row['param_sync']:<14s} "
                f"params={row['params']:d} numel={row['numel']:d} ({100.0 * row['numel_ratio']:.1f}%)"
            )
        plan = tensor_wise.collective_summary()
        logger.info(
            f"tensor_wise overlap: grad={plan['grad_overlap']} param={plan['param_overlap']} "
            f"bucket={plan['bucket_mb']:d}MiB"
        )

    def _build_optimizer(self, model: nn.Module | None = None) -> torch.optim.Optimizer:
        if self._tensor_wise is not None:
            return self._tensor_wise
        return self._ensure_engine().build_optimizer(self._require_model(model))

    def _build_scheduler(
        self, optimizer: torch.optim.Optimizer | None = None
    ) -> torch.optim.lr_scheduler.LRScheduler:
        """Build LR scheduler."""
        return self._ensure_engine().build_scheduler(self._require_optimizer(optimizer))

    def _clip_gradients(self, max_norm: float) -> float:
        """Gradient clipping. Returns the pre-clip global gradient norm."""
        if self._tensor_wise is not None:
            return self._tensor_wise.clip_grad_norm_(max_norm)
        if hasattr(self.optimizer, "clip_grad_norm"):
            return self.optimizer.clip_grad_norm(max_norm)
        return clip_gradients(self.model, max_norm)

    def _compute_grad_norm(self) -> float:
        if self._tensor_wise is not None:
            return self._tensor_wise.clip_grad_norm_(0.0)
        return get_grad_norm(self.model)

    def _clean_nan_gradients(self) -> None:
        """Replace NaN/Inf gradients with 0."""
        if self._tensor_wise is not None:
            self._tensor_wise.scrub_nan_gradients()
            return
        if self.training_args.distributed_strategy == "deepspeed":
            raise RuntimeError(
                "NaN gradient cleanup cannot safely rewrite ZeRO-2 partitions. "
                "Use DeepSpeed overflow handling or disable the host-side check."
            )
        clean_nan_gradients(self.model)

    def _load_pretrained(self, path: str) -> None:
        """Load pretrained weights, preferring model.load_pretrained if available."""
        if hasattr(self.model, "load_pretrained"):
            self.model.load_pretrained(path, device=self.ctx.device)
        elif hasattr(self.model, "model") and hasattr(self.model.model, "load_pretrained"):
            self.model.model.load_pretrained(path, device=self.ctx.device)
        else:
            load_pretrained(self.model, path, self.ctx)
        self.logger.log_pretrained_loaded(path)

    def _handle_resume(self, path: str, step: int, epoch: int) -> None:
        """Resume model weights from a discovered checkpoint.

        For ``dcp`` and DeepSpeed checkpoints, weight loading is deferred until
        after distributed wrapping, since the backend-specific loader needs its
        sharded layout. Calling ``load_pretrained`` here would also fail because
        there is no consolidated single-file model in a resumable checkpoint dir.
        """
        if is_lora_adapter_checkpoint(path):
            if not self.training_args.use_lora:
                raise ValueError("Resuming a LoRA adapter checkpoint requires --use-lora.")
            meta = read_adapter_meta(path) or {}
            base_checkpoint = meta.get("base_checkpoint")
            if base_checkpoint:
                if self.ctx.is_main:
                    logger.info(
                        "LoRA resume: loading base weights from %s",
                        base_checkpoint,
                    )
                self._load_pretrained(base_checkpoint)
            elif self.ctx.is_main:
                logger.info(
                    "LoRA resume: model provider supplied base weights; "
                    "adapter weights will load before distributed wrapping."
                )
            self._lora_resume_adapter_path = path
            return

        if self.training_args.distributed_strategy == "deepspeed":
            if self.ctx.is_main:
                logger.info(
                    "resume: DeepSpeed checkpoint at %s — deferring weight load until after engine initialization.",
                    path,
                )
        else:
            fmt = detect_checkpoint_format(path)
            if fmt == "dcp":
                if self.ctx.is_main:
                    logger.info(
                        "resume: detected DCP checkpoint at %s — deferring weight load until after wrap_model.",
                        path,
                    )
            else:
                load_pretrained(self.model, path, self.ctx)

    def _freeze_modules(self, freeze_str: str) -> None:
        """Freeze specified modules by dot-path."""
        if not freeze_str:
            freeze_func = getattr(self.model, "freeze_modules", None)
            if callable(freeze_func):
                freeze_func()
            return
        assert self.model is not None
        freeze_modules(self.model, freeze_str, logger=self.logger)

    def _save_checkpoint(self) -> str | None:
        validate_tensor_wise_checkpoint_args(self.training_args)
        return self._ensure_engine_bound().save_checkpoint(
            Path(self.checkpoint_dir) / f"steps_{self.completed_steps}",
            step=self.completed_steps,
            epoch=self.current_epoch,
            extra_state=self._get_dataloader_state(),
            model_cfg=self.model_cfg,
            data_cfg=self.data_cfg,
            wait=False,
            export_deepspeed=False,
        )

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

    def _finalize(self) -> None:
        """End of training: save final checkpoint, export DeepSpeed weights, release engine."""
        try:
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
        finally:
            if self._tensor_wise is not None:
                self._tensor_wise.close()

    # ═══════════════════════════════════════════════
    # Data / state — per-loader epoch + one-shot RNG restore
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

    def _init_data_iterator(self, name: str) -> None:
        """Initialize iterator for named dataloader and store in self._data_iters.

        Uses a per-loader epoch counter (self._epochs). The primary loader "vla"
        mirrors self.current_epoch (set by checkpoint resume) so its shuffle
        stream is aligned; other loaders start at 0 unless restored.

        SKIP `set_epoch` when this loader's state was just restored via
        `dl.load_state_dict()` — `StatefulDistributedSampler.set_epoch` clears
        the `_yielded` progress counter, which would re-emit the epoch from
        sample 0 and silently undo the in-epoch resume position.
        """
        dl = self.dataloaders[name]
        epoch = self._epochs.get(name, self.current_epoch if name == "vla" else 0)
        sampler = getattr(dl, "sampler", None)
        restored_from_state = name in self._resume_dataloader_state
        if sampler is not None and hasattr(sampler, "set_epoch") and not restored_from_state:
            sampler.set_epoch(epoch)
        self._epochs[name] = epoch
        self._data_iters[name] = iter(dl)
        # One-shot RNG restore (only the first loader to init triggers it).
        self._maybe_restore_rng_once()
        if self.ctx.is_main:
            logger.info(f"Dataloader '{name}' positioned at epoch={epoch}")

    def _advance_epoch(self, name: str) -> None:
        """Move the named dataloader to the next epoch."""
        self._epochs[name] = self._epochs.get(name, 0) + 1
        if name == "vla":
            self.current_epoch = self._epochs[name]
        dl = self.dataloaders[name]
        if hasattr(dl, "sampler") and hasattr(dl.sampler, "set_epoch"):
            dl.sampler.set_epoch(self._epochs[name])
        self._data_iters[name] = iter(dl)

    def _fetch_batch(self, dl_name: str):
        """Fetch next batch, handle epoch boundary by cycling the iterator."""
        batch = self._fetch_batch_cpu(dl_name)
        return self._move_batch_to_device(batch)

    def _fetch_batch_cpu(self, dl_name: str):
        """Fetch next CPU batch without moving it to the training device."""
        try:
            batch = next(self._data_iters[dl_name])
        except StopIteration:
            self._advance_epoch(dl_name)
            batch = next(self._data_iters[dl_name])
        return batch

    def _move_batch_to_device(self, batch):
        """Move a fetched batch to the current model device."""
        device = next(self.model.parameters()).device
        if hasattr(batch, "to"):
            batch = batch.to(device)
        return batch
