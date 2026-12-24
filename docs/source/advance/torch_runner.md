# Torch Engine and Runner

`loongforge.engines.torch.runner` is the single execution entrypoint for the Torch engine. It exposes `TorchEngine` and `run_training_loop()`, so both supervised fine-tuning trainers and external training runtimes share one implementation of distributed wrapping, precision, optimization, residency, checkpoint state, and iteration cadence.

## Architecture and Module Layout

The Torch engine separates execution lifecycle from distributed primitives, optimizers, and shared utilities:

- `loongforge/engines/torch/runner.py`: defines `TorchEngine`, `run_training_loop`, `ModelArgument`, `ModelResult`, and `StructuredPayload`.
- `loongforge/engines/torch/distributed/`: owns `parallel.py` (model preparation, wrapping, `MetaModelInitializer`, `ModelPretrainedLoader`, and `ModelResidency`), `checkpoint.py` (`CheckpointValue`, weight export/load, and DCP/PT checkpoints), `utils.py` (`freeze_modules` and `ModelForwardInputDtypePolicy`), `ddp_utils/`, `fsdp_utils/`, and `fp8_utils/`.
- `loongforge/engines/torch/optimizer/`: owns `optimizer.py` (`OptimizerParamGroup`), `lr_scheduler.py`, `dmuon.py`, and `tensor_wise_optimizer/`.
- `loongforge/engines/torch/utils/`: owns `runtime.py` (`DTYPES`, `parse_dtype_from_str`, RNG utilities) and `lora.py` (`inject_lora_adapter`, `load_adapter_into_model`).
- `loongforge/training/torch_args.py`: defines `TrainingArgs`, CLI flag parsing, and family-aware argument validation.

## `TorchEngine` Lifecycle

`TorchEngine` owns one prepared model instance together with its distributed context, optimizer, learning-rate scheduler, gradient scaler, residency manager, and step counters.

| Stage | Primary methods | Behavior |
| --- | --- | --- |
| Runtime setup | `initialize_runtime()`, `setup(model, ...)` | Initializes process groups when needed, prepares DDP/FSDP2/HSDP/DeepSpeed/FP8/activation checkpointing, builds parameter groups and optimizer, and registers residency state. Optional preparation callbacks let trainers customize wrapping or optimizer construction without duplicating state management. |
| Forward and backward | `forward()`, `forward_context()`, `before_micro_batch()`, `backward()` | Runs autocast and FP8 forward contexts, scopes gradient synchronization across micro-batch forward and backward passes, and applies `GradScaler` when enabled. |
| Optimization and graphs | `optimizer_step()`, `step_optimizer()`, `run_captured_step()`, `record_update()` | Clips gradients, updates parameters, returns `(grad_norm, learning_rates)`, and records update attempts in `completed_steps` and successful updates in `successful_steps`. Captured full-iteration CUDA graphs pass their step callable to `run_captured_step()` so attempt and success tracking stays unified. Auxiliary optimizers use `step_optimizer(..., count_attempt=False)`. |
| Scheduling | `scheduler_step()` | Advances the managed scheduler explicitly. Standard SFT advances once per step, DeepSpeed delegates scheduler stepping when configured, and external callers control scheduling directly. |
| Residency and weights | `offload_model()`, `onload_model()`, `offload_optimizer()`, `onload_optimizer()`, `inference_context()`, `export_weights()`, `load_weights()` | Moves parameters, retained gradients, and optimizer states between accelerator and host memory while preserving buffer aliases. `export_weights(..., trainable_only=True)` exports only trainable parameters and required buffers across DDP and FSDP2. |
| Checkpoints and teardown | `save_checkpoint()`, `load_checkpoint()`, `close()` | Persists and restores model weights, optimizer state, step counters, RNG state, and caller-provided `extra_state` in PT or DCP format (with optional asynchronous save). `close()` waits for pending async saves, clears caches, and destroys only process groups created by the engine. |

## `FinetuneTrainer` Composition and Extension Hooks

`FinetuneTrainer` in `loongforge/training/embodied/sft.py` directly composes a single `TorchEngine` instance for all distributed strategies (including DeepSpeed) and delegates iteration, profiling, logging, manual GC, and checkpoint cadence to `run_training_loop()`. Model-specific trainers under `loongforge/training/embodied/custom/` inherit directly from `FinetuneTrainer` and override only the operation-level hooks they need:

- `_wrap_model_for_training(model)`: return a wrapped model when a family needs custom DDP graph synchronization or nested FSDP2 sharding.
- `_build_optimizer(model)`: customize parameter grouping or optimizer selection (for example, capturable AdamW or TensorWise inner optimizers).
- `_build_scheduler(optimizer)`: override scheduler creation when required.
- `_captured_train_step()`: return a zero-argument full-iteration CUDA graph update callable executed through `TorchEngine.run_captured_step()`, where the callable executes the update and the engine records attempt and success step counts.
- `_after_grad_norm()`: run post-norm, pre-step hooks such as asynchronous teacher prefetching.
- `_on_train_exception()`: release trainer-owned resources cleanly before `TorchEngine.close()`.
