# Torch 引擎与执行器

`loongforge.engines.torch.runner` 是 Torch 引擎的唯一执行入口，对外提供 `TorchEngine` 类与无状态训练循环函数 `run_training_loop()`。监督微调训练器与外部训练运行时共同调用 `TorchEngine`，每个训练实例只维护一套分布式包装、混合精度、优化器、显存驻留和检查点状态。

## 模块组织

Torch 引擎按执行控制、分布式原语、优化器与通用工具分层：

- `loongforge/engines/torch/runner.py`：提供 `TorchEngine`、`run_training_loop`、`ModelArgument`、`ModelResult` 和 `StructuredPayload`。
- `loongforge/engines/torch/distributed/`：包含 `parallel.py`（模型准备、包装、`MetaModelInitializer`、`ModelPretrainedLoader`、`ModelResidency`）、`checkpoint.py`（`CheckpointValue`、权重导入导出与 DCP/PT 检查点）、`utils.py`（`freeze_modules` 与 `ModelForwardInputDtypePolicy`）、`ddp_utils/`、`fsdp_utils/` 和 `fp8_utils/`。
- `loongforge/engines/torch/optimizer/`：包含 `optimizer.py`（`OptimizerParamGroup`）、`lr_scheduler.py`、`dmuon.py` 和 `tensor_wise_optimizer/`。
- `loongforge/engines/torch/utils/`：包含 `runtime.py`（`DTYPES`、`parse_dtype_from_str` 与随机种子工具）以及 `lora.py`（`inject_lora_adapter`、`load_adapter_into_model`）。
- `loongforge/training/torch_args.py`：定义 `TrainingArgs`、命令行参数解析以及与模型族相关的参数校验。

## `TorchEngine` 生命周期

`TorchEngine` 持有分布式上下文、模型、优化器、学习率调度器、`GradScaler`、驻留管理器以及训练步数计数。

| 执行阶段 | 主要接口 | 行为约定 |
| --- | --- | --- |
| 初始化与准备 | `initialize_runtime()`、`setup(model, ...)` | 按需初始化进程组，统一执行 DDP/FSDP2/HSDP/DeepSpeed/FP8/激活检查点包装，构建参数组与优化器并登记驻留状态。支持传入自定义包装、优化器与调度器回调，避免重复维护状态。 |
| 前向与反向 | `forward()`、`forward_context()`、`before_micro_batch()`、`backward()` | 统一管理 autocast 与 FP8 上下文，使梯度同步上下文覆盖微批次完整的前向与反向过程，并按配置启用梯度缩放。 |
| 参数更新与捕获图 | `optimizer_step()`、`step_optimizer()`、`run_captured_step()`、`record_update()` | 执行梯度裁剪与参数更新，返回 `(grad_norm, learning_rates)`，分别在 `completed_steps` 与 `successful_steps` 中记录更新尝试次数和成功次数。整步 CUDA 图通过 `run_captured_step()` 统一登记步数，辅助优化器通过 `step_optimizer(..., count_attempt=False)` 执行不计步更新。 |
| 学习率调度 | `scheduler_step()` | 显式推进学习率调度器。常规 SFT 每步推进一次，DeepSpeed 在配置启用时交由其自身管理，外部调用方按需独立控制。 |
| 显存驻留与权重同步 | `offload_model()`、`onload_model()`、`offload_optimizer()`、`onload_optimizer()`、`inference_context()`、`export_weights()`、`load_weights()` | 在加速器与主机内存之间迁移参数、梯度及优化器状态，并保持 buffer 别名关系。`export_weights(..., trainable_only=True)` 在 DDP 和 FSDP2 下仅导出可训练参数及必要 buffer。 |
| 检查点与释放 | `save_checkpoint()`、`load_checkpoint()`、`close()` | 以 PT 或 DCP 格式（支持异步保存）保存和恢复权重、优化器状态、步数、RNG 状态以及调用方自定义的 `extra_state`。`close()` 等待异步保存完成、释放缓存，并仅销毁引擎自身创建的进程组。 |

## `FinetuneTrainer` 组合结构与扩展点

`loongforge/training/embodied/sft.py` 中的 `FinetuneTrainer` 直接组合单个 `TorchEngine` 实例（包括 DeepSpeed 在内的全部策略均共用该实例），并将迭代、性能分析、日志、手动 GC 与检查点节奏委托给 `run_training_loop()`。`loongforge/training/embodied/custom/` 下的自定义训练器直接继承 `FinetuneTrainer`，只需覆盖与默认行为不同的操作钩子：

- `_wrap_model_for_training(model)`：用于需要自定义图内 DDP 同步或嵌套 FSDP2 分片的模型族。
- `_build_optimizer(model)`：用于自定义参数分组或优化器构建（如 capturable AdamW 或 TensorWise 内层优化器）。
- `_build_scheduler(optimizer)`：用于自定义学习率调度器。
- `_captured_train_step()`：无参数钩子，返回整步 CUDA 图更新回调并交由 `TorchEngine.run_captured_step()` 执行；回调负责执行参数更新，引擎负责记录更新尝试与成功步数。
- `_after_grad_norm()`：用于在梯度范数计算后、参数更新前执行异步预取等操作。
- `_on_train_exception()`：用于在异常退出路径上释放训练器自有资源。
