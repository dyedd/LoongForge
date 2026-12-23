# 支持新模型

本文档介绍如何在 LoongForge 中支持新模型，涵盖 **LLM 模型**、**VLM 模型**和**自定义模型**（以 Wan 模型为例）。通常，你只需添加相应的配置文件并完成注册，无需修改核心代码。

## 1. 支持 LLM 模型
### 1.1 添加新 LLM 配置
如果你的 LLM 是现有架构的新规格（例如从 Llama3-8B 到 Llama3-70B），只需创建新的 YAML 文件。

* **路径**：configs/models/<model_family>/<model_name>.yaml
* **示例**：configs/models/llama3/llama3_70b.yaml：

```yaml
# 继承该模型系列的通用配置类
_target_: loongforge.models.foundation.Llama3Config

# 修改特定参数
num_layers: 80
hidden_size: 8192
ffn_hidden_size: 28672
num_attention_heads: 64
# ... 其他参数
```

### 1.2 注册模型名称
在 loongforge/models/catalog.py 的 MODEL_CONFIG_REGISTRY 中注册，之后即可直接通过名称引用模型（如 `llama3-70b`）。

```python
MODEL_CONFIG_REGISTRY = {
    "megatron": {
        LanguageModelFamilies.LLAMA: {
            # ... 已有模型
            "llama3-70b": "llama3/llama3_70b.yaml",
        },
    },
}
```

## 2. 支持 VLM 模型
VLM 可以看作 **ViT + 投影层 + LLM**。添加新 VLM 模型时，LLM 部分可以复用现有配置（无需重写 LLM 详情），主要添加**视觉编码器**、**模态对齐投影层**和 **VLM 组合配置**。支持 VLM 模型的流程分为三个主要步骤：

    1. **准备组件配置**：定义 LLM 基座、视觉编码器和投影层配置。
    2. **创建组合配置**：编写 VLM 的顶层 YAML 配置文件。
    3. **注册模型名称**：在 catalog.py 中注册新模型。

### 2.1 视觉编码器（ViT）配置
定义 Vision Transformer 参数。

* **路径**：configs/models/image_encoder/<encoder_name>.yaml
* 示例：configs/models/image_encoder/qwen2_5_vit.yaml

```yaml
# 通过此路径找到 Qwen2VisionRMSNormConfig 类，使用以下参数（如 num_layers、hidden_size 等）创建其实例
_target_: loongforge.models.encoder.Qwen2VisionRMSNormConfig

num_layers: 32
hidden_size: 1280
kv_channels: 80
ffn_hidden_size: 3420
patch_size: 14
num_attention_heads: 16
num_query_groups: 16
image_size: [1344, 1344]
# ... 其他参数
```

### 2.2 投影层配置
Projector 的实现与 OmniEncoder 相互关联。每种 VLM 模型配备专用的 Projector。你需要选择 Projector 类型，其维度信息将在模型组合配置中指定。

* **路径**：configs/models/image_projector/<projector_name>.yaml
* **示例**：configs/models/image_projector/qwen_mlp_adapter.yaml

```yaml
# 选择 image_projector 类型
_target_: loongforge.models.encoder.MLPAdapterConfig

# 修改组件特定的配置参数
normalization: "RMSNorm"
add_bias_linear: True
model_type: "qwen2_5_vl_adapter"
```

### 2.3 创建组合（VLM 顶层 YAML）配置
此步骤是定义 VLM 模型的关键。你需要创建一个"组装"上述组件并设置关键对齐参数的 YAML 文件。

* **推荐路径**：`configs/models/<vlm_family>/<my_new_vlm>.yaml`，内容结构：

```yaml
# 1. 使用 defaults 列表导入组件
defaults:
  # 导入 Encoder
  - ../../models/image_encoder@model.image_encoder: qwen2_5_vit

  # 导入 Projector
  - ../../models/image_projector@model.image_projector: qwen_mlp_adapter

  # 导入 LLM
  - ../../models/llama3@model.foundation: llama3_8b
  - _self_

model:
  # 定义全局模型参数
  position_idx_func: ${position_func:mrope_ids}
  loss_func: ${loss_func:default}

  # 对齐基座模型详情
  foundation:
    rotary_base: 1000000
    group_query_attention: true

  # 对齐 image_projector 详情
  image_projector:
    activation_func: ${act:gelu}
```

### 2.4 模型注册
你需要在 loongforge/models/catalog.py 中注册。打开 catalog.py 并向 MODEL_CONFIG_REGISTRY 字典中添加条目：

```python
MODEL_CONFIG_REGISTRY = {
    "megatron": {
        VisionLanguageModelFamilies.VLM: {
            # === 添加你的新模型 ===
            "my-custom-vlm-8b": "<vlm_family>/my_new_vlm.yaml",
        },
    },
}
```

注册成功后，即可直接通过名称引用模型（如 `my-custom-vlm-8b`）。

## 3. 支持自定义模型（以 Wan 为例）
Wan 系列模型配置位于 `configs/models/wan/`，例如：

* `configs/models/wan/wan2_2_i2v.yaml`

### 3.1 添加新 Wan 配置
如果是 Wan 的新规格或变体，建议复制现有配置并修改必要参数：

```
configs/models/wan/<your_wan_variant>.yaml
```

### 3.2 注册模型名称
```python
MODEL_CONFIG_REGISTRY = {
    "megatron": {
        DiffusionModelFamilies.WAN2_2_I2V: {
            # ... 已有模型
            "my-wan-variant": "wan/<your_wan_variant>.yaml",
        },
    },
}
```

## 4. 支持具身模型与张量 RL 协议

具身模型运行在 Torch 引擎上，需在 `loongforge/models/catalog.py` 的 `TrainingEngine.TORCH` 下登记 YAML 配置路径，并通过 `loongforge/models/embodied/registry.py` 的 `@register_model("<model_type>")` 注册模型类。每个模型族对应 `configs/models/<family>/` 下的 YAML 配方、`loongforge/models/embodied/<family>/model_configuration_<family>.py` 中的模型配置类，以及 `loongforge/data/embodied/<family>/` 中的数据配置类。

### 4.1 原生张量 RL 协议

支持原生强化学习采样、概率回放、监督前向或速度预测的模型，继承 `loongforge/models/embodied/rl/interface.py` 中的 `RLPolicyMixin`。该协议仅消费模型空间内已准备好的张量；环境字段映射、夹爪符号约定与强化学习算法状态由外部调用方维护。

| 请求类型 | 返回类型 | 用途 |
| --- | --- | --- |
| `ObservationBatch` | `SampleResult` | 在模型空间采样动作，返回可直接回放的记录及请求的 log-prob 与 value。 |
| `ReplayRequest` | `ReplayResult` | 基于同一采样记录执行可微前向，重算 log-prob、value 或 entropy。 |
| `SupervisedRequest` | `SupervisedResult` | 返回保留计算图的标量监督损失与模型指标。 |
| `VelocityRequest` | `VelocityResult` | 在给定整数扩散时间步下输出模型全宽原始速度预测。 |

接入模型需通过 `RLCapabilities(sample=..., replay=..., values=..., entropy=..., supervised=..., velocity=...)` 声明实际支持的操作，实现 `from_rl_config(cls, config: RLModelConfig)`，并按需复用 `loongforge/models/embodied/rl/readout.py` 中的 `FlowRLReadout`。

### 4.2 编译与精度声明

`RLPolicyMixin` 提供以下可选属性与钩子，供分布式包装和编译流程遵循模型约束：

- `compile_block_types` 与 `rollout_compile_block_types`：分别声明训练与推理阶段适用区域 `torch.compile` 的子模块类型。
- `preserve_param_dtype`：模型内部自行管理混合参数精度时设为 `True`，避免设备迁移时被统一强转。
- `preserve_forward_input_dtype`：需要保留调用方浮点输入精度（如 FP32 回放张量）时返回 `True`。
- `default_fp8_targets()` 与 `fp8_unsupported_reason()`：声明默认 FP8 转换目标或显式的不支持原因。
- `post_fsdp_wrap(device=..., compute_dtype=...)`：在分布式包装后检查是否残留 meta 张量，并完成与设备绑定的缓冲区初始化。
