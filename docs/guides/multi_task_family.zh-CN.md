[English](multi_task_family.md) | 简体中文

# multi_task 模型家族

## 概述

`multi_task` 是 model-bench 新增的模型家族（family），用于支持**共享 backbone + 每个 horizon 独立预测头**的多任务架构。与 `window_seq`（单头输出 `[B, K]`）不同，`multi_task` 模型的 `forward()` 返回一个 dict：

```python
{"1d": [B, 1], "5d": [B, 1], "10d": [B, 1]}
```

adapter 负责将 dict 归一化为 `{"pred": [B, K]}`，使下游 loss、metrics、prediction frame 与 `window_seq` 完全一致，无需修改训练/评测管线。

**当前状态**：已支持，可通过 `train.model.family: multi_task` 使用。head 已改为根据 `label_cols` 动态构建，无需硬编码 horizon key（参见"动态 head 构建"一节）。

## 改动范围

### 修改的文件

| 文件 | 改动 |
|------|------|
| `packages/model-bench/src/model_bench/training/adapters.py` | 新增 `MultiTaskAdapter` 类、`_stack_multi_task_dict()` 辅助函数；`build_adapter()` 增加 `label_cols` 参数和 `multi_task` 分发 |
| `packages/model-bench/src/model_bench/training/pipeline.py` | 将 `label_cols` 传递给 `build_adapter()` |
| `packages/model-bench/src/model_bench/training/train_check.py` | `build_adapter()` 调用增加 `label_cols=dataset_meta["label_cols"]`（修复 multi_task 运行 train_check 报错） |
| `packages/model-bench/src/model_bench/models/multi_task_baseline/wrapper.py` | head 从硬编码 `["1d", "5d", "10d"]` 改为由 `label_cols` 动态推导 |

### 新增的文件

| 文件 | 说明 |
|------|------|
| `packages/model-bench/src/model_bench/models/multi_task_baseline/__init__.py` | 模型入口，导出 `build_model` |
| `packages/model-bench/src/model_bench/models/multi_task_baseline/wrapper.py` | 示例模型：共享 Transformer encoder + 动态 per-horizon 线性头 |
| `packages/model-bench/configs/experiment/daily_alpha158_multi_task_1d.yaml` | 示例实验配置 |
| `packages/model-bench/tests/test_multi_task_baseline.py` | 15 个模型级单元测试（动态 head、forward、shape 校验、集成） |
| `docs/guides/multi_task_family.md` | 本文档 |

### 未改动的模块

以下模块**无改动**——adapter 将 dict 输出归一化为 `[B, K]` 后，下游完全无感知：

- `training/trainer.py` — 训练主循环
- `training/losses.py` — 损失函数
- `training/metrics.py` — 验证指标
- `training/predictor.py` — 推理与预测帧生成
- `training/schemas.py` — batch / prediction 校验
- `training/datasets.py` — 数据加载与 batch 采样
- `training/config.py` — 训练配置校验（`multi_task` 作为 family 值已天然支持）
- `evaluation/` — 评测管线（消费标准 prediction frame）
- `data/` — 数据管线

## 架构设计

### 数据流

```
model.forward(x)              adapter.forward()            loss / metrics
     │                              │                          │
     ▼                              ▼                          ▼
dict[str, Tensor]    →    _stack_multi_task_dict()    →    {"pred": [B, K]}
{"1d": [B,1],             stacked into [B, K] by
 "5d": [B,1],             the label_cols→horizon map
 "10d": [B,1]}
```

### 堆叠顺序确定逻辑

`_stack_multi_task_dict()` 按以下优先级确定各 task 在 `[B, K]` 中的列顺序：

1. **`label_cols`（最高优先级）**：遍历 `label_cols`，通过 `label_col_to_horizon()` 将 `label_1d` → `"1d"`、`label_5d` → `"5d"` 等，在模型输出的 dict 中查找对应 key
2. **`model.task_order`**：当未传入 `label_cols` 时，使用模型声明的 task 顺序
3. **`sorted(dict.keys())`**：最后的回退策略

### 与 window_seq 的对比

| | `window_seq` | `multi_task` |
|---|---|---|
| 模型输出 | `[B, K]` tensor | `dict[str, Tensor]` |
| 预测头 | 单头，直接输出 K 维 | 每 horizon 独立头 |
| 堆叠顺序 | 模型内部控制 | adapter 按 `label_cols` 控制 |
| 下游兼容 | — | 归一化后完全等价 |

### 错误处理

| 场景 | 行为 |
|------|------|
| 模型返回 dict 但缺少某个 horizon key | 抛出 `KeyError`，列出缺失的 key 和可用 key |
| 模型返回 tensor（非 dict） | 走 fallback 路径，行为等价于 `window_seq` |
| `multi_task` family 但未传 `label_cols` | `build_adapter()` 抛出 `ValueError` |
| `model.task_order` 不是 list/tuple | `validate_model()` 抛出 `TypeError` |
| 模型输出 dict 中有额外 task（不在 label_cols 中） | 忽略，不参与堆叠 |

## 动态 head 构建

`multi_task_baseline` 的 `MultiTaskTransformerModel` 已从硬编码 head 升级为动态构建：

- **驱动源**：`label_cols`（如 `["label_1d", "label_5d", "label_10d"]`），由 `model_loader.py` 从 dataset metadata 注入 `build_model` 的 config 参数
- **horizon 推导**：通过 `label_col_to_horizon()` 将 `"label_5d"` → `"5d"`，`"label_20d"` → `"20d"`
- **head 构建**：`nn.ModuleDict` 由 `task_order` 动态生成，每个 head 结构不变（Linear → Act → Dropout → Linear → 1）
- **`task_order` 自动生成**：从 `label_cols` 推导，不再需要手动设置
- **回退**：当 `label_cols` 为 `None` 或空列表时，回退到 `["1d", "5d", "10d"]`

这意味着你可以只改 `packages/model-bench/configs/config.yaml` 的 `labels.label_cols`（如增加 `label_20d`），config 合并后模型会自动创建 4 个 head，无需改动模型代码。

## 测试

| 文件 | 测试数 | 覆盖内容 |
|------|:------:|----------|
| `packages/model-bench/tests/test_multi_task_baseline.py` | 15 | task_order 推导 / forward 输出 / shape 校验 / build_model 集成 / adapter 集成 |
| `packages/model-bench/tests/test_cross_section_family.py` | 4 | `cross_section` adapter 的 mask 展平与 prediction frame 生成 |

运行：

```bash
uv run pytest packages/model-bench/tests/test_multi_task_baseline.py packages/model-bench/tests/test_cross_section_family.py -v
```

train_check 也支持 multi_task family：

```bash
python -m model_bench.training.train_check \
  --config packages/model-bench/configs/experiment/daily_alpha158_multi_task_1d.yaml \
  --set paths.shared_data_root=<your_writable_path> \
  --set outputs.feature_panel_path=<your_panel> ...
```

## 模型接入规范

接入 `multi_task` family 的模型需满足以下契约：

### 1. `forward(x: [B, T, F]) -> dict[str, Tensor]`

- key 为 **horizon 字符串**，与 dataset 的 label_cols 通过 `label_col_to_horizon()` 映射对应
- 常见 key：`"1d"`, `"5d"`, `"10d"`
- value 为 `[B, 1]`（或 `[B, task_dim]`）张量

### 2. 动态构建 head（推荐）

从 `label_cols` 动态推导 horizon key 并构建 head，无需硬编码：

```python
from model_bench.training.schemas import label_col_to_horizon


class MyMultiTaskModel(nn.Module):
    def __init__(self, input_dim, d_model, label_cols=None):
        super().__init__()
        self.backbone = nn.Linear(input_dim, d_model)
        if label_cols:
            self.task_order = [label_col_to_horizon(c, i) for i, c in enumerate(label_cols)]
        else:
            self.task_order = ["1d", "5d", "10d"]  # fallback
        self.heads = nn.ModuleDict({k: nn.Linear(d_model, 1) for k in self.task_order})

    def forward(self, x):
        shared = self.backbone(x[:, -1, :])
        return {k: head(shared) for k, head in self.heads.items()}
```

### 3. `build_model(config)` 入口

与所有 model-bench 模型一致，`config` 中已注入 `seq_len`、`input_dim`、`output_dim`、`feature_cols`、`label_cols`。`build_model` 应将 `label_cols` 透传给模型构造函数。

### 最小示例（不含动态 head 的简化版）

```python
class MyMultiTaskModel(nn.Module):
    def __init__(self, input_dim, d_model, label_cols=None):
        super().__init__()
        self.backbone = nn.Linear(input_dim, d_model)  # shared backbone
        self.heads = nn.ModuleDict(
            {
                "1d": nn.Linear(d_model, 1),  # one head per horizon
                "5d": nn.Linear(d_model, 1),
                "10d": nn.Linear(d_model, 1),
            }
        )
        self.task_order = ["1d", "5d", "10d"]

    def forward(self, x):
        shared = self.backbone(x[:, -1, :])  # [B, D]
        return {k: head(shared) for k, head in self.heads.items()}
```

## 配置示例

```yaml
train:
  enabled: true
  backend: pytorch
  model:
    name: multi_task_baseline
    module_path: model_bench.models.multi_task_baseline
    family: multi_task           # key point: use the multi_task family
    build_fn: build_model
    output_dim: 3
    params:
      d_model: 128
      n_heads: 8
      e_layers: 3
      d_ff: 256
      dropout: 0.1
      head_dropout: 0.0
  loss:
    name: ic
  metric:
    names: [ic, mse, mae, rmse]
  batch_mode: by_datetime
```

完整示例见 `packages/model-bench/configs/experiment/daily_alpha158_multi_task_1d.yaml`。

## 后续扩展方向

当前 `multi_task` 实现聚焦于多 horizon 联合预测。adapter 架构预留了以下扩展空间：

1. **异质任务**：模型 dict 可包含不同性质的任务（如同时预测收益和波动率），只要 key 与 label_cols 通过 horizon 映射对应即可；未在 label_cols 中的 key 会被忽略
2. **任务级 loss 加权**：如需不同任务使用不同 loss 权重，可在 `loss` 配置中扩展 `task_weights` 字段，并在 adapter 层面透传 task 级别的 `_task_outputs`
3. **辅助任务**：纯辅助任务（无对应 label）的预测不会被堆叠到 `pred` 中，但模型仍可产出它们用于内部正则化；如需在 loss 中消费，需扩展 loss 模块以接收 `outputs` 中的额外字段
