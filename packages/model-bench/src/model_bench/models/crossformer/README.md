# Crossformer 模型说明

本目录提供了一个与 model-bench 完全兼容的 `window_seq` 模型：`crossformer`。

## 接口约定

- 输入：`[B, T, F]`
- 输出：`[B, K]`
- family：`window_seq`

说明：
- `B`：batch size
- `T`：lookback 序列长度（如 40）
- `F`：输入特征数（如 Alpha158 的 158）
- `K`：预测目标维度（如 1d/5d/10d 共 3 个标签）

## 模型结构

`wrapper.py` 中的 `CrossformerModel` 采用“两阶段编码 + 融合头”结构：

1. `input_norm`: 对输入做 `LayerNorm(F)`
2. 时间分支（temporal branch）
   - `time_input_proj: Linear(F -> d_model)`
   - `time_pos_embedding`
   - `temporal_encoder: TransformerEncoder × e_layers`
   - 沿时间维做平均池化得到 `time_summary`
3. 特征分支（variate branch）
   - 输入转置为 `[B, F, T]`
   - `variate_input_proj: Linear(T -> d_model)`
   - `variate_pos_embedding`
   - `variate_encoder: TransformerEncoder × e_layers`
   - 沿特征 token 维做平均池化得到 `variate_summary`
4. 融合与预测
   - `concat([time_summary, variate_summary])`
   - `head: Linear(2D -> D) -> Act -> Dropout -> Linear(D -> K)`

简化流程：

```text
[B, T, F]
  -> input_norm
  -> temporal encoder + mean(T) -> [B, D]
  -> variate encoder + mean(F)  -> [B, D]
  -> concat -> [B, 2D]
  -> head -> [B, K]
```

## 默认超参数

默认值定义在 `CROSSFORMER_DEFAULTS`：

- `d_model: 128`
- `n_heads: 8`
- `e_layers: 2`
- `d_ff: 256`
- `dropout: 0.1`
- `activation: gelu`
- `norm_first: false`
- `head_dropout: 0.0`

## 训练配置示例

```yaml
train:
  model:
    name: crossformer_small
    module_path: model_bench.models.crossformer
    family: window_seq
    build_fn: build_model
    output_dim: 3
    params:
      d_model: 128
      n_heads: 8
      e_layers: 2
      d_ff: 256
      dropout: 0.1
      activation: gelu
      norm_first: false
      head_dropout: 0.0
```

完整基础配置：

```text
packages/model-bench/configs/experiment/daily_alpha158_crossformer_1d.yaml
```

## Loss 分实验（已对齐 PatchTST/Vanilla 策略）

当前已提供如下 loss 分实验配置：

- `packages/model-bench/configs/experiment/daily_alpha158_loss_ic_crossformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_mse_crossformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_mae_crossformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_huber_crossformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_ic_mse_crossformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_ic_mse_ic1p0_mse0p1_crossformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_ic_mse_ic1p0_mse0p01_crossformer_1d.yaml`

这些配置均继承 `daily_alpha158_crossformer_1d.yaml`，并默认沿用 `portfolio_v1` 回测配置。

## 文件结构

```text
packages/model-bench/src/model_bench/models/crossformer/
├── __init__.py
├── wrapper.py
└── README.md
```
