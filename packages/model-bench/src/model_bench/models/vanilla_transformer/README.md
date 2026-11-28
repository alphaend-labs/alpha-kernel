# Vanilla Transformer 模型说明

本目录提供了一个与 model-bench 完全兼容的 `window_seq` 模型：`vanilla_transformer`。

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

`wrapper.py` 中的 `VanillaTransformerModel` 结构如下：

1. `input_proj`: `Linear(F -> d_model)`
2. 可学习位置编码：`pos_embedding`（形状 `[1, T, d_model]`）
3. `pre_norm`: `LayerNorm(d_model)`，作用在 `input_proj(x) + pos_embedding`
4. `encoder`: `nn.TransformerEncoder`，堆叠 `e_layers` 个 `TransformerEncoderLayer`
5. 时序池化：取最后一个时间步表示 `h[:, -1, :]`
6. 预测头 `head`：`Linear(d_model -> d_model) -> Act -> Dropout -> Linear(d_model -> K)`

默认激活函数支持：`gelu / relu / silu`。

## 默认超参数

默认值定义在 `VANILLA_TRANSFORMER_DEFAULTS`：

- `d_model: 128`
- `n_heads: 8`
- `e_layers: 3`
- `d_ff: 256`
- `dropout: 0.1`
- `activation: gelu`
- `norm_first: false`
- `head_dropout: 0.0`

## 训练配置示例

```yaml
train:
  model:
    name: vanilla_transformer_small
    module_path: model_bench.models.vanilla_transformer
    family: window_seq
    build_fn: build_model
    output_dim: 3
    params:
      d_model: 128
      n_heads: 8
      e_layers: 3
      d_ff: 256
      dropout: 0.1
      activation: gelu
      norm_first: false
      head_dropout: 0.0
```

完整基础配置：

```text
packages/model-bench/configs/experiment/daily_alpha158_vanilla_transformer_1d.yaml
```

## Loss 分实验（已对齐 PatchTST 方案）

当前已提供与 PatchTST 同风格的 loss 分实验配置：

- `packages/model-bench/configs/experiment/daily_alpha158_loss_ic_vanilla_transformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_mse_vanilla_transformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_mae_vanilla_transformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_huber_vanilla_transformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_ic_mse_vanilla_transformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_ic_mse_ic1p0_mse0p1_vanilla_transformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_ic_mse_ic1p0_mse0p01_vanilla_transformer_1d.yaml`

这些配置都继承 `daily_alpha158_vanilla_transformer_1d.yaml`，并默认沿用 `portfolio_v1` 回测配置。

## 文件结构

```text
packages/model-bench/src/model_bench/models/vanilla_transformer/
├── __init__.py
├── wrapper.py
└── README.md
```
