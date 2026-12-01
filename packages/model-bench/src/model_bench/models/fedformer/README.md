# FEDformer 模型说明

本目录提供了一个与 model-bench 完全兼容的 `window_seq` 模型：`fedformer`。

## 接口约定

- 输入：`[B, T, F]`
- 输出：`[B, K]`
- family：`window_seq`

说明：
- `B`：batch size
- `T`：lookback 序列长度（如 40）
- `F`：输入特征维度（如 Alpha158 的 158）
- `K`：预测目标维度（如 1d/5d/10d 共 3 个标签）

## 模型结构（本仓库适配版）

`wrapper.py` 中采用 Encoder-only 的 FEDformer 风格结构：

1. 输入映射：`Linear(F -> d_model)` + 可学习位置编码 + `LayerNorm`
2. 堆叠 `e_layers` 个 FEDformer 编码层，每层包含：
   - `SeriesDecomp`：分解为 `seasonal + trend`
   - `FourierMixer`：对前 `max_modes` 个低频分量（含直流分量）做频域混合，每个权重绑定到固定频率索引
   - FFN 残差与再次分解
3. 跨层累加趋势项，与季节项融合
4. 时间维平均池化
5. MLP head 输出 `[B, K]`

该实现保留了 FEDformer 的两点核心思想：
- 频域增强（Frequency Enhanced）
- 趋势/季节性分解（Decomposition）

并对齐到 model-bench 的统一训练契约。

## 默认超参数

默认值定义在 `FEDFORMER_DEFAULTS`：

- `d_model: 128`
- `e_layers: 3`
- `d_ff: 256`
- `dropout: 0.05`
- `activation: gelu`
- `moving_avg: 25`
- `max_modes: 16`
- `head_dropout: 0.0`

## 训练配置示例

```yaml
train:
  model:
    name: fedformer_small
    module_path: model_bench.models.fedformer
    family: window_seq
    build_fn: build_model
    output_dim: 3
    params:
      d_model: 128
      e_layers: 3
      d_ff: 256
      dropout: 0.05
      activation: gelu
      moving_avg: 25
      max_modes: 16
      head_dropout: 0.0
```

## 实验配置（同样训练策略 + 新回测框架）

基础配置：

```text
packages/model-bench/configs/experiment/daily_alpha158_fedformer_1d.yaml
```

loss 分实验：

- `packages/model-bench/configs/experiment/daily_alpha158_loss_ic_fedformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_mse_fedformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_mae_fedformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_huber_fedformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_ic_mse_fedformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_ic_mse_ic1p0_mse0p1_fedformer_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_loss_ic_mse_ic1p0_mse0p01_fedformer_1d.yaml`

以上配置继承统一基础配置，并默认接入 `portfolio_v1` 回测框架。

## 文件结构

```text
packages/model-bench/src/model_bench/models/fedformer/
├── __init__.py
├── wrapper.py
└── README.md
```
