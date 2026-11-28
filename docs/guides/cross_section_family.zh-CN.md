[English](cross_section_family.md) | 简体中文

# cross_section 模型家族

## 概述

`cross_section` 用于显式建模多股票关系。与 `window_seq` 的“一条样本是一只股票”
不同，`cross_section` 的一条样本是一个交易日上的固定股票 universe：

```text
X: [B, S, T, F]
y: [B, S, K]
valid_mask: [B, S]
```

其中 `B` 是 batch 内交易日数，`S` 是固定股票 slot 数，`T` 是 lookback，
`F` 是特征维，`K` 是标签维。

当前状态：已支持，可通过 `dataset.layout: cross_section` 和
`train.model.family: cross_section` 使用。

## 数据产物

`dataset.layout=cross_section` 时，data stage 输出的 `.npz` 包含：

- `X [D, S, T, F]`
- `y [D, S, K]`
- `valid_mask [D, S]`
- `instrument [S]`
- `datetime [D]`
- `split [D]`
- `feature_cols [F]`
- `label_cols [K]`
- `dataset_layout = cross_section`

`valid_mask=false` 表示该股票 slot 在该预测日缺少完整对齐 lookback 或有效标签。
这些 slot 会被填充为 `dataset.cross_section.pad_value`，并在训练时排除。

## Adapter 数据流

`CrossSectionAdapter` 让 trainer、loss、metrics 和 evaluation 继续使用标准扁平契约：

```text
DataLoader batch:
  X [B,S,T,F], y [B,S,K], valid_mask [B,S]

model.forward:
  pred_panel [B,S,K]

adapter:
  keep only the slots with valid_mask=true
  pred [M,K], y [M,K], datetime [M], instrument [M]

loss / metrics / prediction parquet:
  same as window_seq
```

因此 eval stage 仍然消费标准长表 prediction artifact：

- `datetime`
- `instrument`
- `split`
- `horizon`
- `pred`
- `target`
- `model_name`
- `run_id`

## 配置示例

```yaml
dataset:
  layout: cross_section
  lookback: 40
  drop_nan_window: true
  cross_section:
    max_stocks: null
    pad_value: 0.0

train:
  enabled: true
  backend: pytorch
  model:
    name: cross_section_transformer
    module_path: model_bench.models.cross_section_transformer
    family: cross_section
    build_fn: build_model
    output_dim: 3
    params:
      d_model: 128
      n_heads: 8
      temporal_layers: 2
      stock_layers: 2
      d_ff: 256
      dropout: 0.1
  loss:
    name: ic
  metric:
    names: [ic, mse, mae, rmse]
  batch_mode: sample
```

完整示例见 `packages/model-bench/configs/experiment/daily_alpha158_cross_section_1d.yaml`。

## 参考模型

第一版内置 `model_bench.models.cross_section_transformer`。它没有直接复制其他研究的上游实现，
而是按 model-bench 的 4D/mask 契约实现了一个轻量参考模型：

1. 每只股票独立做时间轴 Transformer 编码；
2. 在每个时间步沿股票轴做 self-attention；
3. 用最后时间步的股票表示输出 `[B,S,K]`。

该设计参考了显式建模股票间关系的 Transformer 思路，作为参考的baseline，后续可考虑复现该类别的其他模型，例如：
MASTER 的 momentary inter-stock attention 和 HRformer 的 inter-stock correlation attention。

## 注意事项

- `cross_section` 必须使用 `dataset.layout=cross_section` 的数据产物。
- `valid_mask` 是 loss、metrics、prediction frame 的有效样本来源。
- `S` 当前是固定 universe，缺失股票用 padding + mask 处理。
- 如果 `loss.name=ic`，`cross_section` 可使用 `batch_mode=sample`，因为每个样本已经是日期截面。
- 模型如果支持 `forward(x, valid_mask=...)`，adapter 会传入 mask；否则只传 `x`。
