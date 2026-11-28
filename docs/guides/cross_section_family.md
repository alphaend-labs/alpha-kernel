English | [简体中文](cross_section_family.zh-CN.md)

# The cross_section model family

## Overview

`cross_section` models relationships between stocks explicitly. Unlike `window_seq`, where one sample is one stock,
one `cross_section` sample is a fixed stock universe on one trading day:

```text
X: [B, S, T, F]
y: [B, S, K]
valid_mask: [B, S]
```

Here `B` is the number of trading days in a batch, `S` the number of fixed stock slots, `T` the lookback,
`F` the feature dimension and `K` the label dimension.

Current status: supported, through `dataset.layout: cross_section` and
`train.model.family: cross_section`.

## Data artifact

With `dataset.layout=cross_section`, the `.npz` written by the data stage contains:

- `X [D, S, T, F]`
- `y [D, S, K]`
- `valid_mask [D, S]`
- `instrument [S]`
- `datetime [D]`
- `split [D]`
- `feature_cols [F]`
- `label_cols [K]`
- `dataset_layout = cross_section`

`valid_mask=false` means the stock slot lacks a fully aligned lookback or a valid label on that prediction date.
Those slots are filled with `dataset.cross_section.pad_value` and excluded during training.

## Adapter data flow

`CrossSectionAdapter` lets the trainer, loss, metrics and evaluation keep using the standard flat contract:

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

So the eval stage still consumes the standard long-format prediction artifact:

- `datetime`
- `instrument`
- `split`
- `horizon`
- `pred`
- `target`
- `model_name`
- `run_id`

## Config example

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

The full example is `packages/model-bench/configs/experiment/daily_alpha158_cross_section_1d.yaml`.

## Reference model

The first version ships `model_bench.models.cross_section_transformer`. It does not copy any other research's upstream implementation;
it is a lightweight reference model built to model-bench's 4D/mask contract:

1. each stock is encoded independently with a Transformer along the time axis;
2. at every time step, self-attention runs along the stock axis;
3. the stock representations at the last time step produce `[B,S,K]`.

The design follows the idea of Transformers that model inter-stock relationships explicitly. It serves as a reference baseline; other models of this kind could be reproduced later, for example
MASTER's momentary inter-stock attention and HRformer's inter-stock correlation attention.

## Notes

- `cross_section` must use a data artifact built with `dataset.layout=cross_section`.
- `valid_mask` is the source of valid samples for the loss, the metrics and the prediction frame.
- `S` is currently a fixed universe; missing stocks are handled with padding + mask.
- With `loss.name=ic`, `cross_section` may use `batch_mode=sample`, because each sample is already a date cross-section.
- If the model supports `forward(x, valid_mask=...)`, the adapter passes the mask; otherwise it passes only `x`.
