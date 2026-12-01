# Cross Section Transformer

Native model-bench reference model for the `cross_section` family.

## Contract

- Input: `X [B, S, T, F]`
- Optional mask: `valid_mask [B, S]`
- Output: `pred [B, S, K]`

`B` is the number of end dates in the mini-batch, `S` is the fixed stock
universe size, `T` is `dataset.lookback`, `F` is the feature dimension, and `K`
is the number of label columns.

## Architecture

The model is inspired by inter-stock attention ideas used by stock Transformers
such as MASTER and HRformer, but is implemented locally to match the
model-bench adapter contract:

1. Project each stock's feature sequence to `d_model`.
2. Encode each stock's own lookback window with a temporal Transformer.
3. Apply self-attention across stocks using the final state of each lookback window.
4. Predict per-stock multi-horizon returns from that cross-sectional representation.

Padded stock slots should be passed through `valid_mask`; the model masks them
as attention keys, and the `CrossSectionAdapter` excludes them from losses,
metrics, and prediction parquet output.

## Config

```yaml
train:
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
      activation: gelu
      norm_first: false
      head_dropout: 0.0
```
