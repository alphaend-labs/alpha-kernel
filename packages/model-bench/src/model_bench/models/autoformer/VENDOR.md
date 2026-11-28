# Autoformer Vendor Notes

`AutoCorrelation` in `wrapper.py` is copied from the official Autoformer
implementation and then adapted in place. This directory does not keep a
separate `vendor/` tree; the upstream code lives inside `wrapper.py`.

- Source repo: `thuml/Autoformer`
- Upstream URL: https://github.com/thuml/Autoformer
- Checked against: `51c7d416ae12` (2025-02-28, upstream HEAD at the time of the
  check). `layers/AutoCorrelation.py` last changed upstream in `1227b8757a5b`
  (2024-01-12) and `layers/Autoformer_EncDec.py` in `490bb749365e` (2021-10-27).
- Copyright: Copyright (c) 2021 THUML @ Tsinghua University
- License: MIT (reproduced below)

Upstream files used:

- `layers/AutoCorrelation.py`
  - `AutoCorrelation.time_delay_agg_training`
  - `AutoCorrelation.time_delay_agg_inference`
  - `AutoCorrelation.forward` (period discovery via `rfft` / `irfft`, then delay aggregation)
  - `AutoCorrelationLayer`
- `layers/Autoformer_EncDec.py`
  - `moving_avg` (both-ends repeat padding + `AvgPool1d`)
  - `series_decomp`
  - `EncoderLayer` (attention residual, decomposition, 1x1 conv FFN, second decomposition)
  - `Encoder` (layer stack plus final norm; the local `AutoformerEncoder` drops
    the optional `conv_layers` path and the returned attention list)

Local adaptations inside those blocks:

- type annotations and renamed module-level wrappers (`MovingAverage1d`, `SeriesDecomp`, `AutoformerEncoderLayer`, `AutoformerEncoder`)
- `top_k` is clamped to `[1, length]` so a short lookback cannot request more lags than the series
- FFT runs in float32 so AMP does not hit the cuFFT power-of-two constraint
- `time_delay_agg_full` and `output_attention` are not included
- encoder norm is `nn.LayerNorm`, not upstream `my_Layernorm`

Not taken from upstream:

- decoder, seasonal/trend initialization, and `DataEmbedding_wo_pos`
- `exp/`, `data_provider/`, `scripts/`, and the training entrypoint

model-bench-only pieces in `wrapper.py`:

- `AutoformerWindowModel`: Conv1d value embedding, sinusoidal positional encoding, encoder-only stack, temporal mean pooling, and an MLP head
- `build_model`, which maps the local `window_seq` config onto that module
- contract: input `[B, T, F]`, output `[B, K]`

Upstream Autoformer predicts `[B, pred_len, c_out]` with an encoder-decoder.
The head above is the project-specific replacement for that interface.

## MIT License

```
MIT License

Copyright (c) 2021 THUML @ Tsinghua University

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
