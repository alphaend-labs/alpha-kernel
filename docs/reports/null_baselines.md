English | [简体中文](null_baselines.zh-CN.md)

# Null-model baselines

## Why

Low-frequency or buffered strategies (`TopK 5D`, `TopK Drop5 2D`, `Stable Drop5 Buf3 ...`) commonly reach
Sharpe ≥ 0.9 in the current experiments, even when the underlying model's RankIC is weak. Part of that
is a real improvement in risk-adjusted return (low turnover → small cost drag), but **part of it is an artifact
of the strategy itself**: any signal (even pure noise), once a low-frequency / buffered strategy filters out its
day-to-day flipping and spreads out the trading cost, gets a higher Sharpe.

To separate the two, we **run a set of "null" predictions that carry no model information through the same backtest stack**.
Only what the real model adds over the null is real alpha; whatever gap does not open up is the
dividend of frequency reduction.

## What is provided

`packages/model-bench/src/model_bench/evaluation/null_baselines.py` reads the
prediction parquet the training stage already produced (it must satisfy `evaluation/schemas.REQUIRED_PREDICTION_COLS`),
keeps every column except `pred`, and replaces only `pred` with one of the following four synthetic signals:

| kind                 | Signal                                    | Expected RankIC | Purpose                                         |
| -------------------- | ----------------------------------------- | ----------- | ----------------------------------------------- |
| `random`             | each row drawn independently from uniform [-1, 1], reset by seed | ~0          | pure noise, the lower bound for any strategy |
| `constant`           | all set to 0                              | 0 (flat)    | equal-weight whole market; rank ties broken arbitrarily by the implementation |
| `persistent`         | yesterday's realized 1d return as today's prediction, broadcast to every horizon | close to 0 at 1d | one-day momentum baseline (the template must contain horizon='1d' rows) |
| `reverse_persistent` | the negation of the above                 | close to 0 at 1d | one-day reversal baseline (same requirement) |

The `target` column is kept as is, so RankIC, the error metrics and the backtest engine see **exactly the same** labels
as in the real model's run.

> **About the multi-horizon semantics of `persistent`**: an early implementation applied `.shift(1)` to `target`
> per horizon, but the 5d/10d `target` is itself a 5/10-day forward return, and the targets of two adjacent days
> overlap by 4/5 or 9/10 days, which pushes RankIC mechanically close to 1 (RankIC of 0.75–0.87 was
> once observed on 5d/10d); that is a label-window overlap artifact, not a signal. The current implementation takes "yesterday's realized 1-day return" from the
> `horizon='1d'` target and broadcasts it to 1d/5d/10d, so every horizon shares the same semantics.

## How to use it

### 1. Generate null prediction parquet files

Point it at any prediction file the training stage wrote:

```bash
# pure random noise on the test split
python -m model_bench.evaluation.null_baselines \
    --input  artifacts/<exp>/<run_dir>/predictions/test_predictions.parquet \
    --output artifacts/null/random_seed0/test_predictions.parquet \
    --kind random --seed 0

# use yesterday's realized return as today's prediction
python -m model_bench.evaluation.null_baselines \
    --input  artifacts/<exp>/<run_dir>/predictions/test_predictions.parquet \
    --output artifacts/null/persistent/test_predictions.parquet \
    --kind persistent
```

To also see validation metrics, run it once more on `val_predictions.parquet`.
For a distribution rather than a point estimate from `random`, run it with a few different `--seed` values.

### 2. Run eval on the null artifacts

The eval stage can point at any prediction paths through `eval.prediction_paths` (see
`evaluation/io.resolve_prediction_paths`). The cleanest way is to copy an existing experiment
YAML, turn training off, and override only the prediction inputs:

```yaml
extends: [../local/local_mac.yaml]   # or any experiment/profile config you want to compare against

experiment:
  name: null_baseline_random_seed0

train:
  enabled: false

eval:
  enabled: true
  prediction_paths:
    valid: artifacts/null/random_seed0/val_predictions.parquet
    test:  artifacts/null/random_seed0/test_predictions.parquet
  # backtest / construction / costs are inherited from the extended config,
  # so the null runs through exactly the same strategy stack as the real model. Do not change them.
```

Then:

```bash
model-bench --config packages/model-bench/configs/experiment/null_baseline_random_seed0.yaml --stage eval
```

### 3. Compare

Metrics and plots land in the same place as for a normal run
(`artifacts/<exp>/<run_dir>/metrics/...`); build the cross-strategy comparison table the same way as for real models. Focus on:

- **TopK Daily Sharpe / Excess Return** — how much does pure noise lose? That is the
  headline number for cost drag.
- **Stable Drop5 Buf3 2D Sharpe** — how much Sharpe does the buffered strategy "create out of nothing" on pure noise?
  As long as a real model's Sharpe under this strategy is close to that value, it **does not count as alpha**.
- **Turnover** — the turnover of `persistent` / `reverse_persistent` is close to that of a real signal;
  `random`'s turnover is close to the upper bound (the whole TopK replaced every day) and can bound the worst-case cost.

A practical criterion: a model has real alpha under a strategy only if its Sharpe under that strategy exceeds the Sharpe of the **same-strategy random baseline**
by **more than the random baseline's own seed-to-seed standard deviation**.

## What the null controls and what it does not

- **Controls**: the strategy side's frequency reduction, buffering, cost spreading, and the market beta exposure of equal-weight TopK.
- **Does not control**: survivorship bias in the universe, label construction (forward return, trade
  delay), feature look-ahead. These are properties of the data panel itself and need a separate audit;
  `persistent` can also probe labels / look-ahead along the way: if its RankIC is absurdly high, the
  panel leaks.
