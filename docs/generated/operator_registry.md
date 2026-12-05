English | [简体中文](operator_registry.zh-CN.md)

# Operator Registry

Generated from `factor_kernel.factors.expr.operators.DEFAULT_OPERATOR_REGISTRY` and `factor_kernel.factors.expr.capabilities.NUMERIC_BACKEND_CAPABILITIES` (the single sources of truth). Regenerate with `python scripts/build_operator_registry_doc.py`.

`Backend` says where the operator's *definition* comes from: a Qlib expression, a pandas post-step, a hand-written kernel, or a rewrite into other operators. `Numeric backend` answers the orthogonal question of which `FactorRunSpec.execution_backend` values have an approved local implementation once the planner has decided to materialize the node locally -- it does not say whether the planner keeps the node local rather than delegating it to Qlib. `numpy+pandas` usually means both backends share one matrix kernel, so the `execution_backend` switch changes nothing for that node; `pandas` means `execution_backend="numpy"` falls back for the portion containing it. `lowered` operators are rewritten before planning, so their expansion carries the backends instead, and a blank cell means no local implementation is declared at all -- today those are exactly the operators that are not runnable yet.

| Name | Scope | Arity | Backend | Numeric backend | Qlib | Support | Constraints | Missing semantics | Description |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ABS` | elementwise | unary | qlib | numpy+pandas | Abs | native |  |  | Absolute value. |
| `ADV` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | Rolling average daily value. |
| `BB_LOWER` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | Lower Bollinger band at one rolling standard deviation. |
| `BB_MIDDLE` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | Rolling mean used as the middle Bollinger band. |
| `BB_UPPER` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | Upper Bollinger band at one rolling standard deviation. |
| `COUNT` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | Rolling count of observations satisfying a condition. |
| `CS_QUANTILE` | cross_sectional | binary | pandas | numpy+pandas |  | pandas_post |  |  | Cross-sectional quantile by date using linear interpolation. |
| `CS_SCALE` | cross_sectional | variable | pandas | numpy+pandas |  | pandas_post |  |  | Scale each date so finite absolute values sum to the target (default 1). |
| `CS_STD` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | Cross-sectional sample standard deviation. |
| `CS_STD_POPULATION` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | Cross-sectional population standard deviation. |
| `CS_STD_SAMPLE` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | Cross-sectional sample standard deviation. |
| `CUM_SUM` | time_series | unary | custom |  |  | planned |  |  | Cumulative sum over time. |
| `DECAYLINEAR` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | Source spelling alias for DECAY_LINEAR with the same linear-decay weighting. |
| `DECAY_LINEAR` | time_series | binary | custom | numpy+pandas |  | native |  | rolling: factual_rows / drop_missing / emit_reduction | Linear-decay rolling value with oldest-to-newest weights 1..n normalized by the full-window triangular sum. |
| `DELAY` | time_series | binary | qlib | numpy+pandas | Ref | native |  |  | Lagged reference value. |
| `DELTA` | time_series | binary | qlib | numpy+pandas | Delta | native |  |  | Difference against a lagged value. |
| `EMA` | time_series | binary | qlib | pandas | EMA | native |  | recursive: decay / emit_state / cumulative_valid | Exponential moving average. |
| `EXP` | elementwise | unary | rewrite | numpy+pandas |  | native |  |  | Exponential transform. |
| `FILTER` | logical | binary | rewrite | lowered |  | native |  | lowered DAG | Multiply by a condition mask, setting finite values to zero where false. |
| `FLOOR` | elementwise | unary | pandas | numpy+pandas |  | pandas_post |  |  | Round down to the nearest integer. |
| `HIGHDAY` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | One-based periods since the oldest rolling maximum. |
| `HIGH_DAY` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | One-based periods since the oldest rolling maximum. |
| `IF` | logical | ternary | rewrite | lowered |  | native |  | lowered DAG | Select between two series according to a condition. |
| `INDUSTRY_NEUTRALIZE` | cross_sectional | binary | custom | numpy+pandas |  | native |  |  | Subtract each date's industry-group mean: x minus the mean of finite x sharing the same category label on that date. A missing label or a non-finite x gives a missing value; a group of one gives 0. |
| `INV` | elementwise | unary | rewrite | lowered |  | native |  | lowered DAG | Reciprocal of a value. |
| `KURT` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | Cross-sectional unbiased Fisher excess kurtosis. |
| `KURT_BIASED` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | Cross-sectional biased Fisher excess kurtosis used by AlphaLoop function_lib. |
| `LOG` | elementwise | unary | qlib | numpy+pandas | Log | native |  |  | Natural logarithm. |
| `LOG1P` | elementwise | unary | rewrite | numpy+pandas |  | native |  |  | Natural logarithm of one plus the input. |
| `LOWDAY` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | One-based periods since the oldest rolling minimum. |
| `LOW_DAY` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | One-based periods since the oldest rolling minimum. |
| `MACD` | time_series | ternary | rewrite | lowered |  | native |  | lowered DAG | Difference between short- and long-window exponential means. |
| `MAX` | elementwise | binary | rewrite | numpy+pandas |  | native |  |  | Elementwise maximum of two values. |
| `MEAN` | time_series | binary | qlib | pandas | Mean | native |  | inherits `TS_MEAN` | Rolling mean alias for TS_MEAN. |
| `MEDIAN` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | Cross-sectional median by date. |
| `MIN` | elementwise | binary | rewrite | numpy+pandas |  | native |  |  | Elementwise minimum of two values. |
| `PERCENTILE` | time_series | ternary | rewrite | lowered |  | native |  | lowered DAG | Rolling quantile with source-order arguments; equivalent to TS_QUANTILE(x, p, q). |
| `POW` | elementwise | binary | qlib | numpy+pandas | Power | native |  |  | Raise a series to a power. |
| `PREVIOUS_OUTPUT` | time_series | unary | custom |  |  | planned |  |  | Reference a previous generated output. |
| `PROD` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | Source spelling alias for TS_PRODUCT. |
| `RANK` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | Cross-sectional rank; distinct from TS_RANK. |
| `REGBETA` | time_series | ternary | rewrite | lowered |  | native |  | lowered DAG | Source alias for rolling regression beta with an intercept. |
| `REGRESI` | time_series | ternary | custom | numpy+pandas |  | native | `window >= 2` | rolling: factual_rows / drop_missing / require_current | Current-point residual from rolling pair regression. |
| `REGRESSION_BETA` | time_series | ternary | custom | numpy+pandas |  | native | `window >= 2` | rolling: factual_rows / drop_missing / emit_reduction | Rolling pair-regression beta with an intercept. |
| `REGRESSION_BETA_SEQUENCE` | time_series | ternary | custom | numpy+pandas |  | native | `window >= 2` | rolling: factual_rows / drop_missing / emit_reduction | Rolling regression beta against fixed within-window observation ordinals. |
| `REGRESSION_RESIDUAL` | time_series | variable | custom |  |  | planned |  | unresolved (not runnable) | Rolling multivariate regression residual. |
| `REGRESSION_RESIDUAL_SEQUENCE` | time_series | ternary | custom | numpy+pandas |  | native | `window >= 2` | rolling: factual_rows / drop_missing / require_current | Current-point rolling regression residual against observation ordinals. |
| `RETURNS` | time_series | unary | rewrite | lowered |  | native |  | lowered DAG | One-period return. |
| `RMA` | time_series | binary | custom | numpy+pandas |  | native | `window >= 2` | recursive: hold / mask / rolling_valid | Wilder moving average seeded by the first full-window arithmetic mean in run history, then alpha = 1/n. |
| `RSI` | time_series | binary | rewrite | lowered |  | native | `window >= 2` | lowered DAG | Classic Wilder RSI with initial window means and alpha = 1/n. |
| `RSI_EMA_SPAN` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | AlphaLoop-compatible RSI from adjusted span-based EMA gain/loss means (alpha = 2/(n+1)), retaining the recursive value across source gaps. |
| `SCALE` | cross_sectional | variable | pandas | numpy+pandas |  | pandas_post |  |  | Source spelling for cross-sectional absolute-sum scaling (default target 1). |
| `SEQUENCE` | time_series | unary | custom |  |  | planned |  |  | Broadcast a time-ordinal sequence. |
| `SIGN` | elementwise | unary | qlib | numpy+pandas | Sign | native |  |  | Sign of a value. |
| `SIGNED_POWER` | elementwise | binary | rewrite | lowered |  | native |  | lowered DAG | Signed power transform. |
| `SKEW` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | Cross-sectional sample skewness with bias correction. |
| `SKEW_BIASED` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | Cross-sectional biased moment skewness; date availability follows run policy. |
| `SMA` | time_series | ternary | custom | numpy+pandas |  | native | `window >= 2` | recursive: hold / mask / rolling_valid | Smoothed moving average recursion with alpha = m/n seeded by the first observed value (unadjusted, adjust=False). |
| `SMA_EWM_ADJUSTED` | time_series | ternary | pandas | numpy+pandas |  | pandas_post | `window >= 2` | recursive: decay / emit_state / cumulative_valid | AlphaLoop-compatible exponentially weighted mean with alpha = m/n using adjusted weights (adjust=True), cumulative min-periods, and pandas gap emission. |
| `SQRT` | elementwise | unary | rewrite | numpy+pandas |  | native |  |  | Square root. |
| `STD` | time_series | binary | qlib | pandas | Std | native |  | inherits `TS_STD` | Rolling standard deviation alias for TS_STD. |
| `SUM` | time_series | binary | qlib | pandas | Sum | native |  | inherits `TS_SUM` | Rolling sum alias for TS_SUM. |
| `SUMAC` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | Rolling sum alias for TS_SUM. |
| `SUMIF` | logical | ternary | rewrite | lowered |  | native |  | lowered DAG | Rolling sum where a condition is true. |
| `TALIB` | time_series | variable | talib |  |  | planned |  |  | Invoke a named TA-Lib function. |
| `TS_ARGMAX` | time_series | binary | pandas | numpy+pandas |  | pandas_post |  | rolling: factual_rows / drop_missing / emit_reduction | Zero-based periods since the oldest rolling maximum. |
| `TS_ARGMAX_FROM_START` | time_series | binary | pandas | numpy+pandas |  | pandas_post |  | rolling: factual_rows / drop_missing / emit_reduction | One-based position of the oldest rolling maximum, counted from the window start. |
| `TS_ARGMIN` | time_series | binary | pandas | numpy+pandas |  | pandas_post |  | rolling: factual_rows / drop_missing / emit_reduction | Zero-based periods since the oldest rolling minimum. |
| `TS_ARGMIN_FROM_START` | time_series | binary | pandas | numpy+pandas |  | pandas_post |  | rolling: factual_rows / drop_missing / emit_reduction | One-based position of the oldest rolling minimum, counted from the window start. |
| `TS_CORR` | time_series | ternary | qlib | pandas | Corr | native |  | rolling: factual_rows / drop_missing / emit_reduction | Rolling correlation. |
| `TS_CORR_SEQUENCE` | time_series | binary | pandas | numpy+pandas |  | pandas_post | `window >= 2` | rolling: factual_rows / drop_missing / emit_reduction | Rolling correlation against per-instrument observation ordinals. |
| `TS_COVARIANCE` | time_series | ternary | qlib | pandas | Cov | native |  | rolling: factual_rows / drop_missing / emit_reduction | Rolling covariance. |
| `TS_COVARIANCE_SEQUENCE` | time_series | binary | pandas | numpy+pandas |  | pandas_post | `window >= 2` | rolling: factual_rows / drop_missing / emit_reduction | Rolling covariance against per-instrument observation ordinals. |
| `TS_KURT` | time_series | binary | qlib | numpy+pandas | Kurt | native | `window >= 4` | rolling: factual_rows / drop_missing / emit_reduction | Rolling unbiased Fisher excess kurtosis. |
| `TS_KURT_BIASED` | time_series | binary | pandas | numpy+pandas |  | pandas_post | `window >= 4` | rolling: factual_rows / drop_missing / emit_reduction | Rolling biased Fisher excess kurtosis; window availability follows run policy. |
| `TS_MAD` | time_series | binary | qlib | pandas | Mad | native |  | rolling: factual_rows / drop_missing / emit_reduction | Rolling mean absolute deviation. |
| `TS_MAD_MEDIAN` | time_series | binary | pandas | pandas |  | pandas_post |  | rolling: factual_rows / drop_missing / emit_reduction | Rolling median absolute deviation; missing windows follow run policy. |
| `TS_MAX` | time_series | binary | qlib | numpy+pandas | Max | native |  | rolling: factual_rows / drop_missing / emit_reduction | Rolling maximum. |
| `TS_MEAN` | time_series | binary | qlib | numpy+pandas | Mean | native |  | rolling: factual_rows / drop_missing / emit_reduction | Rolling simple mean. |
| `TS_MEDIAN` | time_series | binary | rewrite | pandas |  | native |  | rolling: factual_rows / drop_missing / emit_reduction | Rolling median. |
| `TS_MIN` | time_series | binary | qlib | numpy+pandas | Min | native |  | rolling: factual_rows / drop_missing / emit_reduction | Rolling minimum. |
| `TS_PCTCHANGE` | time_series | binary | rewrite | pandas |  | native |  |  | Percentage change over a lag. |
| `TS_PCTCHANGE_ZERO_FILL` | time_series | binary | pandas | pandas |  | pandas_post |  |  | AlphaLoop-compatible percentage change with zero-filled missing outputs. |
| `TS_PRODUCT` | time_series | binary | custom | numpy+pandas |  | native |  | rolling: factual_rows / drop_missing / emit_reduction | Rolling product. |
| `TS_QUANTILE` | time_series | ternary | qlib | pandas | Quantile | native |  | rolling: factual_rows / drop_missing / emit_reduction | Rolling quantile. |
| `TS_QUANTILE_FULL_DOMAIN` | time_series | binary | custom |  |  | planned |  |  | Non-causal full-input-domain quantile compatibility variant; execution is intentionally blocked. |
| `TS_RANK` | time_series | binary | qlib | pandas | Rank | native |  | rolling: factual_rows / drop_missing / require_current | Rolling time-series rank. |
| `TS_RESI` | time_series | binary | qlib | numpy+pandas | Resi | native | `window >= 2` | rolling: factual_rows / drop_missing / require_current | Rolling regression residual. |
| `TS_RSQUARE` | time_series | binary | qlib | numpy+pandas | Rsquare | native | `window >= 2` | rolling: factual_rows / drop_missing / emit_reduction | Rolling regression R-squared. |
| `TS_SKEW` | time_series | binary | qlib | numpy+pandas | Skew | native | `window >= 3` | rolling: factual_rows / drop_missing / emit_reduction | Rolling sample skewness with bias correction. |
| `TS_SKEW_BIASED` | time_series | binary | pandas | numpy+pandas |  | pandas_post | `window >= 3` | rolling: factual_rows / drop_missing / emit_reduction | Rolling biased Fisher-Pearson skewness; window availability follows run policy. |
| `TS_SLOPE` | time_series | binary | qlib | numpy+pandas | Slope | native | `window >= 2` | rolling: factual_rows / drop_missing / emit_reduction | Rolling regression slope. |
| `TS_STD` | time_series | binary | qlib | numpy+pandas | Std | native |  | rolling: factual_rows / drop_missing / emit_reduction | Rolling standard deviation. |
| `TS_SUM` | time_series | binary | qlib | numpy+pandas | Sum | native |  | rolling: factual_rows / drop_missing / emit_reduction | Rolling sum. |
| `TS_VAR` | time_series | binary | qlib | numpy+pandas | Var | native |  | rolling: factual_rows / drop_missing / emit_reduction | Rolling variance. |
| `TS_ZSCORE` | time_series | binary | rewrite | numpy+pandas |  | native |  | rolling: factual_rows / drop_missing / require_current | Rolling z-score. |
| `VAR` | time_series | binary | qlib | pandas | Var | native |  | inherits `TS_VAR` | Rolling variance alias for TS_VAR. |
| `WMA` | time_series | binary | qlib | pandas | WMA | native |  | rolling: factual_rows / drop_missing / emit_reduction | Weighted moving average. |
| `WMA_EXP_DECAY` | time_series | ternary | pandas | pandas |  | pandas_post |  | rolling: factual_rows / drop_missing / emit_reduction | Rolling exponentially decayed weighted mean with explicit decay. |
| `WMA_EXP_DECAY_0P9` | time_series | binary | pandas | pandas |  | pandas_post |  | inherits `WMA_EXP_DECAY` | AlphaLoop-weight-compatible exponentially decayed mean (decay=0.9); missing windows follow run policy. |
| `ZSCORE` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | Cross-sectional z-score. |
| `ZSCORE_POPULATION` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | Cross-sectional z-score with population standard deviation. |
| `ZSCORE_SAMPLE` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | Cross-sectional z-score with sample standard deviation. |
