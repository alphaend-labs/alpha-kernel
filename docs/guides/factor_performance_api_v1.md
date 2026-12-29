English | [简体中文](factor_performance_api_v1.zh-CN.md)

# Factor performance API v1

`factor_performance/v1` is the stable orchestration contract for external systems that use
factor-kernel as the signal evaluation and layered-backtest backend. Callers should depend on
this API instead of forwarding the keyword arguments of `run_factor_layered_backtest`.

## Public interface

```python
from factor_kernel.factors import (
    FactorEvaluationSpec,
    evaluate_factor_performance,
    summarize_factor_performance,
)

spec = FactorEvaluationSpec(
    horizon="1d",
    factor_sign=1.0,
    layers=10,
    top_k=1,
    trade_delay=1,
    preprocess={"standardize": True, "method": "cross_section_rank"},
)

result = evaluate_factor_performance(factor_df, execution_panel_df, spec)
summary = summarize_factor_performance(result)
```

`run_factor_layered_backtest` remains available as the lower-level implementation, but its
individual keyword parameters are not the external compatibility boundary.

## Input frames

`factor_df` is a unique long-form panel keyed by `datetime, instrument`. It must contain
`factor_value` (or the compatibility alias `value`); `factor_id` and `factor_name` are optional.

`execution_panel_df` is also unique on `datetime, instrument`. It must contain the target and
split columns selected by the spec. If the split column is absent, the existing signal adapter
uses `test`. When `tradability_filter.enabled=true`, the same frame also supplies execution-date
tradability flags.

## FactorEvaluationSpec

The serialized declaration contains every option that can change the computed metrics or the
identity of the returned artifact:

| Field | Default | Contract |
|---|---:|---|
| `api_version` | `factor_performance/v1` | Exact public contract version |
| `horizon` | `1d` | Positive integer daily horizon (`<days>d`) used for prediction and annualization |
| `factor_sign` | `1.0` | Finite, non-zero multiplier applied before ranking |
| `layers` | `10` | Number of cross-sectional layers, at least 2 |
| `top_k` | `1` | Number of top/bottom layers, in `[1, layers]` |
| `trade_delay` | `1` | Non-negative execution-session delay for tradability filtering |
| `preprocess` | `{}` | JSON-compatible factor preprocessing declaration |
| `target_col` | derived | Execution-panel target column; omitted values resolve to `label_{horizon}` |
| `split_col` | `split` | Execution-panel split column |
| `model_name` | `null` | Optional stable model/factor display name |
| `run_id` | `factor_run` | Run identity written to prediction artifacts |
| `long_only` | `true` | Layered portfolio reporting mode |
| `factor_metric_names` | fixed v1 tuple | Selected RankIC metric names |
| `layered_metric_names` | fixed v1 tuple | Selected layered metric names |
| `tradability_filter` | `{}` | JSON-compatible execution-date filter declaration |

Configuration mappings are copied and recursively frozen during construction. `to_dict()` returns
a fresh JSON-compatible declaration with defaults included. `fingerprint` is a
`sha256:<hex>` digest of the canonical serialized declaration. A complete downstream cache key
must additionally include digests of both `factor_df` and `execution_panel_df`; the spec
fingerprint alone identifies configuration, not input data.

The default metric tuples are exported as `DEFAULT_FACTOR_PERFORMANCE_METRIC_NAMES` and
`DEFAULT_LAYERED_PERFORMANCE_METRIC_NAMES`. They are explicitly frozen by v1 rather than
delegated to the backend's current `all metrics` set. Adding a backend metric therefore does not change an existing default
request or its fingerprint; callers opt into it by naming it. Changing a v1 default or the meaning
or removal of a v1 field requires a new API version.

## Result contract

`evaluate_factor_performance` returns `FactorLayeredBacktestResult`. The existing detailed
artifacts remain available:

- `prediction_df`
- `rankic_df`
- `layer_returns`
- `portfolio_curve`
- `factor_metrics`
- `layered_metrics`
- `signal_stats`

The public wrapper additionally records `evaluation_spec` and `evaluation_spec_fingerprint` on
the result. `result.to_dict()` includes this provenance and the scalar metric dictionaries; the
DataFrames remain explicit artifact fields rather than being embedded into JSON.

## Stable summary names

`summarize_factor_performance(result)` returns only scalar performance metrics as
`dict[str, float]`. It preserves the metric naming already used by factor performance reports:

- prefix every RankIC and layered-backtest metric with `layered_`;
- normalize `/`, `.`, and spaces to `_`;
- exclude operational `signal_stats`.

Examples include `layered_rankic_mean`, `layered_rankic_mean_1d`,
`layered_top_information_ratio`, and `layered_spread_annualized_return`.

This naming rule is the v1 summary contract. Detailed DataFrame schemas remain separately
versioned by their existing validators.

## Qlib-native holdings interface

`factor_portfolio/v1` adapts a materialized single-factor panel to the existing public Qlib
daily-backtest contract. Execution is delegated to `qlib.backtest.backtest` and
`TopkDropoutStrategy`; it does not use the local Python `portfolio_v1` engine.

```python
import os

from factor_kernel.backtest_api import (
    DailyBacktestRequest,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
)
from factor_kernel.factors import (
    FactorPortfolioEvaluationSpec,
    evaluate_factor_portfolio_performance,
    summarize_factor_portfolio_performance,
)

request = DailyBacktestRequest(
    market_data=MarketDataSpec(
        provider_uri=f"{os.environ['ALPHA_KERNEL_DATA_ROOT']}/qlib_data/cn_data",
        market="csi300",
    ),
    start_time="2022-01-01",
    end_time="2025-12-31",
    benchmark="SH000300",
    strategy=TopkDropoutStrategySpec(topk=50, n_drop=5),
    execution=DailyExecutionSpec(
        deal_price="open",
        limit_threshold=0.095,
        buy_cost_rate=0.0005,
        sell_cost_rate=0.0015,
        min_cost=5.0,
        account=100_000_000.0,
        trade_unit=100.0,
        limit_trade_mode="all_trades",
    ),
    signal_kind="factor_value",
)

portfolio_spec = FactorPortfolioEvaluationSpec(
    backtest_request=request,
    factor_sign=1.0,
    preprocess={"method": "qlib_cs_rank", "fillna": 0.0},
)
portfolio_result = evaluate_factor_portfolio_performance(factor_df, portfolio_spec)
portfolio_summary = summarize_factor_portfolio_performance(portfolio_result)
```

The function intentionally does not take `execution_panel_df`. Qlib builds its Exchange from the
provider named by `MarketDataSpec`, so suspension/no-quote state, adjusted execution prices, and
dynamic market membership come from the same market-data source used by the backtest.
`factor_portfolio/v1` requires `backend="qlib_daily_v1"` and `signal_kind="factor_value"`; requests
for model predictions or ensemble scores must use their own orchestration contract.

Starting with SPEC-0020 v1.1.0, `qlib_daily_v1` visits holdings in ascending instrument order for valuation and sell execution. This removes sensitivity to `PYTHONHASHSEED` in those steps. Changing the order of floating-point additions can change rounding. If holdings reach `topk + n_drop`, Qlib has no new buy candidates. When holdings tie at the sell cutoff, their traversal order can then affect which stocks are sold. A different portfolio can shift historical annualized returns by tenths of a percentage point. Rerun both sides of a comparison with the same version.

The request explicitly carries the stable market and execution boundary:

- provider URI, region, dynamic market or explicit instrument list, and benchmark;
- TopkDropout `topk`, `n_drop`, and risk degree;
- `rebalance_every_n_days` (default `1`, the daily rotation both backends share): `portfolio_v1`
  applies the TopkDropout rule only on every N-th signal session and marks holdings to market
  in between; `qlib_daily_v1` fails closed on any value other than `1`. The phase is anchored on
  the first signal-bearing execution session inside the request window, so shifting `start_time`
  shifts the phase; the result manifest reports it as `rebalance_anchor_date` (`null` on
  `qlib_daily_v1`) together with `qlib_reconcilable`, which is derived from the Qlib backend's
  fail-closed conditions (periodic rebalance or an impact model both make it `false`).
  `qlib_reconcilable` means rule alignment only: Qlib leaves the order of equal scores
  unspecified, so the `portfolio_v1` manifest also reports `selection_ties`
  (`boundary_tie_days`, `first_boundary_tie_date`), counting rebalance days on which the
  sell cut or the buy cut separates two equal scores. The two backends agree bit for bit
  only before `first_boundary_tie_date` (`null` when there is no such tie); `qlib_daily_v1`
  reports `selection_ties: null`;
- deal price, limit threshold and limit handling mode;
- buy/sell costs, minimum cost, account size, and trade unit;
- execution window and the fixed one-session signal lag.

Both backends restrict the ScoreArtifact to the inclusive `start_time`/`end_time` request window.
The portfolio market loader may read one prior trading session solely to compute the first benchmark
return; it never executes a signal from before `start_time`.

For the local `portfolio_v1` backend, `signal_diagnostics_enabled` controls optional
cross-session signal-overlap diagnostics. It defaults to `False` so the public backtest API does
not pay their per-session cost unless they are explicitly requested. The resolved value is kept
in the request manifest; the Qlib backend does not consume this local diagnostic option.

For market impact modeling, `DailyExecutionSpec` supports `impact_model: "disabled" | "sqrt"`, `impact_coefficient`, `impact_exponent`, `adv_window`, and `impact_max_bps`:
`DailyExecutionSpec.execution_backend` selects the local implementation used by the `portfolio_v1` account path. `pandas` is the reference implementation; `numpy` enables covered NumPy kernels and records the actual backend in `PortfolioBacktestResult.backend_usage`. A component without a supported NumPy shape falls back to Pandas automatically, so callers can compare both paths under the same serialized request.

- When using `backend="portfolio_v1"`, market impact cost is natively calculated via `execute_daily_intents()`, and daily bookkeeping enforces cash conservation in both execution implementations.
- When using `backend="qlib_daily_v1"`, execution is delegated to Qlib's native `SimulatorExecutor`, whose native execution path is not wired to this project's ADV-based impact model. Configuring `impact_model != "disabled"` on `qlib_daily_v1` is rejected with `ValueError` at both request creation and execution time.


`FactorPortfolioEvaluationSpec.to_dict()` includes the fully resolved
`DailyBacktestRequest`; the serialized declaration can be restored directly. Its fingerprint
covers factor preprocessing and the backtest request. A complete cache key must additionally
include the factor artifact and Qlib-provider data-version digests.

The result is the existing `DailyBacktestResult`: normalized daily returns, normalized Qlib
positions, scalar metrics, a resolved manifest, and the raw Qlib indicator artifact. The factor
spec, fingerprint, and score-preparation statistics are added to the manifest.

`DailyBacktestResult.metrics["qlib_compatible_metrics"]` contains the explicit Qlib-compatible
metric block in addition to the historical scalar metrics. Values that are undefined for an
empty or zero-variance series are serialized as `null`; they are not silently converted to zero.
