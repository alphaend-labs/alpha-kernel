English | [简体中文](portfolio_impact_capacity.zh-CN.md)

# ADV impact cost and capacity analysis

The pandas and NumPy implementations of portfolio_v1 share the same execution coordinator. The public API's qlib_daily_v1 is a separate native Qlib reference backend that does not support this project's ADV impact parameters; enabling them there is rejected explicitly, never silently switched to another implementation.

## Configuration

The following is an incremental eval.backtest config, merged into an existing portfolio_v1 experiment config. Capital, amount and fees are all in RMB; the default normalized capital of 1.0 cannot be read as a real RMB capacity.

```yaml
execution:
  impact_model: sqrt
  impact_coefficient: 0.01
  impact_exponent: 0.5
  adv_window: 20
  impact_max_bps: null
account:
  initial_cash: 10000000.0
capacity:
  enabled: true
  multipliers: [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
  max_participation_rate: 0.1
  max_impact_bps: 50.0
```

The default is impact_model=disabled. The coefficient is in return units, and the default exponent=0.5 is the square-root model: impact_bps = coefficient × participation**exponent × 10000. Fixed commission, slippage and minimum fee semantics are unchanged; the impact fee is added to total_cost on its own and does not change the fill price.

ADV is the mean raw traded amount over the N trading days before the execution date, excluding the same day and any future data. Callers should provide a history panel covering the full trading calendar (including the warm-up period), not one filtered to the held instruments first. An existing adv_notional column is treated as a caller-provided precomputed input, and the caller is responsible for its window, units and lack of look-ahead. Missing days and invalid traded amounts leave the window incomplete; with the model enabled, that instrument's orders are blocked. The Qlib loader loads the warm-up history automatically, and scoring-date clipping keeps its original contract.

### ADV warm-up checks

With the impact model enabled (`impact_model != "disabled"`), the backtest and evaluation pipelines (including `evaluator`, `pipeline` and `backtest_api`) all call `validate_portfolio_v1_adv_warmup` as a defensive check:
1. determine the first execution date (`earliest_signal_date + trade_delay`);
2. check that the market calendar has at least `adv_window` consecutive trading days before the first execution date;
3. check that every instrument to be traded has continuous valid trading data across the warm-up window (`amount > 0` and nothing missing);
4. if the history is short or an instrument misses trading days, raise a `ValueError` that names the first execution date, the required window, the dates actually available and the instruments, so insufficient warm-up cannot cause an implicit universe bias. With the impact model disabled the original lenient behavior is unchanged.

## Reading the report, and diagnostic metrics

With the impact model or capacity.enabled on, the eval pipeline picks test (otherwise valid / the first available split), reruns it at every capital level, and writes capacity_summary.json, capital_sensitivity.parquet and impact_cost_sensitivity.png. The summary records the split, the model parameters and the accounting profile; the raw data identity and the full config can be traced from the run's resolved_config and manifest. eval.plots.save_impact_cost_sensitivity can turn the plot off; the data is still written.

Net return is end NAV / initial capital - 1, including first-day trading fees. total_cost already includes impact_cost; do not add the two together again.

### Telling missing ADV data apart from a real zero capacity

The capacity analysis separates "incomplete data" from "really no capacity":
- **Incomplete data (`capacity_status="unknown"`, `data_status="missing_adv"`)**: when missing ADV blocks orders, the backtest panel did not provide a complete warm-up, and the capacity figure must not be read as 0; `max_capital` and `max_capital_multiplier` are `null`, and the details are in `no_adv_diagnostics`, `missing_adv_count` and `missing_adv_dates`.
- **Real zero capacity (`capacity_status="zero"`, `data_status="complete"`)**: only when data coverage is complete, no order is blocked by missing ADV, and even the lowest tested level (such as 0.1x) still violates the participation or impact limit, is the strategy's real capacity judged to be zero, reported as `max_capital=0.0`.
- **Feasible levels (`capacity_status="constrained"` or `"unconstrained"`)**: when every level is feasible it is marked `unconstrained`; when there is a boundary between feasible and over-limit levels, bisection refines it on the monotone grid, reports the largest feasible capital `max_capital`, and marks it `constrained`.

### Backtest summary and no_adv_data diagnostics

So that users do not mistake a missing universe for impact-cost drag, the backtest summary and diagnostic artifacts carry standardized diagnostics:
1. `diagnostic_metrics.json`:
   - `top_no_adv_blocked_order_count`: total orders blocked for missing ADV (0.0 with the model disabled).
   - `top_no_adv_blocked_day_count`: trading days with orders blocked for missing ADV (0.0 with the model disabled).
   - `top_no_adv_blocked_instrument_count`: instruments with orders blocked for missing ADV (0.0 with the model disabled).
2. `capacity_summary.json` and `DailyBacktestResult.manifest`:
   - the `no_adv_diagnostics` object: `blocked_order_count`, `blocked_day_count`, `blocked_instrument_count`, `first_date`, `last_date`. With the impact model disabled every count is 0; with it enabled they agree exactly with the underlying fill records.

## Verification

Tests with the model enabled cover bit-exact fee agreement for buy/sell rotation across the pandas and NumPy implementations, the square-root formula, board lots / partial fills, cash conservation, first-day net return, missing days and capacity boundaries. The existing 13 forward_return reconciliation scenarios and fixtures are unchanged. A real-data replay needs available market data and a complete warm-up period; unit tests cannot replace production capacity calibration.

The missing-ADV statistics in the capacity summary come from the single backtest at the lowest capital level with missing ADV, identified by `diagnostics_capital_multiplier`. Order counts come straight from fills, keeping multiple orders for the same instrument on the same day, and are not summed across levels; per-level statistics remain in the sensitivity grid. The pipeline never overwrites the summary with another level's statistics.
