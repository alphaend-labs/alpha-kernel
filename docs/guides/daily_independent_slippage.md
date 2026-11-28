English | [简体中文](daily_independent_slippage.zh-CN.md)

# Daily independent slippage and fee modes

The public daily API and the research portfolio_v1 support cost_mode=legacy / separate_slippage.
The default, legacy, keeps the existing trading semantics; the new mode must be selected explicitly.
This contract is a daily cost-type slippage: it does not move the base observed fill price, and charges a cash cost on the actual traded amount.
It is not the price-type slippage of the post-open executor, and it does not prove that the open price was tradable or that the input was available at that time.

## Fee rules

Let N be the absolute actual traded amount, b the one-side base fee rate, and s the slippage in bps.
Under separate_slippage the base fee is max(N*b/10000, min_cost),
the independent slippage is N*s/10000, and the total cost is the sum of the base fee, the independent slippage and the existing impact model's cost.
The minimum fee bounds only the base fee; it applies once to each actual fill, and a zero fill has no fee.
Partial fills are charged on the actual amount, not the original order amount. Re-ordering on another day creates a new fill, and the minimum fee is computed again.
The buy and sell base fees keep the existing combined rates, which may include taxes; the commission_cost field still carries this base fee,
and does not mean a separate commission / stamp duty split has been added.
When a one-side rate is not provided, that side falls back only to commission_bps; slippage is always a separate line.

For example, buying RMB 1,000,000 with a 5 bps base fee, 10 bps independent slippage and impact off gives
a base fee of RMB 500, slippage of RMB 1,000 and a total cost of RMB 1,500. For a RMB 1,000 fill with a RMB 5 minimum fee,
the same slippage adds RMB 1, for a total fee of RMB 6.
With RMB 1,005 cash, a price of RMB 10, a board lot of 100 shares and a RMB 5 minimum fee,
one lot can be bought with zero slippage; with 5 bps added that lot needs RMB 1,005.5 and cannot be bought for lack of cash.
Order budgeting and actual fills use the same fee function, so slippage changes subsequent lot counts, holdings and the fill path.

Under legacy, a one-side rate covers commission_bps + slippage_bps;
when only one side is configured, the other side falls back to that total, and both sides' fees are recorded in commission_cost.
With no one-side rate configured, the minimum fee applies to the sum of commission and slippage, and the top-up is recorded in commission_cost;
the minimum fee may absorb the added slippage of small orders. These behaviors are kept to reproduce historical trades exactly.
cost_bps is the nominal rate excluding the minimum-fee top-up and impact, not the actual all-in rate.

Impact is still added separately by the existing ADV model; when fixed slippage and impact are both on,
the caller should calibrate which economic cost components they represent, so the same impact source is not counted twice.

## Public Python API (runnable as-is)

The following synthetic flat-price market data only verifies the fee path:

~~~python
import pandas as pd
from factor_kernel.backtest_api import (
    DailyBacktestRequest,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
    run_daily_backtest,
)

dates = pd.bdate_range("2024-01-02", periods=4)
panel = pd.DataFrame(
    {
        "datetime": dates,
        "instrument": "SH600000",
        "open": 10.0,
        "close": 10.0,
        "volume": 1000000.0,
        "amount": 10000000.0,
        "trade_factor": 1.0,
    }
)
scores = panel.iloc[:-1][["datetime", "instrument"]].assign(score=1.0)
benchmark = panel.assign(instrument="SH000300")
request = DailyBacktestRequest(
    market_data=MarketDataSpec(provider_uri="/unused", market="csi300"),
    start_time="2024-01-02",
    end_time="2024-01-05",
    benchmark="SH000300",
    strategy=TopkDropoutStrategySpec(topk=1, n_drop=1),
    execution=DailyExecutionSpec(
        account=100000,
        buy_cost_rate=0.0005,
        sell_cost_rate=0.0015,
        min_cost=5,
        cost_mode="separate_slippage",
        slippage_bps=5,
    ),
    backend="portfolio_v1",
)
result = run_daily_backtest(
    request,
    scores,
    execution_panel=panel,
    benchmark_panel=benchmark,
)
assert result.raw_indicator.fills["slippage_cost"].sum() > 0
assert result.manifest["costs"]["cost_contract_version"] == "daily_cost/v2"
~~~

The public buy_cost_rate/sell_cost_rate are proportions (0.0005 is 5 bps); slippage_bps is in bps.
The public API's default slippage is 0. Passing a non-zero slippage in legacy mode raises,
and separate_slippage must be selected explicitly.
qlib_daily_v1 rejects the new mode (including zero slippage), and so does the backend comparison;
raising Qlib's open_cost/close_cost cannot pass for independent slippage.
qlib_reconcilable=false means the request is beyond what Qlib can reconcile.

## Research YAML and the direct typed entry points

The full config is [portfolio_independent_slippage.yaml](../reference/portfolio_independent_slippage.yaml).
Copy it to the input directory, add pred.parquet,
panel.parquet and benchmark.parquet with the project's standard schemas, and run model-bench --config portfolio_independent_slippage.yaml --stage eval in that input directory.
The public API's execution.slippage_bps corresponds in research YAML to
eval.backtest.costs.slippage_bps, not eval.backtest.execution.slippage_bps.

~~~yaml
eval:
  backtest:
    engine: portfolio_v1
    accounting_contract_version: 1
    costs:
      cost_mode: separate_slippage
      buy_cost_bps: 5
      sell_cost_bps: 15
      slippage_bps: 5
      min_cost: 5
~~~

In research configs the new mode defaults to 0 when `slippage_bps` is not written. legacy still uses the historical default of 2 bps.
When a YAML configures any one-side rate together with an explicit non-zero `slippage_bps`, legacy raises.
To add slippage separately, choose `separate_slippage`. To reproduce the legacy total rate, omit slippage to keep the historical fallback, or set it to 0 explicitly.
When only one side's rate is set, these two spellings affect the other side's fallback rate.
Calling engine.run_portfolio_backtest directly follows the same slippage omission rules.
A direct ExecutionPolicy still defaults slippage to 0 and does not use the research YAML default.
The framework's typed entry points build_portfolio_backtest_input / run_portfolio_backtest_e2e
pass cost_mode through and apply the same fee rules above.

The kernel-owned costs substructure rejects unknown keys, and fee keys misplaced in the root backtest or in execution are rejected too.
Config resolution, eval validation and direct typed construction all check this; the rest of the backtest config remains the original lenient dict.
When the framework omits engine, daily fees are checked as layered; separate_slippage must select
portfolio_v1 explicitly, and other engines cannot declare the mode.
Invalid modes and negative, NaN or Inf fees never reach a fill.

## Audit and compatibility

The public result's manifest.costs, eval's metrics/<split>_cost_manifest.json and
eval_stage_summary.json.costs.<split> hold the same cost contract:
version, mode, units, the actual-traded-amount convention, the minimum-fee scope, the nominal cost_bps scope,
the requested parameters, each side's effective parameters and overrides, and the impact config.
Legacy one-side mode lists the effective slippage as 0 in the fee manifest. When slippage is omitted, the manifest's requested parameters still record the historical default of 2 bps.
The generic total fallback for an unconfigured side is listed as the base fee source.
resolved_request.execution and eval_resolved_config.json both keep the declared parameters.
fills keep commission_cost/slippage_cost/impact_cost/total_cost,
and the total fee goes into cash, NAV and the cost metrics.

The API version is still backtest_request/v1; the fee contracts are daily_cost/v1 (legacy)
and daily_cost/v2 (separate_slippage). The new request fields, default config fields and cost manifest
change the full JSON serialization and the config digest hash. After alpha-loop upgrades its dependency, the `request_fingerprint` based on the full daily request serialization changes too.
Historical fill tables under the default legacy mode should not change; original historical manifests are not rewritten.
The new mode with zero slippage should give the same trading results only when its base fee assumptions match the old run.
