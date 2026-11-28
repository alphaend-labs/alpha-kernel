English | [简体中文](portfolio_backtest_v1.zh-CN.md)

# Portfolio V1 backtest framework: notes for collaborators

This document is for everyone who develops, reproduces experiments or reads artifacts in this repository, now or later. It describes the main changes brought by the latest round of backtest framework upgrades.

It focuses on these questions:

1. what changed in the architecture
2. how the backtest mechanics differ from before
3. which additional artifacts are now produced
4. which key config parameters were added
5. what to watch for as a collaborator when using it and investigating results

Companion config references:

- [portfolio_backtest_v1_full_config.yaml](../reference/portfolio_backtest_v1_full_config.yaml)
- [portfolio_backtest_v1_config_reference.md](../reference/portfolio_backtest_v1_config_reference.md)

## 1. Summary in one sentence

The backtest module has grown from the original "lightweight layered return aggregation" into a minimal working "holdings-state-driven backtest engine".

The main path is now:

- `prediction -> target_weights -> orders -> fills -> holdings -> account -> portfolio_curve`

The old layered backtest is kept as a layered diagnostic view.

## 2. Scope of this change

The goal of this upgrade is to give benchmark backtests more credible trading semantics without introducing too much complexity.

The current `portfolio_v1` support is explicitly limited to:

- `horizon='1d'`
- `strategy_mode='long_only'`
- `construction.method in {'topk', 'topk_drop', 'stable'}`
- `construction.weighting='equal'`
- `execution.non_tradable_action='carry'`

Not yet supported:

- a `5d/10d` multi-day holding engine
- `long_short`
- capacity constraints
- more complex trade execution strategies

## 3. Architecture changes

## 3.1 The backtest engine went from a single file to a modular structure

The `portfolio_v1` implementation used to live in one file; it has been split into a small subpackage, making it easier to extend rebalancing logic, turnover control and fill models later.

The current structure:

```text
packages/factor-kernel/src/factor_kernel/portfolio/
  __init__.py
  common.py
  interface.py
  market.py
  construction.py
  execution.py
  accounting.py
  metrics.py
  engine.py
```

Module responsibilities:

- `market.py`
  - execution panel preparation
  - benchmark return series computation
- `construction.py`
  - stock selection
  - target weight generation
  - rebalance order generation
- `execution.py`
  - order fill simulation
  - blocking by suspension / limit up/down
  - deduction of commission and slippage
- `accounting.py`
  - holdings updates
  - account updates
  - portfolio net value curve construction
- `metrics.py`
  - portfolio backtest metrics
- `engine.py`
  - main loop scheduling

For compatibility with existing references, the old entry point [portfolio_backtest.py](../../packages/model-bench/src/model_bench/evaluation/portfolio_backtest.py) is kept, but it is now only a backward-compatible wrapper.

This means:

- `from model_bench.evaluation.portfolio_backtest import run_portfolio_backtest` in old code still works
- new code that needs to extend the internal logic should change it directly under `evaluation/portfolio/`

## 3.2 Unified input/output interfaces inside the framework (consolidation)

In preparation for end-to-end input/output, `portfolio_v1` now provides unified interfaces inside the framework:

- `portfolio/interface.py`
  - `PortfolioBacktestInput`: the unified input carrier
  - `resolve_portfolio_v1_backtest_defaults`: the single entry for defaults
  - `validate_portfolio_v1_eval_requirements`: the single entry for config validation
  - `build_portfolio_backtest_input`: builds the run input from the eval config
  - `run_portfolio_backtest_e2e`: the end-to-end execution entry (input -> output)

This means the portfolio business rules (defaults, validation, parameter assembly) have moved down into the framework and are no longer scattered across the outer orchestrator.

## 3.3 The evaluator supports two engine branches

The evaluation entry point now chooses by `eval.backtest.engine`:

- `layered`
- `portfolio_v1`

That is:

- the old lightweight layered backtest is still usable
- the new holdings backtest is a separate engine, not a local patch on the old one

## 3.4 The data-side interface was upgraded alongside

To support more realistic execution semantics, the Alpha158 execution panel now keeps more market fields and trading constraint flags.

The execution panel `portfolio_v1` depends on includes at least:

- `datetime`
- `instrument`
- `open`
- `close`
- `volume`
- `amount`
- `is_suspended_flag`
- `is_limit_up_flag`
- `is_limit_down_flag`

The flags produced and kept by the data side's `trading_filter` usually also include:

- `is_st_flag`
- `is_limit_up_down_flag`

Correspondingly, the experiment configs add a set of data artifacts better suited to backtesting:

- `packages/model-bench/configs/experiment/daily_alpha158_data_portfolio_v1.yaml`

The base PatchTST config has also switched to the new data path:

- `packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml`

So when collaborating on `portfolio_v1` runs, prefer the data artifacts with the `_portfolio_v1` suffix, for example:

- `alpha158_csi500_portfolio_v1.parquet`
- `alpha158_feature_mapping_portfolio_v1.json`
- `alpha158_csi500_lookback40_portfolio_v1.npz`

## 4. Mechanism changes

## 4.1 From "layered return statistics" to "holdings-state driven"

The old layered backtest was closer to:

- aggregating forward returns by layer
- computing `top / bottom / spread / benchmark`

The new `portfolio_v1` maintains the portfolio state explicitly:

- given a day's prediction scores, generate target weights
- generate rebalance orders from the current holdings and the target weights
- simulate fills on the execution date under trading constraints
- update cash, holdings and net value after deducting costs
- update the portfolio value with the next trading day's returns

So the backtest result now really depends on:

- whether current holdings carry over
- whether a trade happens that day
- whether costs are enough to eat the gross excess return
- whether a stock cannot be traded because of suspension / limit up/down

## 4.2 The minimal key elements of real trading semantics are in

`portfolio_v1` now supports:

- `trade_delay`
- `entry_price`
- fixed `commission_bps`
- fixed `slippage_bps`
- blocking by suspension
- no buying at limit up
- no selling at limit down
- `carry` when untradable
- a partial fill model (`fill_model=partial`)

So the backtest is no longer a paper statistic of "prediction times future return", but closer to a minimally credible benchmark.

The execution phase is driven by one shared sell → realized cash → buy → accounting coordinator; construction
only declares order intents, `priority` and `execution_sequence`, and never estimates sale proceeds. The public audit contract consists of
`OrderIntentBatch`, `PreflightResultBatch`, `FillResultBatch` and `ExecutionResult`; the current
`EXECUTION_SCHEMA_VERSION` is `1.0.0`. The Pandas and NumPy backends both consume the same contract and the same fee,
tradability, trading unit and cash rules, differing only in the state adaptation layer.

## 4.3 Holdings carry over instead of assuming a fresh start every day

The system no longer assumes the portfolio is rebuilt frictionlessly every day.

If a stock was held the previous day and is still in today's target portfolio:

- it is not forced to "sell and then buy again"
- but it is rebalanced to the new target weight

So high turnover now mainly comes from:

- the target portfolio changing every day
- the equal-weight portfolio realigning weights every day

rather than simply "every stock doing a round trip every day".

## 4.4 Rebalance frequency and turnover controls were added

New parameters:

- `construction.method`
- `construction.rebalance_every_n_days`
- `construction.buffer`
- `construction.drop_n`
- `construction.min_trade_threshold`

Semantics:

- `=1`: rebalance on every signal date, the same as before
- `=2`: rebalance only every second signal date
- larger integers: rebalance at a lower frequency

In the current implementation:

- non-rebalance days generate no new orders
- holdings carry over directly on non-rebalance days
- on non-rebalance days `top_turnover=0`, `trading_cost=0`
- a rebalance day first does "stable selection":
  - `topk`: hold the current top `K` directly
  - `topk_drop`: only limit replacements to at most `drop_n` holdings per rebalance
  - `stable`: use both `buffer + drop_n` to control turnover
  - a current holding still within `top_k + buffer` can be protected from a forced sale
  - at most `drop_n` holdings are replaced per rebalance (limiting large rebalances)
- before ordering, a "minimum trade threshold" filter applies:
  - if a stock's `|delta_weight| < min_trade_threshold`, the order is zeroed and marked `hold`

This is a low-complexity but useful turnover control that directly reduces noise trades caused by jitter at the boundary.

## 4.5 The layered view is kept as a diagnostic chart, not deleted

Although the main backtest engine has switched to `portfolio_v1`, the layered view remains very valuable, because it is better at answering:

- whether the factor ranking is monotone
- whether the layers' return curves diverge

So the current behavior is:

- `portfolio_v1` does the realistic portfolio backtest
- layered curves are still computed additionally for visual diagnosis

## 5. Output changes

## 5.1 New process artifacts

Under `portfolio_v1`, evaluation now additionally outputs:

- `metrics/diagnostic_metrics.json`
- `metrics/*_target_weights.parquet`
- `metrics/*_orders.parquet`
- `metrics/*_fills.parquet`
- `metrics/*_daily_holdings.parquet`
- `metrics/*_daily_account.parquet`

These artifacts answer, respectively:

- why the main backtest result is good or bad (`diagnostic_metrics.json`)
- what the target portfolio is
- which orders were actually placed
- which orders were filled and which were blocked
- what was actually held each day
- each day's net value, cash, return, turnover and cost

They are the first-hand evidence when investigating whether "the results look odd".

The supplementary diagnostic metrics included by default:

- `top_gross_annualized_return`
- `top_annualized_cost_drag`
- `top_fill_rate`
- `top_blocked_order_ratio`
- `top_average_invested_ratio`
- `signal_rank_score_overlap_corr_mean`
- `signal_rank_score_churn_mean`

These do not replace the main benchmark metrics, but they help explain:

- whether gross return was eaten by costs
- whether the target trades could actually be filled
- whether untradable constraints interfered significantly with the result
- whether the portfolio stayed close to fully invested
- whether the prediction ranking itself jitters too much from day to day

## 5.2 `portfolio_curve` carries more information

Besides the original cumulative return, `*_portfolio_curve.parquet` now contains more portfolio-level fields, for example:

- `gross_return`
- `top_return`
- `benchmark_return`
- `top_excess_return`
- `top_turnover`
- `signal_rank_score_overlap_corr`
- `signal_rank_score_churn`
- `trading_cost`
- `cost_drag`
- `cumulative_gross_return`
- `cumulative_top_relative_return`
- `cumulative_gross_relative_return`

These fields let us tell apart:

- whether the gross return is real
- why the net return deteriorated
- whether the problem comes from the model, the turnover or the costs

## 5.3 The Qlib reconciliation metric block

`backtest_api`'s `DailyBacktestResult.metrics` also contains the nested
`qlib_compatible_metrics` block, so serializing the API's `metrics` directly does not lose this convention either.
The evaluation stage writes `metrics/qlib_compatible_metrics.json` additionally only with `portfolio_v1`, organized by split;
the layered engine does not produce an empty file. The file uses the field names of Qlib's
`risk_analysis(freq="day")`, outputting `mean`, `std`, `annualized_return`,
`information_ratio` and `max_drawdown` for `return`, `bench` and
`excess_return_with_cost` respectively.

The block uses Qlib's daily default convention: `mode="sum"`, annualization factor `238`, `std(ddof=1)`,
and records these conventions explicitly in `metadata`. It is a reconciliation-only artifact and does not replace the historical
metrics such as `top_information_ratio` and `top_max_drawdown`; those keep their original historical convention.
`return` here is already the portfolio return after trading costs, and
`excess_return_with_cost = return - bench`; do not deduct costs again. The block only claims compatibility with Qlib's
default daily implementation, not that it is the proven generating convention of any paper's tables.
When a series is empty or its standard deviation is undefined, the value is written as `null`; `0` never stands in for a computable result.

## 5.4 The meaning of the chart output has changed

`figures/layered_backtest.png` is no longer the old pure layered chart.

Under `portfolio_v1`, the chart is now a mixed diagnostic view:

- panel 1: `net / gross / universe baseline`
- panel 2: `relative return vs universe baseline`
- panel 3: `layered return curves`

So you can see the realistic portfolio backtest result without losing the layered monotonicity view.

## 6. New and adjusted key parameters

These are the parameters collaborators most need to know.

## 6.1 Engine selection

```yaml
eval:
  backtest:
    engine: portfolio_v1
    accounting_contract_version: 1
```

Options:

- `layered`
- `portfolio_v1`

## 6.2 Loading the execution panel

```yaml
eval:
  load_feature_panel: true
  feature_panel_path: /path/to/feature_panel.parquet
```

Notes:

- `portfolio_v1` must load the execution panel
- without an execution panel, the backtest fails immediately

## 6.3 Portfolio construction parameters

```yaml
eval:
  backtest:
    construction:
      method: topk
      top_k: 30
      drop_n: 5
      rebalance_every_n_days: 1
      weighting: equal
      buffer: 0
      min_trade_threshold: 0.0
```

Notes:

- `method`
  - `topk`: each rebalance holds the current top `K` directly
  - `topk_drop`: each rebalance replaces only the `N` relatively weakest current holdings
  - `stable`: uses both `buffer + drop_n` for stable rebalancing
- `top_k`
  - in `portfolio_v1`, the "number of stocks held"
- `drop_n`
  - effective with `method=topk_drop` / `stable`
  - the maximum number of stocks replaced per rebalance
- `rebalance_every_n_days`
  - controls rebalance frequency
- `weighting`
  - only `equal` is supported for now
- `buffer`
  - effective only with `method=stable`
  - the holding protection band, protecting current holdings "still within `top_k + buffer`"
  - `=0` is equivalent to no extra holding protection
- `min_trade_threshold`
  - the minimum rebalance threshold; no order is placed when `|delta_weight|` is below it
  - useful for filtering out pointless trades caused by tiny weight perturbations

Recommended starting values (usable as a benchmark starting point):

- `buffer: 2~5`
- `drop_n: max(1, floor(top_k * 0.1 ~ 0.2))`
- `min_trade_threshold: 0.001 ~ 0.003` (a weight-change threshold of 10~30 bps)

Important:

- `layered`'s `eval.backtest.layered_top_k` and `portfolio_v1`'s `construction.top_k` do not mean the same thing
- `layered_top_k` in `layered` means "take the top few layers"
- `construction.top_k` in `portfolio_v1` means "hold the top so many stocks"

## 6.4 Signal stability penalty

```yaml
eval:
  backtest:
    construction:
      signal_stability:
        enabled: false
        penalty_strength: 0.0
```

Notes:

- `signal_rank_score_overlap_corr` is the Pearson correlation of standardized ranking scores on the overlapping stocks of two adjacent signal dates
- `signal_rank_score_churn` is the mean absolute change of standardized ranking scores over the union of the two periods' stock pools on two adjacent signal dates
- with `enabled=false` only the diagnostic metrics are output, and stock selection ranking is unchanged
- with `enabled=true`, before rebalancing, `current ranking score - penalty_strength * max(current ranking score - previous ranking score, 0)` is used as the TopK selection score
- the larger `penalty_strength`, the more it penalizes stocks that "suddenly shot up from a low position today"

This switch handles the case of "high RankIC but unstable predictions, with turnover and costs too high in practice". It does not penalize all day-to-day change; it is a signal-level hysteresis: a stock newly rushing to the front must be stronger than existing high-scoring stocks to be selected into TopK, and a stock already at the front that dips slightly today is not penalized extra for the dip itself. It does not duplicate `stable/topk_drop`: `stable/topk_drop` controls turnover at the holdings level, while `signal_stability` is a stability penalty at the prediction ranking level.

## 6.5 Execution parameters

```yaml
eval:
  backtest:
    execution:
      trade_delay: 1
      entry_price: close
      non_tradable_action: carry
      fill_model: full
      max_fill_ratio: 1.0
```

Notes:

- `trade_delay`
  - the delay between the signal date and the execution date
- `entry_price`
  - `open` / `close` are supported
- `non_tradable_action`
  - only `carry` is supported for now
- `fill_model`
  - `full`: fill in full when tradable (default)
  - `partial`: fill proportionally when tradable
- `max_fill_ratio`
  - effective only with `fill_model=partial`
  - range `[0, 1]`; for example `0.5` means each order fills at most 50%

`portfolio_v1` revalues holdings at the execution price, executes trades, then marks the account to the same bar's close. Sells are capped by position size and buys by available cash.

`execution.execution_backend` selects the implementation. The default `pandas` is the reference implementation. The `numpy` option selects the NumPy close mark-to-market kernel. The daily loop and execution coordinator are shared. `PortfolioBacktestResult.backend_usage` records the mark-to-market path.

When migrating Model Bench evaluation configs, remove `execution.accounting_profile` and set `eval.backtest.accounting_contract_version: 1`. Versioned configs share the historical explicit `qlib_daily` contract digest for equivalent settings. Historical configs with an omitted profile or explicit `forward_return` each retain their original contract digest. Replay historical results with the original code revision and saved `resolved_config.yaml`.

Run `uv run python scripts/compare_portfolio_execution_backends.py` to reconcile the two implementations on identical inputs and settings.

## 6.6 Cost and account parameters

```yaml
eval:
  backtest:
    costs:
      commission_bps: 3.0
      slippage_bps: 2.0
    account:
      initial_cash: 1.0
```

Notes:

- the cost model is still a simple fixed-cost model
- but it is already enough to make the benchmark sensitive to high-turnover strategies

Costs can be set to zero to distinguish "the model has no alpha" from "the model has alpha but trading costs eat it":

```yaml
eval:
  backtest:
    costs:
      commission_bps: 0.0
      slippage_bps: 0.0
```

## 6.7 Layered diagnostic parameters

```yaml
eval:
  backtest:
    layers: 10
```

Notes:

- under `portfolio_v1`, `layers` is mainly used for the layered diagnostic curves
- it does not directly decide the number of holdings

## 7. Usage advice for collaborators

## 7.1 Default recommended workflow

To reproduce or continue the current benchmark evaluation:

1. prefer `portfolio_v1`
2. confirm the feature panel comes from the `portfolio_v1` data config
3. look at `factor_metrics` first
4. then `portfolio_curve`, `daily_account`, `fills`
5. the charts last

Because under the new framework:

- good factor metrics do not guarantee a good net excess return
- a poor net excess return may be a matter of costs and turnover

## 7.2 What to check first when results look wrong

Check these artifacts first:

- `metrics/*_daily_account.parquet`
  - look at `top_turnover`, `trading_cost`, `cost_drag`
- `metrics/*_fills.parquet`
  - look for large numbers of `blocked_*`
- `metrics/*_target_weights.parquet`
  - check that the expected number of stocks is really held each day
- `metrics/*_portfolio_curve.parquet`
  - check whether `gross` and `net` diverge noticeably

Common patterns:

- `gross` is fine, `net` is poor
  - usually means costs are too high
- `target_weights` are stable, but `fills` are unusually few
  - usually means untradable constraints are at work
- the `layered` curves diverge somewhat, but `net_vs_baseline` is poor
  - usually means there is some signal, but not enough to cover turnover and costs

## 7.3 TimeBridge as an example: adding RankIC correlation and a cost=0 backtest

```bash
model-bench \
  --config packages/model-bench/configs/experiment/daily_alpha158_timebridge_1d.yaml \
  --stage train \
  --set artifacts.root_dir=artifacts \
  --set artifacts.run_name=timebridge_train \
  --set train.enabled=true \
  --set eval.enabled=false \
  --set runtime.device=cuda:3 \
  --set outputs.dataset_path=$ALPHA_KERNEL_DATA_ROOT/datasets/alpha158_csi500_lookback40_portfolio_v1.npz
```
Record this training run directory; the three evals that follow all reuse its predictions:
```bash
TRAIN_RUN_DIR=$(ls -td artifacts/daily_alpha158_timebridge_1d/*timebridge_train* | sed -n '1p')
echo "$TRAIN_RUN_DIR"
```
### Step 2: baseline backtest
Default trading costs (`commission_bps=3.0`, `slippage_bps=2.0`), with the signal stability penalty off:
```bash
model-bench \
  --config packages/model-bench/configs/experiment/daily_alpha158_timebridge_1d.yaml \
  --stage eval \
  --set artifacts.root_dir=artifacts \
  --set artifacts.run_name=timebridge_portfolio_baseline \
  --set eval.enabled=true \
  --set eval.input_run_dir="$TRAIN_RUN_DIR" \
  --set eval.load_feature_panel=true \
  --set eval.feature_panel_path=$ALPHA_KERNEL_DATA_ROOT/features/alpha158_csi500_portfolio_v1.parquet \
  --set eval.backtest.engine=portfolio_v1 \
  --set eval.backtest.accounting_contract_version=1 \
  --set eval.backtest.construction.method=topk \
  --set eval.backtest.construction.top_k=30 \
  --set eval.backtest.construction.signal_stability.enabled=false
```
### Step 3: turn on the signal stability penalty
Everything else as in the baseline, with `signal_stability` on:
```bash
model-bench \
  --config packages/model-bench/configs/experiment/daily_alpha158_timebridge_1d.yaml \
  --stage eval \
  --set artifacts.root_dir=artifacts \
  --set artifacts.run_name=timebridge_signal_stability_1p0 \
  --set eval.enabled=true \
  --set eval.input_run_dir="$TRAIN_RUN_DIR" \
  --set eval.load_feature_panel=true \
  --set eval.feature_panel_path=$ALPHA_KERNEL_DATA_ROOT/features/alpha158_csi500_portfolio_v1.parquet \
  --set eval.backtest.engine=portfolio_v1 \
  --set eval.backtest.accounting_contract_version=1 \
  --set eval.backtest.construction.method=topk \
  --set eval.backtest.construction.top_k=30 \
  --set eval.backtest.construction.signal_stability.enabled=true \
  --set eval.backtest.construction.signal_stability.penalty_strength=1.0
```
### Step 4: cost=0 backtest
Still reusing the same training predictions, with only trading costs set to zero, to judge whether costs eat the alpha:
```bash
model-bench \
  --config packages/model-bench/configs/experiment/daily_alpha158_timebridge_1d.yaml \
  --stage eval \
  --set artifacts.root_dir=artifacts \
  --set artifacts.run_name=timebridge_cost0_signal_stability_0p9 \
  --set eval.enabled=true \
  --set eval.input_run_dir="$TRAIN_RUN_DIR" \
  --set eval.load_feature_panel=true \
  --set eval.feature_panel_path=$ALPHA_KERNEL_DATA_ROOT/features/alpha158_csi500_portfolio_v1.parquet \
  --set eval.backtest.engine=portfolio_v1 \
  --set eval.backtest.accounting_contract_version=1 \
  --set eval.backtest.construction.method=topk \
  --set eval.backtest.construction.top_k=30 \
  --set eval.backtest.costs.commission_bps=0.0 \
  --set eval.backtest.costs.slippage_bps=0.0 \
  --set eval.backtest.construction.signal_stability.enabled=true \
  --set eval.backtest.construction.signal_stability.penalty_strength=0.9
```
## 7.4 The current meaning of `benchmark_return`

`benchmark_return` in the current `portfolio_v1` is closer to:

- the mean 1-day return of the stock pool on the execution date

It is more of a `universe baseline` than an index benchmark in the strict sense.

This means:

- relative returns are currently mainly against "the mean return of the tradable stock pool"
- comparing with an index or an external benchmark later will need a more explicit benchmark definition

## 8. Compatibility with the old workflow

Current compatibility:

- the old layered backtest can still be used
- the old `portfolio_backtest` import path still works
- the new `run_portfolio_backtest_e2e` serves as the unified framework entry point (recommended for new extensions)
- old experiments that want to switch to the new backtest usually do not need to retrain
- but they need a new `portfolio_v1` feature panel with complete execution fields

In other words:

- training artifacts can be reused
- the execution panel can no longer keep only pure factor fields

## 9. Known issues most worth watching

As a collaborator, three issues currently need special attention:

1. `portfolio_v1` is still the minimal version: `1d long_only topk/topk_drop/stable equal-weight`
2. `construction.top_k` means something different from `top_k` in the old layered backtest
3. `buffer/drop_n/min_trade_threshold` change turnover and costs significantly; interpret results separately from the old version

Ignoring these three points most easily leads to:

- results that look like they "suddenly got worse"
- when in fact the config semantics and trading costs changed together

## 10. Recommended next steps

On the current architecture, the most natural order of evolution is:

1. keep improving "trade execution realism"
   - liquidity-driven partial fills (currently only fixed-ratio partial fills are supported)
   - capacity constraints (ADV participation)
   - finer cost items (stamp duty / transfer fees, etc.)
2. clarify the semantics of `baseline / benchmark / universe`
3. output portfolio metrics and execution metrics in further separated layers
4. then consider more complex capabilities such as multi-day holding and rolling sub-portfolios

This is also the most suitable way to control complexity on the benchmark's main path for now.

## 11. Upgrade notes: the L2 NumPy engine and the hard cash constraint

In one combined fix, the backtest engine was upgraded along two dimensions:

### 11.1 L2 NumPy state vectorization
- **Consistency**: stock selection, score ranking, limit up/down blocking and benchmark return computation stay 100% aligned with the main line.

### 11.2 Aligning the hard cash constraint and settlement rules
- **Eliminating negative cash**: in the old implementation, funding gaps from trading fees or unfilled sell orders were advanced by negative cash (the actual invested ratio sometimes reached 100.3%); the new version, through the shared `ExecutionCoordinator`, strictly limits buy budgets to `cash_after_sells`, eliminating negative cash entirely.
- **Buy budgets and status labels**:
  - a small amount of cash left unused by rounding buys to lots is marked as a normal `filled`; only a buy actually reduced for lack of available cash is marked `cash_limited_partial`;
  - floating-point dust holdings ($\le 10^{-12}$) no longer wrongly trigger `position_limited`.
- **Impact on existing baselines**:
  because the cash flow rule changed from "allowing overdraft" to "a hard constraint of physically available cash", in scenarios with real whole-market / CSI300 data and commissions, existing strategies' annualized returns drift reasonably by about $\pm 0.3\,\text{pp}$. The difference is not a change in the model signal, but the normal alignment brought by the cash realism constraint.
