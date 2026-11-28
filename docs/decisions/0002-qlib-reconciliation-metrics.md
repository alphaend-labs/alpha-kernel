# 0002: Gaps against Qlib were metric conventions, not the engine

Status: accepted (2026-11-01). Origin: internal #376, internal #377.

## Context

One Alpha158 prediction signal was evaluated three ways: Qlib's native workflow, the
local `portfolio_v1` engine, and a published paper's table. The signal metrics (IC, ICIR,
RankIC, RankICIR) agreed, but `portfolio_v1` reported a far lower information ratio and
annualized return and a far larger maximum drawdown. The usual explanation is that the
engines execute differently: TopkDropout details, sell-before-buy ordering, tradability
rules, mark-to-market accounting.

## What the check found

CSI300, 2022-01-04 to 2025-12-26 (966 trading days), Top50 Drop5, buy 5 / sell 15 bps,
RMB 5 minimum fee, open execution, the same scores, both run through `backtest_api`:

- **The two backends agree.** `qlib_daily_v1` is Qlib's own `backtest` with
  `TopkDropoutStrategy` and Qlib's Exchange. With daily Top50 Drop5, each corresponding
  field of the two backends, read in the same metric convention, differed by about 1e-15.
  Under these parameters none of the suspected execution differences was the source of
  the gap.
- **The metrics were read in different conventions.** The results carry both an absolute
  convention (net value: `annualized_return`, `sharpe`, `max_drawdown`) and an excess
  convention (`annualized_excess_return`, `information_ratio`, `max_excess_drawdown`). The
  `portfolio_v1` row had been taken from the absolute convention; the Qlib and paper rows
  are excess-return figures.
- **The two metric blocks differ by design.** This is a separate comparison from the one
  above: the local metrics and Qlib's `risk_analysis` use different formulas, so they
  differ a little even on one backend's series. The local metrics compound returns, annualize with
  252 days and take drawdowns on the compounded curve; Qlib's `risk_analysis` uses the
  arithmetic mean, 238 days and drawdowns on the cumulative sum. On the same series the
  difference is within ±0.4 pp of annualized excess return, about 3% of IR and 0.3–2 pp of
  drawdown: not enough to explain the gap, and the ranking of strategies does not change.
- Two machines with different CPU architectures and data snapshot tails, and runs with 1,
  8 and 20 threads, gave bit-identical signal metrics.

## Options considered

- **Change the existing metrics to Qlib's conventions.** Rejected: it would silently
  change every historical result.
- **Document the conventions only.** Necessary but not enough for comparisons with
  papers, which report Qlib's figures.
- **Add a separate Qlib-compatible block and leave existing fields alone.** Chosen.

## Decision

- Results carry `qlib_compatible_metrics`: for `return`, `bench` and
  `excess_return_with_cost`, the `mean`, `std`, `annualized_return`, `information_ratio`
  and `max_drawdown` fields of Qlib's `risk_analysis(freq="day")`, computed with its daily
  defaults (`mode="sum"`, 238-day annualization, `std(ddof=1)`) and recorded in the block's
  metadata. The evaluation stage writes it as `metrics/qlib_compatible_metrics.json` for
  `portfolio_v1`.
- `return` is already net of costs, so `excess_return_with_cost = return - bench`; costs
  are not deducted twice. A value undefined for an empty or zero-variance series is `null`,
  never `0`.
- The existing metrics keep their conventions (compounding, 252 days, `ddof=0`).
- To compare with Qlib or a paper: run through `backtest_api` (not the low-level engine,
  whose defaults such as `initial_cash=1.0` with a RMB 5 minimum fee distort results), and
  read the Qlib-compatible block.

## Consequences

- The 1e-15 agreement is a measured result for the configuration above, not a guarantee
  for every request. It holds for one fixed signal, Top50 Drop5, fixed fees and open
  execution, with no tied scores at the selection cut. Requests that `qlib_daily_v1`
  refuses are outside it by construction: periodic rebalancing
  ([0004](0004-periodic-rebalancing.md)), an impact model, independent slippage, reference
  status input
  ([0005](0005-daily-reference-status.md)) and the causal open gate
  ([0006](0006-causal-open-gate.md)). Their results carry `qlib_reconcilable=false`.
- The block claims compatibility with Qlib's default daily implementation, not that it is
  the convention any particular paper used.
- Bit-level agreement between the backends holds only while no two equal scores sit at a
  selection cut; see [0003](0003-selection-ties.md).

## Contract

SPEC-0009. Code: `factor_kernel.backtest_api` (the Qlib-compatible block in the result
metrics), the evaluation stage's `metrics/qlib_compatible_metrics.json`. See
[the factor performance API](../guides/factor_performance_api_v1.md) and
[the portfolio backtest](../guides/portfolio_backtest_v1.md).
