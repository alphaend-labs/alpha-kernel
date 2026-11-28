# 0007: Neutralization is a daily cross-sectional OLS residual inside the eval stage

Status: accepted (2026-10-23). Origin: internal #86.

## Context

Factor scores reached portfolio construction as raw cross-sections, so industry and size
exposures were never removed. Momentum and breakout factors in particular tend to
concentrate in a few industries or in small caps, and a rotation then produces a large
drawdown. Factor mining also needed a way to reject candidates that are mostly industry
beta.

A first implementation lived only in the combination scripts; the main evaluation stage
had no hook, and the retention interface was unused.

## Options considered

- **Neutralize inside each combination script.** Rejected: results would depend on which
  script ran, and the main pipeline would stay un-neutralized.
- **A risk model with factor covariances.** Out of scope; the need was exposure removal,
  not risk forecasting.
- **Constrain holdings by industry in portfolio construction.** A different tool: it
  limits positions, not the signal. Neutralization does not make TopK holdings
  industry-constrained.
- **Regress the signal on point-in-time exposures date by date, inside the eval stage,
  before any metric.** Chosen.

## Decision

- `eval.neutralization`: each split's `pred` is replaced, before any metric or backtest,
  by the residual of a daily OLS on industry dummies and log market cap (configurable
  exposures, categorical or continuous with an optional log). The whole stage consumes
  the residual; the raw signal survives only in
  `metrics/<split>_neutralized_predictions.parquet`.
- **Rows without a valid exposure are dropped, never passed through with their raw
  value.** Days with too few observations or residual degrees of freedom raise by default.
- Exposures must be point in time: industry from an as-of expansion of membership
  intervals, never back-filled with the latest classification.
- The section enters `contract_digest` only when enabled; the exposure panel's path does
  not, its content does: the stage digests the slice it reads (`exposure_panel_digest`),
  and `exposure_digest` pins it into the contract. An enforced profile must pin it.
- **Gate on the neutralized RankIC t-statistic, not on the retention ratio.** The ratio
  `neutralized_IC / raw_IC` is unstable when the raw IC is near zero and is reported only.
- For a whole factor library, `neutralize_factor_matrix` solves one multi-right-hand-side
  least squares per day (300 factors in 37 s against about 1,369 s column by column), with
  residuals identical to the single-factor path; `evaluate_neutralization_matrix` returns
  raw and neutralized IC, RankIC, retention and t-statistics per factor.

## Evidence

On a 966-day CSI300 signal, the kernel's residuals match an independent normal-equation
OLS to 5.2e-15. End to end with `portfolio_v1`, RankIC fell from 0.043 to 0.026 and net
excess return from +8.9% to +1.1%, while the top-50 industry active share fell from 0.37
to 0.24, below every draw of a random-basket baseline (mean 0.25): most of that signal's excess return was
industry allocation. See [the reconciliation record](../reports/factor_neutralization_reconciliation.md).

## Contract

SPEC-0007. Code: `factor_kernel.factors.neutralization`, the eval stage's neutralization
step. See [factor neutralization](../guides/factor_neutralization.md).
