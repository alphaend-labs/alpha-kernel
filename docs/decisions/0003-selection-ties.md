# 0003: Ties at a TopK cut are reported, not reordered to imitate Qlib

Status: accepted (2026-11-03). Origin: internal #378.

## Context

With one signal run on both backends, daily returns stopped agreeing bit for bit from
one particular day onwards. On the signal date before it, two instruments outside the
portfolio had exactly equal scores and competed for the last buy slot. Qlib bought one,
`portfolio_v1` bought the other, and from then on the holdings differed by one stock. The
effect on the full-period excess return was 0.002 pp, but the run was still labeled
`qlib_reconcilable`.

The two engines break ties differently:

- Qlib's `TopkDropoutStrategy` sorts with `pred_score.sort_values(ascending=False)` and
  defines no tie rule. pandas' default sort is not stable, so the order of equal scores
  depends on array length and sort internals (measured: kept with 4 elements, reversed
  with 300).
- `portfolio_v1` breaks ties explicitly with `tie_break="instrument_asc"`.

## Options considered

- **A `tie_break="qlib"` mode that reproduces Qlib's sort.** It would make ties agree
  under one pandas version, but depends on pandas internals and could break silently on
  an upgrade. Worth it only if bit-level reproduction of Qlib were itself the goal.
- **Fold ties into `qlib_reconcilable`** (for example renaming it
  `qlib_reconcilable_except_ties`). Rejected: `qlib_reconcilable` is a property of the
  request, known before the run from its parameters; ties are a property of the signal.
  Merging them mixes two layers.
- **Documentation only.** Not enough: a reader cannot tell from the result whether a
  given run was affected.
- **Keep the deterministic rule, keep `qlib_reconcilable` as rule alignment, and report
  ties as a result field.** Chosen.

## Decision

- `qlib_reconcilable` means rule alignment. It promises bit-level agreement only when no
  selection cut separates equal scores.
- The `portfolio_v1` manifest reports `selection_ties` with `boundary_tie_days` and
  `first_boundary_tie_date`: the rebalance days on which the **sell cut** or the **buy
  cut** separates two equal scores, and the first such day. Ties entirely inside the
  selected set change nothing and are not counted.
- `first_boundary_tie_date` is the main field: before it the backends can be reconciled
  bit for bit; from it on their holdings may differ, and later tie counts describe only
  the kernel's own path. It is `null` when there is no such tie; `qlib_daily_v1` reports
  `selection_ties: null`.
- The tie rule stays `instrument_asc` by default, so results are deterministic across
  processes and platforms.

## Consequences

- Signals with many ties (discrete scores, weak signals) diverge from Qlib early; the
  manifest says when.
- Reproducing Qlib's choice at a tie remains out of scope.

## Contract

SPEC-0009. Code: `factor_kernel.portfolio` (construction and the `selection_ties`
report), `factor_kernel.backtest_api`. See [the factor performance API](../guides/factor_performance_api_v1.md).
