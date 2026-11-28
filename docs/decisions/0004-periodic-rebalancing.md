# 0004: Periodic rebalancing joins the request contract; Qlib's backend refuses it

Status: accepted (2026-10-28). Origin: internal #362.

## Context

A turnover sweep over three factor pools and thirteen construction rules found one knob
that helped every pool: the rebalance period. Rebalancing every 5 or 10 signal days cut
annualized trading cost from about 5% to 1% or 0.5%, and phase-averaged net excess return
rose by 3 to 7 pp against daily rebalancing. Buffer bands (`stable`) and signal hysteresis
(`signal_stability`) showed no such evidence.

External callers reach backtests only through the versioned request
(`backtest_request/v1`), whose `TopkDropoutStrategySpec` had only `topk`, `n_drop` and
`risk_degree`; the rebalance period existed only on the low-level engine function.

## Options considered

- **Expose every construction knob the engine has.** Rejected: the request is a
  compatibility promise, and knobs without evidence (buffer, hysteresis) would be frozen
  into it.
- **Emulate periodic rebalancing on Qlib's backend.** Rejected: Qlib's
  `TopkDropoutStrategy` has no such parameter, and an emulation would no longer be Qlib's
  own engine, which is the point of that backend.
- **Add only the rebalance period, supported by `portfolio_v1`, refused by Qlib's
  backend.** Chosen.

## Decision

- `TopkDropoutStrategySpec.rebalance_every_n_days`, an integer ≥ 1, default 1 (daily, the
  behavior both backends share). An old request without the key restores to the same
  request.
- Semantics: `qlib_topk_drop` selection is unchanged; it runs on every N-th execution day
  that has a signal, and holdings are marked to market in between. Budgeting and
  `risk_degree` are unchanged.
- The phase is anchored on the first signal-bearing execution day inside the request
  window, so shifting `start_time` shifts the phase. The manifest reports the anchor as
  `rebalance_anchor_date` (`null` on `qlib_daily_v1`).
- `qlib_daily_v1` fails closed for any value other than 1, both when the request is built
  and when it runs.
- `qlib_reconcilable` in the manifest is derived from the same conditions that make the
  Qlib backend refuse a request (a periodic rebalance or an impact model makes it
  `false`), so the contract, the runner and the flag cannot disagree.
- Only this field was admitted. SPEC-0009 records the admission rule for construction
  fields: the request's `strategy` admits only fields that both backends can interpret or
  that `qlib_daily_v1` can refuse fail-closed; other engine knobs (buffer bands, signal
  hysteresis) stay out of the contract until there is evidence across factor pools.

## Consequences

- Results with a period other than 1 are `portfolio_v1`-only and are labeled as such.
- The request's resolved form gains one key, which changes fingerprints computed over the
  full serialized request.

## Contract

SPEC-0009 (admission rule for construction fields). Code: `factor_kernel.backtest_api`
(`contracts.TopkDropoutStrategySpec`, the runner), `factor_kernel.portfolio`. The eval
stage exposes the same knob as `eval.backtest.construction.rebalance_every_n_days`.
