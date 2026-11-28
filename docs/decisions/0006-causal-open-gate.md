# 0006: Open-price execution is gated on what is known at the open

Status: accepted for the daily gate (2026-11-15); pre-open availability evidence remains
open. Origin: internal #333, internal #401, internal #404.

## Context

With `deal_price="open"`, `portfolio_v1` flagged limit-up and limit-down from the
execution day's `$change`, and the Qlib backend gave Qlib's Exchange a float threshold
that also reads the same day's `$change`. Whether an order filled at T+1's open therefore
depended on T+1's close. A one-session signal lag does not remove look-ahead at the
matching step: keeping the open and everything before it unchanged and moving only the
close from +5% to +10% changed open fills.

Switching the gate to the open price alone (same 9.5% threshold, same `all_trades`
assumption) changed annualized net excess return by about 0.4 to 0.6 pp on two fixed
prediction sets. That shows the timing dependence; it does not show that the old gate
always inflates returns.

## Options considered

- **Change the existing gate in place.** Rejected: historical results reconciled against
  Qlib would silently change meaning.
- **Approximate the open limit from `open / previous_close`.** Acceptable only as a
  labeled approximation; it ignores rounding, exemptions and per-board rules.
- **An explicit execution mode that uses the open price and the official limits from the
  daily reference, alongside the historical mode.** Chosen.

## Decision

- `limit_gate_mode`: `legacy_close` (default) keeps the historical gate on the daily
  `close_raw` and the Qlib reconciliation baseline; `causal_open` decides the open gate
  only from `open_raw` and `high_limit/low_limit`.
- `causal_open` forces `entry_price=open`, `reference_mode=required` and a match ratio of
  exactly 1.0, and is supported only by `portfolio_v1`. `qlib_daily_v1` refuses it; a
  backend never falls back silently to the close gate.
- `limit_trade_mode` (`directional` or `all_trades`) is an independent assumption and is
  not changed by the mode.
- Exemption bases must be consistent and usable at the open: `vendor_sentinel` and
  `listing_rule` must be true; `none_unchecked` and `none_bar_checked` must be false;
  `bar_breach` with true is a posterior exemption and is rejected. `none_bar_checked` is
  allowed because it does not change the ordinary limit decision. An earlier rule that
  rejected it made almost all real data unusable and was reverted (internal #401,
  internal #404).
- Rejections are reported per row with one primary reason; filtering out rejected keys to
  make a window run is not allowed.

## Consequences

- `market_open_causal=true` means only that the gate reads the open. Daily data cannot
  show when a value became available, so `availability_verified` stays `false`, and
  suspension is still judged on whole-day `paused/has_bar`.
- The fill assumption is idealized: after seeing the open price one can still trade at
  that same auction price, with no queue or volume constraint. Touching a limit does not
  mean no queued order could fill.
- Strict point-in-time replay, where every field carries `effective_at`/`available_at`
  evidence and orders match against trade prints after submission, is a separate protocol
  (`portfolio_post_open_v1`); see [post-open execution](../guides/post_open_execution.md).
- Evidence that pre-open states and limits were available historically is still being
  collected; until then, results may be called fail-closed but not point-in-time verified.

## Contract

SPEC-0009. Code: `factor_kernel.backtest_api` (`DailyExecutionSpec.limit_gate_mode`),
`factor_kernel.portfolio`. See [the config reference](../reference/portfolio_backtest_v1_config_reference.md).
