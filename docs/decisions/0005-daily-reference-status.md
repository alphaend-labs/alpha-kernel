# 0005: Trading states and price limits come from a per-instrument, per-day reference

Status: accepted (2026-11-11). Origin: internal #334, internal #386, internal #388.

## Context

The public daily backtest decided tradability with a single float, `limit_threshold`,
defaulting to 0.095, and the Qlib panel loader had no explicit ST, suspension, limit
price or exemption state; missing states were filled with False. A uniform 9.5% limit
mislabels normal moves on boards with 20% limits as untradable, and cannot represent ST
limits by board and date, rule changes, IPO and resumption exemptions, ex-rights days or
price rounding. Raising the threshold for the 20% boards alone moved annualized net excess
return by about 0.05 to 0.15 pp in either direction, so the size and sign of the error are
not fixed.

## Options considered

- **Per-board thresholds.** Better than one number, still wrong for ST by date,
  exemptions, rounding and rule changes.
- **Let the kernel read reference data itself.** Rejected: the kernel does not fetch data
  ([0001](0001-dataset-connector.md)).
- **A reference panel keyed by date and instrument, read through the dataset catalog by
  the application and handed to the kernel, with explicit strictness modes.** Chosen.

## Decision

- The kernel accepts a reference panel unique on `(datetime, instrument)` (or a reader
  injected by the application): `paused`, `has_bar`, `is_st`, `limit_exempt`, and the raw
  `high_limit`, `low_limit` and `close_raw`. Limits are compared with raw prices, never
  with adjusted ones.
- Three modes:
  - `legacy` (default): without reference input, keep the old flags. This preserves
    historical baselines.
  - `optional`: use what is there; missing rows or fields keep the old flags, a complete
    valid price group replaces them, known suspended or exempt states win.
  - `required`: every state must be a recognizable boolean and every active row needs
    valid limit prices; unknown is never filled as tradable. A match-ratio threshold
    applies.
- An explicit reference panel is the only source of status and limit fields; same-named
  columns are not borrowed from the execution panel.
- The manifest records source, version, coverage per field, price basis, fallbacks and
  capability gaps. Separate files can be pinned by SHA-256 under an enforced contract.
- Qlib's native backend does not take reference input and refuses it. A result that
  actually used reference fields is not `qlib_reconcilable`, even in `legacy` mode.

## Evidence

Twelve cases rebuilt independently from official market data, contemporaneous exchange
rules and issuer announcements (main board 10% and rounding, the 20% boards before and
after their rule change, ST on each board, IPO exemptions, explicit suspension and no-bar
days, ex-rights) match the frozen vendor fields; the fixture and its sources ship with
the tests. Of 18 historical vendor samples, 17 are complete and pass; the one with an
unknown `has_bar` is rejected in `required` mode as intended. On a public replay
(307 instruments, about 12,000 execution rows) four input paths reproduce their frozen
baselines to 1e-10.

## Consequences

- The rebuilt cases are an independent reconstruction from official sources, not the
  exchange's raw daily limit feed, and do not cover every market and date.
- End-of-day fields such as `close_raw` and `has_bar` do not prove what was known before
  the open; manifests keep `availability_verified=false`. Gating open-price execution
  causally is [0006](0006-causal-open-gate.md).

## Contract

SPEC-0008 (the datasets), SPEC-0009 (execution semantics and reference modes). Code:
`factor_kernel.backtest_api` (`DailyExecutionSpec.reference_mode`,
`reference_min_match_ratio`), `model_bench.data.execution_reference`. See
[the config reference](../reference/portfolio_backtest_v1_config_reference.md).
