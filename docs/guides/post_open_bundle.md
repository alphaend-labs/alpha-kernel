English | [简体中文](post_open_bundle.zh-CN.md)

# Building an observe-then-trade execution bundle from approved offline evidence

This entry point serves SPEC-0009. It reuses the existing post-open executor and fixes the observation, sizing, submission and matching timing; it does not change daily causal_open/legacy_close. The producer does not read databases, does not collect from the network, and does not turn daily `current` tables into point-in-time facts.

## Two separate steps

Generate and check the bundle from files reviewed in advance:

~~~bash
PYTHONPATH=packages/factor-kernel/src:packages/data-connector/src:packages/model-bench/src \
python scripts/build_post_open_bundle.py --plan /path/to/plan.json --out /path/to/new-bundle
~~~

Run this only after the output build_manifest.json shows phase=bundle_ready:

~~~bash
PYTHONPATH=packages/factor-kernel/src:packages/data-connector/src:packages/model-bench/src \
python scripts/replay_post_open.py --bundle /path/to/new-bundle/bundle.json --out /path/to/new-replay
~~~

No output directory may already exist. Exit code 0 from build only means the bundle is ready; strict_replay_completed is still false. When field / trade print availability evidence is missing, it exits with code 2 and phase=rejected, keeps pit_issues.parquet, trade_issues.parquet and decision_price_audit.parquet, and writes no bundle.json. Structural, hash and other loading errors give phase=failed and raise. Only replay's execution_completed means execution finished; audit-only does not mean a full replay. No source's gaps may be removed by deleting execution keys.

## Build plan

The fields come from the code in model_bench.data.post_open_bundle; the digests in the example must be replaced with the actual file SHA-256 values; do not run with placeholder digests:

~~~json
{
  "artifact_spec": "post_open_build_plan/v1",
  "evidence_class": "unspecified",
  "request": {
    "start_time": "2024-01-03",
    "end_time": "2024-01-04",
    "strategy": {"topk": 50, "n_drop": 5}
  },
  "execution_keys": {"path": "keys.parquet", "sha256": "<SHA256>"},
  "calendar": {"path": "calendar.csv", "sha256": "<SHA256>"},
  "signal": {"path": "fixed_scores.parquet", "sha256": "<SHA256>"},
  "closing_prices": {"path": "adjusted_closes.parquet", "sha256": "<SHA256>"},
  "reference_sources": [
    {"path": "approved_status_facts.parquet", "sha256": "<SHA256>", "kind": "versioned_reference"}
  ],
  "decision_price_sources": [
    {"path": "approved_price_candidates.parquet", "sha256": "<SHA256>", "kind": "decision_price_candidates"}
  ],
  "decision_price_policy": {"allow_previous_close": false},
  "trade_sources": [
    {"path": "approved_trades.parquet", "sha256": "<SHA256>", "kind": "market_trades"}
  ]
}
~~~

Relative paths resolve against the plan file's directory. Input SHAs are checked first, then values are read from those same bytes and copied into the new directory, so the replay does not depend on the original paths still existing. keys are datetime/instrument; they must include every declared execution key of every session within the request, and no session outside it; calendar includes the warm-up for lagged signals. signal supports the public API's fixed prediction format. closing_prices is the adjusted-unit close on exactly the same key set, used independently for closing valuation. Sessions missing a lagged signal follow the existing policy of "mark holdings to market, never borrow future scores".

reference_sources provide PointInTimeReference's field facts directly; the fields, the legal source kinds and the bitemporal rules are in docs/guides/post_open_execution.md. decision_price cannot be slipped in here to bypass the price selection policy. With no approved facts, use an empty source list to trigger a full gap audit; an empty CSV is not the same as approved facts. Suspension, ST, limits, exemptions and adjustment factors are each evidenced separately; end-of-day has_bar, inference from the day's high/low and fetched_at can never fill in evidence.

## Decision valuation and fill prices are separate

The candidate table uses CANDIDATE_COLUMNS from the code. Each row carries the session key, role, raw price_raw, event_at, available_at, expires_at, version and evidence_id; times carry an explicit UTC offset, available_at is no earlier than the event, and expires_at is later than the event. Priority is fixed: auction_trade, then quote, and last the explicitly enabled previous_close:

- A same-day auction trade event must fall in the half-open interval [09:25:00,09:30:00); a quote event must be strictly before the observation time. Both kinds require available_at no later than the observation and still within its validity; a continuous-auction trade after 09:30 cannot pose as auction_trade to override a quote.
- previous_close is disabled by default. When enabled, it accepts only a historical price from exactly the previous trading day on the explicit calendar, never guessing across missing sessions. Every previous_close candidate must declare both the price_factor used for quantity conversion and a corporate_action boolean conclusion; for active keys at observation time, the builder checks that the candidate factor matches the PIT factor exactly and rejects a previous_close that declares a corporate action; this entry point does not handle such cross-day price conversions yet. Keys confirmed suspended consume no sizing price, so factor pairing and the corporate action block are skipped for them, but every previous_close candidate must still carry the field declarations above. The producer must still prove the raw price convention, corporate action conversion and validity period; the day's daily open is never taken as an already known price.
- For each kind, first take the latest event known at the time and its latest available revision, then check validity; an expired latest version does not revive an old event or old revision, and does not quietly fall through to a lower-priority role. Multiple rows at the same clock are rejected rather than disambiguated; unknown roles, illegal times and invalid prices are rejected.
- With no qualifying candidate the gap is kept; a future first print cannot be used as a price known at 09:30. A strategy that needs "place the order only once the first print appears" should define a separate event-triggered protocol.
- The selected price is used only for valuation and fixing quantities at observation. Matching still requires the state, limits and adjustment factor in effect at that time; the observed price expiring afterwards does not by itself make a fill fail. Future prints never rewrite order quantities.

Source roles and times must both have their production logic reviewed by the operator. A file SHA only pins identity; naming something quote/versioned_reference does not certify the vendor's statements. The build plan, each input digest and the price policy go into producer_provenance.json, whose content SHA is bound to the bundle and enters the replay manifest.

## Wind raw trade print adapter

trade_sources accept market_trades with the canonical columns by default; both the canonical entry and the Wind entry require an exact UInt64 sequence, read CSV as plain digit text, and reject floats, decimal/scientific forms, booleans, missing values, negatives and overflows, so identities above 2**53 are never rounded. It can also be used explicitly:

~~~json
{
  "path": "wind_trade_export.parquet",
  "sha256": "<SHA256>",
  "kind": "market_trades",
  "format": "wind_l2",
  "availability": {"path": "approved_availability.parquet", "sha256": "<SHA256>"}
}
~~~

The raw input must have the Wind fields normalize_wind_trades needs. A mixed event stream processes only rows with exactly kind=trade; a non-empty source with no such trade rows is rejected as a format error, so a typo cannot become zero gaps. When there really are no trade prints, submit an explicit empty source that keeps its column definitions. The time-invalid flag must be false; the Unix milliseconds, the Shanghai session and the raw HHMMSSmmm are cross-checked. price/10000 converts to the raw RMB price, volume is the raw share count, and trade_id becomes sequence as is; float sequences are rejected, and CSV is read as strings to preserve integers above 2**53. Within one security and millisecond, rows are ordered by sequence, and a duplicate event identity is rejected.

The availability file provides datetime/instrument/event_at/sequence, available_at and a non-empty evidence_id per event, joined one to one with the original trade prints. Missing evidence is reported to trade_issues; available_at is never set to event_at or fetched_at. A later actual availability time is kept as is; the existing execution protocol skips such prints and never fills retroactively. Without an availability file a gap audit is possible, but no successful bundle can be produced.

By default orders expire at 09:31, only the morning continuous auction is supported, and prints in the same millisecond as submission are not matched; with no qualifying print the order expires, and an unknown state is rejected. A late first print or an afternoon resumption does not change the pre-fixed window. A print is a price-volume proxy and does not prove this order was filled in the queue.

## Coverage and the limits of historical evidence

trade_coverage_verified=false: pinned files and per-event clock checks do not certify the completeness of the vendor's export, and an empty file only expresses an explicit empty input; it cannot prove the market had no trades. system_reception_verified=false: historical market availability is independent of this system's contemporaneous reception, and fabricating nonexistent reception logs is forbidden. When the existing daily sources lack historical state / limit versions, keep the real rejection report; a synthetic bundle passing only verifies the code and cannot replace a historical window acceptance.

## Data nature flag and compatibility

A plan can declare evidence_class=synthetic/historical/unspecified; the default is unspecified. Synthetic examples must be explicitly marked synthetic; the flag travels through the build manifest, the bundle, the SHA-pinned producer provenance and the replay preflight/manifest, and the bundle is checked for consistency with the production record. A historical bundle must carry SHA-pinned producer provenance; a handwritten bundle may also provide a source record that meets the version and flag constraints. This check only verifies that the record exists and its content identity matches; it does not certify that this producer generated it, nor the vendor's statements. The flag still does not certify historical availability, coverage or reception; strict_replay_completed still only means execution of the declared inputs completed.

Replay remains compatible with old handwritten bundles without artifact_spec; an explicit version accepts only post_open_bundle/v1. Synthetic/unspecified handwritten bundles may have no producer_provenance, in which case they do not claim to have gone through this producer or the candidate price policy; when a production record is present, its content SHA, version and data nature must check out.

Wind availability evidence_ids are validated per event, and the original witness file's SHA and a snapshot are kept in the producer's source record; the current trade print replay results do not expand witness IDs row by row, so look them up in the pinned witness file by event key. The previous_close selection audit additionally records corporate_action_review, and previous_close_corporate_action_review_count in the build manifest counts the corporate action declarations of selected candidates, including suspended keys that did not consume the price; so that count being above zero can coexist with bundle_ready and is not the number of blocked active keys. An active key declaring a corporate action is rejected; a suspended key keeps the candidate's risk flag but no price conversion is required on that basis.
