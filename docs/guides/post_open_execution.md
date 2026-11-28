English | [简体中文](post_open_execution.zh-CN.md)

# Observe-then-trade delayed execution: a standalone replay protocol

`run_post_open_backtest` / `PostOpenBacktestRequest` use `portfolio_post_open_v1` and `observe_then_trade_prints/v1`. This is a standalone research execution protocol; it does not change `portfolio_v1`'s `legacy_close/causal_open` or the Qlib reconciliation baseline. The daily API rejects the new request type; the new entry point rejects daily DataFrames/attrs as point-in-time evidence. The eval daily executor does not accept this protocol; use the public Python API or `scripts/replay_post_open.py`.

## Timing and matching

Signals use a fixed prediction from at least the previous trading day on an explicit trading calendar. By default it observes at 09:30 Shanghai time, submits 1 millisecond later and expires at 09:31; a positive delay, the window, the participation rate and costs are all ex-ante parameters in the request. Only the morning continuous-auction window is supported. At observation, holdings are valued, stocks selected and quantities fixed with the known decision_price; later fill prices or sale proceeds cannot rewrite order quantities. These orders are internal intents awaiting execution; cash is checked at every print event, which does not prove a broker would accept an order without reserved funds. TopkDropout selection reuses the existing ranking rules, and the rebalance interval still counts dates that have a signal.

Trade prints after submission and before expiry (including the expiry instant) are processed on the event clock. Prints in the same millisecond as submission do not match; at the same timestamp across instruments, buys are processed before sells, so the proceeds of a simultaneous sale are never assumed to fund a buy in advance. Each print fills up to volume × participation rate, the remaining order quantity, board lots, holdings and the actual cash limit. The minimum commission is charged cumulatively per order. An execution date without the matching lagged signal places no orders, keeps marking to market and does not advance the rebalance count; account records signal_date/signal_present, and the manifest lists the execution dates missing a signal, their count and the rebalance anchor. Unfilled quantities expire; there is no fallback to the daily open, and the absence of prints is not taken as a suspension. Historical prints that only became available after their event time are skipped, not re-matched on arrival; only prints whose available_at equals event_at are matched, and the manifest records this policy explicitly.

Trade prints only provide a price-volume proxy; they do not prove this order was filled in the queue. Buy/sell direction and the all_trades/directional limit assumptions stay explicit; matching re-reads the state in effect at that moment. Slippage applies to the print price, bounded by the effective upper and lower limits. The system's actual receive clock is always unverified, and the market event clock must never be mixed with the receive clock.

`price_factor` is the number of raw shares per adjusted unit: adjusted unit price = raw price × price_factor, raw shares = adjusted units × price_factor. A factor change inside the matching window is rejected outright. Closing valuation separately consumes the adjusted-unit close; this protocol keeps research books in adjusted units, has no ledger for cash distributions from corporate actions, and is not live-trading accounting or capacity certification.

## Strict field evidence

The operator first reviews the data producer and the field semantics, then specifies `EvidenceSource(path, sha256, kind)`. The loader verifies the file content's SHA-256 and reads values directly from the pinned CSV/Parquet; a caller cannot pass an unrelated hash or an attrs boolean to certify a field. Hash and clock checks only prove content identity and time consistency within the approved source; they do not certify the vendor's statements themselves.

Each fact row contains:

| Column | Meaning |
| --- | --- |
| datetime / instrument | Shanghai trading day and the original execution instrument key |
| field / value | field and value |
| effective_at / expires_at | effective interval, closed on the left and open on the right, must carry a UTC offset |
| available_at | when it was historically available to the market, must carry a UTC offset; not a backfilled fetched_at |
| version / evidence_id | non-empty version and the location of the original evidence |

A fact is consumed when effective_at ≤ consumption time < expires_at and available_at ≤ consumption time. For one field, take the latest event already in effect first, then the latest version already published at that time; an ambiguity at the same clock is rejected, and an expired latest version does not revive an older version.

is_st is a required audit anchor; this proxy neither drops instruments nor infers limits from it; limits come from the approved high_limit/low_limit facts. The required states are paused, is_st and limit_exempt; active keys also need decision_price and price_factor, and non-exempt keys need high_limit/low_limit. A confirmed suspension needs no price; an unknown state is rejected. A legitimate exemption allows the limits to be missing, but the exemption itself must have a qualifying source. `has_bar`, inference from the day's high/low, and end-of-day states cannot serve as strict anchors.

Source kinds: decision_price is market_event; states and limits are exchange_notice/versioned_reference, and rule-based limits/exemptions also allow regulatory_rule; price_factor is versioned_reference/corporate_action. A name is not a proof: the operator must still audit the production logic; a posterior source cannot be renamed versioned_reference.

`PointInTimeReference.audit()` returns field problems over the full denominator of original execution keys, and `require()` rejects when there are gaps. Missing data does not delete keys, and unknown is never turned into false. The new entry point runs only after that input object has been checked. The result records the sources, a digest of the field facts, a digest of the keys, the evidence_ids used and the clocks; `temporal_validation_passed` means the approved facts passed time validation and must not be equated with vendor certification or a guarantee of real fills.

The existing daily `causal_open` is only a price-observation patch, and `availability_verified` is always false; the old path where a trusted caller set it true through attrs has been removed. This changes manifests that previously self-reported true, but not their orders, fills or the old mode's gating computation.

## Python calls and offline bundles

```python
from factor_kernel.backtest_api import (
    PostOpenBacktestRequest,
    TopkDropoutStrategySpec,
    run_post_open_backtest,
)
from factor_kernel.portfolio.pit_reference import EvidenceSource, PointInTimeReference

reference = PointInTimeReference(keys, (status_source, price_source))
request = PostOpenBacktestRequest(
    start_time="2024-01-03",
    end_time="2024-01-04",
    strategy=TopkDropoutStrategySpec(topk=50, n_drop=5),
)
result = run_post_open_backtest(
    request,
    fixed_scores,
    calendar=explicit_calendar,
    reference=reference,
    trade_sources=(pinned_trade_source,),
    closing_prices=adjusted_close_panel,
)
```

The trade print file columns are datetime, instrument, event_at, available_at, sequence, price_raw, volume_raw. sequence is an exact non-negative UInt64 integer; CSV must use plain ASCII digits, Parquet must be an integer or plain digit text; floats, decimal/scientific text, booleans, missing values, negatives and overflows are all rejected, and identities above 2**53 never pass through a float. Identities must be unique per instrument and timestamp; prices and volumes must be valid. A market_trades source is bound to its content hash. An empty file must keep its column definitions; the result is an explicit expiry, which does not prove the market had no trades.

An offline JSON bundle contains request, reference_sources and trade_sources (each with path/sha256/kind), and execution_keys, calendar, signal and closing_prices (each with path/sha256). The calendar file's column is datetime, signal has datetime/instrument/score, and closing_prices has datetime/instrument/close. Relative paths resolve against the bundle file's directory. The output directory must not exist:

```bash
PYTHONPATH=packages/factor-kernel/src:packages/data-connector/src:packages/model-bench/src python scripts/replay_post_open.py --bundle /path/to/bundle.json --out /path/to/new-run
```

`--audit-only` only checks the point-in-time coverage of fields and cannot be called a successful full replay. Once the observation preflight finishes it writes preflight.json and pit_issues.parquet; a failure in loading, preflight or execution is saved separately as failure.json, and the specific fields, keys and consumption clocks of PIT errors go to failure_pit_issues.parquet, keeping the original preflight files. Hash/format errors can happen before the preflight files are produced. strict_replay_completed=true is written only on success. The manifest pins the request, calendar, signal, closing valuation, original execution keys, evidence and trade print source identities.

A full-window acceptance needs the same fixed prediction, the original actual execution keys, fees and strategy, attributing the input patch and the new protocol separately. When evidence is incomplete, report the rejections and gaps; a partial or synthetic pass cannot replace a historical full-window acceptance.

## Supplementary notes on audit and accounting boundaries

The offline replay's `status.json` is the entry point for the run phase / final state; phase is loading, executing, audit_completed, execution_completed or failed; only execution_completed has strict_replay_completed=true. Both a successful audit-only run and a successful execution exit with code 0, so the kind of completion must be judged by phase. preflight.json is the historical evidence of the observation preflight; it keeps phase=preflight, audit_only and strict_replay_completed=false, and is not overwritten even if execution later succeeds; failures are saved separately as failure.json.

A trade print source may cover sessions outside the requested dates; the whole source is still pinned by content hash, and trade_scope records source_rows, requested_session_rows and outside_requested_session_rows. Only requested sessions are matched, and every key of a consumed session must belong to the original reference key set; out-of-range sessions produce no fills. The completeness of the opening snapshot aggregation is guaranteed by the operator's frozen query, so aggregate_completeness_verified=false; open_prices is a set of unique values, and repeated snapshots can make observations larger than the set's length, so equality of the two cannot certify completeness.

is_st is a state audit anchor that must have historical evidence; this protocol does not recompute limits from it; effective limits come from the approved facts, and not every ST security is assumed to have a 5% limit. The revision rule is fixed: the latest event already in effect wins, and within it the latest revision already published at consumption time wins; if the latest revision has expired, it is rejected and the old event is not revived. A late-published revision of an earlier event does not override a newer event already in effect.

Orders are currently built only once per day: buy candidates exclude instruments held at the start of the day, and sell intents only dispose of start-of-day holdings, so buying and selling the same instrument on the same day are mutually exclusive; there is no general settlement-age ledger, and this cannot be extended to repeated intraday rebalancing. If a sale event, together with existing cash, still cannot pay the cumulative minimum fee, the whole replay is rejected explicitly and the failure saved; no negative-cash result is produced, and the sale is not silently treated as unfilled. The original boundaries on adjusted units and on a ledger for corporate cash events remain.


## Building a bundle from offline sources

`scripts/build_post_open_bundle.py` produces a content-pinned data bundle on the original fixed execution keys and reports gaps in field / trade print availability times. The observation sizing price is chosen by pre-fixed rules over the auction, quotes and, when explicitly enabled, the previous trading day's reference price; a future first print cannot serve as a price known before observation. At fill time the observed price no longer has to remain valid, while state, limits and adjustment factors are still checked on the consumption clock at that time. The full plan, output states, source review and the Wind trade print adapter are in [post_open_bundle.md](post_open_bundle.md).
