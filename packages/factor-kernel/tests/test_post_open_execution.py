"""Behavioral acceptance for internal #333 temporal facts and chronological execution."""

import hashlib
from dataclasses import replace

import pandas as pd
import pytest

from factor_kernel.backtest_api import (
    PostOpenBacktestRequest,
    TopkDropoutStrategySpec,
    run_daily_backtest,
    run_post_open_backtest,
)
from factor_kernel.portfolio.pit_reference import (
    EvidenceSource,
    PointInTimeReference,
    PointInTimeValidationError,
    session_clock,
)

DAYS = ["2024-01-02", "2024-01-03", "2024-01-04"]


def source(tmp_path, name, rows, kind):
    path = tmp_path / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return EvidenceSource(str(path), hashlib.sha256(path.read_bytes()).hexdigest(), kind)


def facts(days=DAYS[1:], codes=("AAA", "BBB")):
    rows = []
    for day in days:
        for code in codes:
            for field, value in {
                "paused": False,
                "is_st": False,
                "limit_exempt": False,
                "high_limit": 11,
                "low_limit": 9,
                "decision_price": 10,
                "price_factor": 1,
            }.items():
                rows.append(
                    {
                        "datetime": day,
                        "instrument": code,
                        "field": field,
                        "value": value,
                        "effective_at": f"{day}T09:00:00+08:00",
                        "expires_at": f"{day}T15:00:01+08:00",
                        "available_at": f"{day}T09:00:00+08:00",
                        "version": "v1",
                        "evidence_id": f"{code}:{day}:{field}",
                    }
                )
    return rows


def reference(tmp_path, rows=None):
    rows = facts() if rows is None else rows
    keys = pd.DataFrame(rows)[["datetime", "instrument"]].drop_duplicates()
    prices = [row for row in rows if row["field"] == "decision_price"]
    status = [row for row in rows if row["field"] != "decision_price"]
    sources = [source(tmp_path, "status.csv", status, "versioned_reference")]
    if prices:
        sources.append(source(tmp_path, "prices.csv", prices, "market_event"))
    return PointInTimeReference(keys, tuple(sources))


def event(day=DAYS[1], code="AAA", time="09:30:01", price=10, volume=1000, sequence=1):
    return {
        "datetime": day,
        "instrument": code,
        "event_at": f"{day}T{time}+08:00",
        "available_at": f"{day}T{time}+08:00",
        "sequence": sequence,
        "price_raw": price,
        "volume_raw": volume,
    }


def request(**kwargs):
    base = PostOpenBacktestRequest(
        start_time=DAYS[1],
        end_time=DAYS[1],
        strategy=TopkDropoutStrategySpec(topk=1, n_drop=1, risk_degree=1),
        account=1000,
        trade_unit=1,
        max_participation=1,
        buy_cost_rate=0,
        sell_cost_rate=0,
        min_cost=0,
        slippage_bps=0,
    )
    return replace(base, **kwargs)


def run(tmp_path, *, req=None, rows=None, events=None, scores=None, closes=None):
    req = req or request()
    events = [event()] if events is None else events
    cols = list(event())
    trade = source(tmp_path, "trades.csv", pd.DataFrame(events, columns=cols), "market_trades")
    scores = (
        pd.DataFrame(
            [
                {"datetime": DAYS[0], "instrument": "AAA", "score": 1},
                {"datetime": DAYS[0], "instrument": "BBB", "score": 0},
                {"datetime": DAYS[1], "instrument": "AAA", "score": 0},
                {"datetime": DAYS[1], "instrument": "BBB", "score": 1},
            ]
        )
        if scores is None
        else scores
    )
    closes = (
        pd.DataFrame(
            [
                {"datetime": day, "instrument": code, "close": 10}
                for day in DAYS[1:]
                for code in ("AAA", "BBB")
            ]
        )
        if closes is None
        else closes
    )
    return run_post_open_backtest(
        req,
        scores,
        calendar=DAYS,
        reference=reference(tmp_path, rows),
        trade_sources=(trade,),
        closing_prices=closes,
    )


def test_orders_precede_fills_and_ignore_close_and_post_window_prices(tmp_path):
    a = run(tmp_path, events=[event(), event(time="10:00:00", price=10.5, sequence=2)])
    assert a.orders.requested_quantity.tolist() == [100]
    assert a.fills.quantity.sum() == 100
    closes = pd.DataFrame(
        [
            {"datetime": day, "instrument": code, "close": 20}
            for day in DAYS[1:]
            for code in ("AAA", "BBB")
        ]
    )
    b = run(
        tmp_path, events=[event(), event(time="10:00:00", price=9.5, sequence=2)], closes=closes
    )
    pd.testing.assert_frame_equal(a.orders, b.orders)
    pd.testing.assert_frame_equal(
        a.fills.drop(columns="source_sha256"), b.fills.drop(columns="source_sha256")
    )
    assert a.fills.source_sha256.iloc[0] != b.fills.source_sha256.iloc[0]
    assert b.account.nav_end.iloc[0] == 2000
    assert (a.fills.event_at > a.fills.submitted_at).all()
    assert a.manifest["temporal_validation_passed"]
    assert not a.manifest["system_reception_verified"]


def test_window_prices_change_fills_but_not_requested_quantities(tmp_path):
    a = run(tmp_path)
    b = run(tmp_path, events=[event(price=10.5)])
    assert a.orders.requested_quantity.tolist() == b.orders.requested_quantity.tolist()
    assert b.fills.quantity.sum() == 95
    assert b.orders.status.tolist() == ["expired_partial"]
    assert b.account.cash_end.iloc[0] >= 0


@pytest.mark.parametrize("time", ["09:25:00", "09:30:00", "09:30:00.001", "09:31:00.001"])
def test_no_pre_submission_or_post_deadline_fills(tmp_path, time):
    result = run(tmp_path, events=[event(time=time)])
    assert result.fills.empty
    assert result.orders.status.tolist() == ["expired_unfilled"]


def test_empty_print_source_is_expiry_not_suspension_or_daily_fallback(tmp_path):
    result = run(tmp_path, events=[])
    assert result.fills.empty
    assert result.orders.status.tolist() == ["expired_unfilled"]


def test_delayed_reception_cannot_retroactively_fill_an_earlier_print(tmp_path):
    row = event()
    row["available_at"] = f"{DAYS[1]}T09:30:02+08:00"
    assert run(tmp_path, events=[row]).fills.empty


def test_volume_cap_partial_fills_and_per_order_minimum_fee(tmp_path):
    result = run(
        tmp_path,
        req=request(max_participation=0.1, min_cost=5),
        events=[event(volume=200, sequence=1), event(time="09:30:02", volume=300, sequence=2)],
    )
    assert result.fills.quantity.tolist() == [20, 30]
    assert result.fills.cost.sum() == 5
    assert result.account.cash_end.iloc[0] == 495
    assert result.orders.status.tolist() == ["expired_partial"]


def test_later_sale_does_not_fund_an_earlier_buy(tmp_path):
    req = request(end_time=DAYS[2])
    events = [
        event(),
        event(day=DAYS[2], code="BBB", time="09:30:01"),
        event(day=DAYS[2], code="AAA", time="09:30:02"),
    ]
    result = run(tmp_path, req=req, events=events)
    assert result.fills.instrument.tolist() == ["AAA", "AAA"]
    assert result.account.cash_end.iloc[-1] == 1000
    # With a further buy print after the sale, the same fixed buy can execute.
    events.append(event(day=DAYS[2], code="BBB", time="09:30:03", sequence=2))
    result = run(tmp_path, req=req, events=events)
    assert result.fills.instrument.tolist() == ["AAA", "AAA", "BBB"]
    assert (result.fills.cash_after >= 0).all()


def test_same_timestamp_buys_cannot_spend_simultaneous_sale_proceeds(tmp_path):
    result = run(
        tmp_path,
        req=request(end_time=DAYS[2]),
        events=[event(), event(day=DAYS[2], code="AAA"), event(day=DAYS[2], code="BBB")],
    )
    assert result.fills.instrument.tolist() == ["AAA", "AAA"]


@pytest.mark.parametrize(
    "field", ["paused", "is_st", "limit_exempt", "high_limit", "decision_price", "price_factor"]
)
def test_future_or_unknown_fields_rejected_without_shrinking_keys(tmp_path, field):
    rows = facts()
    for row in rows:
        if row["field"] == field:
            row["available_at"] = row["datetime"] + "T16:00:00+08:00"
    view = reference(tmp_path, rows)
    assert len(view.keys) == 4
    with pytest.raises(PointInTimeValidationError) as exc:
        view.require()
    assert field in set(exc.value.issues.field)
    assert len(exc.value.issues[["datetime", "instrument"]].drop_duplicates()) == 4


def test_real_exemption_needs_no_limits_but_requires_approved_evidence(tmp_path):
    rows = facts()
    rows = [row for row in rows if row["field"] not in {"high_limit", "low_limit"}]
    for row in rows:
        if row["field"] == "limit_exempt":
            row["value"] = True
    result = run(tmp_path, rows=rows, events=[event(price=15)])
    assert not result.fills.empty
    assert result.fills.price.iloc[0] == 15


def test_posterior_sources_and_has_bar_cannot_be_pit_anchors(tmp_path):
    rows = [row for row in facts() if row["field"] != "decision_price"]
    src = source(tmp_path, "posterior.csv", rows, "daily_high_low")
    keys = pd.DataFrame(rows)[["datetime", "instrument"]].drop_duplicates()
    with pytest.raises(ValueError, match="source kind"):
        PointInTimeReference(keys, (src,))
    rows[0]["field"] = "has_bar"
    src = source(tmp_path, "posterior.csv", rows, "versioned_reference")
    with pytest.raises(ValueError, match="unsupported evidence field"):
        PointInTimeReference(keys, (src,))


def test_hash_and_ambiguous_clock_and_naive_times_rejected(tmp_path):
    rows = facts()
    view = reference(tmp_path, rows)
    keys = view.keys
    src = source(tmp_path, "bad.csv", rows, "versioned_reference")
    with pytest.raises(ValueError, match="SHA-256"):
        PointInTimeReference(keys, (replace(src, sha256="0" * 64),))
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError, match="ambiguous"):
        reference(tmp_path, rows)
    rows = facts()
    rows[0]["available_at"] = "2024-01-03 09:00:00"
    with pytest.raises(ValueError, match="offset"):
        reference(tmp_path, rows)


def test_caller_cannot_mutate_keys_or_manifest_or_facts_after_loading(tmp_path):
    view = reference(tmp_path)
    copied_keys = view.keys
    copied_keys.loc[0, "instrument"] = "ALTERED"
    view.manifest["sources"][0]["sha256"] = "fake"
    (tmp_path / "status.csv").write_text("replaced")
    assert view.at(DAYS[1], "AAA", session_clock(DAYS[1], "09:30:00"))["limit_exempt"] is False
    assert "ALTERED" not in set(view.keys.instrument)
    assert view.manifest["sources"][0]["sha256"] != "fake"


def test_daily_endpoint_explicitly_rejects_post_open_request(tmp_path):
    with pytest.raises(TypeError, match="run_post_open_backtest"):
        run_daily_backtest(request(), pd.DataFrame())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"latency_ms": 0},
        {"signal_lag_sessions": 0},
        {"max_participation": 1.1},
        {"execution_end": "09:30:00"},
        {"account": float("nan")},
    ],
)
def test_bad_protocol_requests_rejected(kwargs):
    with pytest.raises(ValueError):
        request(**kwargs)


def test_latest_expired_revision_does_not_resurrect_old_state(tmp_path):
    rows = facts()
    update = dict(rows[0])
    update.update(
        value=True,
        available_at=DAYS[1] + "T09:20:00+08:00",
        expires_at=DAYS[1] + "T09:25:00+08:00",
        version="v2",
    )
    rows.append(update)
    with pytest.raises(PointInTimeValidationError) as exc:
        reference(tmp_path, rows).require()
    assert "paused" in set(exc.value.issues.field)


def test_suspension_after_submission_blocks_matching(tmp_path):
    rows = facts()
    update = dict(rows[0])
    update.update(
        value=True,
        effective_at=DAYS[1] + "T09:30:00.500+08:00",
        available_at=DAYS[1] + "T09:30:00.500+08:00",
        version="v2",
    )
    rows.append(update)
    result = run(tmp_path, rows=rows)
    assert result.fills.empty
    assert result.orders.last_block_reason.tolist() == ["suspended_at_match"]


@pytest.mark.parametrize(
    "mode,price,filled",
    [
        ("all_trades", 11, False),
        ("directional", 11, False),
        ("all_trades", 9, False),
        ("directional", 9, True),
    ],
)
def test_buy_limit_direction_is_independent_of_execution_protocol(tmp_path, mode, price, filled):
    result = run(tmp_path, req=request(limit_trade_mode=mode), events=[event(price=price)])
    assert (not result.fills.empty) is filled


@pytest.mark.parametrize(
    "mode,price,filled",
    [
        ("all_trades", 11, False),
        ("directional", 11, True),
        ("all_trades", 9, False),
        ("directional", 9, False),
    ],
)
def test_sell_limit_direction(tmp_path, mode, price, filled):
    result = run(
        tmp_path,
        req=request(end_time=DAYS[2], limit_trade_mode=mode),
        events=[event(), event(day=DAYS[2], code="AAA", price=price)],
    )
    sold = result.fills[result.fills.side.eq("sell")]
    assert (not sold.empty) is filled


def test_print_outside_limits_rejected_before_directional_block_can_hide_it(tmp_path):
    with pytest.raises(ValueError, match="outside approved"):
        run(tmp_path, events=[event(price=12)])


def test_raw_volume_and_lots_convert_to_adjusted_units(tmp_path):
    rows = facts()
    for row in rows:
        if row["field"] == "price_factor":
            row["value"] = 2
    result = run(
        tmp_path,
        req=request(trade_unit=100, max_participation=0.5),
        rows=rows,
        events=[event(volume=200)],
    )
    assert result.orders.requested_quantity.tolist() == [50]
    assert result.fills.quantity.tolist() == [50]
    assert result.fills.raw_quantity.tolist() == [100]
    assert result.fills.notional.tolist() == [1000]
    assert result.account.cash_end.iloc[0] == 0


def test_minimum_fee_transitions_to_ad_valorem_across_partial_prints(tmp_path):
    result = run(
        tmp_path,
        req=request(account=10000, buy_cost_rate=0.01, min_cost=5),
        events=[event(volume=20), event(time="09:30:02", volume=100, sequence=2)],
    )
    assert result.fills.cost.tolist() == [5, 7]
    assert result.orders.fee.tolist() == [12]


def test_post_open_rejects_self_asserted_daily_frame(tmp_path):
    with pytest.raises(TypeError, match="PointInTimeReference"):
        run_post_open_backtest(
            request(),
            pd.DataFrame(),
            calendar=DAYS,
            reference=pd.DataFrame(),
            trade_sources=(),
            closing_prices=pd.DataFrame(),
        )


def test_match_rejects_fact_that_expires_after_observation(tmp_path):
    rows = facts()
    for row in rows:
        if (
            row["datetime"] == DAYS[1]
            and row["instrument"] == "AAA"
            and row["field"] == "high_limit"
        ):
            row["expires_at"] = DAYS[1] + "T09:30:00.500+08:00"
    reference(tmp_path, rows).require()
    with pytest.raises(PointInTimeValidationError) as exc:
        run(tmp_path, rows=rows)
    assert exc.value.issues.field.tolist() == ["high_limit"]
    assert pd.Timestamp(exc.value.issues.consumed_at.iloc[0]) == pd.Timestamp(event()["event_at"])


def test_match_rejects_price_factor_change_inside_window(tmp_path):
    rows = facts()
    update = dict(next(row for row in rows if row["field"] == "price_factor"))
    update.update(
        value=2,
        effective_at=DAYS[1] + "T09:30:00.500+08:00",
        available_at=DAYS[1] + "T09:30:00.500+08:00",
        version="v2",
        evidence_id="factor-change",
    )
    rows.append(update)
    reference(tmp_path, rows).require()
    with pytest.raises(ValueError, match="price_factor changed inside execution window"):
        run(tmp_path, rows=rows)


def test_parquet_facts_preserve_csv_field_values_and_clocks(tmp_path):
    csv_view = reference(tmp_path)
    pinned = []
    for item in csv_view.manifest["sources"]:
        frame = pd.read_csv(item["path"], dtype={"version": str, "evidence_id": str})
        frame["value"] = frame.value.astype(str)
        path = tmp_path / (item["kind"] + ".parquet")
        frame.to_parquet(path, index=False)
        pinned.append(
            EvidenceSource(str(path), hashlib.sha256(path.read_bytes()).hexdigest(), item["kind"])
        )
    parquet_view = PointInTimeReference(csv_view.keys, tuple(pinned))
    parquet_view.require()
    for day, code in csv_view.keys.itertuples(index=False, name=None):
        clock = session_clock(day, "09:30:00")
        assert parquet_view.at(day, code, clock) == csv_view.at(day, code, clock)


def test_missing_lagged_signal_is_audited_without_using_future_scores(tmp_path):
    scores = pd.DataFrame(
        [
            {"datetime": DAYS[0], "instrument": "AAA", "score": 1},
            {"datetime": DAYS[2], "instrument": "BBB", "score": 100},
        ]
    )
    result = run(tmp_path, req=request(end_time=DAYS[2]), scores=scores)
    assert result.account.signal_present.tolist() == [True, False]
    assert result.account.signal_date.tolist() == list(pd.to_datetime(DAYS[:2]))
    assert result.manifest["signal_gap_count"] == 1
    assert result.manifest["signal_gap_execution_dates"] == [DAYS[2]]
    assert result.manifest["rebalance_anchor_date"] == DAYS[1]
    assert result.orders.execution_date.tolist() == [pd.Timestamp(DAYS[1])]
    assert result.fills.instrument.tolist() == ["AAA"]


def test_trade_source_sessions_outside_request_are_counted_not_matched(tmp_path):
    result = run(tmp_path, events=[event(), event(day=DAYS[2], code="OUTSIDE")])
    assert result.manifest["trade_scope"]["source_rows"] == 2
    assert result.manifest["trade_scope"]["requested_session_rows"] == 1
    assert result.manifest["trade_scope"]["outside_requested_session_rows"] == 1
    assert result.fills.instrument.tolist() == ["AAA"]
    with pytest.raises(ValueError, match="outside the declared reference scope"):
        run(tmp_path, events=[event(code="OUTSIDE")])


def test_st_is_audited_but_does_not_replace_approved_effective_limits(tmp_path):
    rows = facts()
    for row in rows:
        if row["field"] == "is_st":
            row["value"] = True
    # Approved limits may follow board-specific rules; a blanket ST 5% rule is invalid.
    result = run(tmp_path, rows=rows, events=[event(price=10.8)])
    assert result.fills.price_raw.tolist() == [10.8]
    assert "is_st" in result.orders.decision_evidence_ids.iloc[0]


def test_later_published_older_event_does_not_override_newer_effective_event(tmp_path):
    rows = facts()
    original = next(row for row in rows if row["field"] == "paused")
    older_revision = dict(
        original, value=True, available_at=DAYS[1] + "T09:20:00+08:00", version="v2"
    )
    newer_event = dict(
        original,
        value=False,
        effective_at=DAYS[1] + "T09:10:00+08:00",
        available_at=DAYS[1] + "T09:11:00+08:00",
        version="v3",
        evidence_id="newer-event",
    )
    rows.extend([older_revision, newer_event])
    state = reference(tmp_path, rows).at(DAYS[1], "AAA", session_clock(DAYS[1], "09:30:00"))
    assert state["paused"] is False
    assert state["evidence_ids"]["paused"] == "newer-event"


def test_selling_print_with_unfunded_minimum_fee_refuses_negative_cash(tmp_path):
    # Day1 spends the available cash. A tiny Day2 sale cannot fund its minimum fee.
    with pytest.raises(ValueError, match="sale fees exceed available cash"):
        run(
            tmp_path,
            req=request(end_time=DAYS[2], account=1005, min_cost=5, trade_unit=0.1),
            events=[event(price=10), event(day=DAYS[2], code="AAA", price=9.5, volume=0.1)],
        )


def test_daily_post_open_orders_never_sell_same_session_bought_quantity(tmp_path):
    result = run(
        tmp_path,
        req=request(end_time=DAYS[2]),
        events=[
            event(),
            event(day=DAYS[2], code="AAA"),
            event(day=DAYS[2], code="BBB", time="09:30:02"),
        ],
    )
    for _, group in result.fills.groupby(["execution_date", "instrument"]):
        assert group.side.nunique() == 1
    assert result.fills.side.tolist() == ["buy", "sell", "buy"]
    assert result.fills.execution_date.iloc[1] > result.fills.execution_date.iloc[0]


def test_expired_observation_price_does_not_invalidate_matching_state(tmp_path):
    rows = facts()
    for row in rows:
        if row["field"] == "decision_price":
            row["expires_at"] = f"{row['datetime']}T09:30:00.500+08:00"
    result = run(tmp_path, rows=rows)
    assert result.fills.quantity.sum() == 100
    assert result.orders.requested_quantity.tolist() == [100]
    # The same expired fact still cannot support a later observation.
    view = reference(tmp_path, rows)
    with pytest.raises(PointInTimeValidationError, match="decision_price"):
        view.at(DAYS[1], "AAA", session_clock(DAYS[1], "09:30:01"))


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_trade_sequences_preserve_full_uint64_identity_and_order(tmp_path, suffix):
    from factor_kernel.backtest_api.post_open import _load_trade_sources

    values = [2**64 - 1, 2**53 + 1, 2**53, 0]
    rows = pd.DataFrame([event(sequence=n) for n in values])
    path = tmp_path / ("exact_sequences" + suffix)
    if suffix == ".csv":
        rows.to_csv(path, index=False)
    else:
        rows.to_parquet(path, index=False)
    pin = EvidenceSource(str(path), hashlib.sha256(path.read_bytes()).hexdigest(), "market_trades")
    loaded, _ = _load_trade_sources((pin,))
    assert str(loaded.sequence.dtype) == "uint64"
    assert loaded.sequence.tolist() == values
    assert loaded.sort_values("sequence").sequence.tolist() == sorted(values)


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
@pytest.mark.parametrize(
    "value",
    [9007199254740992.0, "9007199254740993.0", "9e3", True, -1, 2**64, None, "１２"],
)
def test_trade_sequences_reject_inexact_or_invalid_identity(tmp_path, suffix, value):
    from factor_kernel.backtest_api.post_open import _load_trade_sources

    rows = pd.DataFrame([event(sequence=value)])
    path = tmp_path / ("bad_sequences" + suffix)
    if suffix == ".csv":
        rows.to_csv(path, index=False)
    else:
        # Preserve the invalid lexical representation when it exceeds Arrow integers.
        if isinstance(value, int) and value >= 2**64:
            rows["sequence"] = str(value)
        rows.to_parquet(path, index=False)
    pin = EvidenceSource(str(path), hashlib.sha256(path.read_bytes()).hexdigest(), "market_trades")
    with pytest.raises(ValueError, match="sequence"):
        _load_trade_sources((pin,))
