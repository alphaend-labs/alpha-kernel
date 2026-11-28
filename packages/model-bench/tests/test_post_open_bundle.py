"""Offline producer acceptance: real values stay bound to their approved clocks."""

import hashlib
import json
import subprocess
import sys

import pandas as pd
import pytest

from factor_kernel.portfolio.pit_reference import session_clock
from model_bench.data.post_open_bundle import (
    CANDIDATE_COLUMNS,
    OPTIONAL_CANDIDATE_COLUMNS,
    build_post_open_bundle,
    normalize_wind_trades,
    select_decision_prices,
)
from repo_env import REPO_ROOT, repo_env

DAY = "2024-01-03"
CALENDAR = ["2024-01-02", DAY]
ROOT = REPO_ROOT  # scripts/ and the subprocess cwd live at the workspace root


def candidate(role="quote", event="2024-01-03T09:29:59+08:00", price=10, **updates):
    row = {
        "datetime": DAY,
        "instrument": "SH600000",
        "role": role,
        "price_raw": price,
        "event_at": event,
        "available_at": event,
        "expires_at": DAY + "T15:01:00+08:00",
        "version": "v1",
        "evidence_id": role + ":" + event,
    }
    if role == "previous_close":
        row["price_factor"] = 1.0
        row["corporate_action"] = False
    return {**row, **updates}


def keys():
    return pd.DataFrame([{"datetime": DAY, "instrument": "SH600000"}])


def select(rows, **options):
    return select_decision_prices(
        keys(),
        pd.DataFrame(rows, columns=CANDIDATE_COLUMNS + list(OPTIONAL_CANDIDATE_COLUMNS)),
        CALENDAR,
        observation_time="09:30:00",
        **options,
    )


@pytest.mark.spec("SPEC-0009")
def test_decision_price_uses_known_events_and_explicit_priority():
    rows = [
        candidate("previous_close", "2024-01-02T15:00:00+08:00", 9),
        candidate("auction_trade", DAY + "T09:25:00+08:00", 10),
        candidate(price=10.2),
        candidate(event=DAY + "T09:30:00+08:00", price=20),
        candidate(price=21, available_at=DAY + "T09:30:01+08:00"),
    ]
    facts, audit = select(rows, allow_previous_close=True)
    assert facts.value.tolist() == [10]
    assert audit.role.tolist() == ["auction_trade"]
    assert audit.candidate_rows.tolist() == [5]
    # Changing a future price never changes the selected fact.
    rows[-1]["price_raw"] = 30
    pd.testing.assert_frame_equal(facts, select(rows, allow_previous_close=True)[0])


@pytest.mark.parametrize(
    ("event", "expected_role", "expected_price"),
    [
        ("09:24:59.999", "quote", 10),
        ("09:25:00", "auction_trade", 9),
        ("09:29:59.999", "auction_trade", 9),
        ("09:30:00", "quote", 10),
        ("09:30:01", "quote", 10),
    ],
)
def test_auction_trade_is_limited_to_call_auction_window(event, expected_role, expected_price):
    auction = candidate("auction_trade", DAY + "T" + event + "+08:00", price=9)
    quote = candidate("quote", DAY + "T09:30:05+08:00", price=10)
    facts, audit = select_decision_prices(
        keys(), pd.DataFrame([auction, quote]), CALENDAR, observation_time="09:30:10"
    )
    assert facts.value.tolist() == [expected_price]
    assert audit.role.tolist() == [expected_role]


def test_previous_close_requires_factor_and_corporate_action_attestation():
    row = candidate("previous_close", "2024-01-02T15:00:00+08:00", 9)
    row.pop("corporate_action")
    with pytest.raises(ValueError, match="corporate_action declaration"):
        select([row], allow_previous_close=True)
    row = candidate("previous_close", "2024-01-02T15:00:00+08:00", 9)
    row.pop("price_factor")
    with pytest.raises(ValueError, match="previous_close requires an explicit price_factor"):
        select([row], allow_previous_close=True)
    row = candidate("previous_close", "2024-01-02T15:00:00+08:00", 9)
    row["corporate_action"] = True
    facts, audit = select([row], allow_previous_close=True)
    assert facts.value.tolist() == [9]
    assert audit.corporate_action_review.tolist() == ["required"]


@pytest.mark.parametrize(
    ("factor", "corporate_action", "reason"),
    [
        (2.0, False, "previous_close_price_factor_mismatch"),
        (1.0, True, "previous_close_corporate_action_review_required"),
        (1.0, False, None),
    ],
)
def test_build_rejects_unverified_previous_close_corporate_action_basis(
    tmp_path, factor, corporate_action, reason
):
    plan = make_plan(tmp_path)
    data = json.loads(plan.read_text())
    decision = candidate(
        "previous_close",
        "2024-01-02T15:00:00+08:00",
        9,
        price_factor=factor,
        corporate_action=corporate_action,
    )
    path = tmp_path / "decision.csv"
    pd.DataFrame([decision]).to_csv(path, index=False)
    data["decision_price_sources"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    data["decision_price_policy"]["allow_previous_close"] = True
    plan.write_text(json.dumps(data))
    manifest = build_post_open_bundle(plan, tmp_path / "previous-close-rejected")
    if reason is None:
        assert manifest["phase"] == "bundle_ready"
        return
    assert manifest["phase"] == "rejected"
    assert (
        reason
        in pd.read_parquet(
            tmp_path / "previous-close-rejected" / "pit_issues.parquet"
        ).reason.tolist()
    )


def test_paused_key_needs_no_factor_for_unused_previous_close(tmp_path):
    plan = make_plan(tmp_path)
    data = json.loads(plan.read_text())
    status_path = tmp_path / "status.csv"
    status = pd.read_csv(status_path)
    status.loc[status.field.eq("paused"), "value"] = True
    status = status.loc[~status.field.eq("price_factor")]
    status.to_csv(status_path, index=False)
    data["reference_sources"][0]["sha256"] = hashlib.sha256(status_path.read_bytes()).hexdigest()
    decision_path = tmp_path / "decision.csv"
    pd.DataFrame([candidate("previous_close", "2024-01-02T15:00:00+08:00", 9)]).to_csv(
        decision_path, index=False
    )
    data["decision_price_sources"][0]["sha256"] = hashlib.sha256(
        decision_path.read_bytes()
    ).hexdigest()
    data["decision_price_policy"]["allow_previous_close"] = True
    plan.write_text(json.dumps(data))
    assert build_post_open_bundle(plan, tmp_path / "paused-built")["phase"] == "bundle_ready"


def test_previous_close_is_opt_in_and_exactly_previous_session():
    row = candidate("previous_close", "2024-01-02T15:00:00+08:00", 9)
    assert select([row])[0].empty
    facts, _ = select([row], allow_previous_close=True)
    assert facts.value.tolist() == [9]
    stale = candidate("previous_close", "2024-01-01T15:00:00+08:00", 8)
    assert select([stale], allow_previous_close=True)[0].empty
    with pytest.raises(ValueError, match="boolean"):
        select([row], allow_previous_close="true")


def test_unknown_or_ambiguous_decision_price_is_not_filled_from_daily_open():
    assert select([])[0].empty
    row = candidate()
    facts, audit = select([row, {**row, "price_raw": 11, "evidence_id": "other"}])
    assert facts.empty
    assert audit.status.tolist() == ["ambiguous_decision_price"]
    with pytest.raises(ValueError, match="role"):
        select([candidate("daily_open")])
    with pytest.raises(ValueError, match="availability"):
        select([candidate(available_at=DAY + "T09:29:58+08:00")])


def wind_rows(**updates):
    event = pd.Timestamp(DAY + "T09:30:01+08:00")
    row = {
        "wind_code": "600000.SH",
        "trade_date": DAY,
        "raw_time": 93001000,
        "timestamp_ms": event.value // 1000000,
        "trade_id": 2**53 + 1,
        "price": 100000,
        "volume": 1000,
        "kind": "trade",
        "time_invalid": False,
    }
    return pd.DataFrame([{**row, **updates}])


def witnesses(**updates):
    row = {
        "datetime": DAY,
        "instrument": "SH600000",
        "event_at": DAY + "T09:30:01+08:00",
        "sequence": 2**53 + 1,
        "available_at": DAY + "T09:30:01+08:00",
        "evidence_id": "approved-witness",
    }
    return pd.DataFrame([{**row, **updates}])


def test_wind_units_sequence_and_explicit_availability_witness():
    trades, issues = normalize_wind_trades(wind_rows(), witnesses())
    assert issues.empty
    assert int(trades.sequence.iloc[0]) == 2**53 + 1
    assert trades.price_raw.tolist() == [10]
    assert trades.volume_raw.tolist() == [1000]
    assert trades.event_at.iloc[0] == session_clock(DAY, "09:30:01")
    late, _ = normalize_wind_trades(
        wind_rows(),
        witnesses(available_at=DAY + "T09:30:02+08:00"),
    )
    assert late.available_at.iloc[0] > late.event_at.iloc[0]
    empty = witnesses().iloc[:0]
    rejected, issues = normalize_wind_trades(wind_rows(), empty)
    assert rejected.empty
    assert issues.reason.tolist() == ["no_approved_trade_availability_witness"]


@pytest.mark.parametrize(
    "updates",
    [
        {"trade_id": float(2**53 + 1)},
        {"trade_id": "9e3"},
        {"raw_time": 93002000},
        {"time_invalid": True},
        {"price": 0},
        {"timestamp_ms": 0},
    ],
)
def test_wind_rejects_lossy_sequence_invalid_clocks_and_prices(updates):
    with pytest.raises(ValueError):
        normalize_wind_trades(wind_rows(**updates), witnesses())


def make_plan(tmp_path, *, missing_status=False, wind=False, with_witness=True):
    def save(name, data):
        path = tmp_path / name
        pd.DataFrame(data).to_csv(path, index=False)
        return {"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    facts = []
    for field, value in {
        "paused": False,
        "is_st": False,
        "limit_exempt": False,
        "high_limit": 11,
        "low_limit": 9,
        "price_factor": 1,
    }.items():
        facts.append(
            {
                "datetime": DAY,
                "instrument": "SH600000",
                "field": field,
                "value": value,
                "effective_at": DAY + "T09:00:00+08:00",
                "available_at": DAY + "T09:00:00+08:00",
                "expires_at": DAY + "T15:01:00+08:00",
                "version": "v1",
                "evidence_id": field,
            }
        )
    reference = save("status.csv", facts)
    decision = save("decision.csv", [candidate(expires_at=DAY + "T09:30:00.500+08:00")])
    if wind:
        trade = save("trades.csv", wind_rows())
        trade.update(format="wind_l2")
        if with_witness:
            trade["availability"] = save("availability.csv", witnesses())
    else:
        trade = save(
            "trades.csv",
            [
                {
                    "datetime": DAY,
                    "instrument": "SH600000",
                    "event_at": DAY + "T09:30:01+08:00",
                    "available_at": DAY + "T09:30:01+08:00",
                    "sequence": 1,
                    "price_raw": 10,
                    "volume_raw": 1000,
                }
            ],
        )
    plan = {
        "artifact_spec": "post_open_build_plan/v1",
        "evidence_class": "synthetic",
        "request": {
            "start_time": DAY,
            "end_time": DAY,
            "account": 1000,
            "trade_unit": 1,
            "max_participation": 1,
            "buy_cost_rate": 0,
            "sell_cost_rate": 0,
            "min_cost": 0,
            "slippage_bps": 0,
            "strategy": {"topk": 1, "n_drop": 1, "risk_degree": 1},
        },
        "execution_keys": save("keys.csv", keys()),
        "calendar": save("calendar.csv", [{"datetime": d} for d in CALENDAR]),
        "signal": save(
            "signal.csv",
            [
                {
                    "datetime": CALENDAR[0],
                    "instrument": "SH600000",
                    "score": 1,
                }
            ],
        ),
        "closing_prices": save(
            "closes.csv",
            [
                {
                    "datetime": DAY,
                    "instrument": "SH600000",
                    "close": 11,
                }
            ],
        ),
        "reference_sources": []
        if missing_status
        else [{**reference, "kind": "versioned_reference"}],
        "decision_price_sources": [{**decision, "kind": "decision_price_candidates"}],
        "decision_price_policy": {"allow_previous_close": False},
        "trade_sources": [{**trade, "kind": "market_trades"}],
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path


@pytest.mark.parametrize("wind", [False, True])
def test_build_then_replay_uses_only_snapshot_bytes_and_expiring_sizing_mark(tmp_path, wind):
    plan = make_plan(tmp_path, wind=wind)
    out = tmp_path / "built"
    manifest = build_post_open_bundle(plan, out)
    assert manifest["phase"] == "bundle_ready"
    assert manifest["evidence_class"] == "synthetic"
    assert manifest["strict_replay_completed"] is False
    assert manifest["trade_coverage_verified"] is False
    for source in tmp_path.glob("*.csv"):
        source.write_text("changed-after-build")
    replay = tmp_path / "replay"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/replay_post_open.py"),
            "--bundle",
            str(out / "bundle.json"),
            "--out",
            str(replay),
        ],
        cwd=ROOT,
        env=repo_env(),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert pd.read_parquet(replay / "fills.parquet").quantity.sum() == 100
    assert pd.read_parquet(replay / "orders.parquet").requested_quantity.tolist() == [100]
    replay_manifest = json.loads((replay / "manifest.json").read_text())
    assert replay_manifest["strict_replay_completed"]
    assert replay_manifest["evidence_class"] == "synthetic"
    assert replay_manifest["input_producer"]["provenance"]["evidence_class"] == "synthetic"
    assert json.loads((replay / "preflight.json").read_text())["evidence_class"] == "synthetic"
    assert replay_manifest["input_producer"]["provenance"]["decision_price_policy"]["priority"] == [
        "auction_trade",
        "quote",
        "previous_close",
    ]
    before = (out / "build_manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        build_post_open_bundle(plan, out)
    assert (out / "build_manifest.json").read_bytes() == before


def test_rejected_build_keeps_status_and_trade_gaps_without_bundle(tmp_path):
    plan = make_plan(tmp_path, missing_status=True, wind=True, with_witness=False)
    out = tmp_path / "rejected"
    manifest = build_post_open_bundle(plan, out)
    assert manifest["phase"] == "rejected"
    assert manifest["execution_key_count"] == 1
    assert manifest["pit_issue_count"] == 3
    assert manifest["trade_issue_count"] == 1
    assert not (out / "bundle.json").exists()
    assert set(pd.read_parquet(out / "pit_issues.parquet").field) == {
        "paused",
        "is_st",
        "limit_exempt",
    }
    assert len(pd.read_parquet(out / "decision_price_audit.parquet")) == 1
    assert len(pd.read_parquet(out / "trade_issues.parquet")) == 1


def test_build_rejects_tampering_with_loading_failure_manifest(tmp_path):
    plan = make_plan(tmp_path)
    (tmp_path / "signal.csv").write_text("tampered")
    out = tmp_path / "bad"
    with pytest.raises(ValueError, match="SHA-256"):
        build_post_open_bundle(plan, out)
    manifest = json.loads((out / "build_manifest.json").read_text())
    assert manifest["phase"] == "failed"
    assert not manifest["strict_replay_completed"]
    assert not (out / "bundle.json").exists()


def test_build_cli_distinguishes_ready_and_rejected(tmp_path):
    plan = make_plan(tmp_path, missing_status=True)
    out = tmp_path / "cli-rejected"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/build_post_open_bundle.py"),
            "--plan",
            str(plan),
            "--out",
            str(out),
        ],
        cwd=ROOT,
        env=repo_env(),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2, result.stderr
    assert json.loads(result.stdout)["phase"] == "rejected"


def test_replay_rejects_changed_producer_policy(tmp_path):
    plan = make_plan(tmp_path)
    out = tmp_path / "built"
    build_post_open_bundle(plan, out)
    (out / "producer_provenance.json").write_text("tampered")
    replay = tmp_path / "failed-replay"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/replay_post_open.py"),
            "--bundle",
            str(out / "bundle.json"),
            "--out",
            str(replay),
        ],
        cwd=ROOT,
        env=repo_env(),
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "provenance SHA-256" in result.stderr
    assert not (replay / "orders.parquet").exists()


@pytest.mark.parametrize("sequence", [str(2**53 + 1), str(2**64 - 1)])
def test_canonical_bundle_keeps_exact_large_sequence(tmp_path, sequence):
    from factor_kernel.backtest_api.post_open import _load_trade_sources
    from factor_kernel.portfolio.pit_reference import EvidenceSource

    plan = make_plan(tmp_path)
    data = json.loads(plan.read_text())
    path = tmp_path / "trades.csv"
    path.write_text(path.read_text().replace(",1,10,1000", f",{sequence},10,1000"))
    data["trade_sources"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    plan.write_text(json.dumps(data))
    out = tmp_path / "exact-built"
    assert build_post_open_bundle(plan, out)["phase"] == "bundle_ready"
    bundle = json.loads((out / "bundle.json").read_text())
    pin = bundle["trade_sources"][0]
    loaded, _ = _load_trade_sources(
        (EvidenceSource(str(out / pin["path"]), pin["sha256"], pin["kind"]),)
    )
    assert loaded.sequence.tolist() == [int(sequence)]


@pytest.mark.parametrize("sequence", ["9007199254740993.0", "9e3", "True", "-1", str(2**64)])
def test_canonical_bundle_fails_before_readiness_for_invalid_sequence(tmp_path, sequence):
    plan = make_plan(tmp_path)
    data = json.loads(plan.read_text())
    path = tmp_path / "trades.csv"
    path.write_text(path.read_text().replace(",1,10,1000", f",{sequence},10,1000"))
    data["trade_sources"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    plan.write_text(json.dumps(data))
    out = tmp_path / "invalid-built"
    with pytest.raises(ValueError, match="sequence"):
        build_post_open_bundle(plan, out)
    manifest = json.loads((out / "build_manifest.json").read_text())
    assert manifest["phase"] == "failed"
    assert not manifest["strict_replay_completed"]
    assert not (out / "bundle.json").exists()


def test_build_rejects_unknown_evidence_class(tmp_path):
    plan = make_plan(tmp_path)
    data = json.loads(plan.read_text())
    data["evidence_class"] = "verified"
    plan.write_text(json.dumps(data))
    out = tmp_path / "invalid-class"
    with pytest.raises(ValueError, match="evidence_class"):
        build_post_open_bundle(plan, out)
    assert json.loads((out / "build_manifest.json").read_text())["phase"] == "failed"
    assert not (out / "bundle.json").exists()


def test_replay_rejects_evidence_class_changed_from_pinned_producer(tmp_path):
    plan = make_plan(tmp_path)
    out = tmp_path / "built"
    build_post_open_bundle(plan, out)
    bundle_path = out / "bundle.json"
    bundle = json.loads(bundle_path.read_text())
    bundle["evidence_class"] = "historical"
    bundle_path.write_text(json.dumps(bundle))
    replay = tmp_path / "mismatched-class"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/replay_post_open.py"),
            "--bundle",
            str(bundle_path),
            "--out",
            str(replay),
        ],
        cwd=ROOT,
        env=repo_env(),
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "evidence_class disagrees" in result.stderr
    assert not (replay / "orders.parquet").exists()


@pytest.mark.parametrize("new_event", [False, True])
@pytest.mark.parametrize("role", ["auction_trade", "quote", "previous_close"])
def test_expired_latest_price_never_resurrects_old_event_or_revision(role, new_event):
    day = CALENDAR[0] if role == "previous_close" else DAY
    old_event = day + "T15:00:00+08:00" if role == "previous_close" else day + "T09:25:00+08:00"
    old = candidate(role, old_event, 10)
    new = {
        **old,
        "event_at": day + "T15:00:01+08:00"
        if new_event and role == "previous_close"
        else day + "T09:26:00+08:00"
        if new_event
        else old_event,
        "available_at": DAY + "T09:27:00+08:00",
        "expires_at": DAY + "T09:28:00+08:00",
        "version": "v2",
        "evidence_id": "withdrawn-v2",
        "price_raw": 11,
    }
    facts, audit = select([old, new], allow_previous_close=True)
    assert facts.empty
    assert audit.status.tolist() == ["expired_decision_price"]
    # A revision not yet available at observation must not hide the known price.
    new["available_at"] = DAY + "T09:31:00+08:00"
    new["expires_at"] = DAY + "T15:01:00+08:00"
    assert select([old, new], allow_previous_close=True)[0].value.tolist() == [10]


def test_expired_preferred_price_does_not_silently_fall_through_to_quote():
    rows = [
        candidate("auction_trade", DAY + "T09:25:00+08:00", expires_at=DAY + "T09:29:00+08:00"),
        candidate("quote", DAY + "T09:29:59+08:00", price=12),
    ]
    facts, audit = select(rows)
    assert facts.empty
    assert audit.status.tolist() == ["expired_decision_price"]


def test_build_rejects_expired_latest_decision_revision_without_old_price_fallback(tmp_path):
    plan = make_plan(tmp_path)
    data = json.loads(plan.read_text())
    old = candidate("auction_trade", DAY + "T09:25:00+08:00")
    new = {
        **old,
        "available_at": DAY + "T09:26:00+08:00",
        "expires_at": DAY + "T09:27:00+08:00",
        "version": "v2",
        "evidence_id": "v2",
        "price_raw": 11,
    }
    path = tmp_path / "decision.csv"
    pd.DataFrame([old, new]).to_csv(path, index=False)
    data["decision_price_sources"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    plan.write_text(json.dumps(data))
    out = tmp_path / "expired-rejected"
    manifest = build_post_open_bundle(plan, out)
    assert manifest["phase"] == "rejected"
    assert manifest["pit_issue_count"] == 1
    assert pd.read_parquet(out / "pit_issues.parquet").field.tolist() == ["decision_price"]
    assert pd.read_parquet(out / "decision_price_audit.parquet").status.tolist() == [
        "expired_decision_price"
    ]
    assert not (out / "bundle.json").exists()


def test_candidate_instruments_normalize_before_grouping_and_audit():
    old = candidate(event=DAY + "T09:29:58+08:00", price=9)
    new = candidate(instrument=" SH600000 ")
    facts, audit = select([old, new])
    assert facts.value.tolist() == [10]
    assert audit.candidate_rows.tolist() == [2]
    assert audit.status.tolist() == ["selected"]
    # Equivalent logical keys still participate in same-clock ambiguity checks.
    facts, audit = select([candidate(), new])
    assert facts.empty
    assert audit.candidate_rows.tolist() == [2]
    assert audit.status.tolist() == ["ambiguous_decision_price"]


@pytest.mark.parametrize("kind", ["TRADE", "trade ", "quote", "", None])
def test_nonempty_wind_source_without_exact_trade_kind_is_a_format_error(kind):
    with pytest.raises(ValueError, match="no exact kind=trade"):
        normalize_wind_trades(wind_rows(kind=kind), witnesses().iloc[:0])


def test_wind_mixed_stream_filters_non_trades_but_explicit_empty_source_is_supported():
    raw = pd.concat([wind_rows(), wind_rows(kind="order")], ignore_index=True)
    trades, issues = normalize_wind_trades(raw, witnesses())
    assert len(trades) == 1
    assert issues.empty
    trades, issues = normalize_wind_trades(wind_rows().iloc[:0], witnesses().iloc[:0])
    assert trades.empty
    assert issues.empty
