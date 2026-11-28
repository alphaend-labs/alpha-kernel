"""Build immutable post-open inputs from approved offline facts.

This producer checks identities and clocks; source approval remains the caller's
responsibility. Current daily tables and ingestion times are never promoted to
historical availability. A rejected build retains diagnostics and has no bundle.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_kernel.backtest_api import PostOpenBacktestRequest, TopkDropoutStrategySpec
from factor_kernel.backtest_api.post_open import _load_trade_sources
from factor_kernel.backtest_api.runner import normalize_score_artifact
from factor_kernel.portfolio.pit_reference import (
    COLUMNS,
    EvidenceSource,
    PointInTimeReference,
    PointInTimeValidationError,
    aware_times,
    daily_keys,
    session_clock,
)
from model_bench.core.symbols import convert_symbol_series

KEY = ["datetime", "instrument"]
TRADE_COLUMNS = [
    *KEY,
    "event_at",
    "available_at",
    "sequence",
    "price_raw",
    "volume_raw",
]
CANDIDATE_COLUMNS = [
    *KEY,
    "role",
    "price_raw",
    "event_at",
    "available_at",
    "expires_at",
    "version",
    "evidence_id",
]
OPTIONAL_CANDIDATE_COLUMNS = ("price_factor", "corporate_action")
DECISION_ROLES = ("auction_trade", "quote", "previous_close")


def _read_frame(payload: bytes, suffix: str) -> pd.DataFrame:
    if suffix == ".csv":
        # Preserve exchange sequence integers, including those above 2**53.
        return pd.read_csv(
            io.BytesIO(payload),
            dtype={
                "trade_id": "string",
                "sequence": "string",
                "timestamp_ms": "string",
                "raw_time": "string",
                "price": "string",
                "volume": "string",
                "version": "string",
                "evidence_id": "string",
            },
        )
    if suffix == ".parquet":
        return pd.read_parquet(io.BytesIO(payload))
    raise ValueError("pinned inputs must be CSV or Parquet")


def _ints(values: pd.Series, label: str) -> pd.Series:
    def parse(value: Any) -> int:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{label} must be exact unsigned integers")
        if isinstance(value, Integral):
            number = int(value)
        elif isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
            number = int(value)
        else:
            raise ValueError(f"{label} must be exact unsigned integers, never floats")
        if not 0 <= number <= 2**64 - 1:
            raise ValueError(f"{label} is outside UInt64")
        return number

    return values.map(parse).astype("uint64")


def select_decision_prices(
    keys: pd.DataFrame,
    candidates: pd.DataFrame,
    calendar: list[str],
    *,
    observation_time: str,
    allow_previous_close: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Freeze sizing marks, prioritizing auction, quote, then opt-in prior close.

    Same-day events must be strictly before observation; previous close must come
    from exactly the preceding session. Every candidate carries its own explicit
    availability and expiry. Future or stale rows never become decision facts.
    """
    keys = daily_keys(keys)
    sessions = pd.DatetimeIndex(pd.to_datetime(calendar))
    if sessions.empty or sessions.has_duplicates or not sessions.is_monotonic_increasing:
        raise ValueError("calendar must be unique and strictly increasing")
    for day in sessions:
        session_clock(day, observation_time)
    if not isinstance(allow_previous_close, bool):
        raise ValueError("allow_previous_close must be a boolean")
    if missing := set(CANDIDATE_COLUMNS) - set(candidates):
        raise ValueError(f"decision candidates missing columns: {sorted(missing)}")
    optional = [column for column in OPTIONAL_CANDIDATE_COLUMNS if column in candidates]
    data = candidates[CANDIDATE_COLUMNS + optional].copy()
    data["datetime"] = pd.to_datetime(data.datetime, errors="raise")
    if (
        data.instrument.isna().any()
        or not data.instrument.map(lambda x: isinstance(x, str) and bool(x.strip())).all()
    ):
        raise ValueError("candidate instruments must be nonempty strings")
    data["instrument"] = data.instrument.str.strip()
    if not data.empty:
        daily_keys(data[KEY].drop_duplicates())
    if not data.role.isin(DECISION_ROLES).all():
        raise ValueError("unknown decision price role")
    for name in ("event_at", "available_at", "expires_at"):
        data[name] = aware_times(data[name], name)
    if (data.available_at < data.event_at).any() or (data.expires_at <= data.event_at).any():
        raise ValueError("candidate availability/expiry contradict event clock")
    data["price_raw"] = pd.to_numeric(data.price_raw, errors="raise")
    if not np.isfinite(data.price_raw).all() or (data.price_raw <= 0).any():
        raise ValueError("candidate price must be positive and finite")
    if "price_factor" in data:
        factors = pd.to_numeric(data["price_factor"], errors="coerce")
        if (
            factors.notna().any()
            and (~np.isfinite(factors.dropna()) | factors.dropna().le(0)).any()
        ):
            raise ValueError("candidate price_factor must be positive and finite")
        data["price_factor"] = factors
    if "corporate_action" in data:
        if (
            not data["corporate_action"]
            .dropna()
            .map(lambda value: isinstance(value, (bool, np.bool_)))
            .all()
        ):
            raise ValueError("candidate corporate_action must be an explicit boolean")
    previous = data[data.role.eq("previous_close")]
    if not previous.empty:
        if "price_factor" not in data or previous.price_factor.isna().any():
            raise ValueError(
                "previous_close requires an explicit price_factor in the same unit as the price"
            )
        if "corporate_action" not in data or previous.corporate_action.isna().any():
            raise ValueError("previous_close requires an explicit corporate_action declaration")
    for name in ("version", "evidence_id"):
        if not data[name].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
            raise ValueError(f"candidate {name} must be nonempty")
    groups = {key: group for key, group in data.groupby(KEY, sort=False)}
    facts, audit = [], []
    for day, code in keys.itertuples(index=False, name=None):
        if day not in sessions:
            raise ValueError("execution key absent from calendar")
        observation = session_clock(day, observation_time)
        candidate = groups.get((day, code), data.iloc[:0])
        # Resolve the known event/revision chain before checking expiry. Filtering
        # expiry first would resurrect an older price after its replacement expired.
        eligible = candidate[candidate.available_at <= observation]
        selected = None
        reason = "no_eligible_decision_price"
        for role in DECISION_ROLES:
            if role == "previous_close" and not allow_previous_close:
                continue
            rows = eligible[eligible.role.eq(role)]
            if role == "previous_close":
                offset = sessions.get_loc(day)
                if offset == 0:
                    continue
                expected_day = sessions[offset - 1]
                rows = rows[
                    rows.event_at.dt.tz_convert("Asia/Shanghai")
                    .dt.tz_localize(None)
                    .dt.normalize()
                    .eq(expected_day)
                ]
            else:
                rows = rows[
                    rows.event_at.dt.tz_convert("Asia/Shanghai")
                    .dt.tz_localize(None)
                    .dt.normalize()
                    .eq(day)
                    & rows.event_at.lt(observation)
                ]
                if role == "auction_trade":
                    rows = rows[
                        rows.event_at.ge(session_clock(day, "09:25:00"))
                        & rows.event_at.lt(session_clock(day, "09:30:00"))
                    ]
            if rows.empty:
                continue
            rows = rows.sort_values(["event_at", "available_at"])
            latest = rows.iloc[-1]
            tied = rows[
                rows.event_at.eq(latest.event_at) & rows.available_at.eq(latest.available_at)
            ]
            if len(tied) != 1:
                reason = "ambiguous_decision_price"
            elif latest.expires_at <= observation:
                reason = "expired_decision_price"
            else:
                selected = latest
            break
        record = {
            "datetime": day,
            "instrument": code,
            "candidate_rows": len(candidate),
            "status": reason,
            "role": None,
            "price_raw": np.nan,
            "evidence_id": None,
            "price_factor": np.nan,
            "corporate_action_status": None,
            "corporate_action_review": "not_applicable",
        }
        if selected is not None:
            facts.append(
                {
                    "datetime": day,
                    "instrument": code,
                    "field": "decision_price",
                    "value": selected.price_raw,
                    "effective_at": selected.event_at,
                    "expires_at": selected.expires_at,
                    "available_at": selected.available_at,
                    "version": selected.version,
                    "evidence_id": selected.evidence_id,
                }
            )
            record.update(
                status="selected",
                role=selected.role,
                price_raw=selected.price_raw,
                evidence_id=selected.evidence_id,
            )
            if selected.role == "previous_close":
                record["price_factor"] = selected.price_factor
                declared = bool(selected.corporate_action)
                record["corporate_action_status"] = "present" if declared else "none"
                record["corporate_action_review"] = "required" if declared else "attested_none"
        audit.append(record)
    return pd.DataFrame(facts, columns=COLUMNS), pd.DataFrame(audit)


def normalize_wind_trades(
    raw: pd.DataFrame,
    availability: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize Wind trades with separate approved availability witnesses.

    timestamp_ms is Unix milliseconds; trade_id is the exact exchange sequence.
    A source with only event time cannot establish available_at. Missing witnesses
    are returned as issues, never filled from event_at or ingested_at.
    """
    required = {
        "wind_code",
        "trade_date",
        "timestamp_ms",
        "raw_time",
        "trade_id",
        "price",
        "volume",
        "kind",
        "time_invalid",
    }
    if missing := required - set(raw):
        raise ValueError(f"Wind source missing columns: {sorted(missing)}")
    data = raw.loc[raw.kind.eq("trade")].copy()
    if not raw.empty and data.empty:
        raise ValueError(
            "nonempty Wind source contains no exact kind=trade rows; use explicit empty trade coverage"
        )
    if not data.time_invalid.map(lambda x: isinstance(x, (bool, np.bool_)) and not bool(x)).all():
        raise ValueError("Wind trade time_invalid must be explicitly false")
    data["instrument"] = convert_symbol_series(data.wind_code, target="qlib", errors="raise")
    data["datetime"] = pd.to_datetime(data.trade_date, errors="raise")
    if not data.empty:
        daily_keys(data[KEY].drop_duplicates())
    data["sequence"] = _ints(data.trade_id, "trade_id")
    millis = _ints(data.timestamp_ms, "timestamp_ms")
    data["event_at"] = pd.to_datetime(millis, unit="ms", utc=True)
    local = data.event_at.dt.tz_convert("Asia/Shanghai")
    if not local.dt.tz_localize(None).dt.normalize().eq(data.datetime).all():
        raise ValueError("Wind timestamp/session mismatch")
    raw_clock = (
        local.dt.hour * 10000000
        + local.dt.minute * 100000
        + local.dt.second * 1000
        + local.dt.microsecond // 1000
    )
    if not _ints(data.raw_time, "raw_time").eq(raw_clock).all():
        raise ValueError("Wind raw_time/timestamp_ms mismatch")
    price = _ints(data.price, "price")
    if price.eq(0).any():
        raise ValueError("Wind trade price must be positive")
    data["price_raw"] = price.astype(float) / 10000
    data["volume_raw"] = _ints(data.volume, "volume")
    identity = [*KEY, "event_at", "sequence"]
    if data.duplicated(identity).any():
        raise ValueError("duplicate Wind trade event identity")
    if not set([*identity, "available_at", "evidence_id"]).issubset(availability):
        raise ValueError("availability witnesses require event identity, available_at, evidence_id")
    witnesses = availability[[*identity, "available_at", "evidence_id"]].copy()
    witnesses["datetime"] = pd.to_datetime(witnesses.datetime, errors="raise")
    witnesses["event_at"] = aware_times(witnesses.event_at, "event_at")
    witnesses["available_at"] = aware_times(witnesses.available_at, "available_at")
    witnesses["sequence"] = _ints(witnesses.sequence, "sequence")
    if witnesses.duplicated(identity).any():
        raise ValueError("duplicate trade availability witness")
    if not witnesses.evidence_id.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("availability witness requires evidence_id")
    if (witnesses.available_at < witnesses.event_at).any():
        raise ValueError("trade availability precedes event")
    joined = data[identity + ["price_raw", "volume_raw"]].merge(
        witnesses,
        on=identity,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if joined._merge.eq("right_only").any():
        raise ValueError("trade availability witness outside raw event scope")
    missing = joined._merge.eq("left_only")
    issues = joined.loc[missing, identity].copy()
    issues["field"] = "trade_available_at"
    issues["reason"] = "no_approved_trade_availability_witness"
    normalized = (
        joined.loc[~missing, TRADE_COLUMNS]
        .sort_values(
            ["event_at", "instrument", "sequence"],
            kind="stable",
        )
        .reset_index(drop=True)
    )
    return normalized, issues


def build_post_open_bundle(plan_path: Path, output: Path) -> dict[str, Any]:
    """Snapshot a pinned build plan and retain all diagnostics before replay.

    Output must not exist. Only successful field/trade preflight emits bundle.json;
    audit/build success never asserts strict_replay_completed.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    provenance: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {
        "artifact_spec": "post_open_bundle_build/v1",
        "phase": "loading",
        "strict_replay_completed": False,
        "system_reception_verified": False,
        "trade_coverage_verified": False,
        "trust_boundary": "caller approves producers; hashes do not authenticate availability",
    }

    def write_manifest() -> None:
        path = output / "build_manifest.json"
        pending = output / "build_manifest.json.tmp"
        pending.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str))
        pending.replace(path)

    def snapshot(spec: dict, label: str) -> tuple[pd.DataFrame, dict]:
        path = (Path(plan_path).resolve().parent / spec["path"]).resolve()
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != spec["sha256"]:
            raise ValueError(f"input SHA-256 mismatch: {label}")
        frame = _read_frame(payload, path.suffix)
        name = f"input_{len(provenance):03d}{path.suffix}"
        (output / name).write_bytes(payload)
        entry = {
            "label": label,
            "source_path": str(path),
            "sha256": digest,
            "rows": len(frame),
            "snapshot": name,
        }
        provenance.append(entry)
        return frame, {"path": name, "sha256": digest}

    def generated(frame: pd.DataFrame, name: str) -> dict:
        path = output / name
        frame.to_parquet(path, index=False)
        return {"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    write_manifest()
    try:
        raw = Path(plan_path).read_bytes()
        (output / "build_plan.json").write_bytes(raw)
        manifest["plan_sha256"] = hashlib.sha256(raw).hexdigest()
        plan = json.loads(raw)
        allowed = {
            "artifact_spec",
            "evidence_class",
            "request",
            "execution_keys",
            "calendar",
            "signal",
            "closing_prices",
            "reference_sources",
            "decision_price_sources",
            "trade_sources",
            "decision_price_policy",
        }
        if set(plan) - allowed or plan.get("artifact_spec") != "post_open_build_plan/v1":
            raise ValueError("unknown build plan fields or artifact_spec")
        evidence_class = plan.get("evidence_class", "unspecified")
        if evidence_class not in ("synthetic", "historical", "unspecified"):
            raise ValueError("unknown evidence_class")
        manifest["evidence_class"] = evidence_class
        config = dict(plan["request"])
        config["strategy"] = TopkDropoutStrategySpec(**config["strategy"])
        request = PostOpenBacktestRequest(**config)
        keys, key_pin = snapshot(plan["execution_keys"], "execution_keys")
        keys = daily_keys(keys)
        calendar_frame, calendar_pin = snapshot(plan["calendar"], "calendar")
        sessions = pd.DatetimeIndex(pd.to_datetime(calendar_frame["datetime"], errors="raise"))
        if sessions.empty or sessions.has_duplicates or not sessions.is_monotonic_increasing:
            raise ValueError("calendar must be unique and strictly increasing")
        for day in sessions:
            session_clock(day, request.observation_time)
        days = sessions[
            (sessions >= pd.Timestamp(request.start_time))
            & (sessions <= pd.Timestamp(request.end_time))
        ]
        if days.empty or sessions.get_loc(days[0]) < request.signal_lag_sessions:
            raise ValueError("calendar lacks execution days or signal warmup")
        if not set(days).issubset(set(keys.datetime)) or not keys.datetime.isin(days).all():
            raise ValueError(
                "build execution keys must retain every requested session, without other sessions"
            )
        scores, score_pin = snapshot(plan["signal"], "signal")
        scores = normalize_score_artifact(scores)
        if not scores.datetime.isin(sessions).all() or not np.isfinite(scores.score).all():
            raise ValueError("signals must have finite scores on declared calendar")
        keyset = set(keys.itertuples(index=False, name=None))
        # Verify each lagged score candidate and held universe against the declared denominator.
        for day in days:
            prior = sessions[sessions.get_loc(day) - request.signal_lag_sessions]
            candidates = scores.loc[scores.datetime.eq(prior), "instrument"]
            if any((day, code) not in keyset for code in candidates):
                raise ValueError("lagged signal candidates absent from declared execution keys")
        closes, close_pin = snapshot(plan["closing_prices"], "closing_prices")
        close_keys = daily_keys(closes)
        if set(close_keys.itertuples(index=False, name=None)) != keyset:
            raise ValueError("closing prices must cover exactly the build execution keys")
        close_values = pd.to_numeric(closes["close"], errors="raise")
        if not np.isfinite(close_values).all() or (close_values <= 0).any():
            raise ValueError("closing prices must be positive finite adjusted-unit values")
        refs = []
        for spec in plan.get("reference_sources", []):
            frame, pin = snapshot(spec, "reference_source")
            if "field" in frame and frame.field.eq("decision_price").any():
                raise ValueError("decision_price must use the explicit candidate selection policy")
            refs.append({**pin, "kind": spec["kind"]})
        candidate_frames = []
        for spec in plan.get("decision_price_sources", []):
            if spec.get("kind") != "decision_price_candidates":
                raise ValueError("decision price sources require kind=decision_price_candidates")
            frame, _ = snapshot(spec, "decision_price_source")
            candidate_frames.append(frame)
        candidates = (
            pd.concat(candidate_frames, ignore_index=True)
            if candidate_frames
            else pd.DataFrame(columns=CANDIDATE_COLUMNS)
        )
        policy = plan.get("decision_price_policy", {})
        if set(policy) - {"allow_previous_close"}:
            raise ValueError("unknown decision price policy fields")
        prices, selection = select_decision_prices(
            keys,
            candidates,
            sessions.strftime("%Y-%m-%d").tolist(),
            observation_time=request.observation_time,
            **policy,
        )
        selection.to_parquet(output / "decision_price_audit.parquet", index=False)
        if not prices.empty:
            refs.append({**generated(prices, "decision_prices.parquet"), "kind": "market_event"})
        reference = PointInTimeReference(
            keys,
            tuple(EvidenceSource(str(output / p["path"]), p["sha256"], p["kind"]) for p in refs),
        )
        pit_issues = reference.audit(request.observation_time)
        previous_close_audit = selection[
            selection.status.eq("selected") & selection.role.eq("previous_close")
        ]
        previous_close_issues: list[dict[str, Any]] = []
        for row in previous_close_audit.itertuples(index=False):
            try:
                state = reference.at(
                    row.datetime,
                    row.instrument,
                    session_clock(row.datetime, request.observation_time),
                    require_decision_price=False,
                )
            except PointInTimeValidationError:
                # The regular PIT audit retains the precise missing-state issue.
                continue
            if state["paused"]:
                continue
            issue = {
                "datetime": row.datetime,
                "instrument": row.instrument,
                "field": "decision_price",
                "consumed_at": session_clock(row.datetime, request.observation_time).isoformat(),
            }
            if row.corporate_action_status != "none":
                previous_close_issues.append(
                    {
                        **issue,
                        "reason": "previous_close_corporate_action_review_required",
                    }
                )
                continue
            if not np.isclose(
                float(row.price_factor), float(state["price_factor"]), rtol=0, atol=0
            ):
                previous_close_issues.append(
                    {
                        **issue,
                        "reason": "previous_close_price_factor_mismatch",
                    }
                )
        if previous_close_issues:
            extra = pd.DataFrame(previous_close_issues)
            pit_issues = (
                extra if pit_issues.empty else pd.concat([pit_issues, extra], ignore_index=True)
            )
        pit_issues.to_parquet(output / "pit_issues.parquet", index=False)
        manifest.update(
            execution_key_count=len(keys),
            reference=reference.manifest,
            decision_price_policy={
                "priority": list(DECISION_ROLES),
                "allow_previous_close": policy.get("allow_previous_close", False),
                "same_day_event_cutoff": "strictly before observation",
                "auction_trade_window": "[09:25:00,09:30:00)",
                "previous_close_factor_policy": "candidate factor must equal observed factor",
            },
            decision_price_status_counts=selection.status.value_counts().to_dict(),
            previous_close_corporate_action_review_count=int(
                selection.corporate_action_review.eq("required").sum()
            ),
            pit_issue_count=len(pit_issues),
        )
        trades, trade_issues = [], []
        if not plan["trade_sources"]:
            raise ValueError("at least one explicit pinned trade source is required")
        for spec in plan["trade_sources"]:
            frame, pin = snapshot(spec, "trade_source")
            form = spec.get("format", "canonical")
            if form == "wind_l2":
                if "availability" in spec:
                    availability, _ = snapshot(spec["availability"], "trade_availability")
                else:
                    availability = pd.DataFrame(
                        columns=[*KEY, "event_at", "sequence", "available_at", "evidence_id"],
                    )
                normalized, issues = normalize_wind_trades(frame, availability)
                trade_issues.append(issues)
                pin = generated(normalized, f"trades_{len(trades):03d}.parquet")
            elif form != "canonical":
                raise ValueError("unknown trade source format")
            if spec.get("kind") != "market_trades":
                raise ValueError("trade source requires kind=market_trades")
            trades.append({**pin, "kind": "market_trades"})
        loaded, _ = _load_trade_sources(
            tuple(EvidenceSource(str(output / p["path"]), p["sha256"], p["kind"]) for p in trades)
        )
        if any(key not in keyset for key in loaded[KEY].itertuples(index=False, name=None)):
            raise ValueError("trade event outside declared execution keys")
        issues = (
            pd.concat(trade_issues, ignore_index=True)
            if trade_issues
            else pd.DataFrame(columns=[*KEY, "field", "reason"])
        )
        issues.to_parquet(output / "trade_issues.parquet", index=False)
        manifest.update(
            trade_issue_count=len(issues),
            normalized_trade_rows=len(loaded),
            input_sources=provenance,
        )
        if not pit_issues.empty or not issues.empty:
            manifest["phase"] = "rejected"
            write_manifest()
            return manifest
        producer = {
            "artifact_spec": "post_open_input_provenance/v1",
            "evidence_class": evidence_class,
            "plan_sha256": manifest["plan_sha256"],
            "decision_price_policy": manifest["decision_price_policy"],
            "input_sources": provenance,
            "trade_coverage_verified": False,
            "system_reception_verified": False,
            "trust_boundary": manifest["trust_boundary"],
        }
        producer_payload = json.dumps(producer, ensure_ascii=False, indent=2).encode()
        (output / "producer_provenance.json").write_bytes(producer_payload)
        producer_pin = {
            "path": "producer_provenance.json",
            "sha256": hashlib.sha256(producer_payload).hexdigest(),
        }
        bundle = {
            "artifact_spec": "post_open_bundle/v1",
            "evidence_class": evidence_class,
            "request": plan["request"],
            "execution_keys": key_pin,
            "calendar": calendar_pin,
            "signal": score_pin,
            "closing_prices": close_pin,
            "reference_sources": refs,
            "trade_sources": trades,
            "producer_provenance": producer_pin,
        }
        payload = json.dumps(bundle, ensure_ascii=False, indent=2).encode()
        (output / "bundle.json").write_bytes(payload)
        manifest.update(phase="bundle_ready", bundle_sha256=hashlib.sha256(payload).hexdigest())
        write_manifest()
        return manifest
    except Exception as exc:
        manifest.update(
            phase="failed",
            error_type=type(exc).__name__,
            message=str(exc),
            input_sources=provenance,
        )
        write_manifest()
        raise
