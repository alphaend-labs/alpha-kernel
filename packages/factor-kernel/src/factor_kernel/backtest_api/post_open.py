"""Observation-before-order-before-fill research execution (internal #333).

This separate endpoint does not reinterpret daily ``causal_open``. Orders have
fixed adjusted-unit quantities at the observation clock. Matching consumes trade
prints strictly after submission, caps participation and uses chronological cash.
Prints are price/volume proxies, never evidence of queue position or real fills.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
from dataclasses import asdict, dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_kernel.portfolio.construction import build_qlib_topk_dropout_orders
from factor_kernel.portfolio.pit_reference import (
    EvidenceSource,
    PointInTimeReference,
    aware_times,
    daily_keys,
    session_clock,
)

from .contracts import TopkDropoutStrategySpec

POST_OPEN_BACKEND = "portfolio_post_open_v1"
POST_OPEN_PROTOCOL = "observe_then_trade_prints/v1"


@dataclass(frozen=True)
class PostOpenBacktestRequest:
    start_time: str
    end_time: str
    strategy: TopkDropoutStrategySpec
    account: float = 100_000_000.0
    observation_time: str = "09:30:00"
    latency_ms: int = 1
    execution_end: str = "09:31:00"
    signal_lag_sessions: int = 1
    trade_unit: float = 100.0
    max_participation: float = 0.01
    buy_cost_rate: float = 0.0005
    sell_cost_rate: float = 0.0015
    min_cost: float = 5.0
    slippage_bps: float = 2.0
    limit_trade_mode: str = "all_trades"
    backend: str = field(default=POST_OPEN_BACKEND, init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.strategy, TopkDropoutStrategySpec):
            raise TypeError("post-open strategy must be TopkDropoutStrategySpec")
        start = pd.Timestamp(self.start_time)
        end = pd.Timestamp(self.end_time)
        for day in (start, end):
            session_clock(day, self.observation_time)
        if start > end:
            raise ValueError("post-open start_time must not exceed end_time")
        obs = session_clock(start, self.observation_time)
        deadline = session_clock(start, self.execution_end)
        if (
            not isinstance(self.latency_ms, int)
            or isinstance(self.latency_ms, bool)
            or self.latency_ms < 1
        ):
            raise ValueError("latency_ms must be a positive integer")
        if not obs < obs + pd.Timedelta(milliseconds=self.latency_ms) < deadline:
            raise ValueError(
                "submission must be strictly after observation and before execution_end"
            )
        if obs < session_clock(start, "09:30:00") or deadline > session_clock(start, "11:30:00"):
            raise ValueError("post-open protocol supports the morning continuous auction only")
        if (
            isinstance(self.signal_lag_sessions, bool)
            or not isinstance(self.signal_lag_sessions, int)
            or self.signal_lag_sessions < 1
        ):
            raise ValueError("post-open signals require at least one completed session of lag")
        for name in ("account", "trade_unit", "max_participation"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.max_participation > 1:
            raise ValueError("max_participation must be at most one")
        for name in ("buy_cost_rate", "sell_cost_rate", "min_cost", "slippage_bps"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if self.slippage_bps >= 10_000 or self.sell_cost_rate >= 1:
            raise ValueError("slippage_bps and sell_cost_rate must preserve positive proceeds")
        if self.limit_trade_mode not in {"all_trades", "directional"}:
            raise ValueError("limit_trade_mode must be all_trades or directional")


@dataclass
class PostOpenBacktestResult:
    orders: pd.DataFrame
    fills: pd.DataFrame
    account: pd.DataFrame
    holdings: pd.DataFrame
    manifest: dict[str, Any]


def _load_trade_sources(
    sources: tuple[EvidenceSource, ...],
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    frames, manifest = [], []
    required = {
        "datetime",
        "instrument",
        "event_at",
        "available_at",
        "sequence",
        "price_raw",
        "volume_raw",
    }
    if not sources:
        raise ValueError(
            "post-open matching requires pinned trade sources, including explicit empty coverage"
        )
    for source in sources:
        payload = Path(source.path).read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != source.sha256 or source.kind != "market_trades":
            raise ValueError("trade sources require a matching SHA-256 and kind=market_trades")
        suffix = Path(source.path).suffix
        if suffix == ".csv":
            frame = pd.read_csv(
                io.BytesIO(payload), dtype={"instrument": str, "sequence": "string"}
            )
        elif suffix == ".parquet":
            frame = pd.read_parquet(io.BytesIO(payload))
        else:
            raise ValueError("trade sources must be CSV or Parquet")
        if missing := required - set(frame):
            raise ValueError(f"trade source missing columns: {sorted(missing)}")
        frame = frame[sorted(required)].copy()
        frame["datetime"] = pd.to_datetime(frame.datetime, errors="raise")
        for name in ("event_at", "available_at"):
            frame[name] = aware_times(frame[name], name)
        if (
            frame.instrument.isna().any()
            or not frame.instrument.map(lambda x: isinstance(x, str) and bool(x.strip())).all()
        ):
            raise ValueError("trade instruments must be nonempty strings")
        frame["instrument"] = frame.instrument.str.strip()
        for name in ("price_raw", "volume_raw"):
            frame[name] = pd.to_numeric(frame[name], errors="raise")
            if not np.isfinite(frame[name]).all():
                raise ValueError(f"trade {name} must be finite")
        if (frame.price_raw <= 0).any() or (frame.volume_raw < 0).any():
            raise ValueError("trade prices must be positive and volume nonnegative")
        # Parse before pandas can coerce an exchange identity through float64.
        sequence = []
        for value in frame.sequence:
            if isinstance(value, (bool, np.bool_)):
                raise ValueError("trade sequence must be exact UInt64 integers, never floats")
            if isinstance(value, Integral):
                number = int(value)
            elif isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
                number = int(value)
            else:
                raise ValueError("trade sequence must be exact UInt64 integers, never floats")
            if not 0 <= number <= 2**64 - 1:
                raise ValueError("trade sequence is outside UInt64")
            sequence.append(number)
        frame["sequence"] = pd.Series(sequence, index=frame.index, dtype="uint64")
        if (frame.available_at < frame.event_at).any():
            raise ValueError("trade available_at must not precede event_at")
        if (
            not frame.event_at.dt.tz_convert("Asia/Shanghai")
            .dt.tz_localize(None)
            .dt.normalize()
            .eq(frame.datetime)
            .all()
        ):
            raise ValueError("trade session labels and event clocks disagree")
        frame["source_sha256"] = digest
        frames.append(frame)
        manifest.append({"path": source.path, "sha256": digest, "kind": source.kind})
    trades = pd.concat(frames, ignore_index=True)
    if trades.duplicated(["datetime", "instrument", "event_at", "sequence"]).any():
        raise ValueError("ambiguous duplicate trade event identity")
    return trades, manifest


def _round_quantity(quantity: float, factor: float, unit: float) -> float:
    return math.floor((max(quantity, 0.0) * factor + 1e-9) / unit) * unit / factor


def run_post_open_backtest(
    request: PostOpenBacktestRequest,
    signal: pd.DataFrame | pd.Series,
    *,
    calendar: list[str],
    reference: PointInTimeReference,
    trade_sources: tuple[EvidenceSource, ...],
    closing_prices: pd.DataFrame,
) -> PostOpenBacktestResult:
    """Execute lagged fixed scores with audited temporal inputs and print proxies.

    ``price_factor`` maps one adjusted unit to that many raw shares, so its
    value times a raw price is an adjusted-unit price. Cash distributions and
    a corporate-action ledger are outside this research accounting convention.
    No new orders are submitted after the fixed daily observation; unfilled
    quantities expire at execution_end, including when the print source is empty.
    """
    from .runner import normalize_score_artifact

    if not isinstance(request, PostOpenBacktestRequest):
        raise TypeError("run_post_open_backtest requires PostOpenBacktestRequest")
    if not isinstance(reference, PointInTimeReference):
        raise TypeError(
            "post-open requires PointInTimeReference; daily frames and attrs are not evidence"
        )
    scores = normalize_score_artifact(signal)
    if scores.datetime.isna().any() or not scores.score.notna().all():
        raise ValueError("post-open scores must be non-null")
    sessions = pd.DatetimeIndex(pd.to_datetime(calendar))
    if sessions.empty or sessions.has_duplicates or not sessions.is_monotonic_increasing:
        raise ValueError("calendar must contain strictly increasing unique sessions")
    for day in sessions:
        session_clock(day, request.observation_time)
    days = sessions[
        (sessions >= pd.Timestamp(request.start_time))
        & (sessions <= pd.Timestamp(request.end_time))
    ]
    if days.empty:
        raise ValueError("calendar has no requested execution sessions")
    if not scores.datetime.isin(sessions).all():
        raise ValueError("score dates must belong to the explicit execution calendar")
    if sessions.get_loc(days[0]) < request.signal_lag_sessions:
        raise ValueError("calendar lacks completed-session signal warmup")
    keys = reference.keys
    if not set(days).issubset(set(keys.datetime)):
        raise ValueError("reference must retain execution keys for every requested session")
    # Preflight the complete retained denominator before any order is generated.
    reference.require(request.observation_time)
    trades, trade_manifest = _load_trade_sources(trade_sources)
    keyset = set(keys.itertuples(index=False, name=None))
    scoped = trades[trades.datetime.isin(days)]
    if any(
        key not in keyset
        for key in scoped[["datetime", "instrument"]].itertuples(index=False, name=None)
    ):
        raise ValueError(
            "trade sources contain execution keys outside the declared reference scope"
        )
    closes = daily_keys(closing_prices)
    if "close" not in closing_prices:
        raise ValueError("closing_prices must contain adjusted-unit close")
    closes = closes.merge(
        closing_prices[["datetime", "instrument", "close"]].assign(
            datetime=pd.to_datetime(closing_prices.datetime)
        ),
        on=["datetime", "instrument"],
        validate="one_to_one",
    )
    closes["close"] = pd.to_numeric(closes.close, errors="raise")
    if not np.isfinite(closes.close).all() or (closes.close <= 0).any():
        raise ValueError("closing prices must be positive finite adjusted-unit prices")
    close_map = closes.set_index(["datetime", "instrument"]).close.to_dict()
    score_groups = {date: frame for date, frame in scores.groupby("datetime", sort=False)}
    day_events = {date: frame for date, frame in scoped.groupby("datetime", sort=False)}
    positions: dict[str, float] = {}
    marks: dict[str, float] = {}
    cash = float(request.account)
    previous_nav = cash
    all_orders, all_fills, accounts, holdings = [], [], [], []
    step = 0
    signal_gap_dates: list[str] = []
    rebalance_anchor_date: str | None = None
    for day in days:
        observation = session_clock(day, request.observation_time)
        submitted = observation + pd.Timedelta(milliseconds=request.latency_ms)
        deadline = session_clock(day, request.execution_end)
        previous_day = sessions[sessions.get_loc(day) - request.signal_lag_sessions]
        predictions = score_groups.get(previous_day)
        if predictions is None:
            signal_gap_dates.append(str(day.date()))
        elif rebalance_anchor_date is None:
            rebalance_anchor_date = str(day.date())
        states = {
            instrument: reference.at(day, instrument, observation)
            for instrument in keys.loc[keys.datetime.eq(day), "instrument"]
        }
        if set(positions) - set(states):
            raise ValueError("held positions are absent from the retained execution keys")
        observed_marks = {
            code: float(state["decision_price"]) * float(state["price_factor"])
            for code, state in states.items()
            if not state["paused"]
        }
        current = pd.DataFrame(
            [
                {
                    "instrument": code,
                    "current_notional": quantity * observed_marks.get(code, marks[code]),
                }
                for code, quantity in positions.items()
            ],
            columns=["instrument", "current_notional"],
        )
        observed_nav = cash + float(current.current_notional.sum())
        current["prev_weight"] = current.current_notional / observed_nav
        orders: list[dict[str, Any]] = []
        if predictions is not None:
            if set(predictions.instrument) - set(states):
                raise ValueError("signal candidates absent from execution reference keys")
            if step % request.strategy.rebalance_every_n_days == 0:
                _, intentions = build_qlib_topk_dropout_orders(
                    prediction_slice=predictions.rename(columns={"score": "pred"}),
                    current_holdings_df=current,
                    signal_date=previous_day,
                    execution_date=day,
                    top_k=request.strategy.topk,
                    drop_n=request.strategy.n_drop,
                    nav=observed_nav,
                )
                sell_codes = intentions.loc[intentions.side.eq("sell"), "instrument"].tolist()
                buy_codes = intentions.loc[intentions.side.eq("buy"), "instrument"].tolist()
                # Budget estimates are fixed at observation, never at future sale prices.
                estimated_sales = sum(
                    positions.get(code, 0.0) * observed_marks.get(code, marks.get(code, 0.0))
                    for code in sell_codes
                    if not states[code]["paused"]
                )
                budget = (
                    (cash + estimated_sales) * request.strategy.risk_degree / max(len(buy_codes), 1)
                )
                for side, codes in (("sell", sell_codes), ("buy", buy_codes)):
                    for code in codes:
                        state = states[code]
                        factor = float(state.get("price_factor", 1.0))
                        quantity = (
                            positions.get(code, 0.0)
                            if side == "sell"
                            else (
                                0.0
                                if state["paused"]
                                else _round_quantity(
                                    budget / (observed_marks[code] * (1 + request.buy_cost_rate)),
                                    factor,
                                    request.trade_unit,
                                )
                            )
                        )
                        orders.append(
                            {
                                "execution_date": day,
                                "signal_date": previous_day,
                                "instrument": code,
                                "side": side,
                                "observed_at": observation,
                                "submitted_at": submitted,
                                "expires_at": deadline,
                                "requested_quantity": quantity,
                                "remaining_quantity": quantity,
                                "price_factor": factor,
                                "status": "blocked_suspended"
                                if state["paused"]
                                else "trade_unit_zero"
                                if quantity <= 1e-12
                                else "pending",
                                "order_sequence": len(orders),
                                "filled_quantity": 0.0,
                                "filled_notional": 0.0,
                                "fee": 0.0,
                                "decision_evidence_ids": dict(state["evidence_ids"]),
                                "last_block_reason": None,
                            }
                        )
            step += 1
        order_map = {order["instrument"]: order for order in orders}
        events = day_events.get(day, trades.iloc[:0])
        # A historical print received after it occurred cannot be retroactively
        # filled on receipt. Only event-time market-availability evidence qualifies.
        events = events[
            (events.event_at > submitted)
            & (events.event_at <= deadline)
            & events.available_at.eq(events.event_at)
        ].copy()
        events["_side_priority"] = events.instrument.map(
            lambda code, mapping=order_map: 0 if mapping.get(code, {}).get("side") == "buy" else 1
        )
        events = events.sort_values(
            ["event_at", "_side_priority", "instrument", "sequence"], kind="stable"
        )
        total_cost = 0.0
        for event in events.itertuples(index=False):
            order = order_map.get(event.instrument)
            if (
                order is None
                or order["status"] != "pending"
                or order["remaining_quantity"] <= 1e-12
                or event.volume_raw <= 0
            ):
                continue
            state = reference.at(
                day,
                event.instrument,
                event.event_at,
                require_decision_price=False,
            )
            if state["paused"]:
                order["last_block_reason"] = "suspended_at_match"
                continue
            if not np.isclose(float(state["price_factor"]), order["price_factor"], rtol=0, atol=0):
                raise ValueError(
                    "price_factor changed inside execution window; explicit corporate-action handling required"
                )
            raw = float(event.price_raw)
            if not state["limit_exempt"]:
                if raw > state["high_limit"] * (1 + 1e-8) or raw < state["low_limit"] * (1 - 1e-8):
                    raise ValueError("trade print outside approved effective price limits")
                up, down = (
                    raw >= state["high_limit"] * (1 - 1e-8),
                    raw <= state["low_limit"] * (1 + 1e-8),
                )
                if (up or down) and (
                    request.limit_trade_mode == "all_trades"
                    or (up and order["side"] == "buy")
                    or (down and order["side"] == "sell")
                ):
                    order["last_block_reason"] = "price_limit_at_match"
                    continue
            side = order["side"]
            slipped = raw * (1 + (1 if side == "buy" else -1) * request.slippage_bps / 10_000)
            if not state["limit_exempt"]:
                slipped = min(max(slipped, state["low_limit"]), state["high_limit"])
            price = slipped * order["price_factor"]
            quantity = min(
                order["remaining_quantity"],
                float(event.volume_raw) * request.max_participation / order["price_factor"],
            )
            quantity = _round_quantity(quantity, order["price_factor"], request.trade_unit)
            rate = request.buy_cost_rate if side == "buy" else request.sell_cost_rate
            if side == "buy":
                # Commission minimum is per order, incrementally charged across prints.
                prior_notional = float(order.get("filled_notional", 0.0))
                prior_fee = float(order.get("fee", 0.0))
                affordable = max(
                    min(
                        (cash + prior_fee - request.min_cost) / price,
                        (cash + prior_fee - rate * prior_notional) / (price * (1 + rate)),
                    ),
                    0.0,
                )
                quantity = min(
                    quantity, _round_quantity(affordable, order["price_factor"], request.trade_unit)
                )
            else:
                quantity = min(quantity, positions.get(event.instrument, 0.0))
            if quantity <= 1e-12:
                order["last_block_reason"] = "cash_or_lot_or_volume_constraint"
                continue
            notional = quantity * price
            prior_notional = float(order.get("filled_notional", 0.0))
            prior_fee = float(order.get("fee", 0.0))
            fee = max(request.min_cost, (prior_notional + notional) * rate) - prior_fee
            if side == "buy":
                if notional + fee > cash + 1e-7:
                    raise AssertionError("post-open cash affordability invariant")
                cash -= notional + fee
                positions[event.instrument] = positions.get(event.instrument, 0.0) + quantity
            else:
                cash += notional - fee
                positions[event.instrument] -= quantity
                if positions[event.instrument] <= 1e-12:
                    del positions[event.instrument]
            if cash < -1e-7:
                raise ValueError("sale fees exceed available cash")
            cash = max(cash, 0.0)
            order["filled_notional"] = prior_notional + notional
            order["fee"] = prior_fee + fee
            order["filled_quantity"] += quantity
            order["remaining_quantity"] = max(
                order["requested_quantity"] - order["filled_quantity"], 0.0
            )
            total_cost += fee
            all_fills.append(
                {
                    "execution_date": day,
                    "instrument": event.instrument,
                    "side": side,
                    "event_at": event.event_at,
                    "sequence": event.sequence,
                    "order_sequence": order["order_sequence"],
                    "submitted_at": submitted,
                    "quantity": quantity,
                    "raw_quantity": quantity * order["price_factor"],
                    "price": price,
                    "price_raw": slipped,
                    "notional": notional,
                    "cost": fee,
                    "cash_after": cash,
                    "source_sha256": event.source_sha256,
                    "state_evidence_ids": dict(state["evidence_ids"]),
                }
            )
        for order in orders:
            if order["status"] == "pending":
                order["status"] = (
                    "filled"
                    if order["remaining_quantity"] <= 1e-12
                    else "expired_partial"
                    if order["filled_quantity"] > 0
                    else "expired_unfilled"
                )
        all_orders.extend(orders)
        for code in positions:
            if (day, code) not in close_map:
                raise ValueError(f"missing closing valuation for held key {code}@{day.date()}")
            marks[code] = float(close_map[(day, code)])
            holdings.append(
                {
                    "execution_date": day,
                    "instrument": code,
                    "quantity": positions[code],
                    "mark_price": marks[code],
                    "value": positions[code] * marks[code],
                }
            )
        nav = cash + sum(quantity * marks[code] for code, quantity in positions.items())
        if not np.isfinite(nav) or nav <= 0:
            raise ValueError("post-open NAV must remain positive and finite")
        accounts.append(
            {
                "execution_date": day,
                "signal_date": previous_day,
                "signal_present": predictions is not None,
                "nav_before": previous_nav,
                "nav_end": nav,
                "cash_end": cash,
                "trading_cost": total_cost,
                "net_return": nav / previous_nav - 1,
            }
        )
        previous_nav = nav
    return PostOpenBacktestResult(
        orders=pd.DataFrame(
            all_orders,
            columns=[
                "execution_date",
                "signal_date",
                "instrument",
                "side",
                "observed_at",
                "submitted_at",
                "expires_at",
                "requested_quantity",
                "remaining_quantity",
                "price_factor",
                "status",
                "order_sequence",
                "filled_quantity",
                "filled_notional",
                "fee",
                "decision_evidence_ids",
                "last_block_reason",
            ],
        ),
        fills=pd.DataFrame(
            all_fills,
            columns=[
                "execution_date",
                "instrument",
                "side",
                "event_at",
                "sequence",
                "order_sequence",
                "submitted_at",
                "quantity",
                "raw_quantity",
                "price",
                "price_raw",
                "notional",
                "cost",
                "cash_after",
                "source_sha256",
                "state_evidence_ids",
            ],
        ),
        account=pd.DataFrame(accounts),
        holdings=pd.DataFrame(
            holdings, columns=["execution_date", "instrument", "quantity", "mark_price", "value"]
        ),
        manifest={
            "api_version": "post_open_backtest/v1",
            "backend": request.backend,
            "supported_execution_protocols": [POST_OPEN_PROTOCOL],
            "execution_protocol": POST_OPEN_PROTOCOL,
            "resolved_request": asdict(request),
            "reference": reference.manifest,
            "trade_sources": trade_manifest,
            "trade_scope": {
                "source_rows": len(trades),
                "requested_session_rows": len(scoped),
                "outside_requested_session_rows": len(trades) - len(scoped),
                "policy": "hash all source rows; validate keys for requested sessions; ignore other sessions for matching",
            },
            "signal_sha256": hashlib.sha256(scores.to_csv(index=False).encode()).hexdigest(),
            "calendar_sha256": hashlib.sha256(
                sessions.to_series().to_csv(index=False).encode()
            ).hexdigest(),
            "closing_prices_sha256": hashlib.sha256(
                closes.to_csv(index=False).encode()
            ).hexdigest(),
            "temporal_validation_passed": True,
            "system_reception_verified": False,
            "qlib_reconcilable": False,
            "fill_assumption": "chronological trade-print proxy with fixed quantities, lot/volume/cash caps; no queue proof",
            "same_timestamp_cash_policy": "buys_before_sells_across_instruments",
            "signal_gap_count": len(signal_gap_dates),
            "signal_gap_execution_dates": signal_gap_dates,
            "signal_gap_policy": "hold and mark to market; do not advance rebalance counter or substitute future scores",
            "rebalance_anchor_date": rebalance_anchor_date,
            "trade_availability_policy": "require available_at == event_at; delayed prints skipped without retroactive matching",
            "order_acceptance_assumption": "internal pending intents; cash checked at each print, not proof of broker acceptance",
            "accounting": "adjusted units; price_factor raw shares per adjusted unit; no corporate cash ledger",
            "missing_trade_policy": "explicit order expiry; no daily-open fallback; source absence is not suspension",
        },
    )
