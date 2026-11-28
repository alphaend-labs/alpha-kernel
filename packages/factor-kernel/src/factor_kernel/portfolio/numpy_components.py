"""Array-based panel, order construction and execution helpers for daily portfolios."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .construction import qlib_topk_drop_boundary_tie_cuts
from .execution_coordinator import execute_daily_intents
from .execution_schema import (
    EPS,
    AccountStateBatch,
    ExecutionPolicy,
    ExecutionResult,
    MarketStateBatch,
    OrderIntentBatch,
)


@dataclass(frozen=True)
class NumpyPanelState:
    """Market and signal matrices sharing one immutable instrument/date domain."""

    dates: pd.DatetimeIndex
    instruments: np.ndarray
    market_present: np.ndarray
    signal_present: np.ndarray
    pred: np.ndarray
    entry_price: np.ndarray
    close_price: np.ndarray
    trade_factor: np.ndarray
    suspended: np.ndarray
    st: np.ndarray
    limit_up: np.ndarray
    limit_down: np.ndarray
    adv_notional: np.ndarray


def _build_panel_state(
    signal_df: pd.DataFrame,
    market_df: pd.DataFrame,
    *,
    entry_price: str,
    adv_window: int = 20,
) -> NumpyPanelState:
    # Lazy import avoids factor_kernel.factors.__init__ -> portfolio import cycles.
    from ..factors.panel import fixed_panel_from_long
    from .market import compute_adv_notional

    dates = pd.DatetimeIndex(
        pd.to_datetime(market_df["datetime"]).drop_duplicates().sort_values(),
        name="datetime",
    )
    instruments = pd.Index(
        sorted(
            set(market_df["instrument"].astype(str).str.strip())
            | set(signal_df["instrument"].astype(str).str.strip())
        ),
        name="instrument",
    )
    work = market_df.copy()
    if "trade_factor" not in work:
        work["trade_factor"] = np.nan
    if "adv_notional" not in work:
        work["adv_notional"] = compute_adv_notional(work, window=adv_window, amount_col="amount")
    else:
        work["adv_notional"] = pd.to_numeric(work["adv_notional"], errors="coerce").astype(
            np.float64
        )
    flag_names = [
        "is_suspended_flag",
        "is_st_flag",
        "is_limit_up_flag",
        "is_limit_down_flag",
    ]
    for name in flag_names:
        work[name] = work[name].astype(bool).astype(float)
    market_panel = fixed_panel_from_long(
        work,
        field_columns=[
            *dict.fromkeys((entry_price, "close")),
            "trade_factor",
            "adv_notional",
            *flag_names,
        ],
        dates=dates,
        instruments=instruments,
    )
    signal_panel = fixed_panel_from_long(
        signal_df,
        field_columns=["pred"],
        dates=dates,
        instruments=instruments,
    )
    return NumpyPanelState(
        dates=market_panel.dates,
        instruments=market_panel.instruments.to_numpy(dtype=str),
        market_present=market_panel.mask("observation_mask"),
        signal_present=signal_panel.mask("observation_mask"),
        pred=signal_panel.field("pred"),
        entry_price=market_panel.field(entry_price),
        close_price=market_panel.field("close"),
        trade_factor=market_panel.field("trade_factor"),
        suspended=np.nan_to_num(market_panel.field("is_suspended_flag"), nan=0.0).astype(bool),
        st=np.nan_to_num(market_panel.field("is_st_flag"), nan=0.0).astype(bool),
        limit_up=np.nan_to_num(market_panel.field("is_limit_up_flag"), nan=0.0).astype(bool),
        limit_down=np.nan_to_num(market_panel.field("is_limit_down_flag"), nan=0.0).astype(bool),
        adv_notional=market_panel.field("adv_notional"),
    )


def _ordered_indices(
    scores: np.ndarray,
    mask: np.ndarray,
    *,
    instruments: np.ndarray,
    tie_break: str = "instrument_asc",
) -> np.ndarray:
    indices = np.flatnonzero(mask)
    if not indices.size:
        return indices
    values = scores[indices]
    missing = ~np.isfinite(values)
    safe = np.where(missing, 0.0, values)
    if tie_break == "none":
        return indices[np.lexsort((-safe, missing))]
    return indices[np.lexsort((instruments[indices], -safe, missing))]


def _rank_scores(
    scores: np.ndarray,
    mask: np.ndarray,
    *,
    instruments: np.ndarray,
    tie_break: str = "instrument_asc",
) -> np.ndarray:
    ordered = _ordered_indices(scores, mask, instruments=instruments, tie_break=tie_break)
    out = np.full(scores.shape, np.nan, dtype=np.float64)
    if len(ordered) == 1:
        out[ordered] = 1.0
    elif len(ordered) > 1:
        out[ordered] = 1.0 - np.arange(len(ordered), dtype=float) / float(len(ordered) - 1)
    return out


def _select_candidates(
    ordered: np.ndarray,
    *,
    current_mask: np.ndarray,
    method: str,
    top_k: int,
    buffer: int,
    drop_n: int,
) -> np.ndarray:
    desired = min(int(top_k), len(ordered))
    if desired == 0 or method == "topk" or not current_mask.any():
        return ordered[:desired]
    rank = {int(idx): pos + 1 for pos, idx in enumerate(ordered)}
    current = [int(idx) for idx in np.flatnonzero(current_mask) if int(idx) in rank]
    if not current:
        return ordered[:desired]
    buffer_rank = desired + (int(buffer) if method == "stable" else 0)
    selected = set(current)
    replaceable = sorted(
        [idx for idx in current if rank[idx] > buffer_rank],
        key=lambda idx: (rank[idx], idx),
        reverse=True,
    )
    swaps = 0
    for candidate_value in ordered:
        candidate = int(candidate_value)
        if candidate in selected:
            continue
        if len(selected) < desired:
            selected.add(candidate)
            continue
        if swaps >= int(drop_n) or not replaceable:
            break
        worst = replaceable[0]
        if rank[candidate] >= rank[worst]:
            continue
        selected.remove(worst)
        selected.add(candidate)
        replaceable.pop(0)
        swaps += 1
    for candidate_value in ordered:
        if len(selected) >= desired:
            break
        selected.add(int(candidate_value))
    return np.array([idx for idx in ordered if int(idx) in selected][:desired], dtype=np.intp)


def _equal_weight_target_rows(
    selected: np.ndarray,
    *,
    raw_pred: np.ndarray,
    instruments: np.ndarray,
    signal_date: pd.Timestamp,
    execution_date: pd.Timestamp,
) -> list[dict[str, object]]:
    weight = 1.0 / float(len(selected)) if len(selected) else 0.0
    return [
        {
            "signal_date": signal_date,
            "execution_date": execution_date,
            "instrument": instruments[idx],
            "pred": float(raw_pred[idx]),
            "rank": rank,
            "target_weight": weight,
        }
        for rank, idx in enumerate(selected, start=1)
    ]


def _rebalance_order_rows(
    selected: np.ndarray,
    *,
    holdings: np.ndarray,
    instruments: np.ndarray,
    signal_date: pd.Timestamp,
    execution_date: pd.Timestamp,
    nav: float,
    min_trade_threshold: float,
) -> list[dict[str, object]]:
    targets = np.zeros_like(holdings)
    buy_priority = np.full(len(holdings), np.iinfo(np.int64).max, dtype=np.int64)
    if len(selected):
        targets[selected] = 1.0 / float(len(selected))
        buy_priority[selected] = np.arange(1, len(selected) + 1, dtype=np.int64)
    union = (np.abs(holdings) > EPS) | (targets > 0.0)
    rows: list[dict[str, object]] = []
    for idx in np.flatnonzero(union):
        prev_notional = float(holdings[idx])
        prev_weight = prev_notional / max(float(nav), EPS)
        target_weight = float(targets[idx])
        target_notional = target_weight * float(nav)
        delta_notional = target_notional - prev_notional
        delta_weight = delta_notional / max(float(nav), EPS)
        if abs(delta_weight) < float(min_trade_threshold):
            target_weight = prev_weight
            target_notional = prev_notional
            delta_notional = 0.0
        if target_notional <= EPS and prev_notional <= EPS:
            continue
        if abs(delta_notional) <= EPS and abs(target_notional) <= EPS:
            continue
        side = "buy" if delta_notional > EPS else "sell" if delta_notional < -EPS else "hold"
        rows.append(
            _order_row(
                idx,
                instruments=instruments,
                signal_date=signal_date,
                execution_date=execution_date,
                prev_weight=prev_weight,
                target_weight=target_weight,
                prev_notional=prev_notional,
                target_notional=target_notional,
                nav=nav,
                side=side,
                buy_priority=int(buy_priority[idx]) if side == "buy" else -1,
                sequence=0,
            )
        )
    phase = {"sell": 0, "buy": 1, "hold": 2}
    rows.sort(
        key=lambda row: (
            phase[str(row["side"])],
            int(row["buy_priority"]) if str(row["side"]) == "buy" else 0,
            str(row["instrument"]),
        )
    )
    for sequence, row in enumerate(rows):
        row["execution_sequence"] = sequence
    return rows


def _is_dust_sell_intent(order: Mapping[str, object], policy: ExecutionPolicy) -> bool:
    """Determine if a sell intent has expected fill notional <= EPS under execution policy."""
    if str(order["side"]) != "sell":
        return False
    requested = abs(float(order["delta_notional"]))
    ratio = policy.max_fill_ratio if policy.fill_model == "partial" else 1.0
    return requested > 0.0 and ratio > 0.0 and requested * ratio <= EPS


def _filter_dust_sell_orders(
    orders: list[dict[str, object]],
    policy: ExecutionPolicy,
) -> list[dict[str, object]]:
    """Filter out dust sell intents and re-index execution sequence without mutating holdings."""
    filtered = [order for order in orders if not _is_dust_sell_intent(order, policy)]
    for sequence, row in enumerate(filtered):
        row["execution_sequence"] = sequence
    return filtered


def _build_qlib_orders(
    *,
    ordered: np.ndarray,
    raw_pred: np.ndarray,
    holdings: np.ndarray,
    instruments: np.ndarray,
    signal_date: pd.Timestamp,
    execution_date: pd.Timestamp,
    top_k: int,
    drop_n: int,
    nav: float,
    tie_score: np.ndarray | None = None,
    boundary_tie_cuts: list[str] | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Build Qlib decision intents without reading market state or estimating proceeds.

    ``tie_score`` is the score that produced ``ordered``; with ``boundary_tie_cuts``
    the cut points that separate equal scores are appended to that list.
    """
    current = [int(idx) for idx in np.flatnonzero(holdings > EPS)]
    score_rank = {int(idx): pos for pos, idx in enumerate(ordered)}
    score_values = raw_pred if tie_score is None else tie_score

    def score_of(idx: int) -> float:
        return float(score_values[idx]) if idx in score_rank else float("nan")

    if not current:
        buy = [int(idx) for idx in ordered[: min(top_k, len(ordered))]]
        sell: list[int] = []
        if boundary_tie_cuts is not None:
            pool = [int(idx) for idx in ordered]
            boundary_tie_cuts.extend(
                qlib_topk_drop_boundary_tie_cuts(
                    pool=pool,
                    combined=[],
                    buy_count=int(top_k),
                    drop_n=int(drop_n),
                    score=score_of,
                )
            )
    else:
        last = sorted(
            [idx for idx in current if idx in score_rank],
            key=lambda idx: (score_rank[idx], instruments[idx]),
        )
        last.extend(
            sorted([idx for idx in current if idx not in score_rank], key=instruments.__getitem__)
        )
        today_count = max(int(drop_n) + int(top_k) - len(last), 0)
        current_set = set(current)
        pool = [int(idx) for idx in ordered if int(idx) not in current_set]
        today = pool[:today_count]
        combined = list(dict.fromkeys([*last, *today]))
        combined.sort(key=lambda idx: (score_rank.get(idx, 10**9), instruments[idx]))
        bottom = set(combined[-int(drop_n) :])
        sell = [idx for idx in last if idx in bottom]
        buy_count = max(len(sell) + int(top_k) - len(last), 0)
        buy = today[:buy_count]
        if boundary_tie_cuts is not None:
            boundary_tie_cuts.extend(
                qlib_topk_drop_boundary_tie_cuts(
                    pool=pool,
                    combined=combined,
                    buy_count=buy_count,
                    drop_n=int(drop_n),
                    score=score_of,
                )
            )

    # Construction declares unsized buy decisions. The coordinator resolves
    # their notionals from actual post-sell cash and the qlib_equal policy.
    buy_notional = 0.0
    rows: list[dict[str, object]] = []
    for idx in sell:
        prev_notional = float(holdings[idx])
        if prev_notional <= EPS:
            continue
        rows.append(
            _order_row(
                idx,
                instruments=instruments,
                signal_date=signal_date,
                execution_date=execution_date,
                prev_weight=float(holdings[idx] / max(nav, EPS)),
                target_weight=0.0,
                prev_notional=float(holdings[idx]),
                target_notional=0.0,
                nav=nav,
                side="sell",
                buy_priority=-1,
                sequence=len(rows),
            )
        )
    for priority, idx in enumerate(buy, start=1):
        rows.append(
            _order_row(
                idx,
                instruments=instruments,
                signal_date=signal_date,
                execution_date=execution_date,
                prev_weight=0.0,
                target_weight=buy_notional / max(nav, EPS),
                prev_notional=0.0,
                target_notional=buy_notional,
                nav=nav,
                side="buy",
                buy_priority=priority,
                sequence=len(rows),
            )
        )
    sell_set = set(sell)
    buy_set = set(buy)
    kept = [idx for idx in current if idx not in sell_set]
    target_indices = [*kept, *buy]
    target_indices.sort(key=lambda idx: (score_rank.get(idx, 10**9), instruments[idx]))
    targets = [
        {
            "signal_date": signal_date,
            "execution_date": execution_date,
            "instrument": instruments[idx],
            "pred": float(raw_pred[idx]) if np.isfinite(raw_pred[idx]) else np.nan,
            "rank": score_rank[idx] + 1 if idx in score_rank else 10**9,
            "target_weight": (buy_notional if idx in buy_set else float(holdings[idx]))
            / max(nav, EPS),
        }
        for idx in target_indices
    ]
    return targets, rows


def _order_row(
    idx: int,
    *,
    instruments: np.ndarray,
    signal_date: pd.Timestamp,
    execution_date: pd.Timestamp,
    prev_weight: float,
    target_weight: float,
    prev_notional: float,
    target_notional: float,
    nav: float,
    side: str,
    buy_priority: int,
    sequence: int,
) -> dict[str, object]:
    delta = float(target_notional) - float(prev_notional)
    return {
        "_instrument_index": idx,
        "signal_date": signal_date,
        "execution_date": execution_date,
        "instrument": instruments[idx],
        "prev_weight": float(prev_weight),
        "target_weight": float(target_weight),
        "delta_weight": delta / max(float(nav), EPS),
        "prev_notional": float(prev_notional),
        "target_notional": float(target_notional),
        "delta_notional": delta,
        "side": side,
        "buy_priority": int(buy_priority),
        "execution_sequence": int(sequence),
    }


def _execute_day(
    orders: list[dict[str, object]],
    *,
    panel: NumpyPanelState,
    execution_index: int,
    holdings: np.ndarray,
    cash: float,
    policy: ExecutionPolicy,
) -> ExecutionResult:
    """Execute one daily intent batch without constructing pandas objects."""
    indices = np.fromiter(
        (int(order["_instrument_index"]) for order in orders),
        dtype=np.intp,
        count=len(orders),
    )
    intents = OrderIntentBatch(
        instrument=panel.instruments[indices],
        side=np.array([str(order["side"]) for order in orders], dtype=str),
        requested_notional=np.array(
            [float(order["target_notional"]) for order in orders], dtype=np.float64
        ),
        previous_notional=np.array(
            [float(order["prev_notional"]) for order in orders], dtype=np.float64
        ),
        priority=np.array([float(order["buy_priority"]) for order in orders], dtype=np.float64),
        execution_sequence=np.array(
            [int(order["execution_sequence"]) for order in orders], dtype=np.int64
        ),
    )
    market = MarketStateBatch(
        instrument=panel.instruments[indices],
        present=panel.market_present[indices, execution_index],
        price=panel.entry_price[indices, execution_index],
        suspended=panel.suspended[indices, execution_index],
        limit_up=panel.limit_up[indices, execution_index],
        limit_down=panel.limit_down[indices, execution_index],
        trade_factor=panel.trade_factor[indices, execution_index],
        adv_notional=panel.adv_notional[indices, execution_index],
    )
    active = holdings > EPS
    account = AccountStateBatch(
        instrument=panel.instruments[active],
        holding_notional=holdings[active],
        cash=float(cash),
    )
    return execute_daily_intents(intents, market, account, policy)


def _resolve_order_notionals(
    orders: list[dict[str, object]],
    *,
    execution: ExecutionResult,
    nav: float,
) -> None:
    """Write coordinator-resolved requests back to the strategy audit rows."""
    for fill_position, raw_intent_index in enumerate(execution.fills.intent_index):
        row = orders[int(raw_intent_index)]
        previous = float(row["prev_notional"])
        delta = float(execution.fills.requested_notional[fill_position])
        target = previous + delta
        row["target_notional"] = target
        row["delta_notional"] = delta
        row["prev_weight"] = previous / max(float(nav), EPS)
        row["target_weight"] = target / max(float(nav), EPS)
        row["delta_weight"] = delta / max(float(nav), EPS)


def _resolve_qlib_target_weights(
    targets: list[dict[str, object]],
    *,
    day_orders: list[dict[str, object]],
) -> None:
    buy_weight = {
        str(order["instrument"]): float(order["target_weight"])
        for order in day_orders
        if str(order["side"]) == "buy"
    }
    for row in targets:
        instrument = str(row["instrument"])
        if instrument in buy_weight:
            row["target_weight"] = buy_weight[instrument]


def _fill_rows_from_execution(
    orders: list[dict[str, object]],
    *,
    execution: ExecutionResult,
    signal_date: pd.Timestamp,
    execution_date: pd.Timestamp,
    nav: float,
    trade_unit: float | None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    fill = execution.fills
    for position, raw_intent_index in enumerate(fill.intent_index):
        order = orders[int(raw_intent_index)]
        rows.append(
            {
                "signal_date": signal_date,
                "execution_date": execution_date,
                "instrument": str(fill.instrument[position]),
                "side": str(fill.side[position]),
                "prev_weight": float(order["prev_weight"]),
                "target_weight": float(order["target_weight"]),
                "delta_weight": float(order["delta_weight"]),
                "fill_weight": float(fill.fill_notional[position]) / max(float(nav), EPS),
                "fill_notional": float(fill.fill_notional[position]),
                "fill_amount": float(fill.fill_amount[position]),
                "fill_price": float(fill.fill_price[position]),
                "trade_factor": float(fill.trade_factor[position]),
                "trade_unit": np.nan if trade_unit is None else float(trade_unit),
                "adv_notional": float(fill.adv_notional[position]),
                "participation_rate": float(fill.participation_rate[position]),
                "cost_bps": float(fill.cost_bps[position]),
                "commission_cost": float(fill.commission_cost[position]),
                "slippage_cost": float(fill.slippage_cost[position]),
                "impact_bps": float(fill.impact_bps[position]),
                "impact_cost": float(fill.impact_cost[position]),
                "total_cost": float(fill.total_cost[position]),
                "status": str(fill.status[position]),
                "execution_sequence": int(fill.execution_sequence[position]),
            }
        )
    return rows


def _restore_holdings(
    holdings: np.ndarray,
    *,
    panel: NumpyPanelState,
    execution: ExecutionResult,
) -> None:
    holdings.fill(0.0)
    if not execution.account.instrument.size:
        return
    indices = np.searchsorted(panel.instruments, execution.account.instrument)
    if (indices >= len(panel.instruments)).any() or not np.array_equal(
        panel.instruments[indices], execution.account.instrument
    ):
        raise RuntimeError("Execution coordinator returned an instrument outside the panel domain.")
    holdings[indices] = execution.account.holding_notional
