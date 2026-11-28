"""Pandas compatibility adapter for the NumPy-native execution coordinator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .execution import FILL_FRAME_COLUMNS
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
class PandasExecutionResult:
    """Resolved legacy frames plus the lossless columnar execution result."""

    orders: pd.DataFrame
    fills: pd.DataFrame
    execution: ExecutionResult


def execute_pandas_daily_intents(
    *,
    orders_df: pd.DataFrame,
    execution_market_df: pd.DataFrame,
    current_holdings_df: pd.DataFrame,
    cash_before: float,
    nav: float,
    entry_price_col: str,
    policy: ExecutionPolicy,
) -> PandasExecutionResult:
    """Adapt legacy DataFrames to one coordinator call and compatible audit frames."""
    required_orders = {
        "instrument",
        "side",
        "prev_notional",
        "target_notional",
    }
    if missing := required_orders.difference(orders_df.columns):
        raise ValueError(f"orders_df missing required columns: {sorted(missing)}")
    required_market = {
        "instrument",
        entry_price_col,
        "is_suspended_flag",
        "is_limit_up_flag",
        "is_limit_down_flag",
    }
    if orders_df.empty and execution_market_df.empty:
        execution_market_df = pd.DataFrame(columns=pd.Index(sorted(required_market)))
    if missing := required_market.difference(execution_market_df.columns):
        raise ValueError(f"execution_market_df missing required columns: {sorted(missing)}")
    if not np.isfinite(float(nav)) or float(nav) <= 0.0:
        raise ValueError("nav must be finite and positive.")

    orders = orders_df.copy().reset_index(drop=True)
    orders["instrument"] = orders["instrument"].astype(str)
    if orders["instrument"].duplicated().any():
        raise ValueError("orders_df must contain at most one intent per instrument.")
    order_instruments = orders["instrument"].to_numpy(dtype=str)
    if "execution_sequence" not in orders:
        orders["execution_sequence"] = np.arange(len(orders), dtype=np.int64)
    priority_col = "buy_priority" if "buy_priority" in orders else "priority"
    priority = (
        pd.to_numeric(orders[priority_col], errors="raise").to_numpy(dtype=np.float64)
        if priority_col in orders
        else np.zeros(len(orders), dtype=np.float64)
    )
    intents = OrderIntentBatch(
        instrument=order_instruments,
        side=orders["side"].astype(str).to_numpy(),
        requested_notional=pd.to_numeric(orders["target_notional"], errors="raise").to_numpy(
            dtype=np.float64
        ),
        previous_notional=pd.to_numeric(orders["prev_notional"], errors="raise").to_numpy(
            dtype=np.float64
        ),
        priority=priority,
        execution_sequence=pd.to_numeric(orders["execution_sequence"], errors="raise").to_numpy(
            dtype=np.int64
        ),
    )

    # Align market columns by integer positions instead of materializing a
    # temporary indexed frame for every rebalance.  This keeps the adapter's
    # missing-row and dtype semantics while avoiding repeated DataFrame reindexing.
    market_instruments = execution_market_df["instrument"].astype(str).to_numpy()
    market_index = pd.Index(market_instruments)
    if market_index.has_duplicates:
        raise ValueError("execution_market_df contains duplicate instruments.")
    market_positions = market_index.get_indexer(order_instruments)
    present = market_positions >= 0

    def aligned_numeric(column: str) -> np.ndarray:
        if column not in execution_market_df:
            return np.full(len(orders), np.nan, dtype=np.float64)
        values = pd.to_numeric(execution_market_df[column], errors="coerce").to_numpy(
            dtype=np.float64
        )
        return np.append(values, np.nan)[market_positions]

    def aligned_flag(column: str) -> np.ndarray:
        values = (
            execution_market_df[column].astype("boolean").fillna(False).to_numpy(dtype=np.bool_)
        )
        return np.append(values, False)[market_positions]

    market_batch = MarketStateBatch(
        instrument=order_instruments,
        present=present,
        price=aligned_numeric(entry_price_col),
        suspended=aligned_flag("is_suspended_flag"),
        limit_up=aligned_flag("is_limit_up_flag"),
        limit_down=aligned_flag("is_limit_down_flag"),
        trade_factor=aligned_numeric("trade_factor"),
        adv_notional=aligned_numeric("adv_notional"),
    )

    if current_holdings_df.empty:
        account_instruments = np.array([], dtype=str)
        account_notionals = np.array([], dtype=np.float64)
    else:
        required_holdings = {"instrument", "current_notional"}
        if missing := required_holdings.difference(current_holdings_df.columns):
            raise ValueError(f"current_holdings_df missing required columns: {sorted(missing)}")
        holdings = current_holdings_df[["instrument", "current_notional"]].copy()
        holdings["instrument"] = holdings["instrument"].astype(str)
        holdings["current_notional"] = pd.to_numeric(holdings["current_notional"], errors="raise")
        holdings = holdings.groupby("instrument", sort=False, as_index=False)[
            "current_notional"
        ].sum()
        account_instruments = holdings["instrument"].to_numpy(dtype=str)
        account_notionals = holdings["current_notional"].to_numpy(dtype=np.float64)
    account = AccountStateBatch(
        instrument=account_instruments,
        holding_notional=account_notionals,
        cash=float(cash_before),
    )
    execution = execute_daily_intents(intents, market_batch, account, policy)
    resolved_orders = _resolved_order_frame(orders, execution, nav=float(nav))
    fills = _compatible_fill_frame(resolved_orders, execution, policy=policy)
    return PandasExecutionResult(orders=resolved_orders, fills=fills, execution=execution)


def _resolved_order_frame(
    orders: pd.DataFrame,
    execution: ExecutionResult,
    *,
    nav: float,
) -> pd.DataFrame:
    out = orders.copy()
    fill_intent_index = execution.fills.intent_index
    resolved_delta = np.empty(len(out), dtype=np.float64)
    resolved_delta[fill_intent_index] = execution.fills.requested_notional
    previous = pd.to_numeric(out["prev_notional"], errors="raise").to_numpy(dtype=np.float64)
    target = previous + resolved_delta
    weight_scale = max(float(nav), EPS)
    out[["target_notional", "delta_notional", "prev_weight", "target_weight", "delta_weight"]] = (
        np.column_stack(
            (
                target,
                resolved_delta,
                previous / weight_scale,
                target / weight_scale,
                resolved_delta / weight_scale,
            )
        )
    )
    return out


def _compatible_fill_frame(
    orders: pd.DataFrame,
    execution: ExecutionResult,
    *,
    policy: ExecutionPolicy,
) -> pd.DataFrame:
    fill = execution.fills
    intent_index = fill.intent_index

    def take_numeric(column: str) -> np.ndarray:
        return pd.to_numeric(orders[column], errors="raise").to_numpy(dtype=np.float64)[
            intent_index
        ]

    def take_optional_datetime(column: str) -> pd.Series:
        if column not in orders:
            return pd.Series(pd.NaT, index=np.arange(len(intent_index)))
        return orders[column].take(intent_index).reset_index(drop=True)

    delta = take_numeric("delta_notional")
    delta_weight = take_numeric("delta_weight")
    fill_ratio = np.zeros(len(delta), dtype=np.float64)
    np.divide(fill.fill_notional, delta, out=fill_ratio, where=np.abs(delta) > EPS)
    fill_weight = delta_weight * fill_ratio
    frame = pd.DataFrame(
        {
            "signal_date": take_optional_datetime("signal_date"),
            "execution_date": take_optional_datetime("execution_date"),
            "instrument": fill.instrument,
            "side": fill.side,
            "prev_weight": take_numeric("prev_weight"),
            "target_weight": take_numeric("target_weight"),
            "delta_weight": delta_weight,
            "fill_weight": fill_weight,
            "fill_notional": fill.fill_notional,
            "fill_amount": fill.fill_amount,
            "fill_price": fill.fill_price,
            "trade_factor": fill.trade_factor,
            "trade_unit": np.nan if policy.trade_unit is None else float(policy.trade_unit),
            "adv_notional": fill.adv_notional,
            "participation_rate": fill.participation_rate,
            "cost_bps": fill.cost_bps,
            "commission_cost": fill.commission_cost,
            "slippage_cost": fill.slippage_cost,
            "impact_bps": fill.impact_bps,
            "impact_cost": fill.impact_cost,
            "total_cost": fill.total_cost,
            "status": fill.status,
            "execution_sequence": fill.execution_sequence,
        }
    )
    return frame[FILL_FRAME_COLUMNS]
