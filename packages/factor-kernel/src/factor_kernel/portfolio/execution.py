"""Order execution helpers for portfolio backtests."""

from __future__ import annotations

import pandas as pd

# Canonical column order of the per-rebalance fill frame produced here and reused
# by the engine for empty/concat fallbacks. Single source of truth.
FILL_FRAME_COLUMNS: list[str] = [
    "signal_date",
    "execution_date",
    "instrument",
    "side",
    "prev_weight",
    "target_weight",
    "delta_weight",
    "fill_weight",
    "fill_notional",
    "fill_amount",
    "fill_price",
    "trade_factor",
    "trade_unit",
    "adv_notional",
    "participation_rate",
    "cost_bps",
    "commission_cost",
    "slippage_cost",
    "impact_bps",
    "impact_cost",
    "total_cost",
    "status",
    "execution_sequence",
]


def execute_qlib_daily_orders(
    *,
    orders_df: pd.DataFrame,
    execution_market_df: pd.DataFrame,
    entry_price_col: str,
    commission_bps: float,
    slippage_bps: float,
    buy_cost_bps: float | None = None,
    sell_cost_bps: float | None = None,
    min_cost: float = 0.0,
    cost_mode: str = "legacy",
    fill_model: str = "full",
    max_fill_ratio: float = 1.0,
    current_holdings_df: pd.DataFrame | None = None,
    cash_before: float = 0.0,
    risk_degree: float = 1.0,
    use_qlib_budget: bool = True,
    nav: float = 1.0,
    trade_unit: float | None = None,
    forbid_all_trade_at_limit: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compatibility facade for the shared sell-then-buy execution coordinator."""
    if orders_df.empty:
        return orders_df.copy(), pd.DataFrame(columns=pd.Index(FILL_FRAME_COLUMNS))

    # Lazy imports avoid a module-load cycle: the adapter imports the legacy
    # fill-column contract from this module. Business rules live in the core.
    from .execution_adapters import execute_pandas_daily_intents
    from .execution_schema import ExecutionPolicy

    holdings = current_holdings_df
    if holdings is None:
        derived = orders_df.loc[
            orders_df["side"].astype(str).eq("sell"), ["instrument", "prev_notional"]
        ].copy()
        holdings = derived.rename(columns={"prev_notional": "current_notional"})

    adapted = execute_pandas_daily_intents(
        orders_df=orders_df,
        execution_market_df=execution_market_df,
        current_holdings_df=holdings,
        cash_before=float(cash_before),
        nav=float(nav),
        entry_price_col=entry_price_col,
        policy=ExecutionPolicy(
            budget_policy="qlib_equal" if use_qlib_budget else "target_notional",
            risk_degree=float(risk_degree),
            fill_model=fill_model,
            max_fill_ratio=float(max_fill_ratio),
            commission_bps=float(commission_bps),
            slippage_bps=float(slippage_bps),
            cost_mode=cost_mode,
            buy_cost_bps=buy_cost_bps,
            sell_cost_bps=sell_cost_bps,
            min_cost=float(min_cost),
            trade_unit=trade_unit,
            limit_trade_mode="all_trades" if forbid_all_trade_at_limit else "directional",
        ),
    )
    orders = adapted.orders.sort_values(["execution_sequence", "instrument"]).reset_index(drop=True)
    return orders, adapted.fills
