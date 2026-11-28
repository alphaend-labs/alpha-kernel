"""Holdings and account updates for portfolio backtests."""

from __future__ import annotations

from typing import Any

import pandas as pd

PORTFOLIO_CURVE_COLUMNS = [
    "datetime",
    "signal_date",
    "execution_date",
    "return_end_date",
    "strategy_mode",
    "benchmark_return",
    "top_return",
    "bottom_return",
    "spread_return",
    "top_excess_return",
    "top_turnover",
    "gross_return",
    "trading_cost",
    "cost_drag",
    "signal_rank_score_overlap_corr",
    "signal_rank_score_churn",
    "missing_return_count",
    "nav_end",
    "cash_end",
    "gross_exposure_end",
    "cumulative_benchmark_return",
    "cumulative_gross_return",
    "cumulative_top_return",
    "cumulative_spread_return",
    "cumulative_top_excess_return",
    "cumulative_top_relative_return",
    "cumulative_gross_relative_return",
]


def apply_fills(
    *,
    current_holdings_df: pd.DataFrame,
    fills_df: pd.DataFrame,
    nav: float,
    cash: float,
) -> dict[str, Any]:
    current = (
        current_holdings_df[["instrument", "current_notional"]]
        .groupby("instrument", sort=False)["current_notional"]
        .sum()
    )
    fills = (
        fills_df[["instrument", "fill_notional", "total_cost"]]
        .groupby("instrument", sort=False)
        .agg(
            fill_notional=("fill_notional", "sum"),
            total_cost=("total_cost", "sum"),
        )
    )

    # Both sides are already aggregated by instrument.  Aligning their
    # indexed series avoids materializing two intermediate merge frames.  The
    # explicit sort preserves the row order produced by the legacy outer
    # merge, which is part of the observable backtest artifact.
    instruments = current.index.union(fills.index, sort=True)
    current_notional = pd.to_numeric(current.reindex(instruments), errors="coerce").fillna(0.0)
    fill_notional = pd.to_numeric(
        fills["fill_notional"].reindex(instruments), errors="coerce"
    ).fillna(0.0)
    post_trade_notional = current_notional + fill_notional

    total_buys = float(fill_notional[fill_notional > 0].sum())
    total_sells = float((-fill_notional[fill_notional < 0]).sum())
    total_cost = float(fills["total_cost"].sum())
    cash_no_cost = float(cash - total_buys + total_sells)
    cash_post_cost = float(cash_no_cost - total_cost)
    turnover = float(abs(fill_notional).sum() / max(float(nav), 1.0e-12))

    post_trade_holdings = pd.DataFrame(
        {
            "instrument": instruments,
            "post_trade_notional": post_trade_notional.to_numpy(dtype=float),
        }
    )
    post_trade_holdings = post_trade_holdings.loc[
        post_trade_holdings["post_trade_notional"].abs() > 1.0e-12
    ].copy()
    return {
        "post_trade_holdings": post_trade_holdings,
        "cash_no_cost": cash_no_cost,
        "cash_post_cost": cash_post_cost,
        "total_cost": total_cost,
        "turnover": turnover,
        "nav_before": float(nav),
    }


def mark_holdings_to_qlib_bar_close(
    *,
    holdings_df: pd.DataFrame,
    fills_df: pd.DataFrame,
    execution_market_df: pd.DataFrame,
    entry_price_col: str,
    previous_mark_price: pd.Series | None = None,
    missing_return_policy: str = "raise",
) -> pd.DataFrame:
    """Mark positions at the execution bar close, matching qlib daily account timing."""
    market_cols = list(dict.fromkeys(["instrument", "close", "previous_close", entry_price_col]))
    missing_cols = [col for col in market_cols if col not in execution_market_df.columns]
    if missing_cols:
        raise ValueError(f"Execution market frame missing required columns: {missing_cols}")
    market = execution_market_df[market_cols].copy()
    fill_info = fills_df[["instrument", "fill_notional", "fill_price"]].copy()
    if previous_mark_price is None:
        mark_info = pd.DataFrame(columns=["instrument", "previous_mark_price"])
    else:
        mark_info = (
            previous_mark_price.rename("previous_mark_price")
            .rename_axis("instrument")
            .reset_index()
        )
    merged = (
        holdings_df.merge(market, on="instrument", how="left")
        .merge(fill_info, on="instrument", how="left")
        .merge(mark_info, on="instrument", how="left")
    )
    merged["fill_notional"] = pd.to_numeric(merged["fill_notional"], errors="coerce").fillna(0.0)
    merged["fill_price"] = pd.to_numeric(merged["fill_price"], errors="coerce")
    merged["close"] = pd.to_numeric(merged["close"], errors="coerce")
    merged["previous_close"] = pd.to_numeric(merged["previous_close"], errors="coerce")
    merged["previous_mark_price"] = pd.to_numeric(merged["previous_mark_price"], errors="coerce")
    pre_trade_notional = merged["post_trade_notional"].astype(float) - merged[
        "fill_notional"
    ].astype(float)
    sell_notional = merged["fill_notional"].clip(upper=0.0).astype(float)
    remaining_existing_notional = pre_trade_notional + sell_notional
    current_entry = merged[entry_price_col]
    current_close_valid = merged["close"].gt(0.0) & merged["close"].notna()
    existing_base_price = current_entry.where(current_entry.gt(0.0))
    existing_base_price = existing_base_price.fillna(merged["previous_mark_price"])
    existing_base_price = existing_base_price.fillna(merged["previous_close"])
    existing_mark_valid = existing_base_price.gt(0.0) & existing_base_price.notna()
    existing_end_notional = remaining_existing_notional.copy()
    existing_can_mark = current_close_valid & existing_mark_valid
    existing_end_notional.loc[existing_can_mark] = (
        remaining_existing_notional.loc[existing_can_mark]
        * merged.loc[existing_can_mark, "close"]
        / existing_base_price.loc[existing_can_mark]
    )
    buy_mask = merged["fill_notional"].astype(float) > 1.0e-12
    buy_can_mark = buy_mask & current_close_valid & merged["fill_price"].gt(0.0)
    buy_end_notional = pd.Series(0.0, index=merged.index, dtype=float)
    buy_end_notional.loc[buy_can_mark] = (
        merged.loc[buy_can_mark, "fill_notional"]
        * merged.loc[buy_can_mark, "close"]
        / merged.loc[buy_can_mark, "fill_price"]
    )
    end_notional = existing_end_notional + buy_end_notional
    merged["end_notional"] = end_notional
    merged["realized_return"] = (
        merged["end_notional"] / merged["post_trade_notional"].astype(float) - 1.0
    )
    existing_can_carry = ~current_close_valid & existing_mark_valid
    required_return_missing = (
        (remaining_existing_notional.abs() > 1.0e-12) & ~(existing_can_mark | existing_can_carry)
    ) | (buy_mask & ~buy_can_mark)
    merged["missing_return"] = required_return_missing
    missing_count = int(merged["missing_return"].sum())
    normalized_policy = str(missing_return_policy).strip().lower()
    if missing_count:
        if normalized_policy == "raise":
            missing_names = ", ".join(
                merged.loc[merged["missing_return"], "instrument"].astype(str).head(10).tolist()
            )
            raise ValueError(
                "Missing qlib daily mark-to-market returns for held instruments; "
                f"entry_price={entry_price_col!r}, count={missing_count}, examples=[{missing_names}]"
            )
        if normalized_policy == "zero":
            merged.loc[merged["missing_return"], "end_notional"] = merged.loc[
                merged["missing_return"], "post_trade_notional"
            ]
            merged.loc[merged["missing_return"], "realized_return"] = 0.0
            merged["missing_return"] = False
        else:
            raise ValueError("missing_return_policy must be one of: raise, zero.")
    merged["mark_price"] = merged["close"].where(current_close_valid)
    merged["mark_price"] = merged["mark_price"].fillna(merged["previous_mark_price"])
    merged["mark_price"] = merged["mark_price"].fillna(merged["previous_close"])
    merged["mark_price"] = merged["mark_price"].fillna(merged["fill_price"])
    return merged


def snapshot_holdings(
    *,
    period_holdings: pd.DataFrame,
    signal_date: pd.Timestamp,
    execution_date: pd.Timestamp,
    return_end_date: pd.Timestamp,
    nav: float,
) -> pd.DataFrame:
    if "missing_return" not in period_holdings.columns:
        raise ValueError("period_holdings missing required column: missing_return")
    out = period_holdings[["instrument", "end_notional", "realized_return"]].copy()
    out["missing_return"] = period_holdings["missing_return"].astype(bool).to_numpy()
    out["datetime"] = signal_date
    out["signal_date"] = signal_date
    out["execution_date"] = execution_date
    out["return_end_date"] = return_end_date
    out["end_weight"] = out["end_notional"].astype(float) / max(float(nav), 1.0e-12)
    return (
        out[
            [
                "datetime",
                "signal_date",
                "execution_date",
                "return_end_date",
                "instrument",
                "end_notional",
                "end_weight",
                "realized_return",
                "missing_return",
            ]
        ]
        .sort_values(["instrument"])
        .reset_index(drop=True)
    )


def build_portfolio_curve(account_df: pd.DataFrame) -> pd.DataFrame:
    if account_df.empty:
        return pd.DataFrame(columns=pd.Index(PORTFOLIO_CURVE_COLUMNS))

    out = account_df.sort_values("datetime").reset_index(drop=True).copy()
    out["cumulative_benchmark_return"] = (
        1.0 + out["benchmark_return"].astype(float)
    ).cumprod() - 1.0
    out["cumulative_gross_return"] = (1.0 + out["gross_return"].astype(float)).cumprod() - 1.0
    out["cumulative_top_return"] = (1.0 + out["top_return"].astype(float)).cumprod() - 1.0
    out["cumulative_spread_return"] = (1.0 + out["spread_return"].astype(float)).cumprod() - 1.0
    out["cumulative_top_excess_return"] = out["top_excess_return"].astype(float).cumsum()
    benchmark_nav = 1.0 + out["cumulative_benchmark_return"].astype(float)
    top_nav = 1.0 + out["cumulative_top_return"].astype(float)
    gross_nav = 1.0 + out["cumulative_gross_return"].astype(float)
    out["cumulative_top_relative_return"] = top_nav / benchmark_nav.clip(lower=1.0e-12) - 1.0
    out["cumulative_gross_relative_return"] = gross_nav / benchmark_nav.clip(lower=1.0e-12) - 1.0
    return out
