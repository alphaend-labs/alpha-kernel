"""NumPy implementation of qlib_daily mark-to-market accounting.

This module exposes one component-level kernel. The surrounding portfolio
orchestration can keep using the Pandas path until each component has an
equivalent NumPy implementation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mark_holdings_to_qlib_bar_close_numpy(
    *,
    holdings_df: pd.DataFrame,
    fills_df: pd.DataFrame,
    execution_market_df: pd.DataFrame,
    entry_price_col: str,
    previous_mark_price: pd.Series | None = None,
    missing_return_policy: str = "raise",
) -> pd.DataFrame:
    """Mark holdings at the execution bar close using aligned NumPy arrays.

    The output columns and missing-data semantics match the Pandas oracle.
    Unsupported duplicate-key shapes raise NotImplementedError so the caller
    can fall back to the Pandas implementation.
    """
    market_cols = list(dict.fromkeys(["instrument", "close", "previous_close", entry_price_col]))
    missing_cols = [col for col in market_cols if col not in execution_market_df.columns]
    if missing_cols:
        raise ValueError(f"Execution market frame missing required columns: {missing_cols}")
    if holdings_df["instrument"].duplicated().any():
        raise NotImplementedError("NumPy mark kernel requires unique holding instruments.")
    if execution_market_df["instrument"].duplicated().any():
        raise NotImplementedError("NumPy mark kernel requires unique market instruments.")
    if fills_df["instrument"].duplicated().any():
        raise NotImplementedError("NumPy mark kernel requires unique fill instruments.")
    if previous_mark_price is not None and previous_mark_price.index.has_duplicates:
        raise NotImplementedError("NumPy mark kernel requires unique previous mark instruments.")

    out = holdings_df.copy().reset_index(drop=True)
    instruments = out["instrument"].astype(str).to_numpy()
    market_index = pd.Index(execution_market_df["instrument"].astype(str))
    market_positions = market_index.get_indexer(instruments)
    fill_index = pd.Index(fills_df["instrument"].astype(str))
    fill_positions = fill_index.get_indexer(instruments)

    for column in market_cols[1:]:
        values = np.full(len(out), np.nan, dtype=np.float64)
        valid = market_positions >= 0
        source = pd.to_numeric(execution_market_df[column], errors="coerce").to_numpy(
            dtype=np.float64
        )
        values[valid] = source[market_positions[valid]]
        out[column] = values

    fill_notional = np.zeros(len(out), dtype=np.float64)
    fill_price = np.full(len(out), np.nan, dtype=np.float64)
    valid_fill = fill_positions >= 0
    if valid_fill.any():
        fill_notional_source = pd.to_numeric(fills_df["fill_notional"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        fill_price_source = pd.to_numeric(fills_df["fill_price"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        fill_notional[valid_fill] = np.nan_to_num(
            fill_notional_source[fill_positions[valid_fill]], nan=0.0
        )
        fill_price[valid_fill] = fill_price_source[fill_positions[valid_fill]]
    out["fill_notional"] = fill_notional
    out["fill_price"] = fill_price

    previous_mark = np.full(len(out), np.nan, dtype=np.float64)
    if previous_mark_price is not None and len(previous_mark_price):
        previous_index = pd.Index(previous_mark_price.index.astype(str))
        previous_positions = previous_index.get_indexer(instruments)
        valid_previous = previous_positions >= 0
        previous_values = pd.to_numeric(previous_mark_price, errors="coerce").to_numpy(
            dtype=np.float64
        )
        previous_mark[valid_previous] = previous_values[previous_positions[valid_previous]]
    out["previous_mark_price"] = previous_mark

    post_trade = pd.to_numeric(out["post_trade_notional"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    close = pd.to_numeric(out["close"], errors="coerce").to_numpy(dtype=np.float64)
    previous_close = pd.to_numeric(out["previous_close"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    current_entry = pd.to_numeric(out[entry_price_col], errors="coerce").to_numpy(dtype=np.float64)

    pre_trade = post_trade - fill_notional
    sell_notional = np.minimum(fill_notional, 0.0)
    remaining_existing = pre_trade + sell_notional
    current_close_valid = np.isfinite(close) & (close > 0.0)

    existing_base = np.where(
        np.isfinite(current_entry) & (current_entry > 0.0),
        current_entry,
        np.where(
            np.isfinite(previous_mark) & (previous_mark > 0.0),
            previous_mark,
            previous_close,
        ),
    )
    existing_mark_valid = np.isfinite(existing_base) & (existing_base > 0.0)
    existing_end = remaining_existing.copy()
    existing_can_mark = current_close_valid & existing_mark_valid
    existing_end[existing_can_mark] = (
        remaining_existing[existing_can_mark]
        * close[existing_can_mark]
        / existing_base[existing_can_mark]
    )

    buy_mask = fill_notional > 1.0e-12
    buy_can_mark = buy_mask & current_close_valid & np.isfinite(fill_price) & (fill_price > 0.0)
    buy_end = np.zeros(len(out), dtype=np.float64)
    buy_end[buy_can_mark] = (
        fill_notional[buy_can_mark] * close[buy_can_mark] / fill_price[buy_can_mark]
    )
    end_notional = existing_end + buy_end
    out["end_notional"] = end_notional
    with np.errstate(divide="ignore", invalid="ignore"):
        out["realized_return"] = end_notional / post_trade - 1.0

    existing_can_carry = ~current_close_valid & existing_mark_valid
    missing = (
        (np.abs(remaining_existing) > 1.0e-12) & ~(existing_can_mark | existing_can_carry)
    ) | (buy_mask & ~buy_can_mark)
    out["missing_return"] = missing

    normalized_policy = str(missing_return_policy).strip().lower()
    missing_count = int(missing.sum())
    if missing_count:
        if normalized_policy == "raise":
            names = ", ".join(out.loc[missing, "instrument"].astype(str).head(10).tolist())
            raise ValueError(
                "Missing qlib daily mark-to-market returns for held instruments; "
                f"entry_price={entry_price_col!r}, count={missing_count}, examples=[{names}]"
            )
        if normalized_policy == "zero":
            out.loc[missing, "end_notional"] = out.loc[missing, "post_trade_notional"]
            out.loc[missing, "realized_return"] = 0.0
            out["missing_return"] = False
        else:
            raise ValueError("missing_return_policy must be one of: raise, zero.")

    mark_price = np.where(current_close_valid, close, previous_mark)
    mark_price = np.where(np.isfinite(mark_price), mark_price, previous_close)
    mark_price = np.where(np.isfinite(mark_price), mark_price, fill_price)
    out["mark_price"] = mark_price
    return out
