"""Market data preparation helpers for portfolio backtests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import coerce_bool
from .reference import prepare_reference_panel


def compute_adv_notional(
    df: pd.DataFrame,
    *,
    window: int = 20,
    adv_window: int | None = None,
    amount_col: str = "amount",
) -> pd.Series:
    """Compute Average Daily Volume (ADV) based on amount over previous N completed days.

    ADV_t(N) = mean(amount[t-N:t-1])
    Strictly uses historical completed days without lookahead bias.
    Missing, non-finite, non-positive amounts or insufficient history result in NaN.
    """
    eff_window = int(adv_window) if adv_window is not None else int(window)
    if eff_window < 1:
        raise ValueError(f"adv_window must be at least 1, got {eff_window}.")
    if df.empty or amount_col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=np.float64, name="adv_notional")

    work = pd.DataFrame(
        {
            "datetime": pd.to_datetime(df["datetime"]),
            "instrument": df["instrument"].astype(str),
            "amount": pd.to_numeric(df[amount_col], errors="coerce"),
        },
        index=df.index,
    )
    valid_amount = np.where(
        np.isfinite(work["amount"]) & (work["amount"] > 1.0e-12),
        work["amount"],
        np.nan,
    )
    work["_clean_amount"] = valid_amount
    if work.duplicated(["datetime", "instrument"]).any():
        raise ValueError("ADV requires unique (datetime, instrument) rows.")
    # Use the panel's trading calendar, not the last N observed rows of each asset.
    # An absent asset-day must invalidate the window rather than pull in older data.
    dates = pd.DatetimeIndex(work["datetime"].drop_duplicates().sort_values())
    amounts = work.pivot(index="datetime", columns="instrument", values="_clean_amount")
    amounts = amounts.reindex(dates)
    rolling = amounts.shift(1).rolling(eff_window, min_periods=eff_window).mean()
    values = rolling.to_numpy()[
        dates.get_indexer(work["datetime"]),
        rolling.columns.get_indexer(work["instrument"]),
    ]
    return pd.Series(values, index=df.index, dtype=np.float64, name="adv_notional")


def prepare_execution_panel(
    execution_panel_df: pd.DataFrame,
    *,
    adv_window: int = 20,
    reference_frame: pd.DataFrame | None = None,
    reference_mode: str = "legacy",
    reference_min_match_ratio: float = 1.0,
    limit_gate_mode: str = "legacy_close",
) -> pd.DataFrame:
    work = execution_panel_df.copy()
    work["datetime"] = pd.to_datetime(work["datetime"])
    work["instrument"] = work["instrument"].astype(str).str.strip()
    work, reference_manifest = prepare_reference_panel(
        work,
        reference_frame,
        mode=reference_mode,
        min_match_ratio=reference_min_match_ratio,
        limit_gate_mode=limit_gate_mode,
    )
    for col in ["open", "close", "volume", "amount"]:
        if col not in work.columns:
            work[col] = np.nan
    for col in [
        "is_suspended_flag",
        "is_st_flag",
        "is_limit_up_flag",
        "is_limit_down_flag",
        "is_limit_up_down_flag",
    ]:
        if col not in work.columns:
            work[col] = False
    work["is_suspended_flag"] = coerce_bool(work["is_suspended_flag"])
    work["is_st_flag"] = coerce_bool(work["is_st_flag"])
    work["is_limit_up_flag"] = coerce_bool(work["is_limit_up_flag"])
    work["is_limit_down_flag"] = coerce_bool(work["is_limit_down_flag"])
    work["is_limit_up_down_flag"] = coerce_bool(work["is_limit_up_down_flag"])
    work.attrs["reference_manifest"] = reference_manifest
    work = work.sort_values(["datetime", "instrument"]).reset_index(drop=True)
    work["previous_close"] = work.groupby("instrument", sort=False)["close"].shift(1)
    work["bar_return_close_1d"] = np.where(
        work["previous_close"].astype(float).abs() > 1.0e-12,
        work["close"].astype(float) / work["previous_close"].astype(float) - 1.0,
        np.nan,
    )
    work["bar_return_open_1d"] = np.where(
        work["open"].astype(float).abs() > 1.0e-12,
        work["close"].astype(float) / work["open"].astype(float) - 1.0,
        np.nan,
    )

    if "adv_notional" not in work.columns:
        work["adv_notional"] = compute_adv_notional(work, window=adv_window, amount_col="amount")
    else:
        work["adv_notional"] = pd.to_numeric(work["adv_notional"], errors="coerce").astype(
            np.float64
        )
        if (work["adv_notional"] < -1.0e-12).any():
            raise ValueError("adv_notional contains negative values.")

    return work


def compute_benchmark_return(execution_market_df: pd.DataFrame) -> float:
    values = execution_market_df["bar_return_close_1d"].dropna().astype(float)
    if values.empty:
        return 0.0
    return float(values.mean())


def prepare_benchmark_returns(
    benchmark_panel_df: pd.DataFrame,
    *,
    entry_price_col: str,
) -> dict[pd.Timestamp, float]:
    """Build execution-date benchmark returns from a price or return panel."""
    if benchmark_panel_df.empty:
        raise ValueError("Benchmark panel is empty.")
    work = benchmark_panel_df.copy()
    if "datetime" not in work.columns:
        raise ValueError("Benchmark panel must contain a datetime column.")
    work["datetime"] = pd.to_datetime(work["datetime"])
    if "instrument" in work.columns and work["instrument"].nunique(dropna=True) > 1:
        raise ValueError("Benchmark panel must contain at most one instrument.")

    if "benchmark_return" in work.columns:
        out = work[["datetime", "benchmark_return"]].copy()
    else:
        price_col = str(entry_price_col).strip().lower()
        if price_col not in work.columns or "close" not in work.columns:
            raise ValueError(
                "Benchmark panel must contain benchmark_return or both "
                f"{price_col!r} and 'close' price columns."
            )
        work = work.sort_values("datetime").reset_index(drop=True)
        work["benchmark_return"] = np.where(
            work["close"].shift(1).astype(float).abs() > 1.0e-12,
            work["close"].astype(float) / work["close"].shift(1).astype(float) - 1.0,
            np.nan,
        )
        out = work[["datetime", "benchmark_return"]].copy()

    out["benchmark_return"] = pd.to_numeric(out["benchmark_return"], errors="coerce")
    out = out.dropna(subset=["benchmark_return"])
    if out.empty:
        raise ValueError("Benchmark panel has no valid benchmark returns.")
    if out["datetime"].duplicated().any():
        raise ValueError("Benchmark panel contains duplicate datetime rows.")
    return out.set_index("datetime")["benchmark_return"].astype(float).to_dict()
