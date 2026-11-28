"""Reference-bundle readers over the canonical datasets (``reference_status`` /
``daily_bar`` / ``adjustment_factor``).

These used to be three hand-written ClickHouse queries against the warehouse's
``*_current`` views. They now go through ``model_bench.data.connector``:
the dataset catalog says what each column means, the run's connector decides
whether rows come from the live tables or from a materialized parquet store.

The bundle shape the join expects is unchanged — ``symbol`` (the upstream warehouse canonical /
JoinQuant form), ``trade_date`` (``datetime.date``), the data columns and
``wind_code`` — and every frame carries the dataset provenance in ``attrs``.

Semantics to keep in mind (from the warehouse's table documentation):

- tradable ``= has_bar AND NOT paused``; prices are raw exchange prices;
- ``adj_factor`` is the backward factor (1 at listing; post-adjusted =
  raw × f(t); pre-adjusted as of T = raw × f(t) / f(T)).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from data_connector.frame import PROVENANCE_ATTR
from model_bench.core.symbols import (
    add_converted_symbol_column,
    convert_symbol_series,
    normalize_symbol_text,
    to_joinquant_symbol,
)
from model_bench.data.connector import load_dataset

DAILY_STATUS_DATASET = "reference_status"
DAILY_BAR_DATASET = "daily_bar"
ADJ_FACTOR_DATASET = "adjustment_factor"

DAILY_STATUS_COLUMNS = [
    "paused",
    "is_st",
    "high_limit",
    "low_limit",
    "pre_close",
    "has_bar",
    "limit_exempt",
]


def fetch_daily_status(
    config: dict[str, Any],
    start_date: str,
    end_date: str,
    *,
    symbols: list[str] | None = None,
) -> pd.DataFrame:
    """Daily tradability status (paused / ST / raw limit prices / has_bar / limit_exempt)."""
    frame = load_dataset(
        config,
        DAILY_STATUS_DATASET,
        instruments=symbols,
        start=start_date,
        end=end_date,
        fields=DAILY_STATUS_COLUMNS,
    )
    return to_reference_frame(frame, data_columns=DAILY_STATUS_COLUMNS)


def fetch_daily_bar_close(
    config: dict[str, Any],
    start_date: str,
    end_date: str,
    *,
    symbols: list[str] | None = None,
    include_open: bool = False,
) -> pd.DataFrame:
    """Raw daily close, optionally paired with the raw open for causal gating."""
    fields = ["close"]
    data_columns = ["close_raw"]
    if include_open:
        fields.insert(0, "open")
        data_columns.insert(0, "open_raw")
    frame = load_dataset(
        config,
        DAILY_BAR_DATASET,
        instruments=symbols,
        start=start_date,
        end=end_date,
        fields=fields,
    ).rename(columns={"open": "open_raw", "close": "close_raw"})
    return to_reference_frame(frame, data_columns=data_columns)


def fetch_daily_bar_open_close(
    config: dict[str, Any],
    start_date: str,
    end_date: str,
    *,
    symbols: list[str] | None = None,
) -> pd.DataFrame:
    """Fetch both raw daily open and close observations."""
    return fetch_daily_bar_close(config, start_date, end_date, symbols=symbols, include_open=True)


def fetch_adj_factor(
    config: dict[str, Any],
    start_date: str,
    end_date: str,
    *,
    symbols: list[str] | None = None,
) -> pd.DataFrame:
    """Backward adjustment factor ``adj_factor``."""
    frame = load_dataset(
        config,
        ADJ_FACTOR_DATASET,
        instruments=symbols,
        start=start_date,
        end=end_date,
        fields=["adj_factor"],
    )
    return to_reference_frame(frame, data_columns=["adj_factor"])


def to_reference_frame(frame: pd.DataFrame, *, data_columns: list[str]) -> pd.DataFrame:
    """Canonical ``(datetime, instrument, …)`` → bundle ``(symbol, trade_date, …, wind_code)``."""
    provenance = frame.attrs.get(PROVENANCE_ATTR)
    out = pd.DataFrame(
        {
            "symbol": convert_symbol_series(
                frame["instrument"], target="joinquant", errors="raise"
            ),
            "trade_date": pd.to_datetime(frame["datetime"]).dt.date,
        }
    )
    for col in data_columns:
        out[col] = frame[col].to_numpy() if col in frame.columns else pd.NA
    out["wind_code"] = convert_symbol_series(frame["instrument"], target="wind", errors="raise")
    out = out.sort_values(["symbol", "trade_date"], kind="mergesort").reset_index(drop=True)
    if provenance is not None:
        out.attrs[PROVENANCE_ATTR] = provenance
    return out


def normalize_reference_frame(
    df: pd.DataFrame,
    *,
    symbol_col: str = "symbol",
) -> pd.DataFrame:
    """
    Normalize a reference frame (canonical / JoinQuant symbols) and append ``wind_code``.

    Kept for local bundles and fixtures that already carry the bundle shape.
    An empty input still carries the join columns: a reference table legitimately
    returns no rows when the requested window falls outside its coverage, and the
    caller merges on ``wind_code`` — dropping the column for empty input would
    surface that as an unrelated ``KeyError`` far away from the empty table.
    """
    out = df.copy()
    if out.empty:
        if "wind_code" not in out.columns:
            out["wind_code"] = pd.Series(dtype="object")
        if "trade_date" in out.columns:
            out["trade_date"] = pd.Series(dtype="object")
        return out

    out[symbol_col] = (
        out[symbol_col].astype(str).map(normalize_symbol_text).map(to_joinquant_symbol)
    )
    out = add_converted_symbol_column(
        out,
        source_col=symbol_col,
        target_col="wind_code",
        target="wind",
    )
    if "trade_date" in out.columns:
        out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.date
    return out


# Backwards-compatible name; the frame shape is unchanged.
normalize_joinquant_reference_frame = normalize_reference_frame


__all__ = [
    "ADJ_FACTOR_DATASET",
    "DAILY_BAR_DATASET",
    "DAILY_STATUS_COLUMNS",
    "DAILY_STATUS_DATASET",
    "fetch_adj_factor",
    "fetch_daily_bar_close",
    "fetch_daily_bar_open_close",
    "fetch_daily_status",
    "normalize_joinquant_reference_frame",
    "normalize_reference_frame",
    "to_reference_frame",
]
