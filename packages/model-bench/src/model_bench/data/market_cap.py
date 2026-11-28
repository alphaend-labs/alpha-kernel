"""Daily market capitalization from the canonical dataset ``float_market_cap``.

``free_mv`` (free-float cap, Tushare free-share basis) is the contract column
``float_market_cap``; ``circ_mv`` / ``total_mv`` map onto the optional
``circ_market_cap`` / ``total_market_cap`` columns for a different denominator.
All values are CNY; the neutralization stage takes ``log`` itself. Rows come
through the run's connector (``model_bench.data.connector``).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from data_connector.frame import PROVENANCE_ATTR
from model_bench.core.symbols import (
    convert_symbol_series,
    normalize_symbol_text,
    to_joinquant_symbol,
)
from model_bench.core.vendor_codes import describe_vendor_join_collisions
from model_bench.data.connector import load_dataset
from model_bench.data.instrument_codes import (
    require_legacy_bse_resolved,
    resolve_vendor_code_resolver,
)

MARKET_CAP_DATASET = "float_market_cap"
# Source column name (kept as the user-facing choice) → canonical dataset field.
MARKET_CAP_FIELDS = {
    "free_mv": "float_market_cap",
    "circ_mv": "circ_market_cap",
    "total_mv": "total_market_cap",
}
MARKET_CAP_COLUMNS = tuple(MARKET_CAP_FIELDS)
DEFAULT_MARKET_CAP_COLUMN = "free_mv"


def fetch_market_cap(
    config: dict[str, Any],
    *,
    start_date: str,
    end_date: str,
    symbols: list[str] | None = None,
    column: str = DEFAULT_MARKET_CAP_COLUMN,
    value_col: str = "market_cap",
) -> pd.DataFrame:
    """Return ``datetime, instrument (qlib), <value_col>`` for the window; NULL caps stay NaN."""
    if column not in MARKET_CAP_COLUMNS:
        raise ValueError(f"market cap column must be one of {MARKET_CAP_COLUMNS}, got {column!r}")
    field = MARKET_CAP_FIELDS[column]
    frame = load_dataset(
        config,
        MARKET_CAP_DATASET,
        instruments=symbols,
        start=start_date,
        end=end_date,
        fields=[field],
    )
    provenance = frame.attrs.get(PROVENANCE_ATTR)
    out = normalize_market_cap_frame(frame.rename(columns={field: value_col}), value_col=value_col)
    if provenance is not None:
        out.attrs[PROVENANCE_ATTR] = provenance
    return out


def normalize_market_cap_frame(
    frame: pd.DataFrame, *, value_col: str = "market_cap"
) -> pd.DataFrame:
    out = frame.copy()
    if out.empty:
        return pd.DataFrame(
            {
                "datetime": pd.Series(dtype="datetime64[ns]"),
                "instrument": pd.Series(dtype="object"),
                value_col: pd.Series(dtype="float64"),
            }
        )
    canonical = out["instrument"].astype(str).map(normalize_symbol_text).map(to_joinquant_symbol)
    out["instrument"] = convert_symbol_series(canonical, target="qlib", errors="raise")
    out["datetime"] = pd.to_datetime(out["datetime"])
    out[value_col] = pd.to_numeric(out[value_col], errors="coerce")
    return (
        out[["datetime", "instrument", value_col]]
        .sort_values(["datetime", "instrument"])
        .reset_index(drop=True)
    )


def attach_market_cap(
    config: dict[str, Any],
    panel: pd.DataFrame,
    *,
    column: str = DEFAULT_MARKET_CAP_COLUMN,
    value_col: str = "market_cap",
    date_col: str = "datetime",
    instrument_col: str = "instrument",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Left-join the cap onto ``panel`` (instrument normalized to qlib form), keeping its other columns."""
    resolver = resolve_vendor_code_resolver(config)
    require_legacy_bse_resolved(resolver, panel[instrument_col], config=config)
    keys = panel.copy()
    keys[date_col] = pd.to_datetime(keys[date_col])
    keys[instrument_col] = convert_symbol_series(
        keys[instrument_col], target="qlib", errors="raise"
    )
    keys["_vendor_join"] = resolver.resolve_series(keys[instrument_col])
    keys = keys.drop_duplicates(subset=[date_col, instrument_col]).reset_index(drop=True)
    resolve_collisions = describe_vendor_join_collisions(
        keys, date_col=date_col, instrument_col=instrument_col
    )
    caps = fetch_market_cap(
        config,
        start_date=str(keys[date_col].min().date()),
        end_date=str(keys[date_col].max().date()),
        symbols=sorted(
            convert_symbol_series(keys["_vendor_join"], target="wind", errors="raise")
            .unique()
            .tolist()
        ),
        column=column,
        value_col=value_col,
    )
    caps = caps.rename(columns={"datetime": date_col})
    caps["_vendor_join"] = resolver.resolve_series(caps["instrument"])
    caps = caps.drop_duplicates(subset=[date_col, "_vendor_join"], keep="first")
    caps = caps.drop(columns=["instrument"])
    merged = keys.merge(
        caps,
        on=[date_col, "_vendor_join"],
        how="left",
        validate="many_to_one",
    ).drop(columns=["_vendor_join"])
    covered = merged[value_col].notna()
    stats = {
        "market_cap_column": column,
        "provenance": caps.attrs.get(PROVENANCE_ATTR),
        "panel_rows": int(len(merged)),
        "covered_rows": int(covered.sum()),
        "coverage_ratio": float(covered.mean()) if len(merged) else 0.0,
        "non_positive_rows": int((merged[value_col] <= 0).sum()),
        "resolve_collisions": resolve_collisions,
    }
    return merged, stats


__all__ = [
    "DEFAULT_MARKET_CAP_COLUMN",
    "MARKET_CAP_COLUMNS",
    "MARKET_CAP_DATASET",
    "MARKET_CAP_FIELDS",
    "attach_market_cap",
    "fetch_market_cap",
    "normalize_market_cap_frame",
]
