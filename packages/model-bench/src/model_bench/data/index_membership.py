"""Point-in-time index constituents from the canonical dataset ``index_membership``."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from model_bench.core.symbols import convert_symbol_series
from model_bench.data.connector import load_dataset

INDEX_MEMBERSHIP_DATASET = "index_membership"
INDEX_CODES = {"csi300": "000300.XSHG", "csi500": "000905.XSHG", "sz50": "000016.XSHG"}


def fetch_index_membership(
    config: dict[str, Any], *, market: str, trade_date: str | date
) -> pd.DataFrame:
    """Constituents holding on ``trade_date`` (half-open PIT intervals), qlib ``instrument``
    plus ``vendor_code`` (Wind form) for the highfreq filters."""
    key = str(market).strip().lower()
    if key not in INDEX_CODES:
        raise ValueError(
            f"Unsupported index market: {market!r}; expected one of {tuple(INDEX_CODES)}"
        )
    value = trade_date.isoformat() if isinstance(trade_date, date) else str(trade_date)
    frame = load_dataset(
        config,
        INDEX_MEMBERSHIP_DATASET,
        as_of=value,
        filters={"index_code": INDEX_CODES[key]},
    )
    if frame.empty:
        raise LookupError(f"No index membership for market={key} as_of={value}")
    frame = frame.sort_values("instrument", kind="mergesort").reset_index(drop=True)
    frame["vendor_code"] = convert_symbol_series(frame["instrument"], target="wind", errors="raise")
    return frame


__all__ = ["INDEX_CODES", "INDEX_MEMBERSHIP_DATASET", "fetch_index_membership"]
