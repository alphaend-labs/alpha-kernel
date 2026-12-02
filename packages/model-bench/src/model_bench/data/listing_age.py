"""Calculate inclusive trading-session listing age or its observable lower bound."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model_bench.core.symbols import convert_symbol_series

from .connector import load_dataset


def load_listing_age(
    panel: pd.DataFrame,
    data_config: dict[str, Any],
    source: str,
    pipeline_config: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return observed session counts, a left-censoring mask, and the listing source."""
    provider_uri = data_config.get("provider_uri")
    if not provider_uri:
        raise ValueError(
            "New-listing filtering requires data.provider_uri for its trading calendar."
        )
    provider = Path(provider_uri).expanduser()
    calendar_path = provider / "calendars" / "day.txt"
    if not calendar_path.is_file():
        raise ValueError(f"New-listing trading calendar is missing: {calendar_path}")
    calendar = pd.DatetimeIndex(
        pd.to_datetime(calendar_path.read_text(encoding="utf-8").splitlines(), format="%Y-%m-%d")
    )
    if (
        not len(calendar)
        or calendar.hasnans
        or not calendar.is_unique
        or not calendar.is_monotonic_increasing
    ):
        raise ValueError(
            f"New-listing trading calendar must contain increasing daily dates: {calendar_path}"
        )

    symbols = convert_symbol_series(panel["instrument"], target="qlib", errors="raise")
    if source == "reference":
        listing_source = "instrument_master"
        listings = load_dataset(
            pipeline_config or {},
            listing_source,
            instruments=sorted(symbols.unique()),
            fields=["list_date"],
        )
    else:
        listing_source = "qlib_all_instruments"
        listing_path = provider / "instruments" / "all.txt"
        if not listing_path.is_file():
            raise ValueError(
                f"New-listing filter requires Qlib's all-instrument file: {listing_path}"
            )
        listings = pd.read_csv(
            listing_path,
            sep="\t",
            header=None,
            usecols=[0, 1],
            names=["instrument", "list_date"],
            dtype={"instrument": "string"},
        )
    starts = listings[["instrument", "list_date"]].copy()
    # Only the current panel symbols affect the result.
    starts["instrument"] = starts["instrument"].astype("string").str.upper()
    starts = starts.loc[starts["instrument"].isin(symbols)]
    starts["list_date"] = pd.to_datetime(starts["list_date"], errors="coerce").dt.normalize()
    starts = starts.drop_duplicates()
    if starts["instrument"].duplicated().any():
        raise ValueError(f"Conflicting listing dates in {listing_source}.")
    listing_dates = symbols.map(starts.set_index("instrument")["list_date"])
    missing = listing_dates.isna()
    if missing.any():
        examples = symbols.loc[missing].drop_duplicates().head(5).tolist()
        raise ValueError(
            f"Missing listing dates in {listing_source} for panel instruments: {examples}"
        )

    panel_dates = pd.DatetimeIndex(panel["datetime"]).normalize()
    panel_positions = calendar.get_indexer(panel_dates)
    if (panel_positions < 0).any():
        raise ValueError(
            "New-listing filter found panel dates outside the provider trading calendar."
        )
    listing_dates = pd.DatetimeIndex(listing_dates)
    listing_positions = calendar.searchsorted(listing_dates, side="left")
    ages = panel_positions - listing_positions + 1
    if (ages <= 0).any():
        raise ValueError(f"New-listing filter found panel rows before listing in {listing_source}.")
    left_censored = listing_dates < calendar[0]
    if source == "qlib":
        # Qlib also uses the first available session for pre-calendar listings.
        left_censored |= listing_dates == calendar[0]
    return ages, left_censored, listing_source
