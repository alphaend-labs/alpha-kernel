"""Point-in-time industry membership and its as-of expansion to a daily panel.

Source: dataset ``industry_membership`` of the data-connector catalog, read through the
run's connector (``model_bench.data.connector``). Rows are half-open intervals
``[valid_from, valid_to)`` per ``(taxonomy, instrument)``; ``valid_to`` NULL means still
current. Expanding to a daily frame is an as-of lookup on ``valid_from`` followed by a
``valid_to`` check — never a back-fill from today's classification, which would leak the
future into the backtest.

Currently ingested taxonomies: ``sw_l1`` / ``sw_l2`` / ``sw_l3`` (Shenwan levels 1-3,
Tushare source, history re-keyed to the SWS 2021 codes so one code set spans the whole
range). ``jq_l1`` / ``jq_l2`` / ``zjw`` are declared in the contract but not loaded.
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
from model_bench.core.vendor_codes import VendorCodeResolver
from model_bench.data.connector import load_dataset
from model_bench.data.instrument_codes import (
    require_legacy_bse_resolved,
    resolve_vendor_code_resolver,
)

INDUSTRY_MEMBERSHIP_DATASET = "industry_membership"
DEFAULT_TAXONOMY = "sw_l1"
TAXONOMIES = ("sw_l1", "sw_l2", "sw_l3", "jq_l1", "jq_l2", "zjw")
MEMBERSHIP_COLUMNS = [
    "instrument",
    "wind_code",
    "taxonomy",
    "industry_code",
    "industry_name",
    "valid_from",
    "valid_to",
    "derivation",
    "source",
]


def fetch_industry_membership(
    config: dict[str, Any],
    *,
    taxonomy: str = DEFAULT_TAXONOMY,
    start_date: str,
    end_date: str,
    symbols: list[str] | None = None,
) -> pd.DataFrame:
    """Fetch membership intervals overlapping ``[start_date, end_date]`` for one taxonomy.

    ``instrument`` comes back in qlib form (``SH600000``); ``wind_code`` is added for
    joins with the reference bundle. ``valid_from`` / ``valid_to`` are ``datetime64``.
    """
    taxonomy = _validate_taxonomy(taxonomy)
    frame = load_dataset(
        config,
        INDUSTRY_MEMBERSHIP_DATASET,
        instruments=symbols,
        start=start_date,
        end=end_date,
        filters={"taxonomy": taxonomy},
    )
    return normalize_membership_frame(frame)


def normalize_membership_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Any symbol form → qlib ``instrument`` + ``wind_code``; dates → datetime64."""
    provenance = frame.attrs.get(PROVENANCE_ATTR)
    out = frame.copy()
    if out.empty:
        empty = pd.DataFrame({col: pd.Series(dtype="object") for col in MEMBERSHIP_COLUMNS})
        if provenance is not None:
            empty.attrs[PROVENANCE_ATTR] = provenance
        return empty
    canonical = out["instrument"].astype(str).map(normalize_symbol_text).map(to_joinquant_symbol)
    out["instrument"] = convert_symbol_series(canonical, target="qlib", errors="raise")
    out["wind_code"] = convert_symbol_series(canonical, target="wind", errors="raise")
    out["valid_from"] = pd.to_datetime(out["valid_from"])
    out["valid_to"] = pd.to_datetime(out["valid_to"], errors="coerce")
    for col in ("taxonomy", "industry_code", "industry_name", "derivation", "source"):
        out[col] = out[col].astype(str)
    out = out[MEMBERSHIP_COLUMNS].sort_values(["instrument", "valid_from"]).reset_index(drop=True)
    if provenance is not None:
        out.attrs[PROVENANCE_ATTR] = provenance
    return out


def expand_membership_as_of(
    membership: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    date_col: str = "datetime",
    instrument_col: str = "instrument",
    value_col: str = "industry",
    resolver: VendorCodeResolver | None = None,
) -> pd.DataFrame:
    """Attach the membership that holds on each ``(date, instrument)`` of ``panel``.

    Returns ``panel[[date_col, instrument_col]]`` plus ``value_col`` (the industry code)
    and ``industry_name``; rows without a valid interval get NaN, so the neutralization
    stage sees them as missing exposure rather than as a made-up bucket.
    """
    resolver = resolver or VendorCodeResolver()
    keys = panel[[date_col, instrument_col]].copy()
    keys[date_col] = pd.to_datetime(keys[date_col])
    keys[instrument_col] = convert_symbol_series(
        keys[instrument_col], target="qlib", errors="raise"
    )
    keys["_vendor_join"] = resolver.resolve_series(keys[instrument_col])
    keys = keys.drop_duplicates().sort_values([date_col, instrument_col]).reset_index(drop=True)
    keys["_order"] = range(len(keys))

    if membership.empty:
        keys[value_col] = pd.Series(pd.NA, index=keys.index, dtype="object")
        keys["industry_name"] = pd.Series(pd.NA, index=keys.index, dtype="object")
        return keys.drop(columns=["_order", "_vendor_join"])

    intervals = membership[
        ["instrument", "industry_code", "industry_name", "valid_from", "valid_to"]
    ].copy()
    intervals["valid_from"] = pd.to_datetime(intervals["valid_from"])
    intervals["valid_to"] = pd.to_datetime(intervals["valid_to"], errors="coerce")
    intervals["_vendor_join"] = resolver.resolve_series(intervals["instrument"])
    intervals = intervals.sort_values(["valid_from", "_vendor_join"]).reset_index(drop=True)

    merged = pd.merge_asof(
        keys.sort_values(date_col),
        intervals.drop(columns=["instrument"]),
        left_on=date_col,
        right_on="valid_from",
        by="_vendor_join",
        direction="backward",
        allow_exact_matches=True,
    )
    holds = merged["valid_from"].notna() & (
        merged["valid_to"].isna() | (merged[date_col] < merged["valid_to"])
    )
    merged[value_col] = merged["industry_code"].where(holds)
    merged["industry_name"] = merged["industry_name"].where(holds)
    out = merged.sort_values("_order")[[date_col, instrument_col, value_col, "industry_name"]]
    return out.reset_index(drop=True)


def build_industry_exposure_panel(
    config: dict[str, Any],
    panel: pd.DataFrame,
    *,
    taxonomy: str = DEFAULT_TAXONOMY,
    date_col: str = "datetime",
    instrument_col: str = "instrument",
    value_col: str = "industry",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch membership for the panel's instruments and window, expand as-of, report coverage."""
    resolver = resolve_vendor_code_resolver(config)
    require_legacy_bse_resolved(resolver, panel[instrument_col], config=config)
    dates = pd.to_datetime(panel[date_col])
    instruments = sorted(
        convert_symbol_series(
            resolver.resolve_series(panel[instrument_col]),
            target="wind",
            errors="raise",
        )
        .dropna()
        .unique()
        .tolist()
    )
    membership = fetch_industry_membership(
        config,
        taxonomy=taxonomy,
        start_date=str(dates.min().date()),
        end_date=str(dates.max().date()),
        symbols=instruments,
    )
    exposure = expand_membership_as_of(
        membership,
        panel,
        date_col=date_col,
        instrument_col=instrument_col,
        value_col=value_col,
        resolver=resolver,
    )
    covered = exposure[value_col].notna()
    stats = {
        "taxonomy": taxonomy,
        "provenance": membership.attrs.get(PROVENANCE_ATTR),
        "membership_rows": int(len(membership)),
        "panel_rows": int(len(exposure)),
        "covered_rows": int(covered.sum()),
        "coverage_ratio": float(covered.mean()) if len(exposure) else 0.0,
        "industries": int(exposure.loc[covered, value_col].nunique()),
        "uncovered_instruments": sorted(exposure.loc[~covered, instrument_col].unique().tolist())[
            :50
        ],
    }
    return exposure, stats


def _validate_taxonomy(taxonomy: str) -> str:
    text = str(taxonomy).strip().lower()
    if text not in TAXONOMIES:
        raise ValueError(f"industry taxonomy must be one of {TAXONOMIES}, got {taxonomy!r}")
    return text


__all__ = [
    "DEFAULT_TAXONOMY",
    "INDUSTRY_MEMBERSHIP_DATASET",
    "MEMBERSHIP_COLUMNS",
    "TAXONOMIES",
    "build_industry_exposure_panel",
    "expand_membership_as_of",
    "fetch_industry_membership",
    "normalize_membership_frame",
]
