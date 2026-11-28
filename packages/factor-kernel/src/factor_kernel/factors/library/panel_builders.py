"""Builders for fixed-shape factor evaluation panels."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from factor_kernel.data.qlib import _flatten_columns, _normalize_index, init_qlib

from ..panel import FixedPanel, fixed_panel_from_long

_QLIB_FIELD_MAP = {
    "open": "$open",
    "high": "$high",
    "low": "$low",
    "close": "$close",
    "volume": "$volume",
    "amount": "$amount",
    "vwap": "$vwap",
}


def build_fixed_panel_from_qlib(
    *,
    provider_uri: str,
    market: str,
    start_time: str,
    end_time: str,
    fields: list[str],
    freq: str = "day",
    region: str = "cn",
    reference_frame: pd.DataFrame | None = None,
    init_fn: Callable[..., Any] | None = None,
    instruments_loader: Callable[[str], Any] | None = None,
    features_loader: Callable[..., pd.DataFrame] | None = None,
) -> FixedPanel:
    """Load qlib features and convert them to a :class:`FixedPanel`.

    The optional loader callables are test hooks.  Production calls use
    ``qlib.data.D`` after ``init_qlib``.
    """
    requested_fields = [_normalize_field_name(field) for field in fields]
    if not requested_fields:
        raise ValueError("At least one field is required.")

    qlib_fields = _qlib_fields_for_requested(requested_fields)
    if init_fn is None:
        init_fn = init_qlib
    if instruments_loader is None or features_loader is None:
        init_fn(provider_uri=provider_uri, region=region)
        from qlib.data import D

        instruments_loader = instruments_loader or D.instruments
        features_loader = features_loader or D.features

    instruments = instruments_loader(str(market))
    raw_df = features_loader(
        instruments,
        qlib_fields,
        start_time=str(start_time),
        end_time=str(end_time),
        freq=str(freq),
    )
    if raw_df is None or raw_df.empty:
        raise ValueError(
            "Qlib returned an empty feature dataframe; "
            f"market={market!r}, range={start_time}..{end_time}."
        )

    long_df = _normalize_qlib_feature_frame(raw_df)
    value_df = _build_requested_field_frame(long_df, requested_fields=requested_fields)
    panel = fixed_panel_from_long(
        value_df,
        field_columns=requested_fields,
        metadata={
            "source": "qlib",
            "provider_uri": str(provider_uri),
            "market": str(market),
            "start_time": str(start_time),
            "end_time": str(end_time),
            "freq": str(freq),
            "requested_fields": requested_fields,
            "qlib_fields": qlib_fields,
        },
    )
    masks = build_standard_masks(panel, reference_frame=reference_frame)
    return panel.replace(masks=masks)


def build_standard_masks(
    panel: FixedPanel,
    *,
    reference_frame: pd.DataFrame | None = None,
    limit_tolerance: float = 1.0e-8,
) -> dict[str, np.ndarray]:
    """Build baseline universe/tradability masks for a fixed panel."""
    field_values = list(panel.fields.values())
    universe_mask = np.zeros(panel.shape, dtype=bool)
    for values in field_values:
        universe_mask |= np.isfinite(values)

    if "open" in panel.fields and "close" in panel.fields:
        valid_price_mask = np.isfinite(panel.fields["open"]) & np.isfinite(panel.fields["close"])
    elif "close" in panel.fields:
        valid_price_mask = np.isfinite(panel.fields["close"])
    else:
        valid_price_mask = universe_mask.copy()

    suspended_mask = np.zeros(panel.shape, dtype=bool)
    st_mask = np.zeros(panel.shape, dtype=bool)
    limit_up_mask = np.zeros(panel.shape, dtype=bool)
    limit_down_mask = np.zeros(panel.shape, dtype=bool)

    if reference_frame is not None and not reference_frame.empty:
        reference_masks = _reference_masks(
            reference_frame,
            panel=panel,
            limit_tolerance=float(limit_tolerance),
        )
        suspended_mask |= reference_masks.get("suspended_mask", suspended_mask)
        st_mask |= reference_masks.get("st_mask", st_mask)
        limit_up_mask |= reference_masks.get("limit_up_mask", limit_up_mask)
        limit_down_mask |= reference_masks.get("limit_down_mask", limit_down_mask)

    tradable_mask = valid_price_mask & universe_mask & ~suspended_mask
    return {
        "universe_mask": universe_mask,
        "valid_price_mask": valid_price_mask,
        "suspended_mask": suspended_mask,
        "st_mask": st_mask,
        "limit_up_mask": limit_up_mask,
        "limit_down_mask": limit_down_mask,
        "tradable_mask": tradable_mask,
    }


def _normalize_qlib_feature_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    work = _flatten_columns(_normalize_index(raw_df))
    if "datetime" not in work.columns or "instrument" not in work.columns:
        raise ValueError("Qlib feature frame must contain datetime and instrument columns.")
    work["datetime"] = pd.to_datetime(work["datetime"])
    work["instrument"] = work["instrument"].astype(str).str.strip()
    return work.sort_values(["datetime", "instrument"]).reset_index(drop=True)


def _build_requested_field_frame(
    long_df: pd.DataFrame,
    *,
    requested_fields: list[str],
) -> pd.DataFrame:
    out = long_df[["datetime", "instrument"]].copy()
    for field in requested_fields:
        if field == "return":
            close = _required_numeric_column(long_df, "$close")
            out[field] = close.groupby(long_df["instrument"], sort=False).pct_change()
        elif field == "pre_close":
            close = _required_numeric_column(long_df, "$close")
            out[field] = close.groupby(long_df["instrument"], sort=False).shift(1)
        else:
            qlib_name = _QLIB_FIELD_MAP[field]
            out[field] = _required_numeric_column(long_df, qlib_name)
    return out


def _qlib_fields_for_requested(requested_fields: list[str]) -> list[str]:
    qlib_fields: list[str] = []
    for field in requested_fields:
        if field in {"return", "pre_close"}:
            qlib_fields.append("$close")
        elif field in _QLIB_FIELD_MAP:
            qlib_fields.append(_QLIB_FIELD_MAP[field])
        else:
            raise ValueError(f"Unsupported qlib fixed-panel field: {field!r}")
    return list(dict.fromkeys(qlib_fields))


def _normalize_field_name(field: str) -> str:
    normalized = str(field).strip()
    if normalized.startswith("$"):
        normalized = normalized[1:]
    normalized = normalized.lower()
    aliases = {"amt": "amount", "money": "amount", "returns": "return"}
    return aliases.get(normalized, normalized)


def _required_numeric_column(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        raise ValueError(f"Qlib feature frame missing required column: {column}")
    return pd.to_numeric(df[column], errors="coerce")


def _reference_masks(
    reference_frame: pd.DataFrame,
    *,
    panel: FixedPanel,
    limit_tolerance: float,
) -> dict[str, np.ndarray]:
    ref = _normalize_reference_frame(reference_frame)
    masks: dict[str, np.ndarray] = {}
    if "paused" in ref.columns:
        masks["suspended_mask"] = _boolean_reference_matrix(ref, panel=panel, column="paused")
    elif "is_suspended_flag" in ref.columns:
        masks["suspended_mask"] = _boolean_reference_matrix(
            ref,
            panel=panel,
            column="is_suspended_flag",
        )

    if "is_st" in ref.columns:
        masks["st_mask"] = _boolean_reference_matrix(ref, panel=panel, column="is_st")
    elif "is_st_flag" in ref.columns:
        masks["st_mask"] = _boolean_reference_matrix(ref, panel=panel, column="is_st_flag")

    if "is_limit_up_flag" in ref.columns:
        masks["limit_up_mask"] = _boolean_reference_matrix(
            ref,
            panel=panel,
            column="is_limit_up_flag",
        )
    elif "high_limit" in ref.columns and "close" in panel.fields:
        high_limit = _numeric_reference_matrix(ref, panel=panel, column="high_limit")
        masks["limit_up_mask"] = panel.fields["close"] >= high_limit * (1.0 - limit_tolerance)

    if "is_limit_down_flag" in ref.columns:
        masks["limit_down_mask"] = _boolean_reference_matrix(
            ref,
            panel=panel,
            column="is_limit_down_flag",
        )
    elif "low_limit" in ref.columns and "close" in panel.fields:
        low_limit = _numeric_reference_matrix(ref, panel=panel, column="low_limit")
        masks["limit_down_mask"] = panel.fields["close"] <= low_limit * (1.0 + limit_tolerance)
    return masks


def _normalize_reference_frame(reference_frame: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    if "trade_date" in reference_frame.columns and "datetime" not in reference_frame.columns:
        rename["trade_date"] = "datetime"
    if "wind_code" in reference_frame.columns and "instrument" not in reference_frame.columns:
        rename["wind_code"] = "instrument"
    ref = reference_frame.rename(columns=rename).copy()
    required = {"datetime", "instrument"}
    missing = required.difference(ref.columns)
    if missing:
        raise ValueError(f"Reference frame missing columns: {sorted(missing)}")
    ref["datetime"] = pd.to_datetime(ref["datetime"])
    ref["instrument"] = ref["instrument"].astype(str).str.strip()
    if ref.duplicated(["datetime", "instrument"], keep=False).any():
        raise ValueError("Reference frame contains duplicate (datetime, instrument) rows.")
    return ref


def _boolean_reference_matrix(
    ref: pd.DataFrame,
    *,
    panel: FixedPanel,
    column: str,
) -> np.ndarray:
    values = _numeric_reference_matrix(ref, panel=panel, column=column)
    return np.nan_to_num(values, nan=0.0).astype(bool)


def _numeric_reference_matrix(
    ref: pd.DataFrame,
    *,
    panel: FixedPanel,
    column: str,
) -> np.ndarray:
    if column not in ref.columns:
        raise ValueError(f"Reference frame missing column: {column}")
    temp = ref[["datetime", "instrument", column]].copy()
    temp[column] = pd.to_numeric(temp[column], errors="coerce")
    return fixed_panel_from_long(
        temp,
        field_columns=[column],
        dates=panel.dates,
        instruments=panel.instruments,
    ).fields[column]


__all__ = ["build_fixed_panel_from_qlib", "build_standard_masks"]
