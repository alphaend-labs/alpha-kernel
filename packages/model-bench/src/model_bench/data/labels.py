"""Label construction utilities for future return prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import qlib
from qlib.data import D


def add_future_return_labels(
    df: pd.DataFrame,
    close_col: str = "close",
    horizons: list[int] | None = None,
    trade_delay: int = 1,
    instrument_col: str = "instrument",
    date_col: str = "datetime",
    split_col: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Add multi-horizon future return labels grouped by instrument.

    For horizon h and trade_delay d:
        label_h = close.shift(-(d + h)) / close.shift(-d) - 1

    If split_col is provided, labels are generated independently inside each
    instrument x split segment so targets cannot cross train/valid/test boundaries.
    """
    horizons = horizons or [1, 5, 10]

    if close_col not in df.columns:
        raise ValueError(f"Close column '{close_col}' not found in dataframe.")

    if instrument_col not in df.columns or date_col not in df.columns:
        raise ValueError(f"Required columns '{instrument_col}' and '{date_col}' must exist.")
    if split_col is not None and split_col not in df.columns:
        raise ValueError(f"Required split column '{split_col}' must exist.")

    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out = out.sort_values([instrument_col, date_col]).reset_index(drop=True)

    label_cols: list[str] = []
    group_cols = [instrument_col]
    if split_col is not None:
        group_cols.append(split_col)
    grouped = out.groupby(group_cols, group_keys=False, sort=False)
    for horizon in horizons:
        label_col = f"label_{int(horizon)}d"
        base_price = grouped[close_col].shift(-trade_delay)
        future_price = grouped[close_col].shift(-(trade_delay + int(horizon)))
        out[label_col] = future_price / base_price - 1.0
        label_cols.append(label_col)

    return out, label_cols


def add_alphaloop_return_label(
    df: pd.DataFrame,
    *,
    provider_uri: str,
    market: str,
    expression: str = "Ref($close, -2) / Ref($close, -1) - 1",
    start_time: str,
    end_time: str,
    region: str = "cn",
    instrument_col: str = "instrument",
    date_col: str = "datetime",
    label_col: str = "label_1d",
) -> tuple[pd.DataFrame, list[str]]:
    """Attach the flat-panel label produced by AlphaLoop's Qlib path."""
    qlib.init(provider_uri=provider_uri, region=region)
    label_df = D.features(
        D.instruments(market),
        [expression],
        start_time=start_time,
        end_time=end_time,
        freq="day",
    ).reset_index()
    value_col = str(label_df.columns[-1])
    label_df = label_df.rename(columns={value_col: label_col})
    label_df[date_col] = pd.to_datetime(label_df[date_col])
    base = df.copy()
    base[date_col] = pd.to_datetime(base[date_col])
    merged = base.merge(
        label_df[[date_col, instrument_col, label_col]],
        on=[date_col, instrument_col],
        how="inner",
        validate="one_to_one",
    )
    return merged, [label_col]


def add_strict_future_return_labels(
    df: pd.DataFrame,
    *,
    close_col: str = "close",
    horizons: list[int] | None = None,
    trade_delay: int = 1,
    instrument_col: str = "instrument",
    date_col: str = "datetime",
    split_col: str = "split",
    calendar_dates: pd.Index | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Add calendar-aligned, split-purged future-return labels.

    Without an explicit calendar, use every date present in the source panel.
    Each instrument is reindexed onto that calendar before offsets are applied,
    so a missing suspended row produces an unavailable label instead of silently
    advancing to the next observed row. A label is retained only when its
    sample date, delayed base date, and horizon end date belong to the same
    non-unused split.
    """
    horizons = horizons or [1, 5, 10]
    if trade_delay < 0:
        raise ValueError(f"trade_delay must be non-negative, got {trade_delay}.")
    if close_col not in df.columns:
        raise ValueError(f"Close column {close_col} not found in dataframe.")
    required = [instrument_col, date_col, split_col]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Required columns are missing: {missing}")

    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    if out.duplicated([instrument_col, date_col]).any():
        raise ValueError("Strict labels require unique instrument/date rows.")
    out = out.sort_values([instrument_col, date_col]).reset_index(drop=True)

    calendar = pd.DatetimeIndex(
        sorted(
            pd.unique(out[date_col]) if calendar_dates is None else pd.to_datetime(calendar_dates)
        )
    )
    if calendar.empty:
        raise ValueError("Strict labels require at least one calendar date.")
    date_splits = out[[date_col, split_col]].drop_duplicates()
    if date_splits.duplicated(date_col).any():
        raise ValueError("Strict labels require one split assignment per calendar date.")
    date_splits = date_splits.set_index(date_col)[split_col].reindex(calendar)
    if date_splits.isna().any():
        raise ValueError("Strict label calendar contains dates without a split assignment.")

    instruments = sorted(out[instrument_col].astype(str).unique())
    instrument_index = {instrument: index for index, instrument in enumerate(instruments)}
    normalized = out.assign(**{instrument_col: out[instrument_col].astype(str)})
    close_grid = normalized.pivot(index=date_col, columns=instrument_col, values=close_col).reindex(
        index=calendar, columns=instruments
    )
    row_present_grid = (
        normalized.assign(_row_present=True)
        .pivot(index=date_col, columns=instrument_col, values="_row_present")
        .reindex(index=calendar, columns=instruments)
        .astype("boolean")
        .fillna(False)
        .astype(bool)
    )
    last_observation_dates = normalized.groupby(instrument_col)[date_col].max()
    sample_positions = (
        out[date_col].map({date: index for index, date in enumerate(calendar)}).to_numpy()
    )
    instrument_positions = out[instrument_col].astype(str).map(instrument_index).to_numpy()
    sample_splits = date_splits.to_numpy()[sample_positions]
    split_values = date_splits.to_numpy()

    labels: list[str] = []
    audit: dict[str, Any] = {
        "profile": "strict_oos",
        "calendar_start": str(calendar.min()),
        "calendar_end": str(calendar.max()),
        "calendar_size": int(len(calendar)),
        "trade_delay": int(trade_delay),
        "horizon_values": [int(horizon) for horizon in horizons],
        "horizons": {},
        "boundaries": {},
        "splits": {},
    }

    boundary_specs: list[tuple[str, str, str, int, int]] = []
    for left_split, right_split, boundary_name in (
        ("train", "valid", "train_to_valid"),
        ("valid", "test", "valid_to_test"),
    ):
        left_positions = np.flatnonzero(split_values == left_split)
        right_positions = np.flatnonzero(split_values == right_split)
        if not left_positions.size or not right_positions.size:
            continue
        left_end = int(left_positions.max())
        right_start = int(right_positions.min())
        if left_end < right_start:
            boundary_specs.append((boundary_name, left_split, right_split, left_end, right_start))

    for boundary_name, left_split, right_split, _left_end, right_start in boundary_specs:
        audit["boundaries"][boundary_name] = {
            "left_split": left_split,
            "right_split": right_split,
            "right_start_date": str(calendar[right_start]),
            "horizons": {},
        }

    horizon_masks: dict[str, dict[str, np.ndarray]] = {}
    for horizon in horizons:
        horizon = int(horizon)
        label_col = f"label_{horizon}d"
        labels.append(label_col)
        base_positions = sample_positions + int(trade_delay)
        end_positions = base_positions + horizon
        in_calendar = (base_positions < len(calendar)) & (end_positions < len(calendar))
        base_safe = base_positions.clip(0, len(calendar) - 1)
        end_safe = end_positions.clip(0, len(calendar) - 1)
        base_dates = calendar[base_safe]
        end_dates = calendar[end_safe]
        base_splits = split_values[base_safe]
        end_splits = split_values[end_safe]
        same_split = (
            in_calendar
            & (sample_splits != "unused")
            & (sample_splits == base_splits)
            & (sample_splits == end_splits)
        )

        base_prices = close_grid.to_numpy()[base_safe, instrument_positions]
        end_prices = close_grid.to_numpy()[end_safe, instrument_positions]
        base_numeric = pd.to_numeric(base_prices, errors="coerce")
        end_numeric = pd.to_numeric(end_prices, errors="coerce")
        base_present = row_present_grid.to_numpy()[base_safe, instrument_positions]
        end_present = row_present_grid.to_numpy()[end_safe, instrument_positions]
        panel_row_missing = in_calendar & ~(base_present & end_present)
        sample_last_observation_dates = (
            out[instrument_col].astype(str).map(last_observation_dates).to_numpy()
        )
        panel_row_missing_after_last_observation = panel_row_missing & (
            (base_dates > sample_last_observation_dates)
            | (end_dates > sample_last_observation_dates)
        )
        panel_row_missing_with_later_observation = (
            panel_row_missing & ~panel_row_missing_after_last_observation
        )
        close_value_missing = (
            in_calendar
            & ~panel_row_missing
            & (~np.isfinite(base_numeric) | ~np.isfinite(end_numeric))
        )
        zero_base_price = (
            in_calendar
            & ~panel_row_missing
            & np.isfinite(base_numeric)
            & np.isfinite(end_numeric)
            & (base_numeric == 0)
        )
        candidate = in_calendar & ~panel_row_missing & ~close_value_missing & ~zero_base_price
        retained = same_split & candidate
        values = pd.Series(float("nan"), index=out.index, dtype="float64")
        values.loc[retained] = (
            pd.to_numeric(end_prices[retained], errors="coerce")
            / pd.to_numeric(base_prices[retained], errors="coerce")
            - 1.0
        )
        out[label_col] = values.to_numpy()
        horizon_masks[label_col] = {
            "candidate": candidate,
            "retained": retained,
            "in_calendar": in_calendar,
            "panel_row_missing": panel_row_missing,
            "panel_row_missing_after_last_observation": panel_row_missing_after_last_observation,
            "panel_row_missing_with_later_observation": panel_row_missing_with_later_observation,
            "close_value_missing": close_value_missing,
            "zero_base_price": zero_base_price,
        }

        horizon_audit: dict[str, Any] = {
            "candidate_count": int(candidate.sum()),
            "retained_count": int(retained.sum()),
            "cleared_count": int((candidate & ~retained).sum()),
            "calendar_unavailable_count": int((~in_calendar).sum()),
            "missing_price_count": int((in_calendar & ~candidate).sum()),
            "panel_row_missing_count": int(panel_row_missing.sum()),
            "panel_row_missing_after_last_observation_count": int(
                panel_row_missing_after_last_observation.sum()
            ),
            "panel_row_missing_with_later_observation_count": int(
                panel_row_missing_with_later_observation.sum()
            ),
            "close_value_missing_count": int(close_value_missing.sum()),
            "zero_base_price_count": int(zero_base_price.sum()),
            "label_start_date": str(base_dates[candidate].min()) if candidate.any() else None,
            "label_end_date": str(end_dates[candidate].max()) if candidate.any() else None,
            "retained_label_start_date": str(base_dates[retained].min())
            if retained.any()
            else None,
            "retained_label_end_date": str(end_dates[retained].max()) if retained.any() else None,
        }
        for boundary_name, left_split, _right_split, left_end, _right_start in boundary_specs:
            crossing = (
                (sample_splits == left_split)
                & in_calendar
                & ((base_positions > left_end) | (end_positions > left_end))
            )
            cleared = crossing & candidate & ~retained
            retained_before_boundary = (sample_splits == left_split) & retained & ~crossing
            audit["boundaries"][boundary_name]["horizons"][label_col] = {
                "crossing_sample_count": int(crossing.sum()),
                "cleared_count": int(cleared.sum()),
                "retained_count": int(retained_before_boundary.sum()),
                "cleared_label_start_date": str(base_dates[cleared].min())
                if cleared.any()
                else None,
                "cleared_label_end_date": str(end_dates[cleared].max()) if cleared.any() else None,
                "retained_label_start_date": str(base_dates[retained_before_boundary].min())
                if retained_before_boundary.any()
                else None,
                "retained_label_end_date": str(end_dates[retained_before_boundary].max())
                if retained_before_boundary.any()
                else None,
            }
        audit.setdefault("horizons", {})[label_col] = horizon_audit

    for split_name in ("train", "valid", "test", "unused"):
        split_mask = sample_splits == split_name
        split_summary = audit["splits"].setdefault(split_name, {})
        split_summary["sample_count"] = int(split_mask.sum())
        candidate_masks = [
            split_mask & horizon_masks[label_col]["candidate"] for label_col in labels
        ]
        retained_masks = [split_mask & horizon_masks[label_col]["retained"] for label_col in labels]
        unavailable_masks = [
            split_mask & ~horizon_masks[label_col]["in_calendar"] for label_col in labels
        ]
        candidate_any = (
            np.logical_or.reduce(candidate_masks) if candidate_masks else np.zeros_like(split_mask)
        )
        retained_all = (
            np.logical_and.reduce(retained_masks) if retained_masks else np.zeros_like(split_mask)
        )
        unavailable_any = (
            np.logical_or.reduce(unavailable_masks)
            if unavailable_masks
            else np.zeros_like(split_mask)
        )
        split_summary["candidate_count"] = int(candidate_any.sum())
        split_summary["retained_count"] = int(retained_all.sum())
        split_summary["cleared_count"] = int((candidate_any & ~retained_all).sum())
        split_summary["calendar_unavailable_count"] = int(unavailable_any.sum())

        for label_col in labels:
            masks = horizon_masks[label_col]
            split_candidate = split_mask & masks["candidate"]
            split_retained = split_mask & masks["retained"]
            split_summary[label_col] = {
                "candidate_count": int(split_candidate.sum()),
                "retained_count": int(split_retained.sum()),
                "cleared_count": int((split_candidate & ~split_retained).sum()),
                "calendar_unavailable_count": int((split_mask & ~masks["in_calendar"]).sum()),
                "panel_row_missing_count": int((split_mask & masks["panel_row_missing"]).sum()),
                "panel_row_missing_after_last_observation_count": int(
                    (split_mask & masks["panel_row_missing_after_last_observation"]).sum()
                ),
                "panel_row_missing_with_later_observation_count": int(
                    (split_mask & masks["panel_row_missing_with_later_observation"]).sum()
                ),
                "close_value_missing_count": int((split_mask & masks["close_value_missing"]).sum()),
                "zero_base_price_count": int((split_mask & masks["zero_base_price"]).sum()),
            }

    return out, labels, audit
