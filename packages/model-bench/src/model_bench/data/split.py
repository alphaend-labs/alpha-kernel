"""Time-based split utilities for train/valid/test partitioning."""

from __future__ import annotations

import pandas as pd


def assign_time_split(
    df: pd.DataFrame,
    split_config: dict,
    date_col: str = "datetime",
) -> pd.DataFrame:
    """Assign split column values: train, valid, test, or unused."""
    required = [
        "train_start",
        "train_end",
        "valid_start",
        "valid_end",
        "test_start",
        "test_end",
    ]
    missing = [key for key in required if key not in split_config]
    if missing:
        raise ValueError(f"Missing split config keys: {missing}")

    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    ref_tz = out[date_col].dt.tz

    train_start = _parse_split_bound(split_config["train_start"], end=False, tz=ref_tz)
    train_end = _parse_split_bound(split_config["train_end"], end=True, tz=ref_tz)
    valid_start = _parse_split_bound(split_config["valid_start"], end=False, tz=ref_tz)
    valid_end = _parse_split_bound(split_config["valid_end"], end=True, tz=ref_tz)
    test_start = _parse_split_bound(split_config["test_start"], end=False, tz=ref_tz)
    test_end = _parse_split_bound(split_config["test_end"], end=True, tz=ref_tz)

    if not (train_start <= train_end < valid_start <= valid_end < test_start <= test_end):
        raise ValueError(
            "Split date ranges overlap or are unordered. "
            "Expected: train_end < valid_start and valid_end < test_start."
        )

    out["split"] = "unused"

    out.loc[(out[date_col] >= train_start) & (out[date_col] <= train_end), "split"] = "train"
    out.loc[(out[date_col] >= valid_start) & (out[date_col] <= valid_end), "split"] = "valid"
    out.loc[(out[date_col] >= test_start) & (out[date_col] <= test_end), "split"] = "test"

    return out


def _parse_split_bound(value: str | pd.Timestamp, *, end: bool, tz) -> pd.Timestamp:
    """
    Parse a config split boundary.

    Date-only strings use start-of-day for starts and end-of-day for ends so minute
    bars on the boundary date are included.
    """
    raw = str(value).strip()
    ts = pd.Timestamp(pd.to_datetime(raw))
    # to_datetime raises on invalid input, so ts is always a real Timestamp (never NaT);
    # the asserts narrow the pandas-stub Timestamp|NaTType union for normalize() and the return.
    assert isinstance(ts, pd.Timestamp)
    if _is_date_only(raw):
        ts = ts.normalize()
        if end:
            ts = ts + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    assert isinstance(ts, pd.Timestamp)
    return _align_timestamp_tz(ts, tz)


def _is_date_only(raw: str) -> bool:
    text = raw.strip()
    if len(text) <= 10:
        return True
    return " " not in text and "T" not in text


def _align_timestamp_tz(ts: pd.Timestamp, tz) -> pd.Timestamp:
    """Align a split boundary to the timezone of the panel datetime column."""
    if tz is None:
        return ts.tz_localize(None) if ts.tzinfo is not None else ts
    if ts.tzinfo is None:
        return ts.tz_localize(tz)
    return ts.tz_convert(tz)


def get_split_summary(df: pd.DataFrame, split_col: str = "split") -> dict:
    """Return sample count and date range for each split."""
    if split_col not in df.columns:
        raise ValueError(f"Split column '{split_col}' not found.")
    if "datetime" not in df.columns:
        raise ValueError("Column 'datetime' not found for date range summary.")

    summary: dict[str, dict[str, str | int | None]] = {}
    for split_name, group in df.groupby(split_col):
        summary[str(split_name)] = {
            "count": int(len(group)),
            "start": str(group["datetime"].min()) if not group.empty else None,
            "end": str(group["datetime"].max()) if not group.empty else None,
        }
    return summary
