"""Single-asset sliding window builder."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def build_flat_panel_dataset(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_cols: list[str],
    *,
    instrument_col: str = "instrument",
    date_col: str = "datetime",
    split_col: str = "split",
    drop_nan_labels: bool = True,
    dataset_profile: str | None = None,
) -> dict[str, Any]:
    """Build [N, 1, F] rows without a historical lookback window."""
    required = [instrument_col, date_col, split_col, *feature_cols, *label_cols]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Required flat-panel columns are missing: {missing}")
    work_df = df.sort_values([date_col, instrument_col]).reset_index(drop=True).copy()
    work_df = work_df[work_df[split_col].astype(str) != "unused"].copy()
    if drop_nan_labels:
        work_df = work_df.dropna(subset=label_cols)
    work_df = work_df.reset_index(drop=True)
    payload = {
        "X": work_df[feature_cols].to_numpy(dtype=np.float32)[:, None, :],
        "y": work_df[label_cols].to_numpy(dtype=np.float32),
        "instrument": work_df[instrument_col].astype(str).to_numpy(dtype=object),
        "datetime": pd.to_datetime(work_df[date_col]).to_numpy(dtype="datetime64[ns]"),
        "split": work_df[split_col].astype(str).to_numpy(dtype=object),
        "feature_cols": np.asarray(feature_cols, dtype=object),
        "label_cols": np.asarray(label_cols, dtype=object),
        "dataset_layout": np.asarray("single_asset", dtype=object),
    }
    payload["dataset_profile"] = np.asarray(
        "alphaloop_compatible" if dataset_profile is None else dataset_profile, dtype=object
    )
    return payload


def build_single_asset_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_cols: list[str],
    lookback: int,
    instrument_col: str = "instrument",
    date_col: str = "datetime",
    split_col: str = "split",
    drop_nan_window: bool = True,
    drop_nan_features: bool | None = None,
    drop_nan_labels: bool | None = None,
    dataset_profile: str | None = None,
) -> dict[str, Any]:
    """
    Build [N, lookback, C] windows and aligned labels for single-asset sequences.

    Returns a dictionary with X, y, instrument, datetime, split, feature_cols, label_cols.
    """
    if lookback <= 0:
        raise ValueError(f"lookback must be positive, got {lookback}")
    if not feature_cols:
        raise ValueError("feature_cols is empty.")
    if not label_cols:
        raise ValueError("label_cols is empty.")

    for col in [instrument_col, date_col, split_col]:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in dataframe.")

    work_df = df.copy()
    work_df[date_col] = pd.to_datetime(work_df[date_col])
    work_df = work_df.sort_values([instrument_col, date_col]).reset_index(drop=True)

    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    inst_list: list[str] = []
    date_list: list[np.datetime64] = []
    split_list: list[str] = []

    if drop_nan_features is None:
        drop_nan_features = drop_nan_window
    if drop_nan_labels is None:
        drop_nan_labels = drop_nan_window

    for instrument, group in work_df.groupby(instrument_col, sort=False):
        group = group.sort_values(date_col).reset_index(drop=True)
        feat_values = group[feature_cols].to_numpy(dtype=np.float32, copy=False)
        label_values = group[label_cols].to_numpy(dtype=np.float32, copy=False)
        split_values = group[split_col].astype(str).to_numpy()
        date_values = pd.to_datetime(group[date_col]).to_numpy()

        for i in range(lookback - 1, len(group)):
            if split_values[i] == "unused":
                continue

            x_window = feat_values[i - lookback + 1 : i + 1]
            y_value = label_values[i]

            if drop_nan_features and np.isnan(x_window).any():
                continue
            if drop_nan_labels and np.isnan(y_value).any():
                continue

            x_list.append(x_window)
            y_list.append(y_value)
            inst_list.append(str(instrument))
            date_list.append(date_values[i])
            split_list.append(str(split_values[i]))

    if x_list:
        x = np.stack(x_list).astype(np.float32)
        y = np.stack(y_list).astype(np.float32)
    else:
        x = np.empty((0, lookback, len(feature_cols)), dtype=np.float32)
        y = np.empty((0, len(label_cols)), dtype=np.float32)

    payload = {
        "X": x,
        "y": y,
        "instrument": np.array(inst_list, dtype=object),
        "datetime": np.array(date_list, dtype="datetime64[ns]"),
        "split": np.array(split_list, dtype=object),
        "feature_cols": np.array(feature_cols, dtype=object),
        "label_cols": np.array(label_cols, dtype=object),
        "dataset_layout": np.array("single_asset", dtype=object),
    }
    if dataset_profile is not None:
        payload["dataset_profile"] = np.array(dataset_profile, dtype=object)
    return payload


def build_cross_section_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_cols: list[str],
    lookback: int,
    instrument_col: str = "instrument",
    date_col: str = "datetime",
    split_col: str = "split",
    drop_nan_window: bool = True,
    drop_nan_features: bool | None = None,
    drop_nan_labels: bool | None = None,
    max_stocks: int | None = None,
    pad_value: float = 0.0,
    dataset_profile: str | None = None,
) -> dict[str, Any]:
    """
    Build aligned cross-section windows.

    Each sample is one end date.  The stock axis follows a fixed sorted
    universe, and ``valid_mask`` marks slots with a complete aligned lookback
    window and usable label.
    """
    if lookback <= 0:
        raise ValueError(f"lookback must be positive, got {lookback}")
    if not feature_cols:
        raise ValueError("feature_cols is empty.")
    if not label_cols:
        raise ValueError("label_cols is empty.")

    for col in [instrument_col, date_col, split_col]:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in dataframe.")

    work_df = df.copy()
    work_df[date_col] = pd.to_datetime(work_df[date_col])
    work_df[instrument_col] = work_df[instrument_col].astype(str)
    work_df = work_df.sort_values([date_col, instrument_col]).reset_index(drop=True)

    universe: list[str] = sorted(work_df[instrument_col].unique().tolist())
    if max_stocks is not None and int(max_stocks) > 0:
        universe = universe[: int(max_stocks)]
        work_df = work_df[work_df[instrument_col].isin(universe)].copy()
    if not universe:
        raise ValueError("Cross-section universe is empty.")

    unique_dates = np.array(sorted(work_df[date_col].unique()), dtype="datetime64[ns]")
    s_size = len(universe)
    feature_dim = len(feature_cols)
    label_dim = len(label_cols)

    row_map: dict[tuple[str, np.datetime64], tuple[np.ndarray, np.ndarray, str]] = {}
    for row in work_df.itertuples(index=False):
        row_dict = row._asdict()
        inst = str(row_dict[instrument_col])
        dt = np.datetime64(pd.Timestamp(row_dict[date_col]).to_datetime64())
        features = np.array([row_dict[col] for col in feature_cols], dtype=np.float32)
        labels = np.array([row_dict[col] for col in label_cols], dtype=np.float32)
        split = str(row_dict[split_col])
        row_map[(inst, dt)] = (features, labels, split)

    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    date_list: list[np.datetime64] = []
    split_list: list[str] = []

    if drop_nan_features is None:
        drop_nan_features = drop_nan_window
    if drop_nan_labels is None:
        drop_nan_labels = drop_nan_window

    for date_idx in range(lookback - 1, len(unique_dates)):
        end_date = unique_dates[date_idx]
        split_values = [
            row_map[(inst, end_date)][2] for inst in universe if (inst, end_date) in row_map
        ]
        split = _resolve_cross_section_split(split_values)
        if split == "unused":
            continue

        window_dates = unique_dates[date_idx - lookback + 1 : date_idx + 1]
        x_panel = np.full((s_size, lookback, feature_dim), pad_value, dtype=np.float32)
        y_panel = np.full((s_size, label_dim), pad_value, dtype=np.float32)
        valid_mask = np.zeros((s_size,), dtype=bool)

        for stock_idx, instrument in enumerate(universe):
            rows = [row_map.get((instrument, dt)) for dt in window_dates]
            end_row = row_map.get((instrument, end_date))
            if end_row is None or any(item is None for item in rows):
                continue

            x_window = np.stack([item[0] for item in rows if item is not None]).astype(np.float32)
            y_value = end_row[1].astype(np.float32)
            if drop_nan_features and np.isnan(x_window).any():
                continue
            if drop_nan_labels and np.isnan(y_value).any():
                continue

            x_panel[stock_idx] = x_window
            y_panel[stock_idx] = y_value
            valid_mask[stock_idx] = True

        if not valid_mask.any():
            continue

        x_list.append(x_panel)
        y_list.append(y_panel)
        mask_list.append(valid_mask)
        date_list.append(end_date)
        split_list.append(split)

    if x_list:
        x = np.stack(x_list).astype(np.float32)
        y = np.stack(y_list).astype(np.float32)
        valid_mask = np.stack(mask_list).astype(bool)
    else:
        x = np.empty((0, s_size, lookback, feature_dim), dtype=np.float32)
        y = np.empty((0, s_size, label_dim), dtype=np.float32)
        valid_mask = np.empty((0, s_size), dtype=bool)

    payload = {
        "X": x,
        "y": y,
        "valid_mask": valid_mask,
        "instrument": np.array(universe, dtype=object),
        "datetime": np.array(date_list, dtype="datetime64[ns]"),
        "split": np.array(split_list, dtype=object),
        "feature_cols": np.array(feature_cols, dtype=object),
        "label_cols": np.array(label_cols, dtype=object),
        "dataset_layout": np.array("cross_section", dtype=object),
    }
    if dataset_profile is not None:
        payload["dataset_profile"] = np.array(dataset_profile, dtype=object)
    return payload


def _resolve_cross_section_split(split_values: list[str]) -> str:
    if not split_values:
        return "unused"
    unique = sorted(set(split_values))
    non_unused = [value for value in unique if value != "unused"]
    if len(non_unused) > 1:
        raise ValueError(f"Cross-section end date spans multiple splits: {non_unused}")
    if non_unused:
        return non_unused[0]
    return "unused"
