"""Lightweight data schema definitions and validators."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

INDEX_COLS = ["datetime", "instrument"]
REQUIRED_MARKET_COLS = ["datetime", "instrument", "close"]
LABEL_COLS = ["label_1d", "label_5d", "label_10d"]
SPLIT_COL = "split"


def validate_feature_panel(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_cols: list[str] | None = None,
) -> None:
    """Validate required columns and feature contract for feature panel."""
    if df.empty:
        raise ValueError("Feature panel is empty.")

    missing_index = [col for col in INDEX_COLS if col not in df.columns]
    if missing_index:
        raise ValueError(f"Feature panel missing index columns: {missing_index}")

    if not feature_cols:
        raise ValueError("feature_cols is empty; no usable feature columns found.")

    missing_features = [col for col in feature_cols if col not in df.columns]
    if missing_features:
        raise ValueError(
            "Feature panel missing declared feature columns: " + ", ".join(missing_features[:10])
        )

    if label_cols:
        missing_labels = [col for col in label_cols if col not in df.columns]
        if missing_labels:
            raise ValueError("Feature panel missing label columns: " + ", ".join(missing_labels))


def validate_window_dataset(dataset: dict[str, Any]) -> None:
    """Validate window dataset keys, dimensions, and sample alignment."""
    if infer_dataset_layout(dataset) == "cross_section":
        validate_cross_section_dataset(dataset)
        return

    required_keys = ["X", "y", "instrument", "datetime", "split"]
    missing = [key for key in required_keys if key not in dataset]
    if missing:
        raise ValueError("Window dataset missing keys: " + ", ".join(missing))

    x = dataset["X"]
    y = dataset["y"]
    if not isinstance(x, np.ndarray) or not isinstance(y, np.ndarray):
        raise ValueError("Dataset X and y must be numpy arrays.")
    if x.ndim != 3:
        raise ValueError(f"X must be 3D [N, lookback, C], got ndim={x.ndim}.")
    if y.ndim != 2:
        raise ValueError(f"y must be 2D [N, K], got ndim={y.ndim}.")

    n_samples = x.shape[0]
    aligned_keys = ["y", "instrument", "datetime", "split"]
    for key in aligned_keys:
        arr = dataset[key]
        if len(arr) != n_samples:
            raise ValueError(
                f"Sample size mismatch for '{key}': expected {n_samples}, got {len(arr)}."
            )


def validate_cross_section_dataset(dataset: dict[str, Any]) -> None:
    """Validate masked cross-section dataset keys, dimensions, and alignment."""
    required_keys = ["X", "y", "valid_mask", "instrument", "datetime", "split"]
    missing = [key for key in required_keys if key not in dataset]
    if missing:
        raise ValueError("Cross-section dataset missing keys: " + ", ".join(missing))

    x = dataset["X"]
    y = dataset["y"]
    valid_mask = dataset["valid_mask"]
    if not isinstance(x, np.ndarray) or not isinstance(y, np.ndarray):
        raise ValueError("Dataset X and y must be numpy arrays.")
    if not isinstance(valid_mask, np.ndarray):
        raise ValueError("Cross-section dataset valid_mask must be a numpy array.")
    if x.ndim != 4:
        raise ValueError(f"Cross-section X must be 4D [D, S, lookback, C], got ndim={x.ndim}.")
    if y.ndim != 3:
        raise ValueError(f"Cross-section y must be 3D [D, S, K], got ndim={y.ndim}.")
    if valid_mask.ndim != 2:
        raise ValueError(f"Cross-section valid_mask must be 2D [D, S], got ndim={valid_mask.ndim}.")
    if x.shape[:2] != y.shape[:2] or x.shape[:2] != valid_mask.shape:
        raise ValueError(
            "Cross-section X, y, and valid_mask must share the same [D, S] dimensions."
        )

    n_dates, n_stocks = x.shape[:2]
    if len(dataset["datetime"]) != n_dates:
        raise ValueError(
            f"Cross-section datetime length mismatch: expected {n_dates}, "
            f"got {len(dataset['datetime'])}."
        )
    if len(dataset["split"]) != n_dates:
        raise ValueError(
            f"Cross-section split length mismatch: expected {n_dates}, got {len(dataset['split'])}."
        )
    if len(dataset["instrument"]) != n_stocks:
        raise ValueError(
            f"Cross-section instrument length mismatch: expected {n_stocks}, "
            f"got {len(dataset['instrument'])}."
        )
    if not np.issubdtype(valid_mask.dtype, np.bool_):
        raise ValueError("Cross-section valid_mask must have boolean dtype.")


def infer_dataset_layout(dataset: dict[str, Any]) -> str:
    """Infer dataset layout from explicit metadata or X dimensionality."""
    raw_layout = dataset.get("dataset_layout")
    if raw_layout is not None:
        layout = str(np.asarray(raw_layout).item()).strip().lower()
        if layout:
            return layout

    x = dataset.get("X")
    if isinstance(x, np.ndarray) and x.ndim == 4:
        return "cross_section"
    return "single_asset"
