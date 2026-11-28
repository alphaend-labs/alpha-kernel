"""Evaluation artifact and dataframe schema validation."""

from __future__ import annotations

import pandas as pd

REQUIRED_PREDICTION_COLS = [
    "datetime",
    "instrument",
    "split",
    "horizon",
    "pred",
    "target",
    "model_name",
    "run_id",
]


def validate_prediction_frame(df: pd.DataFrame) -> None:
    """Validate the standardized long-format prediction frame."""
    if df.empty:
        raise ValueError("Prediction frame is empty.")

    missing = [col for col in REQUIRED_PREDICTION_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Prediction frame missing required columns: {missing}")

    if df["pred"].isna().any():
        raise ValueError("Prediction frame contains NaN values in 'pred'.")
    if df["target"].isna().any():
        raise ValueError("Prediction frame contains NaN values in 'target'.")

    if not pd.api.types.is_numeric_dtype(df["pred"]):
        raise ValueError("Prediction frame column 'pred' must be numeric.")
    if not pd.api.types.is_numeric_dtype(df["target"]):
        raise ValueError("Prediction frame column 'target' must be numeric.")


def validate_feature_panel_for_eval(df: pd.DataFrame) -> None:
    """Validate the minimum feature panel fields required by evaluator."""
    required = ["datetime", "instrument"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Feature panel missing required columns for eval: {missing}")


def validate_backtest_frame(df: pd.DataFrame) -> None:
    """Validate the minimum fields required by the lightweight backtest."""
    required = ["datetime", "instrument", "horizon", "pred", "target"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Backtest input frame missing required columns: {missing}")
