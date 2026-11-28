"""Feature preprocessing utilities with cross-sectional operations by date."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def infer_feature_cols(
    df: pd.DataFrame,
    exclude_cols: list[str] | None = None,
    feature_prefix: str | None = "alpha_",
) -> list[str]:
    """Infer feature columns from dataframe with optional prefix preference."""
    default_excludes = ["datetime", "instrument", "close", "split"]
    default_excludes += [col for col in df.columns if str(col).startswith("label_")]
    merged_excludes = set(default_excludes + (exclude_cols or []))

    if feature_prefix:
        prefixed = [col for col in df.columns if str(col).startswith(feature_prefix)]
        prefixed = [col for col in prefixed if col not in merged_excludes]
        if prefixed:
            return prefixed

    return [col for col in df.columns if col not in merged_excludes]


def fill_missing_by_date(
    df: pd.DataFrame,
    feature_cols: list[str],
    date_col: str = "datetime",
) -> pd.DataFrame:
    """Fill missing features by cross-sectional median per date, then fill 0."""
    out = df.copy()
    grouped = out.groupby(date_col, group_keys=False)
    out[feature_cols] = grouped[feature_cols].transform(lambda x: x.fillna(x.median()))
    out[feature_cols] = out[feature_cols].fillna(0.0)
    return out


def winsorize_by_date(
    df: pd.DataFrame,
    feature_cols: list[str],
    lower: float = 0.01,
    upper: float = 0.99,
    date_col: str = "datetime",
) -> pd.DataFrame:
    """Clip feature values with date-wise cross-sectional quantiles."""
    if not (0 <= lower < upper <= 1):
        raise ValueError(f"Invalid winsorize bounds: lower={lower}, upper={upper}")

    out = df.copy()
    for col in feature_cols:
        q_low = out.groupby(date_col)[col].transform(lambda s: s.quantile(lower))
        q_high = out.groupby(date_col)[col].transform(lambda s: s.quantile(upper))
        out[col] = out[col].clip(lower=q_low, upper=q_high)
    return out


def zscore_by_date(
    df: pd.DataFrame,
    feature_cols: list[str],
    date_col: str = "datetime",
    eps: float = 1e-12,
) -> pd.DataFrame:
    """Apply date-wise cross-sectional z-score normalization."""
    out = df.copy()
    for col in feature_cols:
        mean = out.groupby(date_col)[col].transform("mean")
        std = out.groupby(date_col)[col].transform("std")
        safe_std = std.where(std.abs() > eps, other=eps)
        z = (out[col] - mean) / safe_std
        out[col] = z.fillna(0.0)
    return out


def preprocess_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    config: dict[str, Any],
    *,
    preserve_missing_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run feature preprocessing and return stats.

    ``preserve_missing_cols`` skips imputation for those features and restores their
    missing values after normalization; their statistics use observed values only.
    """
    if not feature_cols:
        raise ValueError("feature_cols is empty; cannot preprocess features.")

    prep_cfg = config.get("preprocess", {})
    out = df.sort_values(["datetime", "instrument"]).reset_index(drop=True).copy()
    preserve_cols = list(preserve_missing_cols or [])
    missing = out[preserve_cols].isna()

    missing_before = int(out[feature_cols].isna().sum().sum())

    if prep_cfg.get("fill_missing", True):
        # Invalid LOB quotes must not contribute imputed values to quantiles or z-scores.
        fill_cols = [col for col in feature_cols if col not in preserve_cols]
        if fill_cols:
            out = fill_missing_by_date(out, fill_cols, date_col="datetime")
    if prep_cfg.get("winsorize", True):
        out = winsorize_by_date(
            out,
            feature_cols,
            lower=float(prep_cfg.get("winsorize_lower", 0.01)),
            upper=float(prep_cfg.get("winsorize_upper", 0.99)),
            date_col="datetime",
        )
    if prep_cfg.get("standardize", True):
        out = zscore_by_date(
            out,
            feature_cols,
            date_col="datetime",
            eps=float(prep_cfg.get("eps", 1e-12)),
        )

    out[preserve_cols] = out[preserve_cols].mask(missing)
    missing_after = int(out[feature_cols].isna().sum().sum())

    stats = {
        "missing_before": missing_before,
        "missing_after": missing_after,
        "num_rows": int(len(out)),
        "num_features": int(len(feature_cols)),
        "market": str(config.get("data", {}).get("market", "")),
        "date_range": [
            str(out["datetime"].min()) if not out.empty else None,
            str(out["datetime"].max()) if not out.empty else None,
        ],
        "num_instruments": int(out["instrument"].nunique()) if not out.empty else 0,
    }
    return out, stats


def preprocess_features_alphaloop(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    date_col: str = "datetime",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply AlphaLoop's flat-panel feature preprocessing contract."""
    if not feature_cols:
        raise ValueError("feature_cols is empty; cannot preprocess features.")
    out = df.sort_values([date_col, "instrument"]).reset_index(drop=True).copy()
    out[feature_cols] = out[feature_cols].fillna(0.0)
    out[feature_cols] = out[feature_cols].replace([float("inf"), float("-inf")], 0.0)
    for column in feature_cols:
        out[column] = out.groupby(date_col, sort=False)[column].transform(
            lambda values: (values.rank(pct=True) - 0.5) if len(values) > 1 else 0.0
        )
    return out, {
        "enabled": True,
        "profile": "alphaloop_compatible",
        "order": ["fillna_zero", "inf_zero", "cross_section_rank"],
        "rows": int(len(out)),
        "num_features": int(len(feature_cols)),
        "feature_nan_after": int(out[feature_cols].isna().sum().sum()),
        "feature_inf_after": int(np.isinf(out[feature_cols].to_numpy(dtype=float)).sum()),
    }
