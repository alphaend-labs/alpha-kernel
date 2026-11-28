"""Convert factor panels into standardized prediction frames."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd

from factor_kernel.schemas import validate_prediction_frame


def build_score_frame_from_factor(
    factor_df: pd.DataFrame,
    *,
    factor_sign: float = 1.0,
    preprocess: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a Qlib-compatible score artifact without requiring label data."""
    factor = _normalize_factor_frame(factor_df)
    factor["raw_factor_value"] = factor["factor_value"]
    factor["factor_value"] = pd.to_numeric(factor["factor_value"], errors="coerce")
    factor["processed_factor_value"] = _preprocess_factor_values(
        factor,
        preprocess=preprocess or {},
    )
    factor["score"] = float(factor_sign) * factor["processed_factor_value"]

    before_drop = int(len(factor))
    factor = factor.replace([np.inf, -np.inf], np.nan)
    factor = factor.dropna(subset=["score"]).copy()
    if factor.empty:
        raise ValueError("Score artifact is empty after dropping missing factor values.")

    keep_cols = [
        col
        for col in (
            "datetime",
            "instrument",
            "score",
            "factor_id",
            "factor_name",
            "factor_value",
            "raw_factor_value",
        )
        if col in factor.columns
    ]
    score_frame = factor[keep_cols].sort_values(
        ["datetime", "instrument"],
        ignore_index=True,
    )
    stats = {
        "input_factor_rows": before_drop,
        "output_rows": int(len(score_frame)),
        "dropped_rows": before_drop - int(len(score_frame)),
        "num_dates": int(score_frame["datetime"].nunique()),
        "num_instruments": int(score_frame["instrument"].nunique()),
        "factor_sign": float(factor_sign),
    }
    return score_frame, stats


def build_prediction_frame_from_factor(
    factor_df: pd.DataFrame,
    execution_panel_df: pd.DataFrame,
    *,
    factor_sign: float = 1.0,
    horizon: str = "1d",
    target_col: str = "label_1d",
    split_col: str = "split",
    preprocess: dict[str, Any] | None = None,
    model_name: str | None = None,
    run_id: str = "factor_run",
    default_split: str = "test",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a standard prediction frame from long-format factor values."""
    factor = _normalize_factor_frame(factor_df)
    execution = _normalize_execution_frame(
        execution_panel_df,
        target_col=target_col,
        split_col=split_col,
        default_split=default_split,
    )
    merged = factor.merge(
        execution,
        on=["datetime", "instrument"],
        how="inner",
        validate="one_to_one",
    )
    if merged.empty:
        raise ValueError("Factor frame and execution panel have no overlapping keys.")

    raw_rows = int(len(merged))
    merged["raw_factor_value"] = merged["factor_value"]
    merged["factor_value"] = pd.to_numeric(merged["factor_value"], errors="coerce")
    merged["target"] = pd.to_numeric(merged[target_col], errors="coerce")
    merged["processed_factor_value"] = _preprocess_factor_values(
        merged,
        preprocess=preprocess or {},
    )
    merged["pred"] = float(factor_sign) * merged["processed_factor_value"]

    before_drop = int(len(merged))
    merged = merged.replace([np.inf, -np.inf], np.nan)
    merged = merged.dropna(subset=["pred", "target"]).copy()
    if merged.empty:
        raise ValueError("Prediction frame is empty after dropping missing pred/target rows.")

    factor_name = _resolve_model_name(merged, model_name=model_name)
    prediction = pd.DataFrame(
        {
            "datetime": merged["datetime"],
            "instrument": merged["instrument"],
            "split": merged[split_col].astype(str),
            "horizon": str(horizon),
            "pred": merged["pred"].astype(float),
            "target": merged["target"].astype(float),
            "model_name": factor_name,
            "run_id": str(run_id),
        }
    )
    for col in ["factor_id", "factor_name", "factor_value", "raw_factor_value"]:
        if col in merged.columns:
            prediction[col] = merged[col].to_numpy()
    prediction = prediction.sort_values(["datetime", "instrument"]).reset_index(drop=True)
    validate_prediction_frame(prediction)

    stats = {
        "input_factor_rows": int(len(factor)),
        "execution_rows": int(len(execution)),
        "overlap_rows": raw_rows,
        "output_rows": int(len(prediction)),
        "dropped_rows": before_drop - int(len(prediction)),
        "num_dates": int(prediction["datetime"].nunique()),
        "num_instruments": int(prediction["instrument"].nunique()),
        "factor_sign": float(factor_sign),
        "horizon": str(horizon),
        "target_col": str(target_col),
        "split_col": str(split_col),
    }
    return prediction, stats


def _normalize_factor_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("Factor frame is empty.")
    work = df.copy()
    if "factor_value" not in work.columns:
        if "value" in work.columns:
            work = work.rename(columns={"value": "factor_value"})
        else:
            raise ValueError("Factor frame must contain factor_value or value column.")
    required = ["datetime", "instrument", "factor_value"]
    missing = [col for col in required if col not in work.columns]
    if missing:
        raise ValueError(f"Factor frame missing required columns: {missing}")
    work["datetime"] = pd.to_datetime(work["datetime"])
    work["instrument"] = work["instrument"].astype(str).str.strip()
    if work.duplicated(subset=["datetime", "instrument"], keep=False).any():
        raise ValueError("Factor frame contains duplicate (datetime, instrument) rows.")

    keep_cols = [
        col
        for col in ["datetime", "instrument", "factor_id", "factor_name", "factor_value"]
        if col in work.columns
    ]
    return work[keep_cols].sort_values(["datetime", "instrument"]).reset_index(drop=True)


def _normalize_execution_frame(
    df: pd.DataFrame,
    *,
    target_col: str,
    split_col: str,
    default_split: str,
) -> pd.DataFrame:
    if df.empty:
        raise ValueError("Execution panel is empty.")
    required = ["datetime", "instrument", target_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Execution panel missing required columns: {missing}")
    work = df.copy()
    work["datetime"] = pd.to_datetime(work["datetime"])
    work["instrument"] = work["instrument"].astype(str).str.strip()
    if split_col not in work.columns:
        work[split_col] = str(default_split)
    if work.duplicated(subset=["datetime", "instrument"], keep=False).any():
        raise ValueError("Execution panel contains duplicate (datetime, instrument) rows.")
    return work[["datetime", "instrument", target_col, split_col]].sort_values(
        ["datetime", "instrument"]
    )


def _preprocess_factor_values(
    df: pd.DataFrame,
    *,
    preprocess: dict[str, Any],
) -> pd.Series:
    values = pd.to_numeric(df["factor_value"], errors="coerce")
    method = str(preprocess.get("method", "")).strip().lower()
    profile = str(preprocess.get("profile", "")).strip().lower()
    if method == "qlib_cs_rank" or profile == "qlib_cs_rank":
        return qlib_cs_rank_norm(values, dates=df["datetime"], preprocess=preprocess)

    values = values.replace([np.inf, -np.inf], np.nan)
    out = values.copy()

    if bool(preprocess.get("winsorize", False)):
        lower = float(preprocess.get("winsorize_lower", 0.01))
        upper = float(preprocess.get("winsorize_upper", 0.99))
        if lower < 0.0 or upper > 1.0 or lower >= upper:
            raise ValueError("winsorize_lower/upper must satisfy 0 <= lower < upper <= 1.")
        out = out.groupby(df["datetime"], sort=False).transform(
            lambda group: group.clip(group.quantile(lower), group.quantile(upper))
        )

    if bool(preprocess.get("standardize", False)):
        method = method or "cross_section_zscore"
        if method == "cross_section_zscore":
            out = out.groupby(df["datetime"], sort=False).transform(_zscore)
        elif method == "cross_section_rank":
            out = out.groupby(df["datetime"], sort=False).rank(pct=True, method="average")
        elif method in {"none", "identity"}:
            pass
        else:
            raise ValueError(f"Unsupported factor preprocess method: {method!r}")

    return out


def qlib_cs_rank_norm(
    values: pd.Series,
    *,
    dates: pd.Series,
    preprocess: dict[str, Any] | None = None,
) -> pd.Series:
    """Match qlib Fillna -> ProcessInf -> CSRankNorm for factor signals.

    This is the single public implementation used by evaluation and factor
    combination code, so ties, infinity handling, and configurable fill
    behavior cannot drift between paths.
    """
    options = preprocess or {}
    # dict[str, Any].get types this as including None (float() rejects None), and the
    # Any in the union defeats flow narrowing, so cast the non-None value. The ternary
    # still guards the real ``fillna: null`` config edge at runtime.
    raw_fillna = options.get("fillna", options.get("fill_value", 0.0))
    fillna_value = float(cast(float, raw_fillna if raw_fillna is not None else 0.0))
    process_inf = str(options.get("process_inf", "cross_section_mean")).strip().lower()
    out = values.fillna(fillna_value)
    if process_inf not in {"cross_section_mean", "mean"}:
        raise ValueError("qlib_cs_rank process_inf must be 'cross_section_mean'.")
    out = out.groupby(dates, sort=False).transform(_replace_inf_with_finite_mean)
    return out.groupby(dates, sort=False).rank(pct=True, method="average").sub(0.5).mul(3.46)


def _replace_inf_with_finite_mean(group: pd.Series) -> pd.Series:
    arr = pd.to_numeric(group, errors="coerce")
    finite = arr[np.isfinite(arr)]
    fill_value = float(finite.mean()) if not finite.empty else 0.0
    return arr.where(np.isfinite(arr), fill_value)


def _zscore(group: pd.Series) -> pd.Series:
    std = float(group.std(ddof=0))
    if std <= 0.0 or np.isnan(std):
        return pd.Series(0.0, index=group.index)
    return (group - float(group.mean())) / std


def _resolve_model_name(df: pd.DataFrame, *, model_name: str | None) -> str:
    if model_name:
        return str(model_name)
    if "factor_name" in df.columns and df["factor_name"].nunique(dropna=True) == 1:
        return str(df["factor_name"].dropna().iloc[0])
    if "factor_id" in df.columns and df["factor_id"].nunique(dropna=True) == 1:
        return str(df["factor_id"].dropna().iloc[0])
    return "factor"


__all__ = [
    "build_prediction_frame_from_factor",
    "build_score_frame_from_factor",
    "qlib_cs_rank_norm",
]
