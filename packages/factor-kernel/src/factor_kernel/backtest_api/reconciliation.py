"""Metrics and report summaries for Qlib-versus-portfolio reconciliation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from factor_kernel.metrics import compute_factor_metrics

from .contracts import DailyBacktestResult
from .runner import normalize_score_artifact


def compute_signal_quality(
    signal: pd.Series | pd.DataFrame,
    labels: pd.DataFrame,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute IC/RankIC from one ScoreArtifact and keyed forward labels."""
    scores = normalize_score_artifact(signal)
    required = {"datetime", "instrument", "target"}
    if missing := required.difference(labels.columns):
        raise ValueError(f"labels missing required columns: {sorted(missing)}")
    target = labels[["datetime", "instrument", "target"]].copy()
    target["datetime"] = pd.to_datetime(target["datetime"], errors="raise")
    target["instrument"] = target["instrument"].astype(str).str.strip()
    target["target"] = pd.to_numeric(target["target"], errors="coerce")
    if target.duplicated(["datetime", "instrument"]).any():
        raise ValueError("labels contain duplicate (datetime, instrument) keys.")
    merged = scores.merge(target, on=["datetime", "instrument"], how="inner", validate="one_to_one")
    merged = merged.dropna(subset=["score", "target"]).copy()
    if merged.empty:
        raise ValueError("signal and labels have no finite overlapping rows.")
    prediction = merged.assign(
        split="reconciliation",
        horizon="1d",
        pred=merged["score"],
        model_name="score_artifact",
        run_id="reconciliation",
    )
    metrics, rankic = compute_factor_metrics(prediction, horizons=["1d"])
    metrics.update(_summarize_rankic_alignment(rankic))
    daily_ic = _compute_daily_ic(prediction)
    metrics.update(_summarize_ic(daily_ic))
    coverage = pd.DataFrame(
        [
            {
                "signal_rows": int(len(scores)),
                "finite_score_rows": int(scores["score"].notna().sum()),
                "missing_score_rows": int(scores["score"].isna().sum()),
                "label_rows": int(len(target)),
                "finite_label_rows": int(target["target"].notna().sum()),
                "overlap_rows": int(len(merged)),
                "overlap_dates": int(merged["datetime"].nunique()),
                "overlap_instruments": int(merged["instrument"].nunique()),
            }
        ]
    )
    return metrics, daily_ic, rankic, coverage


def _compute_daily_ic(prediction: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for datetime, group in prediction.groupby("datetime", sort=True):
        if len(group) < 2:
            continue
        value = group["pred"].corr(group["target"], method="pearson")
        if pd.notna(value):
            rows.append({"datetime": datetime, "ic": float(value)})
    if not rows:
        return pd.DataFrame(columns=pd.Index(["datetime", "ic", "cumulative_ic"]))
    out = pd.DataFrame(rows).sort_values("datetime", ignore_index=True)
    out["cumulative_ic"] = out["ic"].cumsum()
    return out


def _summarize_rankic_alignment(rankic: pd.DataFrame) -> dict[str, float]:
    if rankic.empty:
        return {}
    values = rankic["rankic"].to_numpy(dtype=float)
    mean = float(np.mean(values))
    std = float(np.std(values))
    return {
        "rankic_observations": float(len(values)),
        "rankic_t_stat": float(mean / (std / np.sqrt(len(values)))) if std > 1.0e-12 else 0.0,
    }


def _summarize_ic(daily_ic: pd.DataFrame) -> dict[str, float]:
    if daily_ic.empty:
        return {}
    values = daily_ic["ic"].to_numpy(dtype=float)
    mean = float(np.mean(values))
    std = float(np.std(values))
    return {
        "ic_observations": float(len(values)),
        "ic_mean": mean,
        "ic_std": std,
        "ic_ir": float(mean / std) if std > 1.0e-12 else 0.0,
        "ic_t_stat": float(mean / (std / np.sqrt(len(values)))) if std > 1.0e-12 else 0.0,
        "ic_positive_ratio": float(np.mean(values > 0.0)),
        "cumulative_ic_final": float(daily_ic["cumulative_ic"].iloc[-1]),
    }


def summarize_backend_comparison(
    qlib_result: DailyBacktestResult,
    portfolio_result: DailyBacktestResult,
    comparison: pd.DataFrame,
    *,
    tolerance: float = 1.0e-8,
) -> dict[str, Any]:
    """Summarize scalar metrics and per-field daily divergences."""
    fields: dict[str, dict[str, float | int]] = {}
    for field in ("return", "bench", "cost", "excess_return"):
        difference = pd.to_numeric(comparison[f"{field}_difference"], errors="coerce")
        finite = difference[np.isfinite(difference)]
        fields[field] = {
            "common_days": int(len(finite)),
            "mismatch_days": int((finite.abs() > float(tolerance)).sum()),
            "mean_signed_difference": float(finite.mean()) if not finite.empty else float("nan"),
            "max_abs_difference": float(finite.abs().max()) if not finite.empty else float("nan"),
            "mean_abs_difference": float(finite.abs().mean()) if not finite.empty else float("nan"),
            "rmse": float(np.sqrt(np.mean(np.square(finite))))
            if not finite.empty
            else float("nan"),
            "correlation": _aligned_correlation(comparison, field),
        }
    qlib_dates = set(pd.to_datetime(qlib_result.daily_report["datetime"]))
    portfolio_dates = set(pd.to_datetime(portfolio_result.daily_report["datetime"]))
    return {
        "tolerance": float(tolerance),
        "qlib_metrics": qlib_result.metrics,
        "portfolio_metrics": portfolio_result.metrics,
        # Daily results agree bit for bit only before the first boundary tie.
        "selection_ties": portfolio_result.manifest.get("selection_ties"),
        "daily_difference_summary": fields,
        "date_coverage": {
            "qlib_days": len(qlib_dates),
            "portfolio_days": len(portfolio_dates),
            "common_days": len(qlib_dates & portfolio_dates),
            "qlib_only_days": len(qlib_dates - portfolio_dates),
            "portfolio_only_days": len(portfolio_dates - qlib_dates),
        },
        "qlib_manifest": qlib_result.manifest,
        "portfolio_manifest": portfolio_result.manifest,
    }


def _aligned_correlation(comparison: pd.DataFrame, field: str) -> float:
    left = pd.to_numeric(comparison[f"{field}_qlib"], errors="coerce")
    right = pd.to_numeric(comparison[f"{field}_portfolio"], errors="coerce")
    valid = left.notna() & right.notna()
    if int(valid.sum()) < 2 or left[valid].nunique() < 2 or right[valid].nunique() < 2:
        return float("nan")
    return float(left[valid].corr(right[valid]))
