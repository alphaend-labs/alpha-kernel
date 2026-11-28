"""Error and factor metrics for evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

SUPPORTED_ERROR_METRICS = {"mse", "mae", "rmse"}
SUPPORTED_IC_METRICS = {
    "ic_mean",
    "ic_std",
    "ic_ir",
    "ic_positive_ratio",
    "cumulative_ic_final",
}
SUPPORTED_RANKIC_METRICS = {
    "rankic_mean",
    "rankic_std",
    "rankic_ir",
    "rankic_positive_ratio",
    "cumulative_rankic_final",
}
# Backward-compatible public name used by AlphaLoop's factor-performance API.
# It intentionally remains RankIC-only; new evaluators should use
# SUPPORTED_PREDICTIVE_METRICS for both Pearson IC and RankIC families.
SUPPORTED_FACTOR_METRICS = SUPPORTED_RANKIC_METRICS
SUPPORTED_PREDICTIVE_METRICS = SUPPORTED_IC_METRICS | SUPPORTED_RANKIC_METRICS


def compute_error_metrics(
    prediction_df: pd.DataFrame,
    horizons: list[str] | None = None,
    metric_names: list[str] | None = None,
) -> dict[str, float]:
    """Compute error metrics overall and by horizon."""
    metric_names = _normalize_metric_names(metric_names, default=["mse", "mae", "rmse"])
    unknown = sorted(set(metric_names) - SUPPORTED_ERROR_METRICS)
    if unknown:
        raise ValueError(f"Unsupported error metrics: {unknown}")

    work_df = _filter_horizons(prediction_df, horizons)

    metrics: dict[str, float] = {}
    pred = work_df["pred"].to_numpy(dtype=np.float64)
    target = work_df["target"].to_numpy(dtype=np.float64)
    for name in metric_names:
        metrics[name] = _compute_error_metric(name, pred, target)

    for horizon, group in work_df.groupby("horizon", sort=True):
        pred_h = group["pred"].to_numpy(dtype=np.float64)
        target_h = group["target"].to_numpy(dtype=np.float64)
        for name in metric_names:
            metrics[f"{name}/{horizon}"] = _compute_error_metric(name, pred_h, target_h)
    return metrics


def compute_daily_rankic(
    prediction_df: pd.DataFrame,
    horizons: list[str] | None = None,
) -> pd.DataFrame:
    """Compute daily rank IC series for each horizon."""
    work_df = _filter_horizons(prediction_df, horizons).copy()
    work_df["datetime"] = pd.to_datetime(work_df["datetime"])

    rows: list[dict[str, Any]] = []
    for horizon, group in work_df.groupby("horizon", sort=True):
        correlations = compute_daily_correlation(
            group["pred"],
            group["target"],
            dates=group["datetime"],
            method="spearman",
            min_observations=2,
        ).dropna()
        rows.extend(
            {
                "datetime": dt_value,
                "horizon": str(horizon),
                "rankic": float(correlation),
            }
            for dt_value, correlation in correlations.items()
        )

    if not rows:
        return pd.DataFrame(
            columns=pd.Index(["datetime", "horizon", "rankic", "cumulative_rankic"])
        )

    rankic_df = pd.DataFrame(rows).sort_values(["horizon", "datetime"]).reset_index(drop=True)
    rankic_df["cumulative_rankic"] = rankic_df.groupby("horizon")["rankic"].cumsum()
    return rankic_df


def compute_daily_ic(
    prediction_df: pd.DataFrame,
    horizons: list[str] | None = None,
) -> pd.DataFrame:
    """Compute daily cross-sectional Pearson IC series for each horizon."""
    work_df = _filter_horizons(prediction_df, horizons).copy()
    work_df["datetime"] = pd.to_datetime(work_df["datetime"])

    rows: list[dict[str, Any]] = []
    for horizon, group in work_df.groupby("horizon", sort=True):
        correlations = compute_daily_correlation(
            group["pred"],
            group["target"],
            dates=group["datetime"],
            method="pearson",
            min_observations=2,
        ).dropna()
        rows.extend(
            {
                "datetime": dt_value,
                "horizon": str(horizon),
                "ic": float(correlation),
            }
            for dt_value, correlation in correlations.items()
        )

    if not rows:
        return pd.DataFrame(columns=pd.Index(["datetime", "horizon", "ic", "cumulative_ic"]))

    ic_df = pd.DataFrame(rows).sort_values(["horizon", "datetime"]).reset_index(drop=True)
    ic_df["cumulative_ic"] = ic_df.groupby("horizon")["ic"].cumsum()
    return ic_df


def compute_daily_correlation(
    values: pd.Series,
    targets: pd.Series,
    *,
    dates: pd.Series,
    method: str = "spearman",
    min_observations: int = 2,
) -> pd.Series:
    """Compute pairwise-finite daily Pearson IC or Spearman RankIC.

    Ties use average ranks. Cross-sections below ``min_observations`` and
    constant cross-sections are retained as ``NaN`` for rolling estimators.
    """
    if not values.index.equals(targets.index) or not values.index.equals(dates.index):
        raise ValueError("Correlation values, targets, and dates must have identical indices.")
    normalized_method = str(method).strip().lower()
    if normalized_method not in {"pearson", "spearman"}:
        raise ValueError("method must be Pearson or Spearman.")
    if int(min_observations) < 2:
        raise ValueError("min_observations must be at least 2.")

    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(targets, errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    result_name = "ic" if normalized_method == "pearson" else "rankic"
    if not valid.any():
        return pd.Series(dtype=np.float64, name=result_name)

    work = pd.DataFrame(
        {
            "datetime": dates.to_numpy()[valid],
            "x": x[valid],
            "y": y[valid],
        }
    )
    grouped = work.groupby("datetime", sort=True)
    if normalized_method == "spearman":
        work["x"] = grouped["x"].rank(method="average")
        work["y"] = grouped["y"].rank(method="average")
        grouped = work.groupby("datetime", sort=True)
    work["dx"] = work["x"] - grouped["x"].transform("mean")
    work["dy"] = work["y"] - grouped["y"].transform("mean")
    work["dx2"] = work["dx"] * work["dx"]
    work["dy2"] = work["dy"] * work["dy"]
    work["dxdy"] = work["dx"] * work["dy"]
    stats = work.groupby("datetime", sort=True).agg(
        count=("x", "size"),
        variance_x=("dx2", "sum"),
        variance_y=("dy2", "sum"),
        covariance=("dxdy", "sum"),
    )
    denominator = np.sqrt(stats["variance_x"].clip(lower=0.0) * stats["variance_y"].clip(lower=0.0))
    correlation = stats["covariance"] / denominator
    correlation[(stats["count"] < int(min_observations)) | (denominator <= 1.0e-12)] = np.nan
    correlation.name = result_name
    return correlation


def summarize_rankic(
    rankic_df: pd.DataFrame,
    metric_names: list[str] | None = None,
) -> dict[str, float]:
    """Summarize daily rank IC time series into scalar metrics."""
    if rankic_df.empty:
        raise ValueError("RankIC dataframe is empty.")

    requested = _normalize_factor_metric_names(metric_names)
    metrics: dict[str, float] = {}
    metrics.update(
        _filter_metric_dict(
            _summarize_rankic_series(rankic_df["rankic"].to_numpy(dtype=np.float64), prefix=""),
            requested,
        )
    )

    for horizon, group in rankic_df.groupby("horizon", sort=True):
        prefix = str(horizon)
        metrics.update(
            _filter_metric_dict(
                _summarize_rankic_series(
                    group["rankic"].to_numpy(dtype=np.float64),
                    prefix=prefix,
                ),
                requested,
            )
        )
        if "cumulative_rankic_final" in requested:
            metrics[f"cumulative_rankic_final/{horizon}"] = float(
                group["cumulative_rankic"].iloc[-1]
            )

    if "cumulative_rankic_final" in requested:
        metrics["cumulative_rankic_final"] = float(rankic_df["rankic"].sum())
    return metrics


def summarize_ic(
    ic_df: pd.DataFrame,
    metric_names: list[str] | None = None,
) -> dict[str, float]:
    """Summarize daily Pearson IC time series into scalar metrics."""
    if ic_df.empty:
        raise ValueError("IC dataframe is empty.")

    requested = _normalize_ic_metric_names(metric_names)
    metrics: dict[str, float] = {}
    metrics.update(
        _filter_metric_dict(
            _summarize_correlation_series(ic_df["ic"].to_numpy(dtype=np.float64), kind="ic"),
            requested,
        )
    )

    for horizon, group in ic_df.groupby("horizon", sort=True):
        metrics.update(
            _filter_metric_dict(
                _summarize_correlation_series(
                    group["ic"].to_numpy(dtype=np.float64),
                    kind="ic",
                    horizon=str(horizon),
                ),
                requested,
            )
        )
        if "cumulative_ic_final" in requested:
            metrics[f"cumulative_ic_final/{horizon}"] = float(group["cumulative_ic"].iloc[-1])

    if "cumulative_ic_final" in requested:
        metrics["cumulative_ic_final"] = float(ic_df["ic"].sum())
    return metrics


def compute_factor_metrics(
    prediction_df: pd.DataFrame,
    horizons: list[str] | None = None,
    metric_names: list[str] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Compute factor metrics and return the daily RankIC dataframe."""
    rankic_df = compute_daily_rankic(prediction_df, horizons=horizons)
    factor_metrics = summarize_rankic(rankic_df, metric_names=metric_names)
    return factor_metrics, rankic_df


def compute_ic_metrics(
    prediction_df: pd.DataFrame,
    horizons: list[str] | None = None,
    metric_names: list[str] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Compute Pearson IC metrics and return the daily IC dataframe."""
    ic_df = compute_daily_ic(prediction_df, horizons=horizons)
    factor_metrics = summarize_ic(ic_df, metric_names=metric_names)
    return factor_metrics, ic_df


def _compute_error_metric(name: str, pred: np.ndarray, target: np.ndarray) -> float:
    if name == "mse":
        return float(np.mean((pred - target) ** 2))
    if name == "mae":
        return float(np.mean(np.abs(pred - target)))
    if name == "rmse":
        return float(np.sqrt(np.mean((pred - target) ** 2)))
    raise ValueError(f"Unsupported error metric: {name}")


def _filter_horizons(df: pd.DataFrame, horizons: list[str] | None) -> pd.DataFrame:
    if not horizons:
        return df
    horizon_set = {str(horizon) for horizon in horizons}
    filtered = df[df["horizon"].astype(str).isin(horizon_set)].copy()
    if filtered.empty:
        raise ValueError(f"No prediction rows found for horizons={sorted(horizon_set)}")
    return filtered


def _summarize_rankic_series(values: np.ndarray, prefix: str) -> dict[str, float]:
    return _summarize_correlation_series(values, kind="rankic", horizon=prefix)


def _summarize_correlation_series(
    values: np.ndarray,
    *,
    kind: str,
    horizon: str = "",
) -> dict[str, float]:
    metric_suffix = f"/{horizon}" if horizon else ""
    mean = float(np.mean(values))
    std = float(np.std(values))
    ir = mean / std if std > 1.0e-12 else 0.0
    positive_ratio = float(np.mean(values > 0))
    return {
        f"{kind}_mean{metric_suffix}": mean,
        f"{kind}_std{metric_suffix}": std,
        f"{kind}_ir{metric_suffix}": float(ir),
        f"{kind}_positive_ratio{metric_suffix}": positive_ratio,
    }


def _normalize_metric_names(metric_names: list[str] | None, default: list[str]) -> list[str]:
    names = metric_names or default
    return [str(name).strip().lower() for name in names]


def _normalize_factor_metric_names(metric_names: list[str] | None) -> list[str]:
    normalized = _normalize_metric_names(
        metric_names,
        default=[
            "rankic_mean",
            "rankic_std",
            "rankic_ir",
            "rankic_positive_ratio",
            "cumulative_rankic_final",
        ],
    )
    normalized = ["rankic_ir" if name == "icir" else name for name in normalized]
    unknown = sorted(set(normalized) - SUPPORTED_RANKIC_METRICS)
    if unknown:
        raise ValueError(f"Unsupported RankIC metrics: {unknown}")
    return normalized


def _normalize_ic_metric_names(metric_names: list[str] | None) -> list[str]:
    normalized = _normalize_metric_names(
        metric_names,
        default=[
            "ic_mean",
            "ic_std",
            "ic_ir",
            "ic_positive_ratio",
            "cumulative_ic_final",
        ],
    )
    unknown = sorted(set(normalized) - SUPPORTED_IC_METRICS)
    if unknown:
        raise ValueError(f"Unsupported IC metrics: {unknown}")
    return normalized


def _filter_metric_dict(
    metric_dict: dict[str, float], requested_metrics: list[str]
) -> dict[str, float]:
    if not requested_metrics:
        return {}
    allowed_prefixes = tuple(
        f"{name}" for name in requested_metrics if name != "cumulative_rankic_final"
    )
    return {
        key: value
        for key, value in metric_dict.items()
        if key in requested_metrics or key.startswith(allowed_prefixes)
    }
