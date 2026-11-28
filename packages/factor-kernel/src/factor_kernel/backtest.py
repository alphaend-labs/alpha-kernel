"""Lightweight layered backtest for prediction artifacts."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

from .schemas import validate_backtest_frame

SUPPORTED_BACKTEST_METRICS = {
    "top_annualized_return",
    "top_annualized_volatility",
    "top_sharpe",
    "top_max_drawdown",
    "top_annualized_excess_return",
    "top_tracking_error",
    "top_information_ratio",
    "top_win_rate",
    "top_turnover",
    "spread_annualized_return",
    "spread_annualized_volatility",
    "spread_sharpe",
    "spread_max_drawdown",
    "spread_win_rate",
    "benchmark_annualized_return",
}


def run_layered_backtest(
    prediction_df: pd.DataFrame,
    horizon: str = "1d",
    layers: int = 10,
    top_k: int = 1,
    long_only: bool = True,
    metric_names: list[str] | None = None,
    execution_panel_df: pd.DataFrame | None = None,
    trade_delay: int = 1,
    tradability_filter: dict[str, Any] | None = None,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Run a simple daily cross-sectional layered backtest."""
    validate_backtest_frame(prediction_df)
    requested = _normalize_metric_names(metric_names)

    work_df = prediction_df[prediction_df["horizon"].astype(str) == str(horizon)].copy()
    if work_df.empty:
        raise ValueError(f"No prediction rows found for backtest horizon={horizon!r}")

    work_df["datetime"] = pd.to_datetime(work_df["datetime"])
    work_df = _apply_tradability_filter(
        work_df,
        execution_panel_df=execution_panel_df,
        trade_delay=int(trade_delay),
        config=tradability_filter,
    )
    if work_df.empty:
        raise ValueError("No prediction rows left after layered tradability filtering.")

    layered_df = _assign_layers(work_df, layers=layers)
    layer_returns = _compute_layer_returns(layered_df)
    portfolio_curve = _compute_portfolio_curve(
        layered_df=layered_df,
        layer_returns=layer_returns,
        layers=layers,
        top_k=top_k,
        long_only=long_only,
        horizon=horizon,
    )
    metrics = _compute_backtest_metrics(portfolio_curve, horizon=horizon, metric_names=requested)
    return metrics, layer_returns, portfolio_curve


def _apply_tradability_filter(
    prediction_df: pd.DataFrame,
    *,
    execution_panel_df: pd.DataFrame | None,
    trade_delay: int,
    config: dict[str, Any] | None,
) -> pd.DataFrame:
    cfg = config or {}
    if not bool(cfg.get("enabled", False)):
        return prediction_df
    if execution_panel_df is None:
        raise ValueError("Layered tradability filtering requires execution_panel_df.")
    if trade_delay < 0:
        raise ValueError("trade_delay must be non-negative.")

    execution = execution_panel_df.copy()
    missing = [col for col in ["datetime", "instrument"] if col not in execution.columns]
    if missing:
        raise ValueError(f"Execution panel missing required tradability columns: {missing}")
    execution["datetime"] = pd.to_datetime(execution["datetime"])
    execution["instrument"] = execution["instrument"].astype(str).str.strip()
    if execution.duplicated(subset=["datetime", "instrument"], keep=False).any():
        raise ValueError("Execution panel contains duplicate (datetime, instrument) rows.")

    work = prediction_df.copy()
    work["instrument"] = work["instrument"].astype(str).str.strip()
    calendar = sorted(execution["datetime"].drop_duplicates())
    date_to_index = {pd.Timestamp(dt): idx for idx, dt in enumerate(calendar)}

    def _execution_date(signal_date: pd.Timestamp) -> pd.Timestamp | pd.NaT:
        idx = date_to_index.get(pd.Timestamp(signal_date))
        if idx is None:
            return pd.NaT
        execution_idx = idx + trade_delay
        if execution_idx >= len(calendar):
            return pd.NaT
        return pd.Timestamp(calendar[execution_idx])

    work["_execution_datetime"] = work["datetime"].map(_execution_date)
    flag_cols = [
        col
        for col in [
            "is_st_flag",
            "is_suspended_flag",
            "is_limit_up_flag",
            "is_limit_down_flag",
            "is_limit_up_down_flag",
        ]
        if col in execution.columns
    ]
    entry = execution[["datetime", "instrument", *flag_cols]].copy()
    entry["_entry_exists"] = True
    entry = entry.rename(columns={"datetime": "_execution_datetime"})
    entry = entry.rename(columns={col: f"_entry_{col}" for col in flag_cols})
    work = work.merge(
        entry,
        on=["_execution_datetime", "instrument"],
        how="left",
        validate="many_to_one",
    )

    keep = work["_execution_datetime"].notna()
    if bool(cfg.get("drop_missing_execution", True)):
        keep &= _coerce_bool(work["_entry_exists"])

    if bool(cfg.get("drop_st", False)) and "_entry_is_st_flag" in work.columns:
        keep &= ~_coerce_bool(work["_entry_is_st_flag"])
    if bool(cfg.get("drop_suspended", True)) and "_entry_is_suspended_flag" in work.columns:
        keep &= ~_coerce_bool(work["_entry_is_suspended_flag"])

    drop_limit_up_down = bool(cfg.get("drop_limit_up_down", True))
    if drop_limit_up_down and "_entry_is_limit_up_down_flag" in work.columns:
        keep &= ~_coerce_bool(work["_entry_is_limit_up_down_flag"])
    else:
        if (drop_limit_up_down or bool(cfg.get("drop_limit_up", False))) and (
            "_entry_is_limit_up_flag" in work.columns
        ):
            keep &= ~_coerce_bool(work["_entry_is_limit_up_flag"])
        if (drop_limit_up_down or bool(cfg.get("drop_limit_down", False))) and (
            "_entry_is_limit_down_flag" in work.columns
        ):
            keep &= ~_coerce_bool(work["_entry_is_limit_down_flag"])

    drop_cols = [
        col for col in work.columns if col == "_execution_datetime" or col.startswith("_entry_")
    ]
    return work.loc[keep].drop(columns=drop_cols).reset_index(drop=True)


def _coerce_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").fillna(0.0) != 0.0
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.isin({"1", "true", "t", "yes", "y"})


def _assign_layers(df: pd.DataFrame, layers: int) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for _, group in df.groupby("datetime", sort=True):
        ordered = group.sort_values(["pred", "instrument"], kind="mergesort").reset_index(drop=True)
        n_rows = len(ordered)
        layer_ids = (
            np.floor(np.arange(n_rows, dtype=np.float64) * layers / max(n_rows, 1)).astype(int) + 1
        )
        ordered["layer"] = np.clip(layer_ids, 1, layers).astype(int)
        rows.append(ordered)
    return pd.concat(rows, axis=0, ignore_index=True)


def _compute_layer_returns(layered_df: pd.DataFrame) -> pd.DataFrame:
    layer_returns = (
        layered_df.groupby(["datetime", "layer"], sort=True)["target"]
        .mean()
        .reset_index(name="return")
        .sort_values(["datetime", "layer"])
        .reset_index(drop=True)
    )
    layer_returns["cumulative_return"] = layer_returns.groupby("layer")["return"].transform(
        lambda values: (1.0 + values).cumprod() - 1.0
    )
    return layer_returns


def _compute_portfolio_curve(
    layered_df: pd.DataFrame,
    layer_returns: pd.DataFrame,
    layers: int,
    top_k: int,
    long_only: bool,
    horizon: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    previous_top: set[str] | None = None
    top_layers = set(range(layers - top_k + 1, layers + 1))
    bottom_layers = set(range(1, top_k + 1))

    for dt_value, group in layered_df.groupby("datetime", sort=True):
        top_mask = group["layer"].isin(top_layers)
        bottom_mask = group["layer"].isin(bottom_layers)
        benchmark_return = float(group["target"].mean())
        top_return = float(group.loc[top_mask, "target"].mean())
        bottom_return = float(group.loc[bottom_mask, "target"].mean())
        spread_return = float(top_return - bottom_return)

        current_top = {str(instrument) for instrument in group.loc[top_mask, "instrument"].tolist()}
        turnover = math.nan
        if previous_top is not None:
            denom = max(len(previous_top | current_top), 1)
            turnover = 1.0 - (len(previous_top & current_top) / denom)
        previous_top = current_top

        rows.append(
            {
                "datetime": dt_value,
                "horizon": str(horizon),
                "strategy_mode": "long_only" if long_only else "long_short",
                "benchmark_return": benchmark_return,
                "top_return": top_return,
                "bottom_return": bottom_return,
                "spread_return": spread_return,
                "top_excess_return": top_return - benchmark_return,
                "top_turnover": turnover,
            }
        )

    portfolio_df = pd.DataFrame(rows).sort_values("datetime").reset_index(drop=True)
    portfolio_df["cumulative_benchmark_return"] = (
        1.0 + portfolio_df["benchmark_return"]
    ).cumprod() - 1.0
    portfolio_df["cumulative_top_return"] = (1.0 + portfolio_df["top_return"]).cumprod() - 1.0
    portfolio_df["cumulative_spread_return"] = (1.0 + portfolio_df["spread_return"]).cumprod() - 1.0
    portfolio_df["cumulative_top_excess_return"] = portfolio_df["top_excess_return"].cumsum()
    return portfolio_df


def _compute_backtest_metrics(
    portfolio_df: pd.DataFrame,
    horizon: str,
    metric_names: list[str],
) -> dict[str, float]:
    periods_per_year = _periods_per_year(horizon)
    top_returns = portfolio_df["top_return"].to_numpy(dtype=np.float64)
    benchmark_returns = portfolio_df["benchmark_return"].to_numpy(dtype=np.float64)
    spread_returns = portfolio_df["spread_return"].to_numpy(dtype=np.float64)
    excess_returns = portfolio_df["top_excess_return"].to_numpy(dtype=np.float64)
    turnover = portfolio_df["top_turnover"].dropna().to_numpy(dtype=np.float64)

    all_metrics = {
        "benchmark_annualized_return": _annualized_return(benchmark_returns, periods_per_year),
        "top_annualized_return": _annualized_return(top_returns, periods_per_year),
        "top_annualized_volatility": _annualized_volatility(top_returns, periods_per_year),
        "top_sharpe": _annualized_sharpe(top_returns, periods_per_year),
        "top_max_drawdown": _max_drawdown(top_returns),
        "top_annualized_excess_return": float(np.mean(excess_returns) * periods_per_year),
        "top_tracking_error": _annualized_volatility(excess_returns, periods_per_year),
        "top_information_ratio": _annualized_sharpe(excess_returns, periods_per_year),
        "top_win_rate": float(np.mean(top_returns > 0)),
        "top_turnover": float(np.mean(turnover)) if turnover.size else 0.0,
        "spread_annualized_return": _annualized_return(spread_returns, periods_per_year),
        "spread_annualized_volatility": _annualized_volatility(spread_returns, periods_per_year),
        "spread_sharpe": _annualized_sharpe(spread_returns, periods_per_year),
        "spread_max_drawdown": _max_drawdown(spread_returns),
        "spread_win_rate": float(np.mean(spread_returns > 0)),
    }
    return {key: value for key, value in all_metrics.items() if key in metric_names}


def _periods_per_year(horizon: str) -> float:
    match = re.fullmatch(r"(\d+)d", str(horizon).strip().lower())
    if not match:
        return 252.0
    horizon_days = max(int(match.group(1)), 1)
    return 252.0 / float(horizon_days)


def _annualized_return(returns: np.ndarray, periods_per_year: float) -> float:
    if returns.size == 0:
        return 0.0
    compounded = float(np.prod(1.0 + returns))
    if compounded <= 0:
        return -1.0
    return compounded ** (periods_per_year / returns.size) - 1.0


def _annualized_volatility(returns: np.ndarray, periods_per_year: float) -> float:
    if returns.size == 0:
        return 0.0
    return float(np.std(returns, ddof=0) * math.sqrt(periods_per_year))


def _annualized_sharpe(returns: np.ndarray, periods_per_year: float) -> float:
    std = float(np.std(returns, ddof=0))
    if std <= 1.0e-12:
        return 0.0
    return float(np.mean(returns) / std * math.sqrt(periods_per_year))


def _max_drawdown(returns: np.ndarray) -> float:
    if returns.size == 0:
        return 0.0
    equity = np.cumprod(1.0 + returns)
    running_peak = np.maximum.accumulate(equity)
    drawdown = equity / np.maximum(running_peak, 1.0e-12) - 1.0
    return float(drawdown.min())


def _normalize_metric_names(metric_names: list[str] | None) -> list[str]:
    names = metric_names or sorted(SUPPORTED_BACKTEST_METRICS)
    normalized = [str(name).strip().lower() for name in names]
    unknown = sorted(set(normalized) - SUPPORTED_BACKTEST_METRICS)
    if unknown:
        raise ValueError(f"Unsupported backtest metrics: {unknown}")
    return normalized
