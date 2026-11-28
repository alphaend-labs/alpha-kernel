"""Portfolio result statistics for factor backtests."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd

from factor_kernel.portfolio.metrics import (
    annualized_return,
    annualized_sharpe,
    annualized_volatility,
    max_drawdown,
)

PORTFOLIO_PERIOD_METRIC_COLUMNS = [
    "factor_id",
    "factor_name",
    "period",
    "year",
    "start_date",
    "end_date",
    "n_days",
    "benchmark_annualized_return",
    "top_annualized_return",
    "top_annualized_volatility",
    "top_sharpe",
    "top_max_drawdown",
    "top_annualized_excess_return",
    "top_tracking_error",
    "top_information_ratio",
    "top_win_rate",
    "top_turnover",
    "top_gross_annualized_return",
    "top_annualized_cost_drag",
    "top_average_invested_ratio",
]


def compute_portfolio_period_metrics(
    portfolio_curve: pd.DataFrame,
    *,
    factor_id: str,
    factor_name: str,
) -> pd.DataFrame:
    """Compute global and per-calendar-year portfolio metrics for one factor."""
    if portfolio_curve.empty:
        return pd.DataFrame(columns=pd.Index(PORTFOLIO_PERIOD_METRIC_COLUMNS))

    work = portfolio_curve.copy()
    work["datetime"] = pd.to_datetime(work["datetime"])
    rows = [
        _compute_one_period(
            work.sort_values("datetime"),
            factor_id=factor_id,
            factor_name=factor_name,
            period="global",
            year=pd.NA,
        )
    ]
    for year, group in work.groupby(work["datetime"].dt.year, sort=True):
        # groupby keys are stub-typed Hashable; the .dt.year key is an int here.
        year_int = cast(int, year)
        rows.append(
            _compute_one_period(
                group.sort_values("datetime"),
                factor_id=factor_id,
                factor_name=factor_name,
                period=str(year_int),
                year=year_int,
            )
        )
    return pd.DataFrame(rows, columns=pd.Index(PORTFOLIO_PERIOD_METRIC_COLUMNS))


def _compute_one_period(
    frame: pd.DataFrame,
    *,
    factor_id: str,
    factor_name: str,
    period: str,
    year: int | Any,
) -> dict[str, Any]:
    periods_per_year = 252.0
    top_returns = _numeric_array(frame, "top_return")
    benchmark_returns = _numeric_array(frame, "benchmark_return")
    excess_returns = _numeric_array(frame, "top_excess_return")
    gross_returns = _numeric_array(frame, "gross_return")
    turnover = _numeric_array(frame, "top_turnover")
    cost_drag = _numeric_array(frame, "cost_drag")
    invested_ratio = _invested_ratio(frame)

    return {
        "factor_id": factor_id,
        "factor_name": factor_name,
        "period": period,
        "year": year,
        "start_date": frame["datetime"].min().date().isoformat(),
        "end_date": frame["datetime"].max().date().isoformat(),
        "n_days": int(len(frame)),
        "benchmark_annualized_return": annualized_return(benchmark_returns, periods_per_year),
        "top_annualized_return": annualized_return(top_returns, periods_per_year),
        "top_annualized_volatility": annualized_volatility(top_returns, periods_per_year),
        "top_sharpe": annualized_sharpe(top_returns, periods_per_year),
        "top_max_drawdown": max_drawdown(top_returns),
        "top_annualized_excess_return": float(np.mean(excess_returns) * periods_per_year),
        "top_tracking_error": annualized_volatility(excess_returns, periods_per_year),
        "top_information_ratio": annualized_sharpe(excess_returns, periods_per_year),
        "top_win_rate": float(np.mean(top_returns > 0.0)),
        "top_turnover": float(np.mean(turnover)) if turnover.size else 0.0,
        "top_gross_annualized_return": annualized_return(gross_returns, periods_per_year),
        "top_annualized_cost_drag": float(np.mean(cost_drag) * periods_per_year),
        "top_average_invested_ratio": float(np.mean(invested_ratio))
        if invested_ratio.size
        else 0.0,
    }


def _numeric_array(frame: pd.DataFrame, col: str) -> np.ndarray:
    if col not in frame.columns:
        return np.zeros(len(frame), dtype=np.float64)
    return pd.to_numeric(frame[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)


def _invested_ratio(frame: pd.DataFrame) -> np.ndarray:
    if "gross_exposure_end" not in frame.columns or "nav_end" not in frame.columns:
        return np.zeros(len(frame), dtype=np.float64)
    gross = pd.to_numeric(frame["gross_exposure_end"], errors="coerce").fillna(0.0)
    nav = pd.to_numeric(frame["nav_end"], errors="coerce").fillna(0.0).clip(lower=1.0e-12)
    return (gross / nav).to_numpy(dtype=np.float64)


__all__ = ["PORTFOLIO_PERIOD_METRIC_COLUMNS", "compute_portfolio_period_metrics"]
