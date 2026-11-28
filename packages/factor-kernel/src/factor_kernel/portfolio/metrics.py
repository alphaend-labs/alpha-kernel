"""Portfolio metric computations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .common import SUPPORTED_PORTFOLIO_BACKTEST_METRICS

# Qlib risk_analysis(freq="day") uses this daily annualization factor. The
# legacy portfolio metrics intentionally keep their historical 252/ddof=0
# convention; this constant is only for the explicit compatibility block.
QLIB_DAILY_ANNUALIZATION_FACTOR = 238.0


def compute_portfolio_metrics(
    portfolio_df: pd.DataFrame,
    metric_names: list[str],
) -> dict[str, float]:
    if portfolio_df.empty:
        return {name: 0.0 for name in metric_names}

    top_returns = portfolio_df["top_return"].astype(float).to_numpy()
    benchmark_returns = portfolio_df["benchmark_return"].astype(float).to_numpy()
    excess_returns = portfolio_df["top_excess_return"].astype(float).to_numpy()
    turnover = portfolio_df["top_turnover"].astype(float).to_numpy()
    periods_per_year = 252.0

    all_metrics = {
        "benchmark_annualized_return": annualized_return(benchmark_returns, periods_per_year),
        "top_annualized_return": annualized_return(top_returns, periods_per_year),
        "top_annualized_volatility": annualized_volatility(top_returns, periods_per_year),
        "top_sharpe": annualized_sharpe(top_returns, periods_per_year),
        "top_max_drawdown": max_drawdown(top_returns),
        "top_annualized_excess_return": float(np.mean(excess_returns) * periods_per_year),
        "top_tracking_error": annualized_volatility(excess_returns, periods_per_year),
        "top_information_ratio": annualized_sharpe(excess_returns, periods_per_year),
        "top_win_rate": float(np.mean(top_returns > 0)),
        "top_turnover": float(np.mean(turnover)) if turnover.size else 0.0,
        "spread_annualized_return": 0.0,
        "spread_annualized_volatility": 0.0,
        "spread_sharpe": 0.0,
        "spread_max_drawdown": 0.0,
        "spread_win_rate": 0.0,
    }
    return {key: value for key, value in all_metrics.items() if key in metric_names}


_QLIB_SERIES = ("return", "bench", "excess_return_with_cost")


def compute_qlib_compatible_metrics(
    portfolio_df: pd.DataFrame,
    *,
    annualization_factor: float = QLIB_DAILY_ANNUALIZATION_FACTOR,
) -> dict[str, Any]:
    """Compute metrics matching Qlib ``risk_analysis(..., freq='day')``.

    This deliberately does not alter the legacy ``top_*`` metrics. Qlib's
    default ``mode='sum'`` uses arithmetic accumulation, ``ddof=1`` and the
    daily scaler from its frequency table. The excess series is net strategy
    return minus benchmark return.
    """
    series = {
        "return": portfolio_df["top_return"].astype(float)
        if "top_return" in portfolio_df
        else pd.Series(dtype=float),
        "bench": portfolio_df["benchmark_return"].astype(float)
        if "benchmark_return" in portfolio_df
        else pd.Series(dtype=float),
        "excess_return_with_cost": portfolio_df["top_excess_return"].astype(float)
        if "top_excess_return" in portfolio_df
        else pd.Series(dtype=float),
    }
    return _build_qlib_compatible_metrics(series, annualization_factor)


def compute_qlib_compatible_metrics_from_daily_report(
    report: pd.DataFrame,
    *,
    annualization_factor: float = QLIB_DAILY_ANNUALIZATION_FACTOR,
) -> dict[str, Any]:
    """Compute the compatibility block from a normalized daily API report."""
    if report.empty:
        empty = pd.Series(dtype=float)
        return _build_qlib_compatible_metrics(
            {name: empty for name in _QLIB_SERIES}, annualization_factor
        )

    def _column_or_zero(name: str) -> pd.Series:
        if name not in report:
            return pd.Series(0.0, index=report.index, dtype=float)
        return pd.to_numeric(report[name], errors="coerce")

    net_return = _column_or_zero("return") - _column_or_zero("cost")
    benchmark = _column_or_zero("bench")
    return _build_qlib_compatible_metrics(
        {
            "return": net_return,
            "bench": benchmark,
            "excess_return_with_cost": net_return - benchmark,
        },
        annualization_factor,
    )


def _build_qlib_compatible_metrics(
    series: dict[str, pd.Series],
    annualization_factor: float,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "metadata": {
            "source": "qlib.contrib.evaluate.risk_analysis",
            "compatibility_scope": "qlib_default_daily_not_paper_claim",
            "frequency": "day",
            "mode": "sum",
            "annualization_factor": float(annualization_factor),
            "std_ddof": 1,
            "cost_included": True,
            "max_drawdown_mode": "cumulative_sum",
            "series_definitions": {
                "return": "net_strategy_return_after_cost",
                "bench": "benchmark_return",
                "excess_return_with_cost": "return - bench",
            },
        }
    }
    result.update(
        {
            name: _compute_qlib_risk_metrics(values, annualization_factor)
            for name, values in series.items()
        }
    )
    return result


def _compute_qlib_risk_metrics(
    values: pd.Series,
    annualization_factor: float,
) -> dict[str, float | None]:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return _empty_qlib_risk_metrics()
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
    cumulative = values.cumsum()
    max_drawdown = float((cumulative - cumulative.cummax()).min())
    return {
        "mean": mean,
        "std": std if np.isfinite(std) else None,
        "annualized_return": mean * float(annualization_factor),
        "information_ratio": (
            mean / std * float(np.sqrt(annualization_factor))
            if np.isfinite(std) and std > 1.0e-12
            else None
        ),
        "max_drawdown": max_drawdown,
    }


def _empty_qlib_risk_metrics() -> dict[str, float | None]:
    return {
        "mean": None,
        "std": None,
        "annualized_return": None,
        "information_ratio": None,
        "max_drawdown": None,
    }


def compute_portfolio_diagnostics(
    portfolio_df: pd.DataFrame,
    fills_df: pd.DataFrame,
) -> dict[str, float]:
    """Compute a compact set of execution diagnostics for portfolio_v1."""
    diagnostics = {
        "top_gross_annualized_return": 0.0,
        "top_annualized_cost_drag": 0.0,
        "top_fill_rate": 0.0,
        "top_blocked_order_ratio": 0.0,
        "top_average_invested_ratio": 0.0,
        "top_missing_return_count": 0.0,
        "top_missing_return_periods": 0.0,
        "top_no_adv_blocked_order_count": 0.0,
        "top_no_adv_blocked_day_count": 0.0,
        "top_no_adv_blocked_instrument_count": 0.0,
        "signal_rank_score_overlap_corr_mean": 0.0,
        "signal_rank_score_churn_mean": 0.0,
    }
    if portfolio_df.empty:
        return diagnostics

    periods_per_year = 252.0
    gross_returns = portfolio_df["gross_return"].astype(float).to_numpy()
    cost_drag = portfolio_df["cost_drag"].astype(float).to_numpy()
    gross_exposure = portfolio_df["gross_exposure_end"].astype(float).to_numpy()
    nav_end = portfolio_df["nav_end"].astype(float).to_numpy()
    diagnostics["top_gross_annualized_return"] = annualized_return(gross_returns, periods_per_year)
    diagnostics["top_annualized_cost_drag"] = float(np.mean(cost_drag) * periods_per_year)
    diagnostics["top_average_invested_ratio"] = float(
        np.mean(gross_exposure / np.maximum(nav_end, 1.0e-12))
    )
    if "missing_return_count" in portfolio_df.columns:
        missing_counts = portfolio_df["missing_return_count"].astype(float).to_numpy()
        diagnostics["top_missing_return_count"] = float(np.sum(missing_counts))
        diagnostics["top_missing_return_periods"] = float(np.sum(missing_counts > 0.0))
    if "signal_rank_score_overlap_corr" in portfolio_df.columns:
        rank_score_overlap_corr = (
            portfolio_df["signal_rank_score_overlap_corr"].astype(float).to_numpy()
        )
        diagnostics["signal_rank_score_overlap_corr_mean"] = _nanmean_or_zero(
            rank_score_overlap_corr
        )
    if "signal_rank_score_churn" in portfolio_df.columns:
        rank_score_churn = portfolio_df["signal_rank_score_churn"].astype(float).to_numpy()
        diagnostics["signal_rank_score_churn_mean"] = _nanmean_or_zero(rank_score_churn)

    if fills_df.empty:
        return diagnostics

    work = fills_df.copy()
    trade_mask = work["side"].astype(str).isin(["buy", "sell"]) & (
        work["delta_weight"].astype(float).abs() > 1.0e-12
    )
    requested_abs = float(work.loc[trade_mask, "delta_weight"].astype(float).abs().sum())
    filled_abs = float(work.loc[trade_mask, "fill_weight"].astype(float).abs().sum())
    diagnostics["top_fill_rate"] = filled_abs / requested_abs if requested_abs > 1.0e-12 else 1.0
    blocked_mask = (
        work["status"]
        .astype(str)
        .isin(["blocked_suspended", "blocked_limit_up", "blocked_limit_down"])
    )
    diagnostics["top_blocked_order_ratio"] = (
        float(blocked_mask.loc[trade_mask].mean()) if trade_mask.any() else 0.0
    )

    no_adv_diag = compute_no_adv_diagnostics(work)
    diagnostics["top_no_adv_blocked_order_count"] = float(no_adv_diag["blocked_order_count"])
    diagnostics["top_no_adv_blocked_day_count"] = float(no_adv_diag["blocked_day_count"])
    diagnostics["top_no_adv_blocked_instrument_count"] = float(
        no_adv_diag["blocked_instrument_count"]
    )

    return diagnostics


def compute_no_adv_diagnostics(fills_df: pd.DataFrame) -> dict[str, Any]:
    """Compute statistics for orders blocked due to missing ADV data."""
    empty_diag: dict[str, Any] = {
        "blocked_order_count": 0,
        "blocked_day_count": 0,
        "blocked_instrument_count": 0,
        "first_date": None,
        "last_date": None,
    }
    if fills_df.empty or "status" not in fills_df.columns:
        return empty_diag

    blocked = fills_df[fills_df["status"].astype(str).eq("no_adv_data")]
    if blocked.empty:
        return empty_diag

    dates = (
        sorted(blocked["execution_date"].dropna().astype(str).unique().tolist())
        if "execution_date" in blocked.columns
        else []
    )
    insts = (
        sorted(blocked["instrument"].dropna().astype(str).unique().tolist())
        if "instrument" in blocked.columns
        else []
    )

    return {
        "blocked_order_count": int(len(blocked)),
        "blocked_day_count": int(len(dates)),
        "blocked_instrument_count": int(len(insts)),
        "first_date": dates[0] if dates else None,
        "last_date": dates[-1] if dates else None,
    }


def _nanmean_or_zero(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if finite.size else 0.0


def normalize_metric_names(metric_names: list[str] | None) -> list[str]:
    names = metric_names or sorted(SUPPORTED_PORTFOLIO_BACKTEST_METRICS)
    normalized = [str(name).strip().lower() for name in names]
    unknown = sorted(set(normalized) - SUPPORTED_PORTFOLIO_BACKTEST_METRICS)
    if unknown:
        raise ValueError(f"Unsupported portfolio backtest metrics: {unknown}")
    return normalized


def annualized_return(returns: np.ndarray, periods_per_year: float) -> float:
    if returns.size == 0:
        return 0.0
    compounded = float(np.prod(1.0 + returns))
    if compounded <= 0:
        return -1.0
    return compounded ** (periods_per_year / returns.size) - 1.0


def annualized_volatility(returns: np.ndarray, periods_per_year: float) -> float:
    if returns.size == 0:
        return 0.0
    return float(np.std(returns, ddof=0) * np.sqrt(periods_per_year))


def annualized_sharpe(returns: np.ndarray, periods_per_year: float) -> float:
    std = float(np.std(returns, ddof=0))
    if std <= 1.0e-12:
        return 0.0
    return float(np.mean(returns) / std * np.sqrt(periods_per_year))


def max_drawdown(returns: np.ndarray) -> float:
    if returns.size == 0:
        return 0.0
    equity = np.cumprod(1.0 + returns)
    running_peak = np.maximum.accumulate(equity)
    drawdown = equity / np.maximum(running_peak, 1.0e-12) - 1.0
    return float(drawdown.min())
