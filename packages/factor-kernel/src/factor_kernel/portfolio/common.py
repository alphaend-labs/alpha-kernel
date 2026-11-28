"""Shared types and helpers for the modular portfolio backtest."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

SUPPORTED_PORTFOLIO_BACKTEST_METRICS = {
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
    "spread_annualized_return",
    "spread_annualized_volatility",
    "spread_sharpe",
    "spread_max_drawdown",
    "spread_win_rate",
}


@dataclass
class PortfolioBacktestResult:
    metrics: dict[str, float]
    diagnostics: dict[str, float]
    portfolio_curve: pd.DataFrame
    target_weights: pd.DataFrame
    orders: pd.DataFrame
    fills: pd.DataFrame
    holdings: pd.DataFrame
    account: pd.DataFrame
    backend_usage: dict[str, str | dict[str, int]] = field(default_factory=dict)
    # Execution date of the first session that carried a signal: the phase anchor of
    # ``rebalance_every_n_days`` (the counter only advances on signal sessions).
    rebalance_anchor_date: pd.Timestamp | None = None
    # ``qlib_topk_drop`` only: rebalance days whose selection cut separates two equal
    # scores (``boundary_tie_days``) and the first such execution date. Qlib leaves the
    # order of equal scores unspecified, so holdings may diverge from that date on.
    selection_ties: dict[str, Any] | None = None
    qlib_compatible_metrics: dict[str, Any] = field(default_factory=dict)
    reference_manifest: dict[str, Any] = field(default_factory=dict)
    cost_manifest: dict[str, Any] = field(default_factory=dict)


def concat_frames(frames: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=pd.Index(columns))
    return pd.concat(frames, axis=0, ignore_index=True)


def coerce_bool(series: pd.Series) -> pd.Series:
    normalized = series.map(lambda value: False if pd.isna(value) else bool(value))
    return normalized.astype(bool)
