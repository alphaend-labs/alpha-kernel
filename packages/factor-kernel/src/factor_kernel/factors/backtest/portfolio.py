"""Thin adapter from factor panels to portfolio_v1 backtests."""

from __future__ import annotations

from typing import Any

import pandas as pd

from factor_kernel.backtest_api import (
    DailyBacktestRequest,
    DailyBacktestResult,
    run_daily_backtest,
)
from factor_kernel.portfolio.interface import (
    build_portfolio_backtest_input,
    resolve_portfolio_v1_backtest_defaults,
    run_portfolio_backtest_e2e,
)

from ..eval import build_prediction_frame_from_factor, build_score_frame_from_factor
from ..specs import FactorPortfolioBacktestResult, FactorPortfolioEvaluationSpec


def run_factor_portfolio_backtest(
    factor_df: pd.DataFrame,
    execution_panel_df: pd.DataFrame,
    backtest_cfg: dict[str, Any],
    *,
    benchmark_panel_df: pd.DataFrame | None = None,
    factor_sign: float = 1.0,
    target_col: str = "label_1d",
    split_col: str = "split",
    preprocess: dict[str, Any] | None = None,
    model_name: str | None = None,
    run_id: str = "factor_run",
    metric_names: list[str] | None = None,
) -> FactorPortfolioBacktestResult:
    """Run portfolio_v1 from a single factor panel without rewriting the engine."""
    resolved_cfg = resolve_portfolio_v1_backtest_defaults(dict(backtest_cfg))
    horizon = str(resolved_cfg.get("horizon", "1d"))
    prediction_df, signal_stats = build_prediction_frame_from_factor(
        factor_df,
        execution_panel_df,
        factor_sign=factor_sign,
        horizon=horizon,
        target_col=target_col,
        split_col=split_col,
        preprocess=preprocess,
        model_name=model_name,
        run_id=run_id,
    )
    backtest_input = build_portfolio_backtest_input(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel_df,
        benchmark_panel_df=benchmark_panel_df,
        backtest_cfg=resolved_cfg,
        metric_names=metric_names,
    )
    backtest_result = run_portfolio_backtest_e2e(backtest_input)
    return FactorPortfolioBacktestResult(
        prediction_df=prediction_df,
        backtest_result=backtest_result,
        signal_stats=signal_stats,
    )


def evaluate_factor_portfolio_performance(
    factor_df: pd.DataFrame,
    spec: FactorPortfolioEvaluationSpec,
) -> DailyBacktestResult:
    """Run one materialized factor through the Qlib-native daily backtest API."""
    if not isinstance(spec, FactorPortfolioEvaluationSpec):
        raise TypeError("spec must be a FactorPortfolioEvaluationSpec instance.")
    declaration = spec.to_dict()
    score_frame, signal_stats = build_score_frame_from_factor(
        factor_df,
        factor_sign=spec.factor_sign,
        preprocess=declaration["preprocess"],
    )
    assert isinstance(spec.backtest_request, DailyBacktestRequest)
    result = run_daily_backtest(spec.backtest_request, score_frame)
    result.manifest["factor_evaluation_spec"] = declaration
    result.manifest["factor_evaluation_spec_fingerprint"] = spec.fingerprint
    result.manifest["factor_signal_stats"] = signal_stats
    return result


def summarize_factor_portfolio_performance(
    result: DailyBacktestResult,
) -> dict[str, float]:
    """Return stable scalar metrics for a Qlib-native factor backtest."""
    if not isinstance(result, DailyBacktestResult):
        raise TypeError("result must be a DailyBacktestResult instance.")
    return {
        f"portfolio_{str(name).strip().lower().replace('/', '_').replace('.', '_').replace(' ', '_')}": float(
            value
        )
        for name, value in result.metrics.items()
        if isinstance(value, (int, float))
    }


__all__ = [
    "evaluate_factor_portfolio_performance",
    "run_factor_portfolio_backtest",
    "summarize_factor_portfolio_performance",
]
