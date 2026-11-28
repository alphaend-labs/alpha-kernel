"""Stable signal-diagnostic adapter for factor layered backtests."""

from __future__ import annotations

from typing import Any

import pandas as pd

from factor_kernel.backtest import run_layered_backtest
from factor_kernel.metrics import compute_factor_metrics

from ..specs import FactorEvaluationSpec, FactorLayeredBacktestResult
from .signal import build_prediction_frame_from_factor


def run_factor_layered_backtest(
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
    layers: int = 10,
    top_k: int = 1,
    long_only: bool = True,
    factor_metric_names: list[str] | None = None,
    layered_metric_names: list[str] | None = None,
    trade_delay: int = 1,
    tradability_filter: dict[str, Any] | None = None,
) -> FactorLayeredBacktestResult:
    """Run RankIC and cross-sectional layer diagnostics for one factor.

    This path intentionally avoids order simulation, slippage, and holdings. It
    is the lightweight signal-quality gate before choosing a lower-turnover
    portfolio_v1 strategy.
    """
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
    factor_metrics, rankic_df = compute_factor_metrics(
        prediction_df,
        horizons=[str(horizon)],
        metric_names=factor_metric_names,
    )
    layered_metrics, layer_returns, portfolio_curve = run_layered_backtest(
        prediction_df,
        horizon=str(horizon),
        layers=int(layers),
        top_k=int(top_k),
        long_only=bool(long_only),
        metric_names=layered_metric_names,
        execution_panel_df=execution_panel_df,
        trade_delay=int(trade_delay),
        tradability_filter=tradability_filter,
    )
    return FactorLayeredBacktestResult(
        prediction_df=prediction_df,
        factor_metrics=factor_metrics,
        rankic_df=rankic_df,
        layered_metrics=layered_metrics,
        layer_returns=layer_returns,
        portfolio_curve=portfolio_curve,
        signal_stats=signal_stats,
    )


def evaluate_factor_performance(
    factor_df: pd.DataFrame,
    execution_panel_df: pd.DataFrame,
    spec: FactorEvaluationSpec,
) -> FactorLayeredBacktestResult:
    """Evaluate one factor through the versioned public layered-backtest contract."""
    if not isinstance(spec, FactorEvaluationSpec):
        raise TypeError("spec must be a FactorEvaluationSpec instance.")
    declaration = spec.to_dict()
    result = run_factor_layered_backtest(
        factor_df,
        execution_panel_df,
        factor_sign=spec.factor_sign,
        horizon=spec.horizon,
        target_col=spec.target_col,
        split_col=spec.split_col,
        preprocess=declaration["preprocess"],
        model_name=spec.model_name,
        run_id=spec.run_id,
        layers=spec.layers,
        top_k=spec.top_k,
        long_only=spec.long_only,
        factor_metric_names=(
            list(spec.factor_metric_names) if spec.factor_metric_names is not None else None
        ),
        layered_metric_names=(
            list(spec.layered_metric_names) if spec.layered_metric_names is not None else None
        ),
        trade_delay=spec.trade_delay,
        tradability_filter=declaration["tradability_filter"],
    )
    result.evaluation_spec = declaration
    result.evaluation_spec_fingerprint = spec.fingerprint
    return result


def summarize_factor_performance(
    result: FactorLayeredBacktestResult,
) -> dict[str, float]:
    """Return the stable flattened metric contract for a layered result."""
    if not isinstance(result, FactorLayeredBacktestResult):
        raise TypeError("result must be a FactorLayeredBacktestResult instance.")
    summary: dict[str, float] = {}
    for metrics in (result.factor_metrics, result.layered_metrics):
        for name, raw_value in metrics.items():
            normalized = (
                str(name).strip().lower().replace("/", "_").replace(".", "_").replace(" ", "_")
            )
            key = f"layered_{normalized}"
            if key in summary:
                raise ValueError(f"Duplicate flattened factor performance metric: {key!r}.")
            try:
                summary[key] = float(raw_value)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"Factor performance metric {name!r} must be numeric.") from exc
    return summary


__all__ = [
    "evaluate_factor_performance",
    "run_factor_layered_backtest",
    "summarize_factor_performance",
]
