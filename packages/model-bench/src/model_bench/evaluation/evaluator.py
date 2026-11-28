"""Evaluation orchestrator."""

from __future__ import annotations

from typing import Any

import pandas as pd

from factor_kernel.backtest import run_layered_backtest
from factor_kernel.metrics import (
    SUPPORTED_IC_METRICS,
    SUPPORTED_PREDICTIVE_METRICS,
    SUPPORTED_RANKIC_METRICS,
    compute_error_metrics,
    compute_factor_metrics,
    compute_ic_metrics,
)
from factor_kernel.portfolio import build_portfolio_backtest_input, run_portfolio_backtest_e2e
from factor_kernel.schemas import validate_prediction_frame


def evaluate_split(
    prediction_df: pd.DataFrame,
    split_name: str,
    eval_config: dict[str, Any],
    feature_panel_df: pd.DataFrame | None = None,
    benchmark_panel_df: pd.DataFrame | None = None,
    reference_panel_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate a single prediction dataframe split."""
    del split_name
    validate_prediction_frame(prediction_df)
    horizons = eval_config.get("horizons")
    metrics_cfg = eval_config.get("metrics", {})

    error_metrics: dict[str, float] = {}
    if metrics_cfg.get("error"):
        error_metrics = compute_error_metrics(
            prediction_df=prediction_df,
            horizons=horizons,
            metric_names=metrics_cfg.get("error"),
        )

    factor_metrics: dict[str, float] = {}
    ic_df = pd.DataFrame(columns=pd.Index(["datetime", "horizon", "ic", "cumulative_ic"]))
    rankic_df = pd.DataFrame(
        columns=pd.Index(["datetime", "horizon", "rankic", "cumulative_rankic"])
    )
    if metrics_cfg.get("factor"):
        requested = [str(name).strip().lower() for name in metrics_cfg["factor"]]
        requested = ["rankic_ir" if name == "icir" else name for name in requested]
        unknown = sorted(set(requested) - SUPPORTED_PREDICTIVE_METRICS)
        if unknown:
            raise ValueError(f"Unsupported factor metrics: {unknown}")

        ic_metrics = [name for name in requested if name in SUPPORTED_IC_METRICS]
        if ic_metrics:
            ic_metrics_result, ic_df = compute_ic_metrics(
                prediction_df=prediction_df,
                horizons=horizons,
                metric_names=ic_metrics,
            )
            factor_metrics.update(ic_metrics_result)

        rankic_metrics = [name for name in requested if name in SUPPORTED_RANKIC_METRICS]
        if rankic_metrics:
            rankic_metrics_result, rankic_df = compute_factor_metrics(
                prediction_df=prediction_df,
                horizons=horizons,
                metric_names=rankic_metrics,
            )
            factor_metrics.update(rankic_metrics_result)

    reference_manifest: dict[str, Any] = {}
    cost_manifest: dict[str, Any] = {}
    backtest_metrics: dict[str, float] = {}
    qlib_compatible_metrics: dict[str, Any] = {}
    diagnostic_metrics: dict[str, float] = {}
    layer_returns_df = pd.DataFrame(
        columns=pd.Index(["datetime", "layer", "return", "cumulative_return"])
    )
    portfolio_curve_df = pd.DataFrame(
        columns=pd.Index(
            [
                "datetime",
                "horizon",
                "strategy_mode",
                "benchmark_return",
                "top_return",
                "bottom_return",
                "spread_return",
                "top_excess_return",
                "top_turnover",
                "signal_rank_score_overlap_corr",
                "signal_rank_score_churn",
                "cumulative_benchmark_return",
                "cumulative_top_return",
                "cumulative_spread_return",
                "cumulative_top_excess_return",
            ]
        )
    )
    target_weights_df = pd.DataFrame(
        columns=pd.Index(
            ["signal_date", "execution_date", "instrument", "pred", "rank", "target_weight"]
        )
    )
    orders_df = pd.DataFrame(
        columns=pd.Index(
            [
                "signal_date",
                "execution_date",
                "instrument",
                "prev_weight",
                "target_weight",
                "delta_weight",
                "prev_notional",
                "target_notional",
                "delta_notional",
                "side",
            ]
        )
    )
    fills_df = pd.DataFrame(
        columns=pd.Index(
            [
                "signal_date",
                "execution_date",
                "instrument",
                "side",
                "prev_weight",
                "target_weight",
                "delta_weight",
                "fill_weight",
                "fill_notional",
                "fill_price",
                "commission_cost",
                "slippage_cost",
                "total_cost",
                "status",
            ]
        )
    )
    holdings_df = pd.DataFrame(
        columns=pd.Index(
            [
                "datetime",
                "signal_date",
                "execution_date",
                "return_end_date",
                "instrument",
                "end_notional",
                "end_weight",
                "realized_return",
            ]
        )
    )
    account_df = pd.DataFrame(
        columns=pd.Index(
            [
                "datetime",
                "signal_date",
                "execution_date",
                "return_end_date",
                "strategy_mode",
                "nav_before",
                "gross_nav_end",
                "nav_end",
                "cash_end",
                "gross_exposure_end",
                "gross_return",
                "top_return",
                "benchmark_return",
                "top_excess_return",
                "bottom_return",
                "spread_return",
                "top_turnover",
                "trading_cost",
                "cost_drag",
                "signal_rank_score_overlap_corr",
                "signal_rank_score_churn",
            ]
        )
    )

    backtest_cfg = eval_config.get("backtest", {})
    if backtest_cfg.get("enabled", False):
        engine = str(backtest_cfg.get("engine", "layered")).strip().lower()
        layered_top_k = int(backtest_cfg.get("layered_top_k", 1))
        if engine == "portfolio_v1":
            if feature_panel_df is None:
                raise ValueError(
                    "portfolio_v1 backtest requires feature_panel_df during evaluation."
                )
            if backtest_cfg.get("reference") is not None and reference_panel_df is None:
                raise ValueError(
                    "Configured backtest.reference must be loaded by run_eval_pipeline or supplied as reference_panel_df."
                )
            backtest_input = build_portfolio_backtest_input(
                prediction_df=prediction_df,
                execution_panel_df=feature_panel_df,
                backtest_cfg=backtest_cfg,
                metric_names=metrics_cfg.get("backtest"),
                benchmark_panel_df=benchmark_panel_df,
                check_adv_warmup=True,
                reference_frame=reference_panel_df,
            )
            result = run_portfolio_backtest_e2e(backtest_input)
            reference_manifest = result.reference_manifest
            cost_manifest = result.cost_manifest
            backtest_metrics = result.metrics
            qlib_compatible_metrics = result.qlib_compatible_metrics
            diagnostic_metrics = result.diagnostics
            portfolio_curve_df = result.portfolio_curve
            target_weights_df = result.target_weights
            orders_df = result.orders
            fills_df = result.fills
            holdings_df = result.holdings
            account_df = result.account
            _, layer_returns_df, _ = run_layered_backtest(
                prediction_df=prediction_df,
                horizon=str(backtest_cfg.get("horizon", "1d")),
                layers=int(backtest_cfg.get("layers", 10)),
                # Under portfolio_v1, eval.backtest.layered_top_k only controls
                # this layered diagnostic view; actual holdings use
                # construction.top_k.
                top_k=layered_top_k,
                long_only=True,
                metric_names=metrics_cfg.get("backtest"),
                execution_panel_df=feature_panel_df,
                trade_delay=int(backtest_cfg.get("execution", {}).get("trade_delay", 1)),
                tradability_filter=backtest_cfg.get("tradability_filter"),
            )
        else:
            tradability_filter = backtest_cfg.get("tradability_filter")
            if (
                isinstance(tradability_filter, dict)
                and bool(tradability_filter.get("enabled", False))
                and feature_panel_df is None
            ):
                raise ValueError(
                    "Layered tradability filtering requires feature_panel_df during evaluation."
                )
            backtest_metrics, layer_returns_df, portfolio_curve_df = run_layered_backtest(
                prediction_df=prediction_df,
                horizon=str(backtest_cfg.get("horizon", "1d")),
                layers=int(backtest_cfg.get("layers", 10)),
                top_k=layered_top_k,
                long_only=bool(backtest_cfg.get("long_only", True)),
                metric_names=metrics_cfg.get("backtest"),
                execution_panel_df=feature_panel_df,
                trade_delay=int(backtest_cfg.get("execution", {}).get("trade_delay", 1)),
                tradability_filter=tradability_filter,
            )

    return {
        "error_metrics": error_metrics,
        "factor_metrics": factor_metrics,
        "backtest_metrics": backtest_metrics,
        "qlib_compatible_metrics": qlib_compatible_metrics,
        "diagnostic_metrics": diagnostic_metrics,
        "ic_frame": ic_df,
        "rankic_frame": rankic_df,
        "layer_returns_frame": layer_returns_df,
        "portfolio_frame": portfolio_curve_df,
        "target_weights_frame": target_weights_df,
        "orders_frame": orders_df,
        "fills_frame": fills_df,
        "holdings_frame": holdings_df,
        "account_frame": account_df,
        "reference_manifest": reference_manifest,
        "cost_manifest": cost_manifest,
    }


def evaluate_all(
    prediction_frames: dict[str, pd.DataFrame],
    eval_config: dict[str, Any],
    feature_panel_df: pd.DataFrame | None = None,
    benchmark_panel_df: pd.DataFrame | None = None,
    reference_panel_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate all requested prediction splits."""
    error_metrics_by_split: dict[str, dict[str, float]] = {}
    factor_metrics_by_split: dict[str, dict[str, float]] = {}
    backtest_metrics_by_split: dict[str, dict[str, float]] = {}
    qlib_compatible_metrics_by_split: dict[str, dict[str, Any]] = {}
    diagnostic_metrics_by_split: dict[str, dict[str, float]] = {}
    ic_frames_by_split: dict[str, pd.DataFrame] = {}
    rankic_frames_by_split: dict[str, pd.DataFrame] = {}
    layer_returns_by_split: dict[str, pd.DataFrame] = {}
    portfolio_frames_by_split: dict[str, pd.DataFrame] = {}
    target_weight_frames_by_split: dict[str, pd.DataFrame] = {}
    order_frames_by_split: dict[str, pd.DataFrame] = {}
    fill_frames_by_split: dict[str, pd.DataFrame] = {}
    holding_frames_by_split: dict[str, pd.DataFrame] = {}
    account_frames_by_split: dict[str, pd.DataFrame] = {}
    reference_manifests: dict[str, dict[str, Any]] = {}
    cost_manifests: dict[str, dict[str, Any]] = {}

    for split_name, prediction_df in prediction_frames.items():
        result = evaluate_split(
            prediction_df=prediction_df,
            split_name=split_name,
            eval_config=eval_config,
            feature_panel_df=feature_panel_df,
            benchmark_panel_df=benchmark_panel_df,
            reference_panel_df=reference_panel_df,
        )
        if result["cost_manifest"]:
            cost_manifests[split_name] = result["cost_manifest"]
        if result["reference_manifest"]:
            reference_manifests[split_name] = result["reference_manifest"]
        error_metrics_by_split[split_name] = result["error_metrics"]
        factor_metrics_by_split[split_name] = result["factor_metrics"]
        backtest_metrics_by_split[split_name] = result["backtest_metrics"]
        if result["qlib_compatible_metrics"]:
            qlib_compatible_metrics_by_split[split_name] = result["qlib_compatible_metrics"]
        diagnostic_metrics_by_split[split_name] = result["diagnostic_metrics"]
        ic_frames_by_split[split_name] = result["ic_frame"]
        rankic_frames_by_split[split_name] = result["rankic_frame"]
        layer_returns_by_split[split_name] = result["layer_returns_frame"]
        portfolio_frames_by_split[split_name] = result["portfolio_frame"]
        target_weight_frames_by_split[split_name] = result["target_weights_frame"]
        order_frames_by_split[split_name] = result["orders_frame"]
        fill_frames_by_split[split_name] = result["fills_frame"]
        holding_frames_by_split[split_name] = result["holdings_frame"]
        account_frames_by_split[split_name] = result["account_frame"]

    return {
        "error_metrics": error_metrics_by_split,
        "factor_metrics": factor_metrics_by_split,
        "backtest_metrics": backtest_metrics_by_split,
        "qlib_compatible_metrics": qlib_compatible_metrics_by_split,
        "diagnostic_metrics": diagnostic_metrics_by_split,
        "ic_frames": ic_frames_by_split,
        "rankic_frames": rankic_frames_by_split,
        "layer_returns_frames": layer_returns_by_split,
        "portfolio_frames": portfolio_frames_by_split,
        "target_weight_frames": target_weight_frames_by_split,
        "order_frames": order_frames_by_split,
        "fill_frames": fill_frames_by_split,
        "holding_frames": holding_frames_by_split,
        "account_frames": account_frames_by_split,
        "reference_manifests": reference_manifests,
        "cost_manifests": cost_manifests,
    }
