"""Evaluation summary builders."""

from __future__ import annotations

from typing import Any


def build_eval_summary(
    *,
    input_run_dir: str | None,
    prediction_paths: dict[str, str],
    error_metrics: dict[str, dict[str, float]],
    factor_metrics: dict[str, dict[str, float]],
    backtest_metrics: dict[str, dict[str, float]],
    diagnostic_metrics: dict[str, dict[str, float]],
    figure_paths: dict[str, str],
    feature_panel_path: str | None,
    qlib_compatible_metrics: dict[str, dict[str, Any]] | None = None,
    benchmark_panel_source: str | None = None,
    capacity_summary: dict[str, Any] | None = None,
    neutralization: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact stage summary manifest for evaluation."""
    summary: dict[str, Any] = {
        "stage": "eval",
        "status": "completed",
        "input_run_dir": input_run_dir,
        "feature_panel_path": feature_panel_path,
        "benchmark_panel_source": benchmark_panel_source,
        "prediction_paths": prediction_paths,
        "evaluated_splits": sorted(prediction_paths.keys()),
        "figure_paths": figure_paths,
        "error_metrics": error_metrics,
        "factor_metrics": factor_metrics,
        "backtest_metrics": backtest_metrics,
        "qlib_compatible_metrics": qlib_compatible_metrics or {},
        "diagnostic_metrics": diagnostic_metrics,
    }
    if capacity_summary is not None:
        summary["capacity"] = capacity_summary
    if neutralization is not None:
        summary["neutralization"] = neutralization
    return summary
