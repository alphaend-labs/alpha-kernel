from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.portfolio.metrics import (
    QLIB_DAILY_ANNUALIZATION_FACTOR,
    compute_qlib_compatible_metrics,
    compute_qlib_compatible_metrics_from_daily_report,
)


def _curve() -> pd.DataFrame:
    top_return = pd.Series([0.01, -0.02, 0.03], dtype=float)
    benchmark_return = pd.Series([0.005, -0.01, 0.01], dtype=float)
    return pd.DataFrame(
        {
            "top_return": top_return,
            "benchmark_return": benchmark_return,
            "top_excess_return": top_return - benchmark_return,
        }
    )


def test_qlib_compatible_metrics_match_risk_analysis_sum_mode() -> None:
    curve = _curve()
    result = compute_qlib_compatible_metrics(curve)
    values = curve["top_excess_return"]
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    cumulative = values.cumsum()

    assert result["metadata"] == {
        "source": "qlib.contrib.evaluate.risk_analysis",
        "compatibility_scope": "qlib_default_daily_not_paper_claim",
        "frequency": "day",
        "mode": "sum",
        "annualization_factor": 238.0,
        "std_ddof": 1,
        "cost_included": True,
        "max_drawdown_mode": "cumulative_sum",
        "series_definitions": {
            "return": "net_strategy_return_after_cost",
            "bench": "benchmark_return",
            "excess_return_with_cost": "return - bench",
        },
    }
    assert result["excess_return_with_cost"]["mean"] == mean
    assert result["excess_return_with_cost"]["std"] == std
    assert result["excess_return_with_cost"]["annualized_return"] == (
        mean * QLIB_DAILY_ANNUALIZATION_FACTOR
    )
    assert result["excess_return_with_cost"]["information_ratio"] == (
        mean / std * np.sqrt(QLIB_DAILY_ANNUALIZATION_FACTOR)
    )
    assert result["excess_return_with_cost"]["max_drawdown"] == float(
        (cumulative - cumulative.cummax()).min()
    )


def test_qlib_compatible_metrics_are_separate_from_legacy_portfolio_metrics() -> None:
    curve = _curve()
    result = compute_qlib_compatible_metrics(curve)

    assert set(result) == {"metadata", "return", "bench", "excess_return_with_cost"}
    assert result["return"]["annualized_return"] != 0.0
    assert result["excess_return_with_cost"]["max_drawdown"] <= 0.0


def test_qlib_compatible_metrics_empty_curve_is_serializable() -> None:
    result = compute_qlib_compatible_metrics(pd.DataFrame())

    assert result["excess_return_with_cost"] == {
        "mean": None,
        "std": None,
        "annualized_return": None,
        "information_ratio": None,
        "max_drawdown": None,
    }


def test_qlib_compatible_metrics_use_null_for_undefined_information_ratio() -> None:
    result = compute_qlib_compatible_metrics_from_daily_report(
        pd.DataFrame({"return": [0.01], "bench": [0.0], "cost": [0.001]})
    )

    assert result["return"]["mean"] == pytest.approx(0.009)
    assert result["return"]["std"] is None
    assert result["return"]["information_ratio"] is None
    assert result["return"]["annualized_return"] == pytest.approx(0.009 * 238.0)
