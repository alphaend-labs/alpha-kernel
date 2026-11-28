from __future__ import annotations

import pandas as pd
import pytest

from factor_kernel.backtest_api import (
    DailyBacktestRequest,
    DailyBacktestResult,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
    compute_signal_quality,
    summarize_backend_comparison,
)


def test_compute_signal_quality_reports_rankic_and_coverage() -> None:
    signal = pd.DataFrame(
        {
            "datetime": ["2024-01-02"] * 3,
            "instrument": ["AAA", "BBB", "CCC"],
            "score": [3.0, 2.0, 1.0],
        }
    )
    labels = pd.DataFrame(
        {
            "datetime": ["2024-01-02"] * 3,
            "instrument": ["AAA", "BBB", "CCC"],
            "target": [0.3, 0.2, 0.1],
        }
    )

    metrics, daily_ic, rankic, coverage = compute_signal_quality(signal, labels)

    assert metrics["ic_mean"] == pytest.approx(1.0)
    assert daily_ic["ic"].tolist() == [pytest.approx(1.0)]
    assert metrics["rankic_mean"] == pytest.approx(1.0)
    assert rankic["rankic"].tolist() == [pytest.approx(1.0)]
    assert coverage.iloc[0]["overlap_rows"] == 3


def test_summarize_backend_comparison_counts_daily_differences() -> None:
    request = DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300"),
        start_time="2024-01-02",
        end_time="2024-01-03",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=1, n_drop=1),
        execution=DailyExecutionSpec(),
    )
    report = pd.DataFrame({"datetime": pd.to_datetime(["2024-01-02", "2024-01-03"])})
    qlib = DailyBacktestResult(request, report, {"information_ratio": 1.0}, {"a": 1})
    portfolio = DailyBacktestResult(request, report, {"information_ratio": 0.9}, {"b": 2})
    comparison = pd.DataFrame(
        {
            "return_qlib": [0.01, -0.01],
            "return_portfolio": [0.01, -0.009998],
            "return_difference": [0.0, 2e-6],
            "bench_qlib": [0.0, 0.0],
            "bench_portfolio": [0.0, 0.0],
            "bench_difference": [0.0, 0.0],
            "cost_qlib": [0.0, 0.0],
            "cost_portfolio": [0.0, 0.0],
            "cost_difference": [0.0, 0.0],
            "excess_return_qlib": [0.01, -0.01],
            "excess_return_portfolio": [0.01, -0.009998],
            "excess_return_difference": [0.0, 2e-6],
        }
    )

    summary = summarize_backend_comparison(qlib, portfolio, comparison, tolerance=1e-6)

    assert summary["daily_difference_summary"]["return"]["mismatch_days"] == 1
    assert summary["daily_difference_summary"]["return"]["max_abs_difference"] == pytest.approx(
        2e-6
    )
