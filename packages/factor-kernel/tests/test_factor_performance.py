from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest

from factor_kernel.factors import (
    FactorLayeredBacktestResult,
    FactorPortfolioBacktestResult,
    FactorSpec,
    build_factor_performance_frame,
    build_factor_performance_row,
    compute_metric_correlation_summary,
)


@dataclass
class _BacktestResult:
    metrics: dict[str, float]
    diagnostics: dict[str, float]


def _spec(idx: int, *, rank_ic: float) -> FactorSpec:
    return FactorSpec(
        factor_id=f"factor_{idx:03d}",
        factor_name=f"Factor{idx}",
        expression="RANK($close)",
        source_row=idx,
        source_file="/tmp/factors.csv",
        metadata={
            "Rank IC": rank_ic,
            "Rank ICIR": rank_ic * 10,
            "1day.excess_return_with_cost.information_ratio": rank_ic * 20,
            "1day.excess_return_with_cost.annualized_return": rank_ic * 2,
            "1day.excess_return_with_cost.max_drawdown": -abs(rank_ic),
        },
    )


def _layered(rankic: float, layered_ir: float) -> FactorLayeredBacktestResult:
    return FactorLayeredBacktestResult(
        prediction_df=pd.DataFrame(),
        factor_metrics={"rankic_mean": rankic, "rankic_ir": rankic * 10},
        rankic_df=pd.DataFrame(),
        layered_metrics={
            "top_annualized_return": rankic * 3,
            "top_information_ratio": layered_ir,
            "top_annualized_excess_return": rankic * 2,
            "spread_annualized_return": rankic,
            "top_turnover": 0.5,
        },
        layer_returns=pd.DataFrame(),
        portfolio_curve=pd.DataFrame(),
        signal_stats={"output_rows": 100},
    )


def _portfolio(top_return: float, ir: float) -> FactorPortfolioBacktestResult:
    return FactorPortfolioBacktestResult(
        prediction_df=pd.DataFrame(),
        backtest_result=_BacktestResult(
            metrics={
                "top_annualized_return": top_return,
                "top_information_ratio": ir,
                "top_annualized_excess_return": top_return - 0.01,
                "top_max_drawdown": -0.05,
                "top_turnover": 0.4,
            },
            diagnostics={"top_annualized_cost_drag": 0.02, "top_fill_rate": 1.0},
        ),
        signal_stats={"output_rows": 100},
    )


def test_build_factor_performance_row_flattens_layered_portfolio_and_reference() -> None:
    record = build_factor_performance_row(
        _spec(1, rank_ic=0.1),
        window_name="source",
        factor_sign=1.0,
        layered_result=_layered(0.08, 0.5),
        portfolio_result=_portfolio(0.2, 0.7),
    )
    row = record.to_dict()

    assert row["factor_id"] == "factor_001"
    assert row["reference_rank_ic"] == pytest.approx(0.1)
    assert row["layered_rankic_mean"] == pytest.approx(0.08)
    assert row["layered_top_information_ratio"] == pytest.approx(0.5)
    assert row["portfolio_top_annualized_return"] == pytest.approx(0.2)
    assert row["portfolio_top_annualized_cost_drag"] == pytest.approx(0.02)
    assert row["signal_output_rows"] == 100


def test_build_factor_performance_frame_orders_identity_columns() -> None:
    frame = build_factor_performance_frame(
        [
            build_factor_performance_row(
                _spec(1, rank_ic=0.1),
                window_name="source",
                factor_sign=1.0,
            )
        ]
    )

    assert frame.columns.tolist()[:8] == [
        "factor_id",
        "factor_name",
        "window_name",
        "factor_sign",
        "support_status",
        "source_row",
        "source_file",
        "expression",
    ]


def test_compute_metric_correlation_summary_supports_system_and_reference_pairs() -> None:
    records = []
    for idx, value in enumerate([0.1, 0.2, 0.3], start=1):
        records.append(
            build_factor_performance_row(
                _spec(idx, rank_ic=value),
                window_name="source",
                factor_sign=1.0,
                layered_result=_layered(value, value * 2),
                portfolio_result=_portfolio(value * 3, value * 4),
            )
        )
    frame = build_factor_performance_frame(records)

    summary = compute_metric_correlation_summary(
        frame,
        metric_pairs=[
            ("layered_rankic_mean", "portfolio_top_annualized_return"),
            ("reference_rank_ic", "layered_rankic_mean"),
        ],
    )

    keyed = summary.set_index(["metric_x", "metric_y", "method"])
    assert keyed.loc[
        ("layered_rankic_mean", "portfolio_top_annualized_return", "pearson"),
        "correlation",
    ] == pytest.approx(1.0)
    assert keyed.loc[
        ("reference_rank_ic", "layered_rankic_mean", "spearman"),
        "correlation",
    ] == pytest.approx(1.0)
    assert keyed["n"].unique().tolist() == [3]
    assert keyed["sign_agreement_ratio"].unique().tolist() == [1.0]


def test_compute_metric_correlation_summary_can_group_by_window() -> None:
    records = [
        {
            "window_name": "a",
            "layered_rankic_mean": 1.0,
            "portfolio_top_annualized_return": 2.0,
        },
        {
            "window_name": "a",
            "layered_rankic_mean": 2.0,
            "portfolio_top_annualized_return": 4.0,
        },
        {
            "window_name": "b",
            "layered_rankic_mean": 1.0,
            "portfolio_top_annualized_return": -2.0,
        },
        {
            "window_name": "b",
            "layered_rankic_mean": 2.0,
            "portfolio_top_annualized_return": -4.0,
        },
    ]

    summary = compute_metric_correlation_summary(
        pd.DataFrame(records),
        metric_pairs=[("layered_rankic_mean", "portfolio_top_annualized_return")],
        group_cols=["window_name"],
        methods=("pearson",),
    )

    by_window = summary.set_index("window_name")
    assert by_window.loc["a", "correlation"] == pytest.approx(1.0)
    assert by_window.loc["b", "correlation"] == pytest.approx(-1.0)
