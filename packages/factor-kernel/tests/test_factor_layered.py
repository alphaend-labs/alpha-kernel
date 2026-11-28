from __future__ import annotations

import pandas as pd
import pytest

from factor_kernel.factors import run_factor_layered_backtest


def _factor_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dt in ["2024-01-01", "2024-01-02"]:
        for rank, instrument in enumerate(["AAA", "BBB", "CCC", "DDD"]):
            rows.append(
                {
                    "datetime": dt,
                    "instrument": instrument,
                    "factor_id": "factor_001",
                    "factor_name": "LayerDemo",
                    "factor_value": float(rank),
                }
            )
    return pd.DataFrame(rows)


def _execution_panel() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dt_idx, dt in enumerate(["2024-01-01", "2024-01-02"]):
        for rank, instrument in enumerate(["AAA", "BBB", "CCC", "DDD"]):
            rows.append(
                {
                    "datetime": dt,
                    "instrument": instrument,
                    "label_1d": float(rank + 1 + dt_idx) / 100.0,
                    "split": "test",
                }
            )
    return pd.DataFrame(rows)


def test_run_factor_layered_backtest_reports_rankic_and_layers() -> None:
    result = run_factor_layered_backtest(
        _factor_frame(),
        _execution_panel(),
        layers=4,
        top_k=1,
        preprocess={"standardize": True, "method": "cross_section_rank"},
    )

    assert result.signal_stats["output_rows"] == 8
    assert result.factor_metrics["rankic_mean"] == pytest.approx(1.0)
    assert result.factor_metrics["rankic_positive_ratio"] == pytest.approx(1.0)
    assert result.layered_metrics["spread_annualized_return"] > 0
    assert result.layer_returns["layer"].nunique() == 4
    assert result.portfolio_curve["spread_return"].tolist() == pytest.approx([0.03, 0.03])


def test_run_factor_layered_backtest_respects_factor_sign() -> None:
    result = run_factor_layered_backtest(
        _factor_frame(),
        _execution_panel(),
        factor_sign=-1.0,
        layers=4,
        top_k=1,
    )

    assert result.factor_metrics["rankic_mean"] == pytest.approx(-1.0)
    assert result.portfolio_curve["spread_return"].tolist() == pytest.approx([-0.03, -0.03])


def test_run_factor_layered_backtest_applies_execution_tradability_filter() -> None:
    factor = pd.DataFrame(
        {
            "datetime": ["2024-01-01"] * 4,
            "instrument": ["AAA", "BBB", "CCC", "DDD"],
            "factor_id": ["factor_001"] * 4,
            "factor_name": ["LayerDemo"] * 4,
            "factor_value": [0.0, 1.0, 2.0, 3.0],
        }
    )
    rows: list[dict[str, object]] = []
    for dt in ["2024-01-01", "2024-01-02"]:
        for instrument, target in zip(
            ["AAA", "BBB", "CCC", "DDD"],
            [0.01, 0.02, 0.30, 0.04],
            strict=True,
        ):
            rows.append(
                {
                    "datetime": dt,
                    "instrument": instrument,
                    "label_1d": target,
                    "split": "test",
                    "is_suspended_flag": dt == "2024-01-02" and instrument == "CCC",
                    "is_limit_up_down_flag": False,
                }
            )
    execution = pd.DataFrame(rows)

    result = run_factor_layered_backtest(
        factor,
        execution,
        layers=2,
        top_k=1,
        trade_delay=1,
        tradability_filter={"enabled": True, "drop_suspended": True},
    )

    assert result.portfolio_curve["top_return"].item() == pytest.approx(0.04)
    assert result.layer_returns["return"].tolist() == pytest.approx([0.015, 0.04])
