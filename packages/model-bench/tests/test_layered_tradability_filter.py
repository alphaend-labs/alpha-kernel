from __future__ import annotations

import pandas as pd
import pytest

from factor_kernel.backtest import run_layered_backtest
from model_bench.evaluation.config import resolve_eval_defaults, validate_eval_config
from model_bench.evaluation.evaluator import evaluate_split


def _prediction_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": ["2024-01-01"] * 4,
            "instrument": ["AAA", "BBB", "CCC", "DDD"],
            "split": ["test"] * 4,
            "horizon": ["1d"] * 4,
            "pred": [0.0, 1.0, 2.0, 3.0],
            "target": [0.01, 0.02, 0.30, 0.04],
            "model_name": ["unit"] * 4,
            "run_id": ["run"] * 4,
        }
    )


def _execution_panel() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dt in ["2024-01-01", "2024-01-02"]:
        for instrument in ["AAA", "BBB", "CCC", "DDD"]:
            rows.append(
                {
                    "datetime": dt,
                    "instrument": instrument,
                    "is_suspended_flag": False,
                    "is_limit_up_down_flag": False,
                }
            )
    execution = pd.DataFrame(rows)
    # Signal-day blockage should not affect a trade_delay=1 layered backtest.
    execution.loc[
        (execution["datetime"] == "2024-01-01") & (execution["instrument"] == "DDD"),
        "is_suspended_flag",
    ] = True
    # Execution-day blockage should remove CCC before layer assignment.
    execution.loc[
        (execution["datetime"] == "2024-01-02") & (execution["instrument"] == "CCC"),
        "is_suspended_flag",
    ] = True
    return execution


def test_layered_backtest_filters_tradability_on_execution_date() -> None:
    _, _, unfiltered_curve = run_layered_backtest(
        _prediction_frame(),
        layers=2,
        top_k=1,
    )
    _, layer_returns, filtered_curve = run_layered_backtest(
        _prediction_frame(),
        layers=2,
        top_k=1,
        execution_panel_df=_execution_panel(),
        trade_delay=1,
        tradability_filter={"enabled": True, "drop_suspended": True},
    )

    assert unfiltered_curve["top_return"].item() == pytest.approx((0.30 + 0.04) / 2)
    assert filtered_curve["top_return"].item() == pytest.approx(0.04)
    assert filtered_curve["bottom_return"].item() == pytest.approx((0.01 + 0.02) / 2)
    assert layer_returns["return"].tolist() == pytest.approx([0.015, 0.04])


def test_layered_tradability_filter_requires_execution_panel() -> None:
    with pytest.raises(ValueError, match="requires execution_panel_df"):
        run_layered_backtest(
            _prediction_frame(),
            layers=2,
            top_k=1,
            tradability_filter={"enabled": True},
        )


def test_eval_config_requires_feature_panel_for_layered_tradability_filter() -> None:
    resolved = resolve_eval_defaults(
        {
            "eval": {
                "enabled": True,
                "prediction_splits": ["test"],
                "prediction_paths": {"test": "/tmp/test_predictions.parquet"},
                "load_feature_panel": False,
                "backtest": {
                    "enabled": True,
                    "engine": "layered",
                    "layers": 2,
                    "layered_top_k": 1,
                    "tradability_filter": {"enabled": True},
                },
            }
        }
    )

    with pytest.raises(ValueError, match="requires eval.load_feature_panel=true"):
        validate_eval_config(resolved)


def test_evaluate_split_wires_layered_tradability_filter() -> None:
    result = evaluate_split(
        prediction_df=_prediction_frame(),
        split_name="test",
        eval_config={
            "horizons": ["1d"],
            "metrics": {"error": [], "factor": [], "backtest": ["top_annualized_return"]},
            "backtest": {
                "enabled": True,
                "engine": "layered",
                "horizon": "1d",
                "layers": 2,
                "layered_top_k": 1,
                "execution": {"trade_delay": 1},
                "tradability_filter": {"enabled": True, "drop_suspended": True},
            },
        },
        feature_panel_df=_execution_panel(),
    )

    portfolio = result["portfolio_frame"]
    layer_returns = result["layer_returns_frame"]
    assert result["error_metrics"] == {}
    assert portfolio["top_return"].item() == pytest.approx(0.04)
    assert layer_returns["return"].tolist() == pytest.approx([0.015, 0.04])
