from __future__ import annotations

import pandas as pd
import pandas.testing as pdt
import pytest

from factor_kernel.backtest import SUPPORTED_BACKTEST_METRICS
from factor_kernel.factors import (
    DEFAULT_FACTOR_PERFORMANCE_METRIC_NAMES,
    DEFAULT_LAYERED_PERFORMANCE_METRIC_NAMES,
    FACTOR_PERFORMANCE_API_VERSION,
    FactorEvaluationSpec,
    evaluate_factor_performance,
    run_factor_layered_backtest,
    summarize_factor_performance,
)
from factor_kernel.metrics import SUPPORTED_FACTOR_METRICS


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


def test_factor_evaluation_spec_is_immutable_serializable_and_fingerprint_stable() -> None:
    preprocess = {
        "standardize": True,
        "method": "cross_section_rank",
        "options": {"bounds": [0.01, 0.99]},
    }
    spec = FactorEvaluationSpec(
        preprocess=preprocess,
        factor_metric_names=["rankic_mean"],
        layered_metric_names=["spread_annualized_return"],
    )
    equivalent = FactorEvaluationSpec(
        preprocess={
            "options": {"bounds": [0.01, 0.99]},
            "method": "cross_section_rank",
            "standardize": True,
        },
        factor_metric_names=("rankic_mean",),
        layered_metric_names=("spread_annualized_return",),
    )

    preprocess["options"]["bounds"][0] = 0.2
    declaration = spec.to_dict()

    assert declaration["api_version"] == FACTOR_PERFORMANCE_API_VERSION
    assert declaration["preprocess"]["options"]["bounds"] == [0.01, 0.99]
    assert declaration["factor_metric_names"] == ["rankic_mean"]
    assert declaration["layered_metric_names"] == ["spread_annualized_return"]
    restored = FactorEvaluationSpec(**declaration)
    declaration["preprocess"]["method"] = "identity"
    assert restored.to_dict() == spec.to_dict()
    assert restored.fingerprint == spec.fingerprint == equivalent.fingerprint
    assert hash(restored) == hash(spec) == hash(equivalent)
    assert spec.fingerprint.startswith("sha256:")
    with pytest.raises(TypeError):
        spec.preprocess["method"] = "identity"  # type: ignore[index]


def test_factor_evaluation_spec_derives_target_column_from_daily_horizon() -> None:
    spec = FactorEvaluationSpec(horizon="5D")

    assert spec.horizon == "5d"
    assert spec.target_col == "label_5d"
    assert spec.to_dict()["target_col"] == "label_5d"
    assert (
        FactorEvaluationSpec(horizon="5d", target_col="custom_target").target_col == "custom_target"
    )


def test_factor_evaluation_spec_freezes_v1_default_metric_names() -> None:
    declaration = FactorEvaluationSpec().to_dict()

    assert declaration["factor_metric_names"] == list(DEFAULT_FACTOR_PERFORMANCE_METRIC_NAMES)
    assert declaration["layered_metric_names"] == list(DEFAULT_LAYERED_PERFORMANCE_METRIC_NAMES)
    assert set(DEFAULT_FACTOR_PERFORMANCE_METRIC_NAMES) <= SUPPORTED_FACTOR_METRICS
    assert set(DEFAULT_LAYERED_PERFORMANCE_METRIC_NAMES) <= SUPPORTED_BACKTEST_METRICS
    assert FactorEvaluationSpec(factor_metric_names=("icir",)).to_dict()["factor_metric_names"] == [
        "rankic_ir"
    ]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"api_version": "factor_performance/v2"}, "api_version"),
        ({"horizon": "weekly"}, "horizon"),
        ({"horizon": "0d"}, "horizon"),
        ({"target_col": ""}, "target_col"),
        ({"factor_sign": 0.0}, "factor_sign"),
        ({"layers": 1}, "layers"),
        ({"top_k": 0}, "top_k"),
        ({"layers": 2, "top_k": 3}, "top_k"),
        ({"trade_delay": -1}, "trade_delay"),
        ({"preprocess": []}, "preprocess"),
        ({"factor_metric_names": ("rankic_mean", "rankic_mean")}, "duplicate"),
        ({"factor_metric_names": ("unknown",)}, "Unsupported"),
        ({"layered_metric_names": ("unknown",)}, "Unsupported"),
    ],
)
def test_factor_evaluation_spec_rejects_invalid_contract_values(
    kwargs: dict[str, object],
    error: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=error):
        FactorEvaluationSpec(**kwargs)


def test_evaluate_factor_performance_matches_low_level_layered_backtest() -> None:
    spec = FactorEvaluationSpec(
        layers=4,
        top_k=1,
        preprocess={"standardize": True, "method": "cross_section_rank"},
        factor_metric_names=("rankic_mean", "rankic_positive_ratio"),
        layered_metric_names=("spread_annualized_return", "spread_max_drawdown"),
        run_id="public-api-test",
    )

    actual = evaluate_factor_performance(_factor_frame(), _execution_panel(), spec)
    expected = run_factor_layered_backtest(
        _factor_frame(),
        _execution_panel(),
        layers=4,
        top_k=1,
        preprocess={"standardize": True, "method": "cross_section_rank"},
        factor_metric_names=["rankic_mean", "rankic_positive_ratio"],
        layered_metric_names=["spread_annualized_return", "spread_max_drawdown"],
        run_id="public-api-test",
    )

    assert actual.factor_metrics == expected.factor_metrics
    assert actual.layered_metrics == expected.layered_metrics
    assert actual.signal_stats == expected.signal_stats
    pdt.assert_frame_equal(actual.prediction_df, expected.prediction_df)
    pdt.assert_frame_equal(actual.rankic_df, expected.rankic_df)
    pdt.assert_frame_equal(actual.layer_returns, expected.layer_returns)
    pdt.assert_frame_equal(actual.portfolio_curve, expected.portfolio_curve)
    assert actual.evaluation_spec == spec.to_dict()
    assert actual.evaluation_spec_fingerprint == spec.fingerprint
    assert actual.to_dict()["evaluation_spec_fingerprint"] == spec.fingerprint


def test_summarize_factor_performance_promotes_existing_flat_metric_names() -> None:
    result = evaluate_factor_performance(
        _factor_frame(),
        _execution_panel(),
        FactorEvaluationSpec(
            layers=4,
            factor_metric_names=("rankic_mean",),
            layered_metric_names=("spread_annualized_return",),
        ),
    )

    summary = summarize_factor_performance(result)

    assert set(summary) == {
        "layered_rankic_mean",
        "layered_rankic_mean_1d",
        "layered_spread_annualized_return",
    }
    assert summary["layered_rankic_mean"] == pytest.approx(1.0)
    assert all(isinstance(value, float) for value in summary.values())
    assert "signal_output_rows" not in summary


def test_evaluate_factor_performance_requires_versioned_spec() -> None:
    with pytest.raises(TypeError, match="FactorEvaluationSpec"):
        evaluate_factor_performance(
            _factor_frame(),
            _execution_panel(),
            {"layers": 4},  # type: ignore[arg-type]
        )
