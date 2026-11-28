from __future__ import annotations

import pandas as pd
import pytest

import factor_kernel.factors.backtest.portfolio as portfolio_module
from factor_kernel.backtest_api import (
    DailyBacktestRequest,
    DailyBacktestResult,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
)
from factor_kernel.factors import (
    FACTOR_PORTFOLIO_API_VERSION,
    FactorPortfolioEvaluationSpec,
    build_score_frame_from_factor,
    evaluate_factor_portfolio_performance,
    summarize_factor_portfolio_performance,
)


def _request(
    *,
    backend: str = "qlib_daily_v1",
    signal_kind: str = "factor_value",
) -> DailyBacktestRequest:
    return DailyBacktestRequest(
        market_data=MarketDataSpec(
            provider_uri="/tmp/qlib",
            market="csi300",
            instruments=("SH600000", "SZ000001"),
        ),
        start_time="2024-01-02",
        end_time="2024-01-05",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=2, n_drop=1),
        execution=DailyExecutionSpec(
            deal_price="open",
            limit_threshold=0.095,
            buy_cost_rate=0.0005,
            sell_cost_rate=0.0015,
            min_cost=5.0,
            account=100_000_000.0,
            trade_unit=100.0,
            limit_trade_mode="all_trades",
        ),
        backend=backend,  # type: ignore[arg-type]
        signal_kind=signal_kind,  # type: ignore[arg-type]
        run_id="factor-api-test",
    )


def _factor_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "instrument": ["SH600000", "SZ000001", "SH600000", "SZ000001"],
            "factor_id": ["factor_001"] * 4,
            "factor_name": ["DemoFactor"] * 4,
            "factor_value": [0.9, 0.1, 0.2, 0.8],
        }
    )


def test_daily_backtest_request_round_trips_from_serialized_declaration() -> None:
    request = _request()

    restored = DailyBacktestRequest.from_dict(request.to_dict())

    assert restored == request
    assert restored.to_dict() == request.to_dict()


def test_daily_backtest_request_normalizes_json_instruments_to_tuple() -> None:
    request = _request()
    declaration = request.to_dict()
    declaration["market_data"]["instruments"] = list(request.market_data.instruments or ())

    restored = DailyBacktestRequest.from_dict(declaration)

    assert restored == request
    assert isinstance(restored.market_data.instruments, tuple)
    assert hash(restored.market_data) == hash(request.market_data)


def test_factor_portfolio_spec_is_serializable_and_fingerprint_stable() -> None:
    preprocess = {"method": "qlib_cs_rank", "options": {"fill": [0.0]}}
    spec = FactorPortfolioEvaluationSpec(
        backtest_request=_request(),
        factor_sign=-1.0,
        preprocess=preprocess,
    )
    declaration = spec.to_dict()

    preprocess["options"]["fill"][0] = 1.0
    restored = FactorPortfolioEvaluationSpec(**declaration)

    assert declaration["api_version"] == FACTOR_PORTFOLIO_API_VERSION
    assert declaration["preprocess"]["options"]["fill"] == [0.0]
    assert restored.backtest_request == spec.backtest_request
    assert isinstance(restored.backtest_request.market_data.instruments, tuple)
    assert restored.to_dict() == spec.to_dict()
    assert restored.fingerprint == spec.fingerprint
    assert hash(restored) == hash(spec)
    assert spec.horizon == "1d"
    assert spec.top_k == 2
    assert spec.trade_delay == 1
    with pytest.raises(TypeError):
        spec.preprocess["method"] = "identity"  # type: ignore[index]


def test_factor_portfolio_spec_rejects_non_qlib_backend() -> None:
    with pytest.raises(ValueError, match="qlib_daily_v1"):
        FactorPortfolioEvaluationSpec(
            backtest_request=_request(backend="portfolio_v1"),
        )


def test_factor_portfolio_spec_rejects_non_factor_signal_kind() -> None:
    with pytest.raises(ValueError, match="signal_kind='factor_value'"):
        FactorPortfolioEvaluationSpec(
            backtest_request=_request(signal_kind="model_prediction"),
        )


def test_build_score_frame_does_not_require_labels() -> None:
    scores, stats = build_score_frame_from_factor(
        _factor_frame(),
        factor_sign=-1.0,
        preprocess={"method": "identity"},
    )

    assert scores.columns.tolist() == [
        "datetime",
        "instrument",
        "score",
        "factor_id",
        "factor_name",
        "factor_value",
        "raw_factor_value",
    ]
    assert scores["score"].tolist() == pytest.approx([-0.9, -0.1, -0.2, -0.8])
    assert stats["output_rows"] == 4
    assert stats["factor_sign"] == -1.0


def test_evaluate_factor_portfolio_delegates_to_native_qlib_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: dict[str, object] = {}

    def _run(request: DailyBacktestRequest, signal: pd.DataFrame) -> DailyBacktestResult:
        received["request"] = request
        received["signal"] = signal.copy()
        return DailyBacktestResult(
            request=request,
            daily_report=pd.DataFrame(
                {
                    "datetime": pd.to_datetime(["2024-01-03"]),
                    "return": [0.01],
                    "bench": [0.002],
                    "cost": [0.001],
                    "excess_return": [0.007],
                    "cumulative_excess_return": [0.007],
                }
            ),
            positions=pd.DataFrame(
                {
                    "datetime": pd.to_datetime(["2024-01-03"]),
                    "instrument": ["SH600000"],
                    "amount": [100.0],
                }
            ),
            metrics={"annualized_return": 0.2, "information_ratio": 1.5},
            manifest={"backend": "qlib_daily_v1"},
        )

    monkeypatch.setattr(portfolio_module, "run_daily_backtest", _run)
    spec = FactorPortfolioEvaluationSpec(
        backtest_request=_request(),
        factor_sign=-1.0,
        preprocess={"method": "identity"},
    )

    result = evaluate_factor_portfolio_performance(_factor_frame(), spec)

    assert received["request"] is spec.backtest_request
    signal = received["signal"]
    assert isinstance(signal, pd.DataFrame)
    assert signal["score"].tolist() == pytest.approx([-0.9, -0.1, -0.2, -0.8])
    assert result.positions is not None
    assert result.manifest["factor_evaluation_spec"] == spec.to_dict()
    assert result.manifest["factor_evaluation_spec_fingerprint"] == spec.fingerprint
    assert result.manifest["factor_signal_stats"]["output_rows"] == 4


def test_summarize_factor_portfolio_performance_uses_portfolio_prefix() -> None:
    request = _request()
    result = DailyBacktestResult(
        request=request,
        daily_report=pd.DataFrame(),
        metrics={"annualized_return": 0.2, "information_ratio": 1.5},
        manifest={},
    )

    assert summarize_factor_portfolio_performance(result) == {
        "portfolio_annualized_return": 0.2,
        "portfolio_information_ratio": 1.5,
    }


def test_summarize_factor_portfolio_performance_ignores_nested_compatibility_metrics() -> None:
    result = DailyBacktestResult(
        request=_request(),
        daily_report=pd.DataFrame(),
        metrics={
            "annualized_return": 0.2,
            "qlib_compatible_metrics": {"metadata": {"mode": "sum"}},
        },
        manifest={},
    )

    assert summarize_factor_portfolio_performance(result) == {
        "portfolio_annualized_return": 0.2,
    }


def test_evaluate_factor_portfolio_requires_versioned_spec() -> None:
    with pytest.raises(TypeError, match="FactorPortfolioEvaluationSpec"):
        evaluate_factor_portfolio_performance(
            _factor_frame(),
            _request(),  # type: ignore[arg-type]
        )
