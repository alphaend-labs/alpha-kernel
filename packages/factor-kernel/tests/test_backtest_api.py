from __future__ import annotations

from dataclasses import replace
from os.path import expanduser

import pandas as pd
import pytest

import factor_kernel.backtest_api.runner as backtest_runner
from factor_kernel.backtest_api import (
    DailyBacktestRequest,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
    normalize_score_artifact,
    run_backend_comparison,
    run_daily_backtest,
)
from factor_kernel.backtest_api.runner import (
    _add_qlib_limit_flags,
    _compute_metrics,
    _normalize_qlib_positions,
    _prepend_idle_request_dates,
)
from factor_kernel.semantics import CANONICAL_DAILY_V1, FactorEvaluationPolicy


@pytest.fixture
def stub_qlib_prices(monkeypatch):
    monkeypatch.setattr(backtest_runner, "_validate_qlib_deal_prices", lambda *_: None)


def _request() -> DailyBacktestRequest:
    return DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300"),
        start_time="2024-01-02",
        end_time="2024-01-05",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=2, n_drop=1),
        execution=DailyExecutionSpec(),
        run_id="unit-test",
    )


def _signal() -> pd.Series:
    index = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2024-01-02"), "SH600000"),
            (pd.Timestamp("2024-01-02"), "SZ000001"),
            (pd.Timestamp("2024-01-03"), "SH600000"),
            (pd.Timestamp("2024-01-03"), "SZ000001"),
        ],
        names=["datetime", "instrument"],
    )
    return pd.Series([0.2, 0.1, 0.4, 0.3], index=index, name="prediction")


def test_normalize_score_artifact_reorders_and_validates_columns() -> None:
    frame = pd.DataFrame(
        {
            "datetime": ["2024-01-03", "2024-01-02"],
            "instrument": ["SZ000001", "SH600000"],
            "prediction": [0.3, 0.2],
        }
    )

    out = normalize_score_artifact(frame, score_column="prediction")

    assert out.columns.tolist() == ["datetime", "instrument", "score"]
    assert out["datetime"].tolist() == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]


def test_normalize_score_artifact_rejects_duplicate_keys() -> None:
    frame = pd.DataFrame(
        {
            "datetime": ["2024-01-02", "2024-01-02"],
            "instrument": ["SH600000", "SH600000"],
            "score": [0.2, 0.1],
        }
    )

    with pytest.raises(ValueError, match="duplicate"):
        normalize_score_artifact(frame)


def test_topk_spec_uses_qlib_compatible_default_risk_degree() -> None:
    assert TopkDropoutStrategySpec(topk=2, n_drop=1).risk_degree == pytest.approx(0.95)


def test_backtest_request_carries_one_factor_evaluation_policy_into_manifest() -> None:
    policy = FactorEvaluationPolicy(
        policy_id="reconciliation_profile_v1",
        panel_alignment="inner_intersection",
    )
    request = DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300"),
        start_time="2024-01-02",
        end_time="2024-01-05",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=2, n_drop=1),
        execution=DailyExecutionSpec(),
        factor_evaluation_policy=policy,
    )

    assert _request().factor_evaluation_policy is CANONICAL_DAILY_V1
    assert request.to_dict()["factor_evaluation_policy"] == policy.to_dict()


def test_market_data_spec_expands_home_provider_path() -> None:
    spec = MarketDataSpec(provider_uri="~/qlib-data", market="csi300")

    assert spec.provider_uri == expanduser("~/qlib-data")


def test_market_data_spec_treats_empty_instruments_as_dynamic_market() -> None:
    spec = MarketDataSpec(provider_uri="/tmp/qlib", market="csi300", instruments=())

    assert spec.instruments is None
    with pytest.raises(ValueError, match="requires market or explicit instruments"):
        MarketDataSpec(provider_uri="/tmp/qlib", market="", instruments=())


@pytest.mark.usefixtures("stub_qlib_prices")
def test_run_daily_backtest_builds_qlib_request_and_normalizes_report() -> None:
    received: dict[str, object] = {}

    def _initializer(provider_uri: str, region: str) -> None:
        received["init"] = (provider_uri, region)

    def _runner(**kwargs):
        received["kwargs"] = kwargs
        report = pd.DataFrame(
            {
                "return": [0.01, -0.02],
                "bench": [0.005, -0.01],
                "cost": [0.001, 0.002],
            },
            index=pd.to_datetime(["2024-01-03", "2024-01-04"]),
        )
        report.index.name = "datetime"
        return {"1day": (report, pd.DataFrame({"position": [1]}))}, {"indicator": "raw"}

    result = run_daily_backtest(
        _request(),
        _signal(),
        qlib_backtest=_runner,
        instrument_resolver=lambda _: ["SH600000", "SZ000001"],
        qlib_initializer=_initializer,
    )

    kwargs = received["kwargs"]
    assert received["init"] == ("/tmp/qlib", "cn")
    assert kwargs["strategy"]["kwargs"]["topk"] == 2
    assert kwargs["strategy"]["kwargs"]["risk_degree"] == pytest.approx(0.95)
    assert kwargs["strategy"]["kwargs"]["forbid_all_trade_at_limit"] is True
    assert kwargs["strategy"]["kwargs"]["signal"].index.names == ["datetime", "instrument"]
    assert kwargs["exchange_kwargs"]["deal_price"] == "open"
    assert kwargs["exchange_kwargs"]["trade_unit"] == pytest.approx(100.0)
    assert result.daily_report["excess_return"].tolist() == [0.004, -0.012]
    assert result.daily_report["cumulative_excess_return"].iloc[-1] == pytest.approx(-0.008048)
    assert result.manifest["resolved_instrument_count"] == 2
    assert result.manifest["signal_hash"].startswith("sha256:")
    assert result.manifest["qlib_reconcilable"] is True
    assert result.manifest["rebalance_anchor_date"] is None
    assert result.manifest["selection_ties"] is None
    assert result.metrics["qlib_compatible_metrics"]["metadata"]["annualization_factor"] == 238.0
    assert result.metrics["qlib_compatible_metrics"]["excess_return_with_cost"][
        "mean"
    ] == pytest.approx((-0.008) / 2)


def test_request_rejects_double_signal_delay() -> None:
    with pytest.raises(ValueError, match="signal_lag_sessions=1"):
        DailyBacktestRequest(
            market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300"),
            start_time="2024-01-02",
            end_time="2024-01-05",
            benchmark="SH000300",
            strategy=TopkDropoutStrategySpec(topk=2, n_drop=1),
            execution=DailyExecutionSpec(),
            signal_lag_sessions=0,
        )


def _execution_panel() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for datetime, prices in [
        ("2024-01-02", {"SH600000": 10.0, "SZ000001": 20.0}),
        ("2024-01-03", {"SH600000": 10.5, "SZ000001": 19.0}),
    ]:
        for instrument, price in prices.items():
            rows.append(
                {
                    "datetime": datetime,
                    "instrument": instrument,
                    "open": price,
                    "close": price,
                    "volume": 1_000.0,
                    "amount": price * 1_000.0,
                    "trade_factor": 1.0,
                }
            )
    return pd.DataFrame(rows)


def _benchmark_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": ["2024-01-02", "2024-01-03"],
            "instrument": ["SH000300", "SH000300"],
            "open": [4_000.0, 4_000.0],
            "close": [4_000.0, 4_040.0],
        }
    )


def test_portfolio_report_prepends_qlib_compatible_idle_start_date() -> None:
    report = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-03"]),
            "return": [0.01],
            "bench": [0.02],
            "cost": [0.001],
            "excess_return": [-0.011],
            "cumulative_excess_return": [-0.011],
        }
    )
    benchmark = pd.DataFrame(
        {
            "datetime": ["2023-12-29", "2024-01-02", "2024-01-03"],
            "instrument": ["SH000300"] * 3,
            "open": [100.0, 99.0, 101.0],
            "close": [100.0, 99.0, 101.0],
        }
    )

    out = _prepend_idle_request_dates(report, request=_request(), benchmark_panel=benchmark)

    assert out["datetime"].tolist() == [
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-03"),
    ]
    assert out["return"].tolist() == pytest.approx([0.0, 0.01])
    assert out["cost"].tolist() == pytest.approx([0.0, 0.001])
    assert out["bench"].tolist() == pytest.approx([-0.01, 0.02])


def test_portfolio_v1_uses_the_same_signal_contract() -> None:
    request = DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300"),
        start_time="2024-01-02",
        end_time="2024-01-03",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=1, n_drop=1),
        execution=DailyExecutionSpec(account=1_000.0, buy_cost_rate=0.0, sell_cost_rate=0.0),
        backend="portfolio_v1",
    )

    result = run_daily_backtest(
        request,
        _signal(),
        execution_panel=_execution_panel(),
        benchmark_panel=_benchmark_panel(),
    )

    assert result.daily_report["datetime"].tolist() == [pd.Timestamp("2024-01-03")]
    assert result.daily_report["return"].tolist() == [pytest.approx(0.0)]
    assert result.manifest["execution_panel_source"] == "provided"


def test_portfolio_v1_rounds_buy_notional_to_qlib_trade_unit() -> None:
    request = DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300"),
        start_time="2024-01-02",
        end_time="2024-01-03",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=1, n_drop=1, risk_degree=1.0),
        execution=DailyExecutionSpec(
            account=10_000.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            min_cost=0.0,
            trade_unit=100.0,
        ),
        backend="portfolio_v1",
    )

    result = run_daily_backtest(
        request,
        _signal(),
        execution_panel=_execution_panel(),
        benchmark_panel=_benchmark_panel(),
    )

    fills = result.raw_indicator.fills
    buy = fills.loc[fills["side"] == "buy"].iloc[0]
    assert buy["fill_amount"] == pytest.approx(900.0)
    assert buy["fill_notional"] == pytest.approx(9_450.0)
    assert buy["trade_factor"] == pytest.approx(1.0)
    assert buy["trade_unit"] == pytest.approx(100.0)


def test_portfolio_v1_sells_at_execution_price_before_next_buy() -> None:
    signal = pd.Series(
        [1.0, 0.0, 0.0, 1.0],
        index=pd.MultiIndex.from_tuples(
            [
                (pd.Timestamp("2024-01-02"), "AAA"),
                (pd.Timestamp("2024-01-02"), "BBB"),
                (pd.Timestamp("2024-01-03"), "AAA"),
                (pd.Timestamp("2024-01-03"), "BBB"),
            ],
            names=["datetime", "instrument"],
        ),
        name="score",
    )
    execution_panel = pd.DataFrame(
        [
            {
                "datetime": date,
                "instrument": instrument,
                "open": open_,
                "close": close,
                "volume": 1_000.0,
                "amount": 10_000.0,
                "trade_factor": 1.0,
            }
            for date, prices in [
                ("2024-01-02", {"AAA": (10.0, 10.0), "BBB": (10.0, 10.0)}),
                ("2024-01-03", {"AAA": (10.0, 10.0), "BBB": (10.0, 10.0)}),
                ("2024-01-04", {"AAA": (20.0, 20.0), "BBB": (10.0, 10.0)}),
            ]
            for instrument, (open_, close) in prices.items()
        ]
    )
    benchmark_panel = pd.DataFrame(
        {
            "datetime": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "instrument": ["SH000300"] * 3,
            "open": [4_000.0] * 3,
            "close": [4_000.0] * 3,
        }
    )
    request = DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300"),
        start_time="2024-01-02",
        end_time="2024-01-04",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=1, n_drop=1, risk_degree=1.0),
        execution=DailyExecutionSpec(
            account=10_000.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            min_cost=0.0,
            trade_unit=100.0,
        ),
        backend="portfolio_v1",
    )

    result = run_daily_backtest(
        request,
        signal,
        execution_panel=execution_panel,
        benchmark_panel=benchmark_panel,
    )

    second_rebalance = result.raw_indicator.fills.loc[
        lambda frame: frame["execution_date"].eq(pd.Timestamp("2024-01-04"))
    ].set_index("instrument")
    assert second_rebalance.at["AAA", "fill_notional"] == pytest.approx(-20_000.0)
    assert second_rebalance.at["BBB", "fill_notional"] == pytest.approx(20_000.0)


@pytest.mark.usefixtures("stub_qlib_prices")
def test_run_backend_comparison_aligns_qlib_and_portfolio_reports() -> None:
    def _runner(**_):
        report = pd.DataFrame(
            {"return": [0.0], "bench": [0.01], "cost": [0.0]},
            index=pd.to_datetime(["2024-01-03"]),
        )
        report.index.name = "datetime"
        return {"1day": (report, None)}, None

    qlib_result, portfolio_result, comparison = run_backend_comparison(
        _request(),
        _signal(),
        qlib_backtest=_runner,
        instrument_resolver=lambda _: ["SH600000", "SZ000001"],
        qlib_initializer=lambda *_: None,
        execution_panel=_execution_panel(),
        benchmark_panel=_benchmark_panel(),
    )

    assert qlib_result.request.backend == "qlib_daily_v1"
    assert portfolio_result.request.backend == "portfolio_v1"
    assert comparison["return_difference"].tolist() == [pytest.approx(0.0)]


@pytest.mark.usefixtures("stub_qlib_prices")
def test_run_daily_backtest_accepts_prior_session_signal() -> None:
    signal = _signal().loc[
        [
            (pd.Timestamp("2024-01-02"), "SH600000"),
            (pd.Timestamp("2024-01-02"), "SZ000001"),
        ]
    ]

    result = run_daily_backtest(
        _request(),
        signal,
        qlib_backtest=lambda **_: ({"1day": (pd.DataFrame(), None)}, {}),
        instrument_resolver=lambda _: ["SH600000"],
        qlib_initializer=lambda *_: None,
    )

    assert result.manifest["signal_rows"] == 2


@pytest.mark.spec("SPEC-0009")
@pytest.mark.usefixtures("stub_qlib_prices")
def test_run_daily_backtest_scopes_full_artifact_to_request_window() -> None:
    signal = pd.DataFrame(
        {
            "datetime": [
                "2023-12-28",
                "2023-12-29",
                "2024-01-02",
                "2024-01-03",
                "2024-01-08",
            ],
            "instrument": ["AAA"] * 5,
            "score": [0.0, 1.0, 2.0, 3.0, 4.0],
        }
    )
    received: dict[str, pd.Series] = {}

    def _runner(**kwargs):
        received["signal"] = kwargs["strategy"]["kwargs"]["signal"]
        return {"1day": (pd.DataFrame(), None)}, None

    result = run_daily_backtest(
        _request(),
        signal,
        qlib_backtest=_runner,
        instrument_resolver=lambda _: ["AAA"],
        qlib_initializer=lambda *_: None,
    )

    assert result.manifest["signal_rows"] == 2
    assert received["signal"].index.get_level_values("datetime").unique().tolist() == [
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-03"),
    ]


def test_metrics_handles_non_positive_excess_wealth_without_complex_result() -> None:
    report = pd.DataFrame(
        {
            "return": [-1.0],
            "bench": [0.0],
            "cost": [0.0],
            "excess_return": [-1.0],
        }
    )

    metrics = _compute_metrics(report)

    assert metrics["annualized_return"] == -1.0
    assert metrics["annualized_excess_return"] == -1.0


def test_metrics_uses_zero_risk_ratios_for_a_single_observation() -> None:
    report = pd.DataFrame(
        {
            "return": [0.01],
            "bench": [0.0],
            "cost": [0.0],
            "excess_return": [0.01],
        }
    )

    metrics = _compute_metrics(report)

    assert metrics["sharpe"] == 0.0
    assert metrics["information_ratio"] == 0.0


def test_normalize_qlib_position_snapshots_to_holdings_table() -> None:
    snapshots = {
        pd.Timestamp("2024-01-02"): {
            "cash": 100.0,
            "now_account_value": 100.0,
            "SH600000": {"amount": 10.0, "price": 2.0, "weight": 0.2, "count_day": 1},
        }
    }

    positions = _normalize_qlib_positions(snapshots)

    assert positions is not None
    assert positions.to_dict("records") == [
        {
            "datetime": pd.Timestamp("2024-01-02"),
            "instrument": "SH600000",
            "amount": 10.0,
            "price": 2.0,
            "weight": 0.2,
            "count_day": 1,
        }
    ]


def test_qlib_change_field_maps_to_all_trade_limit_flags() -> None:
    panel = pd.DataFrame(
        {
            "instrument": ["UP", "DOWN", "NORMAL", "MISSING"],
            "$change": [0.1, -0.095, 0.0949, float("nan")],
        }
    )

    out = _add_qlib_limit_flags(panel, limit_threshold=0.095)

    assert out["is_limit_up_flag"].tolist() == [True, False, False, False]
    assert out["is_limit_down_flag"].tolist() == [False, True, False, False]


def test_request_rejects_non_boolean_signal_diagnostics_flag() -> None:
    with pytest.raises(TypeError, match="signal_diagnostics_enabled must be a bool"):
        replace(_request(), signal_diagnostics_enabled=1)  # type: ignore[arg-type]


def test_request_restores_legacy_declaration_without_signal_diagnostics_flag() -> None:
    declaration = _request().to_dict()
    del declaration["signal_diagnostics_enabled"]

    restored = DailyBacktestRequest.from_dict(declaration)

    assert restored.signal_diagnostics_enabled is False


@pytest.mark.parametrize("enabled", [False, True])
def test_portfolio_v1_forwards_signal_diagnostics_flag(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
) -> None:
    received: dict[str, object] = {}
    original_runner = backtest_runner.run_portfolio_backtest

    def _capturing_runner(*args, **kwargs):
        received["signal_diagnostics_enabled"] = kwargs["signal_diagnostics_enabled"]
        return original_runner(*args, **kwargs)

    monkeypatch.setattr(backtest_runner, "run_portfolio_backtest", _capturing_runner)
    request = replace(
        _request(),
        backend="portfolio_v1",
        end_time="2024-01-03",
        signal_diagnostics_enabled=enabled,
    )

    result = run_daily_backtest(
        request,
        _signal(),
        execution_panel=_execution_panel(),
        benchmark_panel=_benchmark_panel(),
    )

    assert received["signal_diagnostics_enabled"] is enabled
    assert result.manifest["resolved_request"]["signal_diagnostics_enabled"] is enabled


def test_daily_backtest_request_qlib_backend_rejects_active_impact_model() -> None:
    """DailyBacktestRequest immediately rejects active impact_model for qlib_daily_v1."""
    with pytest.raises(ValueError, match="does not support impact_model='sqrt'"):
        replace(
            _request(),
            backend="qlib_daily_v1",
            execution=replace(DailyExecutionSpec(), impact_model="sqrt", impact_coefficient=0.1),
        )


def test_run_daily_backtest_qlib_backend_runner_rejects_active_impact_model() -> None:
    """_run_qlib_daily defense-in-depth rejects active impact_model if bypassed."""
    req = _request()
    # Bypass frozen dataclass to simulate runner-level defense-in-depth
    object.__setattr__(req.execution, "impact_model", "sqrt")
    try:
        with pytest.raises(ValueError, match="does not support impact_model='sqrt'"):
            run_daily_backtest(
                req,
                _signal(),
                qlib_backtest=lambda **_: ({}, {}),
                instrument_resolver=lambda _: ["SH600000"],
                qlib_initializer=lambda *_: None,
            )
    finally:
        object.__setattr__(req.execution, "impact_model", "disabled")


@pytest.mark.parametrize("model,expected_offset", [("disabled", 1), ("sqrt", 3)])
def test_qlib_panel_loader_fetches_adv_warmup(monkeypatch, model, expected_offset) -> None:
    from types import SimpleNamespace

    import qlib.data

    from factor_kernel.backtest_api.runner import _load_qlib_execution_panels

    calendar = pd.bdate_range("2023-12-20", "2024-01-02")
    req = replace(
        _request(),
        backend="portfolio_v1",
        execution=replace(DailyExecutionSpec(), impact_model=model, adv_window=3),
    )
    starts = []

    def features(codes, fields, **kwargs):
        starts.append(kwargs["start_time"])
        idx = pd.MultiIndex.from_product([codes, calendar], names=["instrument", "datetime"])
        return pd.DataFrame(1.0, index=idx, columns=fields)

    monkeypatch.setattr(
        qlib.data,
        "D",
        SimpleNamespace(calendar=lambda *args, **kwargs: calendar, features=features),
    )
    monkeypatch.setattr(
        "factor_kernel.backtest_api.runner._resolve_qlib_instruments", lambda _: ["AAA"]
    )
    _load_qlib_execution_panels(req, pd.DataFrame())
    prior = calendar[calendar < pd.Timestamp(req.start_time)]
    assert starts == [prior[-expected_offset].strftime("%Y-%m-%d")] * 2


def test_portfolio_v1_runner_adv_warmup_and_manifest_diagnostics() -> None:
    # 1. Disabled impact -> manifest contains no_adv_diagnostics with zeros
    req_disabled = replace(
        _request(),
        backend="portfolio_v1",
        end_time="2024-01-03",
    )
    res_disabled = run_daily_backtest(
        req_disabled,
        _signal(),
        execution_panel=_execution_panel(),
        benchmark_panel=_benchmark_panel(),
    )
    assert "no_adv_diagnostics" in res_disabled.manifest
    assert res_disabled.manifest["no_adv_diagnostics"]["blocked_order_count"] == 0

    # 2. Enabled impact with insufficient warmup -> raises ValueError from validate_portfolio_v1_adv_warmup
    req_impact = replace(
        _request(),
        backend="portfolio_v1",
        end_time="2024-01-03",
        execution=replace(DailyExecutionSpec(), impact_model="sqrt", adv_window=20),
    )
    with pytest.raises(ValueError, match="ADV warmup validation failed"):
        run_daily_backtest(
            req_impact,
            _signal(),
            execution_panel=_execution_panel(),
            benchmark_panel=_benchmark_panel(),
        )


def test_topk_spec_defaults_to_daily_rebalance_and_restores_legacy_declaration() -> None:
    assert TopkDropoutStrategySpec(topk=2, n_drop=1).rebalance_every_n_days == 1

    declaration = _request().to_dict()
    assert declaration["strategy"]["rebalance_every_n_days"] == 1
    del declaration["strategy"]["rebalance_every_n_days"]

    restored = DailyBacktestRequest.from_dict(declaration)

    assert restored.strategy.rebalance_every_n_days == 1
    assert restored == _request()


@pytest.mark.parametrize("value", [0, -5])
def test_topk_spec_rejects_non_positive_rebalance_period(value: int) -> None:
    with pytest.raises(ValueError, match="rebalance_every_n_days must be at least 1"):
        TopkDropoutStrategySpec(topk=2, n_drop=1, rebalance_every_n_days=value)


@pytest.mark.parametrize("value", [True, 5.0, "5"])
def test_topk_spec_rejects_non_integer_rebalance_period(value: object) -> None:
    with pytest.raises(TypeError, match="rebalance_every_n_days must be an int"):
        TopkDropoutStrategySpec(topk=2, n_drop=1, rebalance_every_n_days=value)  # type: ignore[arg-type]


@pytest.mark.spec("SPEC-0009")
def test_daily_backtest_request_qlib_backend_rejects_periodic_rebalance() -> None:
    with pytest.raises(ValueError, match="does not support strategy.rebalance_every_n_days=5"):
        replace(
            _request(),
            backend="qlib_daily_v1",
            strategy=TopkDropoutStrategySpec(topk=2, n_drop=1, rebalance_every_n_days=5),
        )


def test_run_daily_backtest_qlib_backend_runner_rejects_periodic_rebalance() -> None:
    """_run_qlib_daily defense-in-depth rejects a periodic rebalance if the contract is bypassed."""
    req = _request()
    object.__setattr__(req.strategy, "rebalance_every_n_days", 5)
    try:
        with pytest.raises(ValueError, match="does not support strategy.rebalance_every_n_days=5"):
            run_daily_backtest(
                req,
                _signal(),
                qlib_backtest=lambda **_: ({}, {}),
                instrument_resolver=lambda _: ["SH600000"],
                qlib_initializer=lambda *_: None,
            )
    finally:
        object.__setattr__(req.strategy, "rebalance_every_n_days", 1)


@pytest.mark.spec("SPEC-0009")
@pytest.mark.parametrize(
    "period,impact_model,expected",
    [(1, "disabled", True), (5, "disabled", False), (1, "sqrt", False), (5, "sqrt", False)],
)
def test_qlib_reconcilable_is_derived_from_every_qlib_fail_closed_condition(
    period: int, impact_model: str, expected: bool
) -> None:
    request = replace(
        _request(),
        backend="portfolio_v1",
        strategy=TopkDropoutStrategySpec(topk=2, n_drop=1, rebalance_every_n_days=period),
        execution=replace(DailyExecutionSpec(), impact_model=impact_model, adv_window=20),
    )
    assert request.qlib_reconcilable is expected
    # The flag answers exactly one question: would the same declaration run on qlib_daily_v1?
    if expected:
        replace(request, backend="qlib_daily_v1")
    else:
        with pytest.raises(ValueError, match="does not support"):
            replace(request, backend="qlib_daily_v1")


@pytest.mark.spec("SPEC-0009")
@pytest.mark.parametrize("period", [1, 2])
def test_portfolio_v1_forwards_rebalance_period_and_skips_off_cycle_sessions(
    monkeypatch: pytest.MonkeyPatch,
    period: int,
) -> None:
    received: dict[str, object] = {}
    original_runner = backtest_runner.run_portfolio_backtest

    def _capturing_runner(*args, **kwargs):
        received["rebalance_every_n_days"] = kwargs["rebalance_every_n_days"]
        return original_runner(*args, **kwargs)

    monkeypatch.setattr(backtest_runner, "run_portfolio_backtest", _capturing_runner)
    signal = pd.Series(
        [1.0, 0.0, 0.0, 1.0],
        index=pd.MultiIndex.from_tuples(
            [
                (pd.Timestamp("2024-01-02"), "AAA"),
                (pd.Timestamp("2024-01-02"), "BBB"),
                (pd.Timestamp("2024-01-03"), "AAA"),
                (pd.Timestamp("2024-01-03"), "BBB"),
            ],
            names=["datetime", "instrument"],
        ),
        name="score",
    )
    execution_panel = pd.DataFrame(
        [
            {
                "datetime": date,
                "instrument": instrument,
                "open": price,
                "close": price,
                "volume": 1_000.0,
                "amount": 10_000.0,
                "trade_factor": 1.0,
            }
            # The off-cycle session re-prices the book so mark-to-market is observable.
            for date, price in (("2024-01-02", 10.0), ("2024-01-03", 10.0), ("2024-01-04", 11.0))
            for instrument in ("AAA", "BBB")
        ]
    )
    benchmark_panel = pd.DataFrame(
        {
            "datetime": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "instrument": ["SH000300"] * 3,
            "open": [4_000.0] * 3,
            "close": [4_000.0] * 3,
        }
    )
    request = DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300"),
        start_time="2024-01-02",
        end_time="2024-01-04",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(
            topk=1, n_drop=1, risk_degree=1.0, rebalance_every_n_days=period
        ),
        execution=DailyExecutionSpec(
            account=10_000.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            min_cost=0.0,
            trade_unit=100.0,
        ),
        backend="portfolio_v1",
    )

    result = run_daily_backtest(
        request,
        signal,
        execution_panel=execution_panel,
        benchmark_panel=benchmark_panel,
    )

    assert received["rebalance_every_n_days"] == period
    assert result.manifest["resolved_request"]["strategy"]["rebalance_every_n_days"] == period
    assert result.manifest["qlib_reconcilable"] is (period == 1)
    assert result.manifest["rebalance_anchor_date"] == "2024-01-03"
    fills = result.raw_indicator.fills
    first_session = fills.loc[fills["execution_date"].eq(pd.Timestamp("2024-01-03"))]
    second_session = fills.loc[fills["execution_date"].eq(pd.Timestamp("2024-01-04"))]
    assert first_session.set_index("instrument")["fill_notional"].to_dict() == {
        "AAA": pytest.approx(10_000.0)
    }
    if period == 1:
        assert set(second_session["instrument"]) == {"AAA", "BBB"}
    else:
        # The second signal session is off-cycle: holdings are carried, nothing trades,
        # and the carried AAA position is still marked from 10 to 11 in the report.
        assert second_session.empty
        off_cycle = result.daily_report.set_index("datetime").loc[pd.Timestamp("2024-01-04")]
        assert off_cycle["return"] == pytest.approx(0.10)
        assert off_cycle["excess_return"] == pytest.approx(0.10)


def _top_pick_signal(picks: dict[str, str]) -> pd.Series:
    """Score 1.0 for the picked name and 0.0 for the other, one row pair per date."""
    rows = []
    for date, top in picks.items():
        other = "BBB" if top == "AAA" else "AAA"
        rows.append(((pd.Timestamp(date), top), 1.0))
        rows.append(((pd.Timestamp(date), other), 0.0))
    index = pd.MultiIndex.from_tuples([key for key, _ in rows], names=["datetime", "instrument"])
    return pd.Series([value for _, value in rows], index=index, name="score")


@pytest.mark.spec("SPEC-0009")
@pytest.mark.parametrize(
    "start_time,expected_anchor,expected_execution_dates",
    [
        ("2024-01-02", "2024-01-03", {"2024-01-03", "2024-01-05"}),
        ("2024-01-03", "2024-01-04", {"2024-01-04"}),
    ],
)
def test_portfolio_v1_rebalance_phase_is_anchored_on_first_signal_session_in_window(
    start_time: str,
    expected_anchor: str,
    expected_execution_dates: set[str],
) -> None:
    calendar = ("2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08")
    # Signals on the first three sessions (the artifact is wider than the request window);
    # every rebalance that fires changes the pick, so each one leaves a fill.
    signal = _top_pick_signal({"2024-01-02": "AAA", "2024-01-03": "BBB", "2024-01-04": "BBB"})
    execution_panel = pd.DataFrame(
        [
            {
                "datetime": date,
                "instrument": instrument,
                "open": 10.0,
                "close": 10.0,
                "volume": 1_000.0,
                "amount": 10_000.0,
                "trade_factor": 1.0,
            }
            for date in calendar
            for instrument in ("AAA", "BBB")
        ]
    )
    benchmark_panel = pd.DataFrame(
        {
            "datetime": list(calendar),
            "instrument": ["SH000300"] * len(calendar),
            "open": [4_000.0] * len(calendar),
            "close": [4_000.0] * len(calendar),
        }
    )
    request = DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300"),
        start_time=start_time,
        end_time="2024-01-08",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(
            topk=1, n_drop=1, risk_degree=1.0, rebalance_every_n_days=2
        ),
        execution=DailyExecutionSpec(
            account=10_000.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            min_cost=0.0,
            trade_unit=100.0,
        ),
        backend="portfolio_v1",
    )

    result = run_daily_backtest(
        request,
        signal,
        execution_panel=execution_panel,
        benchmark_panel=benchmark_panel,
    )

    # The anchor is the first signal session inside the request window, so moving
    # start_time by one session moves every rebalance by one session.
    assert result.manifest["rebalance_anchor_date"] == expected_anchor
    assert result.manifest["qlib_reconcilable"] is False
    fills = result.raw_indicator.fills
    traded_dates = {pd.Timestamp(d).date().isoformat() for d in fills["execution_date"].unique()}
    assert traded_dates == expected_execution_dates


@pytest.mark.spec("SPEC-0009")
@pytest.mark.parametrize(
    "scores,expected",
    [
        ((0.2, 0.1), {"boundary_tie_days": 0, "first_boundary_tie_date": None}),
        ((0.2, 0.2), {"boundary_tie_days": 1, "first_boundary_tie_date": "2024-01-03"}),
    ],
)
def test_portfolio_v1_manifest_reports_selection_ties(scores, expected) -> None:
    request = DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300"),
        start_time="2024-01-02",
        end_time="2024-01-03",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=1, n_drop=1),
        execution=DailyExecutionSpec(account=1_000.0, buy_cost_rate=0.0, sell_cost_rate=0.0),
        backend="portfolio_v1",
    )
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2024-01-02"), "SH600000"), (pd.Timestamp("2024-01-02"), "SZ000001")],
        names=["datetime", "instrument"],
    )
    result = run_daily_backtest(
        request,
        pd.Series(scores, index=index, name="prediction"),
        execution_panel=_execution_panel(),
        benchmark_panel=_benchmark_panel(),
    )

    # Rule alignment stays a request-level fact; the tie is a separate result field.
    assert result.manifest["qlib_reconcilable"] is True
    assert result.manifest["selection_ties"] == expected


@pytest.mark.spec("SPEC-0009")
def test_public_score_identity_is_the_manifest_signal_hash() -> None:
    from factor_kernel.backtest_api import scope_score_frame, score_hash

    request = DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300"),
        start_time="2024-01-02",
        end_time="2024-01-03",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=1, n_drop=1),
        execution=DailyExecutionSpec(account=1_000.0, buy_cost_rate=0.0, sell_cost_rate=0.0),
        backend="portfolio_v1",
    )
    # One row past end_time: the backtest trades and hashes only the window.
    signal = pd.concat(
        [
            _signal(),
            pd.Series(
                [0.9],
                index=pd.MultiIndex.from_tuples(
                    [(pd.Timestamp("2024-01-04"), "SH600000")], names=["datetime", "instrument"]
                ),
                name="prediction",
            ),
        ]
    )
    result = run_daily_backtest(
        request,
        signal,
        execution_panel=_execution_panel(),
        benchmark_panel=_benchmark_panel(),
    )

    window = scope_score_frame(signal, request)
    assert window["datetime"].max() == pd.Timestamp("2024-01-03")
    assert len(window) == result.manifest["signal_rows"] == 4
    assert result.manifest["signal_hash"] == score_hash(window)
    assert score_hash(window) != score_hash(signal)
    # Raw and normalized forms of one artifact are the same identity.
    frame = signal.rename("alpha").reset_index().iloc[::-1]
    assert score_hash(frame, score_column="alpha") == score_hash(signal)
    assert scope_score_frame(frame, request, score_column="alpha").equals(window)

    with pytest.raises(ValueError, match="does not overlap"):
        scope_score_frame(signal, replace(request, start_time="2025-01-02", end_time="2025-01-03"))


@pytest.mark.spec("SPEC-0020")
@pytest.mark.parametrize("backend", ["qlib_daily_v1", "portfolio_v1"])
@pytest.mark.parametrize("field", ["open", "close"])
@pytest.mark.parametrize("price", [0.0, -1.0])
def test_invalid_deal_price_prevents_matching(monkeypatch, backend, field, price):
    from types import SimpleNamespace

    import qlib.data

    panel = _execution_panel()
    panel.loc[2, field] = price
    request = replace(_request(), backend=backend, execution=DailyExecutionSpec(deal_price=field))

    def features(codes, fields, **kwargs):
        assert codes == ["SH600000"]
        assert fields == ([f"${field}", "$close"] if field == "open" else [f"${field}"])
        assert kwargs == dict(start_time=request.start_time, end_time=request.end_time, freq="day")
        selected = [field] + (["close"] if field == "open" else [])
        return panel.set_index(["instrument", "datetime"])[selected].add_prefix("$")

    def unexpected_match(**kwargs):
        pytest.fail("matching started with an invalid price")

    monkeypatch.setattr(qlib.data, "D", SimpleNamespace(features=features))
    monkeypatch.setattr(backtest_runner, "run_portfolio_backtest", unexpected_match)
    with pytest.raises(ValueError, match=rf"2024-01-03.*SH600000.*{field}"):
        run_daily_backtest(
            request,
            _signal(),
            qlib_initializer=lambda *_: None,
            instrument_resolver=lambda _: ["SH600000"],
            qlib_backtest=unexpected_match,
            execution_panel=panel,
            benchmark_panel=_benchmark_panel(),
        )


@pytest.mark.spec("SPEC-0020")
def test_deal_price_scope_excludes_warmup_later_dates_and_other_instruments():
    panel = pd.DataFrame(
        {
            "datetime": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-05", "2024-01-08"],
            "instrument": ["A", "A", "B", "A", "A"],
            "open": [0, float("nan"), -2, 10, 0],
            "close": [0] * 5,
        }
    )
    backtest_runner._validate_deal_prices(panel, _request(), "open", ("A",))
    for index in (1, 3):
        bad = panel.copy()
        bad.loc[index, "open"] = 0
        with pytest.raises(ValueError, match=panel.loc[index, "datetime"]):
            backtest_runner._validate_deal_prices(bad, _request(), "open", ("A",))


@pytest.mark.spec("SPEC-0020")
@pytest.mark.parametrize("price", ["vwap", ("$open", "$vwap")])
def test_qlib_checks_selected_price_including_separate_sell_field(monkeypatch, price):
    from types import SimpleNamespace

    import qlib.data

    def features(codes, fields, **kwargs):
        index = pd.MultiIndex.from_product(
            [codes, ["2024-01-03"]], names=["instrument", "datetime"]
        )
        return pd.DataFrame({"$open": [10], "$vwap": [-1], "$close": [11]}, index=index)[fields]

    monkeypatch.setattr(qlib.data, "D", SimpleNamespace(features=features))
    request = replace(_request(), execution=DailyExecutionSpec(deal_price=price))
    with pytest.raises(ValueError, match=r"2024-01-03.*AAA.*\$vwap"):
        backtest_runner._validate_qlib_deal_prices(request, ["AAA"])


@pytest.mark.spec("SPEC-0020")
def test_portfolio_manifest_records_missing_open_price_with_valid_close():
    panel = _execution_panel()
    panel.loc[2, "open"] = float("nan")
    request = replace(
        _request(), backend="portfolio_v1", execution=DailyExecutionSpec(deal_price="open")
    )
    result = run_daily_backtest(
        request, _signal(), execution_panel=panel, benchmark_panel=_benchmark_panel()
    )
    assert result.manifest["missing_deal_price"] == {
        "open": {"count": 1, "first_date": "2024-01-03"}
    }


@pytest.mark.spec("SPEC-0020")
def test_qlib_manifest_reports_earliest_missing_price_per_field(monkeypatch):
    from types import SimpleNamespace

    import qlib.data

    quotes = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-05", "2024-01-03", "2024-01-04", "2024-01-01"]),
            "instrument": "SH600000",
            "$open": float("nan"),
            "$vwap": [float("nan"), 10, 10, 10],
            "$close": [11, 11, float("nan"), 11],
        }
    ).set_index(["instrument", "datetime"])

    def features(codes, fields, **kwargs):
        return quotes[fields]

    def runner(**kwargs):
        report = pd.DataFrame(
            {"return": [0.0], "bench": [0.0], "cost": [0.0]},
            index=pd.DatetimeIndex(["2024-01-03"], name="datetime"),
        )
        return {"1day": (report, {})}, {}

    monkeypatch.setattr(qlib.data, "D", SimpleNamespace(features=features))
    request = replace(_request(), execution=DailyExecutionSpec(deal_price=("$open", "$vwap")))
    result = run_daily_backtest(
        request,
        _signal(),
        qlib_initializer=lambda *_: None,
        instrument_resolver=lambda _: ["SH600000"],
        qlib_backtest=runner,
    )
    assert result.manifest["missing_deal_price"] == {
        "open": {"count": 2, "first_date": "2024-01-03"},
        "vwap": {"count": 1, "first_date": "2024-01-05"},
    }
