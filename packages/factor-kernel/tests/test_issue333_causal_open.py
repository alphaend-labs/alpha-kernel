from dataclasses import replace

import pandas as pd
import pytest

from factor_kernel.backtest_api import (
    SUPPORTED_LIMIT_GATE_MODES,
    DailyBacktestRequest,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
    run_daily_backtest,
    supported_limit_gate_modes,
)
from factor_kernel.portfolio.market import prepare_execution_panel


def _panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": ["2024-01-02", "2024-01-02"],
            "instrument": ["OPEN_LIMIT", "FUTURE_CLOSE_LIMIT"],
            "open": [10.0, 10.0],
            "close": [10.0, 12.0],
            "amount": [10_000.0, 10_000.0],
        }
    )


def _reference() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": ["2024-01-02", "2024-01-02"],
            "instrument": ["OPEN_LIMIT", "FUTURE_CLOSE_LIMIT"],
            "paused": [0, 0],
            "has_bar": [1, 1],
            "is_st": [0, 0],
            "limit_exempt": [0, 0],
            "limit_exempt_basis": ["none_unchecked", "none_unchecked"],
            "high_limit": [10.0, 11.0],
            "low_limit": [9.0, 9.0],
            "close_raw": [10.0, 12.0],
            "open_raw": [10.0, 10.0],
        }
    )


def test_causal_open_uses_open_raw_and_ignores_future_close() -> None:
    out = prepare_execution_panel(
        _panel(),
        reference_frame=_reference(),
        reference_mode="required",
        limit_gate_mode="causal_open",
    ).set_index("instrument")

    assert bool(out.loc["OPEN_LIMIT", "is_limit_up_flag"])
    assert not bool(out.loc["FUTURE_CLOSE_LIMIT", "is_limit_up_flag"])
    changed_future = _reference().copy()
    changed_future["close_raw"] = [12.0, 8.0]
    changed = prepare_execution_panel(
        _panel().assign(close=[100.0, 0.1], **{"$change": [0.99, -0.99]}),
        reference_frame=changed_future,
        reference_mode="required",
        limit_gate_mode="causal_open",
    ).set_index("instrument")
    pd.testing.assert_series_equal(
        out["is_limit_up_flag"], changed["is_limit_up_flag"], check_names=False
    )
    timing = out.attrs["reference_manifest"]["timing"]
    assert timing["limit_observation"] == "market_open_raw"
    assert timing["market_open_causal"] is True
    assert timing["availability_verified"] is False
    assert "unverified" in timing["limitation"]


def test_legacy_close_keeps_close_based_limit_gate() -> None:
    out = prepare_execution_panel(
        _panel(),
        reference_frame=_reference(),
        reference_mode="required",
        limit_gate_mode="legacy_close",
    ).set_index("instrument")
    assert bool(out.loc["FUTURE_CLOSE_LIMIT", "is_limit_up_flag"])

    changed = _reference().copy()
    changed["close_raw"] = [10.0, 8.0]
    changed_out = prepare_execution_panel(
        _panel(),
        reference_frame=changed,
        reference_mode="required",
        limit_gate_mode="legacy_close",
    ).set_index("instrument")
    assert not bool(changed_out.loc["FUTURE_CLOSE_LIMIT", "is_limit_up_flag"])


def test_causal_open_rejects_missing_open_raw() -> None:
    reference = _reference().drop(columns=["open_raw"])
    with pytest.raises(ValueError, match="high_limit/low_limit/open_raw"):
        prepare_execution_panel(
            _panel(),
            reference_frame=reference,
            reference_mode="required",
            limit_gate_mode="causal_open",
        )


def test_causal_open_clears_limit_flags_for_suspended_or_exempt_rows() -> None:
    reference = _reference().assign(
        paused=[1, 0],
        limit_exempt=[0, 1],
        limit_exempt_basis=["none_unchecked", "vendor_sentinel"],
    )
    panel = _panel().assign(is_limit_up_flag=True, is_limit_down_flag=True)
    out = prepare_execution_panel(
        panel,
        reference_frame=reference,
        reference_mode="required",
        limit_gate_mode="causal_open",
    )
    assert not out[["is_limit_up_flag", "is_limit_down_flag"]].any().any()


def test_causal_open_requires_open_entry_and_required_reference() -> None:
    with pytest.raises(ValueError, match="requires deal_price='open'"):
        DailyExecutionSpec(
            deal_price="close",
            limit_gate_mode="causal_open",
            reference_mode="required",
        )
    with pytest.raises(ValueError, match="requires reference_mode='required'"):
        DailyExecutionSpec(limit_gate_mode="causal_open")


def test_qlib_backend_rejects_causal_open_before_execution() -> None:
    with pytest.raises(
        ValueError, match="does not support execution.limit_gate_mode='causal_open'"
    ):
        DailyBacktestRequest(
            market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300"),
            start_time="2024-01-02",
            end_time="2024-01-03",
            benchmark="SH000300",
            strategy=TopkDropoutStrategySpec(topk=1, n_drop=1),
            execution=DailyExecutionSpec(
                limit_gate_mode="causal_open",
                reference_mode="required",
            ),
        )


def test_causal_open_rejects_loaded_qlib_panel_path() -> None:
    request = DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300"),
        start_time="2024-01-02",
        end_time="2024-01-03",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=1, n_drop=1),
        execution=DailyExecutionSpec(
            limit_gate_mode="causal_open",
            reference_mode="required",
        ),
        backend="portfolio_v1",
    )
    from factor_kernel.backtest_api import run_daily_backtest

    signal = pd.DataFrame({"datetime": ["2024-01-02"], "instrument": ["AAA"], "score": [1.0]})
    with pytest.raises(ValueError, match="requires an explicit execution_panel"):
        run_daily_backtest(
            request,
            signal,
            execution_panel=None,
            benchmark_panel=None,
            qlib_initializer=lambda *_: None,
        )


def test_causal_open_manifest_rejects_self_asserted_availability_shapes() -> None:
    for attrs in (
        {"availability_verified": True},
        {"availability": {"market_open_verified": True}},
    ):
        reference = _reference()
        reference.attrs["execution_reference"] = attrs
        out = prepare_execution_panel(
            _panel(),
            reference_frame=reference,
            reference_mode="required",
            limit_gate_mode="causal_open",
        )
        timing = out.attrs["reference_manifest"]["timing"]
        assert timing["availability_verified"] is False
        assert "unverified" in timing["limitation"]


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
@pytest.mark.parametrize("limit_trade_mode", ["directional", "all_trades"])
@pytest.mark.parametrize("availability_verified", [False, True])
def test_causal_open_manifest_survives_attrs_cleanup(
    monkeypatch, execution_backend, limit_trade_mode, availability_verified
) -> None:
    import copy

    import factor_kernel.portfolio.engine as engine

    seen = []
    entry, panel_arg = "execute_pandas_daily_intents", "execution_market_df"
    original = getattr(engine, entry)

    def observe(*args, **kwargs):
        seen.append(copy.deepcopy(kwargs[panel_arg].attrs))
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, entry, observe)
    request = DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300"),
        start_time="2024-01-02",
        end_time="2024-01-03",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=1, n_drop=1),
        execution=DailyExecutionSpec(
            account=1_000.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            min_cost=0.0,
            trade_unit=100.0,
            reference_mode="required",
            limit_gate_mode="causal_open",
            execution_backend=execution_backend,
            limit_trade_mode=limit_trade_mode,
        ),
        backend="portfolio_v1",
    )
    execution = pd.DataFrame(
        [
            {
                "datetime": date,
                "instrument": instrument,
                "open": 10.0,
                "close": 10.0,
                "volume": 1_000.0,
                "amount": 10_000.0,
            }
            for date in ("2024-01-02", "2024-01-03")
            for instrument in ("AAA", "BBB")
        ]
    )
    reference = execution[["datetime", "instrument"]].assign(
        paused=0,
        has_bar=1,
        is_st=0,
        limit_exempt=0,
        limit_exempt_basis="none_unchecked",
        high_limit=11.0,
        low_limit=10.0,
        open_raw=10.0,
        close_raw=10.0,
    )
    execution.attrs["source"] = {"identity": "causal-open-fixture"}
    reference.attrs["execution_reference"] = {
        "availability": {"market_open_verified": availability_verified}
    }
    benchmark = pd.DataFrame(
        {
            "datetime": ["2024-01-02", "2024-01-03"],
            "instrument": ["SH000300", "SH000300"],
            "open": [100.0, 100.0],
            "close": [100.0, 100.0],
        }
    )
    signal = pd.DataFrame(
        {
            "datetime": ["2024-01-02", "2024-01-02"],
            "instrument": ["AAA", "BBB"],
            "score": [1.0, 0.0],
        }
    )
    result = run_daily_backtest(
        request,
        signal,
        execution_panel=execution,
        benchmark_panel=benchmark,
        reference_panel=reference,
    )
    if limit_trade_mode == "directional":
        assert set(result.raw_indicator.holdings["instrument"]) == {"AAA"}
        assert result.raw_indicator.fills["fill_amount"].sum() > 0.0
    else:
        assert result.raw_indicator.holdings.empty
        assert result.raw_indicator.fills["fill_amount"].sum() == 0.0
        assert set(result.raw_indicator.fills["status"]) == {"blocked_limit_down"}
    audit = result.manifest["reference"]
    assert audit["limit_gate_mode"] == "causal_open"
    assert audit["timing"]["availability_verified"] is False
    assert audit["timing"]["market_open_causal"] is True
    assert (
        any("availability is unverified" in gap for gap in result.manifest["capability_gaps"])
        is True
    )
    assert seen and all(attrs == {} for attrs in seen)
    assert execution.attrs == {"source": {"identity": "causal-open-fixture"}}
    assert reference.attrs["execution_reference"]["availability"] == {
        "market_open_verified": availability_verified
    }


@pytest.mark.parametrize("path", ["public", "direct"])
@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
@pytest.mark.parametrize("limit_trade_mode", ["directional", "all_trades"])
@pytest.mark.parametrize("side", ["buy", "sell"])
@pytest.mark.parametrize("target_open", [9.0, 10.0, 11.0])
def test_engine_orders_and_fills_ignore_same_day_close(
    path, execution_backend, limit_trade_mode, side, target_open
) -> None:
    from factor_kernel.portfolio import run_portfolio_backtest

    days = pd.date_range("2024-01-02", periods=4)
    target_day = days[2]
    panel = pd.DataFrame(
        [
            {
                "datetime": day,
                "instrument": inst,
                "open": target_open if day == target_day and inst == "AAA" else 10.0,
                "high": 11.0,
                "low": 9.0,
                "close": 10.0,
                "volume": 10_000.0,
                "amount": 100_000.0,
            }
            for day in days
            for inst in ("AAA", "BBB")
        ]
    )
    reference = panel[["datetime", "instrument"]].assign(
        paused=0,
        has_bar=1,
        is_st=0,
        limit_exempt=0,
        limit_exempt_basis="none_unchecked",
        high_limit=11.0,
        low_limit=9.0,
        open_raw=panel.open,
        close_raw=10.0,
    )
    # First establish a real position; the second signal makes a nonzero
    # buy/sell intent in AAA on the target day. Earlier closes stay identical.
    first = "BBB" if side == "buy" else "AAA"
    second = "AAA" if side == "buy" else "BBB"
    prediction = pd.DataFrame(
        [
            {
                "datetime": day,
                "instrument": inst,
                "pred": float(inst == selected),
                "target": 0.0,
                "horizon": "1d",
            }
            for day, selected in zip(days[:2], (first, second), strict=True)
            for inst in ("AAA", "BBB")
        ]
    )
    benchmark = pd.DataFrame(
        {"datetime": days, "instrument": "SH000300", "open": 100.0, "close": 100.0}
    )
    changed_panel, changed_reference = panel.copy(), reference.copy()
    mask = panel.datetime.eq(target_day) & panel.instrument.eq("AAA")
    future_close = 11.0 if side == "buy" else 9.0
    changed_panel.loc[mask, "close"] = future_close
    changed_reference.loc[mask, "close_raw"] = future_close

    def run(execution, ref, gate):
        if path == "public":
            request = DailyBacktestRequest(
                market_data=MarketDataSpec(provider_uri="/unused", market="csi300"),
                start_time=str(days[0].date()),
                end_time=str(target_day.date()),
                benchmark="SH000300",
                strategy=TopkDropoutStrategySpec(topk=1, n_drop=1),
                execution=DailyExecutionSpec(
                    account=10_000.0,
                    buy_cost_rate=0.0,
                    sell_cost_rate=0.0,
                    min_cost=0.0,
                    trade_unit=None,
                    limit_gate_mode=gate,
                    reference_mode="required",
                    execution_backend=execution_backend,
                    limit_trade_mode=limit_trade_mode,
                ),
                backend="portfolio_v1",
            )
            return run_daily_backtest(
                request,
                prediction.rename(columns={"pred": "score"}),
                execution_panel=execution,
                benchmark_panel=benchmark,
                reference_panel=ref,
            ).raw_indicator
        return run_portfolio_backtest(
            prediction,
            execution,
            benchmark_panel_df=benchmark,
            construction_method="qlib_topk_drop",
            top_k=1,
            drop_n=1,
            entry_price="open",
            initial_cash=10_000.0,
            commission_bps=0.0,
            slippage_bps=0.0,
            trade_unit=None,
            execution_backend=execution_backend,
            limit_trade_mode=limit_trade_mode,
            limit_gate_mode=gate,
            reference_mode="required",
            reference_frame=ref,
        )

    base = run(panel, reference, "causal_open")
    changed = run(changed_panel, changed_reference, "causal_open")
    for name in ("orders", "fills"):
        left, right = getattr(base, name), getattr(changed, name)
        left = left.loc[left.execution_date.eq(target_day)].reset_index(drop=True)
        right = right.loc[right.execution_date.eq(target_day)].reset_index(drop=True)
        assert not left.empty
        pd.testing.assert_frame_equal(left, right, check_exact=True)
    target = base.fills.loc[
        base.fills.execution_date.eq(target_day)
        & base.fills.instrument.eq("AAA")
        & base.fills.side.eq(side)
    ]
    assert len(target) == 1
    blocked = (
        target_open != 10.0
        if limit_trade_mode == "all_trades"
        else target_open == (11.0 if side == "buy" else 9.0)
    )
    if blocked:
        assert target.fill_amount.abs().sum() == 0.0
        assert target.status.str.startswith("blocked_limit_").all()
    else:
        assert target.fill_amount.abs().sum() > 0.0

    # Positive control: a reintroduced close gate must make this test fail.
    old_base = run(panel, reference, "legacy_close")
    old_changed = run(changed_panel, changed_reference, "legacy_close")

    def target_fill(result):
        return (
            result.fills.loc[
                result.fills.execution_date.eq(target_day)
                & result.fills.instrument.eq("AAA")
                & result.fills.side.eq(side),
                "fill_amount",
            ]
            .abs()
            .sum()
        )

    assert target_fill(old_base) > 0.0
    assert target_fill(old_changed) == 0.0


def _two_session_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Two consecutive sessions so benchmark returns are computable.

    The manifest fields under test are capability declarations, so the trading
    path only needs to execute, not to be interesting.
    """
    days = ["2024-01-02", "2024-01-03"]
    execution = pd.DataFrame(
        {
            "datetime": days,
            "instrument": ["AAA", "AAA"],
            "open": [10.0, 10.0],
            "close": [10.0, 10.5],
            "amount": [10_000.0, 10_000.0],
        }
    )
    benchmark = pd.DataFrame(
        {
            "datetime": days,
            "instrument": ["SH000300", "SH000300"],
            "open": [100.0, 100.0],
            "close": [100.0, 100.0],
        }
    )
    prediction = pd.DataFrame({"datetime": [days[0]], "instrument": ["AAA"], "score": [1.0]})
    reference = pd.DataFrame(
        {
            "datetime": days,
            "instrument": ["AAA", "AAA"],
            "paused": [0, 0],
            "has_bar": [1, 1],
            "is_st": [0, 0],
            "limit_exempt": [0, 0],
            "limit_exempt_basis": ["none_unchecked", "none_unchecked"],
            "high_limit": [11.0, 11.0],
            "low_limit": [9.0, 9.0],
            "open_raw": [10.0, 10.0],
            "close_raw": [10.0, 10.5],
        }
    )
    return execution, benchmark, prediction, reference


def _request(
    gate: str,
    backend: str = "portfolio_v1",
    reference_mode: str = "required",
) -> DailyBacktestRequest:
    return DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/unused", market="csi300"),
        start_time="2024-01-02",
        end_time="2024-01-03",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=1, n_drop=1),
        execution=DailyExecutionSpec(
            limit_gate_mode=gate,
            reference_mode=reference_mode,
            trade_unit=None,
        ),
        backend=backend,
    )


def test_supported_limit_gate_modes_names_every_backend() -> None:
    """internal #333 acceptance 3: each backend declares the modes it executes."""
    assert supported_limit_gate_modes("portfolio_v1") == ("legacy_close", "causal_open")
    assert supported_limit_gate_modes("qlib_daily_v1") == ("legacy_close",)
    assert set(SUPPORTED_LIMIT_GATE_MODES) == {"portfolio_v1", "qlib_daily_v1"}
    with pytest.raises(ValueError, match="Unsupported v1 backend"):
        supported_limit_gate_modes("not_a_backend")


def test_unsupported_limit_gate_mode_fails_closed_with_named_alternatives() -> None:
    """An unsupported mode must raise while building the request, not downgrade."""
    with pytest.raises(
        ValueError,
        match=r"does not support execution\.limit_gate_mode='causal_open' .*supported: \['legacy_close'\]",
    ):
        _request("causal_open", backend="qlib_daily_v1")


def test_capability_table_is_the_single_source_of_the_guard(monkeypatch) -> None:
    """Shrinking the declared table must shrink what the guard accepts.

    Without this, the guard could hardcode ``legacy_close`` and still pass every
    behaviour test, leaving SPEC-0009's "one table drives the guard" claim
    unverified.
    """
    from factor_kernel.backtest_api import contracts

    narrowed = dict(contracts.SUPPORTED_LIMIT_GATE_MODES)
    narrowed[contracts.QLIB_DAILY_BACKEND] = ()
    monkeypatch.setattr(contracts, "SUPPORTED_LIMIT_GATE_MODES", narrowed)
    # Guard against a future refactor that rebinds the table elsewhere: without
    # this the test would still pass while verifying nothing.
    assert contracts.supported_limit_gate_modes(contracts.QLIB_DAILY_BACKEND) == ()

    with pytest.raises(ValueError, match=r"supported: \[\]"):
        _request("legacy_close", backend="qlib_daily_v1", reference_mode="legacy")


def test_manifest_records_supported_limit_gate_modes_for_both_backends(monkeypatch) -> None:
    """The declared capability is part of the result audit, not just an exception."""
    execution, benchmark, prediction, reference = _two_session_inputs()

    portfolio = run_daily_backtest(
        _request("causal_open"),
        prediction,
        execution_panel=execution,
        benchmark_panel=benchmark,
        reference_panel=reference,
    )
    assert portfolio.manifest["supported_limit_gate_modes"] == ["legacy_close", "causal_open"]
    assert portfolio.manifest["resolved_request"]["execution"]["limit_gate_mode"] == "causal_open"

    legacy = run_daily_backtest(
        _request("legacy_close"),
        prediction,
        execution_panel=execution,
        benchmark_panel=benchmark,
        reference_panel=reference,
    )
    assert legacy.manifest["supported_limit_gate_modes"] == ["legacy_close", "causal_open"]

    # The manifest must echo the table, not a hardcoded literal: shrink the
    # declared portfolio modes and the same request must now be refused.
    from factor_kernel.backtest_api import contracts

    narrowed = dict(contracts.SUPPORTED_LIMIT_GATE_MODES)
    narrowed[contracts.PORTFOLIO_V1_BACKEND] = ("legacy_close",)
    with monkeypatch.context() as patch:
        patch.setattr(contracts, "SUPPORTED_LIMIT_GATE_MODES", narrowed)
        with pytest.raises(ValueError, match=r"supported: \['legacy_close'\]"):
            run_daily_backtest(
                _request("causal_open"),
                prediction,
                execution_panel=execution,
                benchmark_panel=benchmark,
                reference_panel=reference,
            )
        shrunk = run_daily_backtest(
            _request("legacy_close"),
            prediction,
            execution_panel=execution,
            benchmark_panel=benchmark,
            reference_panel=reference,
        )
        assert shrunk.manifest["supported_limit_gate_modes"] == ["legacy_close"]

    # qlib_daily_v1 refuses explicit reference status, so its request stays
    # legacy on both axes; only the declared capability list is under test.
    qlib_request = _request("legacy_close", backend="qlib_daily_v1", reference_mode="legacy")

    def _runner(**_kwargs):
        report = pd.DataFrame(
            {"return": [0.0, 0.0], "bench": [0.0, 0.0], "cost": [0.0, 0.0]},
            index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
        )
        report.index.name = "datetime"
        return {"1day": (report, pd.DataFrame({"position": [1]}))}, {"indicator": "raw"}

    monkeypatch.setattr(
        "factor_kernel.backtest_api.runner._validate_qlib_deal_prices", lambda *_: None
    )
    qlib = run_daily_backtest(
        qlib_request,
        prediction,
        qlib_backtest=_runner,
        instrument_resolver=lambda _resolved: ["AAA"],
        qlib_initializer=lambda *_: None,
    )
    assert qlib.manifest["supported_limit_gate_modes"] == ["legacy_close"]


def test_qlib_reconcilable_reflects_the_limit_gate_axis() -> None:
    """internal #333: a causal_open request can never be reconciled against Qlib.

    The existing parametrisation covers rebalance period and impact model only,
    so a wrong answer on this axis would otherwise survive the whole suite.
    """
    for backend in ("portfolio_v1", "qlib_daily_v1"):
        for gate in ("legacy_close", "causal_open"):
            reference_mode = "required" if gate == "causal_open" else "legacy"
            if backend == "qlib_daily_v1" and gate == "causal_open":
                with pytest.raises(ValueError, match=r"supported: \['legacy_close'\]"):
                    _request(gate, backend=backend, reference_mode=reference_mode)
                continue
            request = _request(gate, backend=backend, reference_mode=reference_mode)
            assert request.qlib_reconcilable is (gate == "legacy_close"), (backend, gate)


def test_eval_path_also_honours_the_capability_table(monkeypatch) -> None:
    """The eval config validator must honour the declared capability table.

    ``portfolio_v1`` is reachable through four entries (``backtest_api``, this
    eval config validator, ``run_portfolio_backtest_e2e``, and the engine
    directly). The first three check the table; a shrunken table must therefore
    already be refused here, before an eval YAML can execute ``causal_open``.
    """
    from factor_kernel.backtest_api import contracts
    from factor_kernel.portfolio import interface

    narrowed = dict(contracts.SUPPORTED_LIMIT_GATE_MODES)
    narrowed[contracts.PORTFOLIO_V1_BACKEND] = ("legacy_close",)
    monkeypatch.setattr(contracts, "SUPPORTED_LIMIT_GATE_MODES", narrowed)
    assert interface._supported_limit_gate_modes() == ("legacy_close",)

    config = _eval_config("causal_open")
    with pytest.raises(ValueError, match=r"not declared by the portfolio_v1 backend"):
        interface.validate_portfolio_v1_eval_requirements(config, load_feature_panel=True)


def _eval_config(gate: str) -> dict:
    """A minimal eval.backtest block that passes every unrelated requirement."""
    return {
        "construction": {
            "method": "topk_drop",
            "weighting": "equal",
            "top_k": 2,
            "drop_n": 1,
            "rebalance_every_n_days": 1,
            "buffer": 0,
            "min_trade_threshold": 0.0,
            "risk_degree": 0.95,
            "tie_break": "instrument_asc",
        },
        "execution": {
            "limit_gate_mode": gate,
            "entry_price": "open",
            "reference_mode": "required",
            "non_tradable_action": "carry",
            "fill_model": "full",
            "missing_return_policy": "raise",
        },
    }


def test_eval_path_requires_full_coverage_for_causal_open() -> None:
    from factor_kernel.portfolio import interface

    config = _eval_config("causal_open")
    config["execution"]["reference_min_match_ratio"] = 0.5
    with pytest.raises(ValueError, match=r"reference_min_match_ratio=1\.0"):
        interface.validate_portfolio_v1_eval_requirements(config, load_feature_panel=True)


def test_eval_path_accepts_declared_modes() -> None:
    """The guard must not reject the modes the table does declare."""
    from factor_kernel.portfolio import interface

    for gate in ("legacy_close", "causal_open"):
        config = _eval_config(gate)
        interface.validate_portfolio_v1_eval_requirements(config, load_feature_panel=True)


@pytest.mark.parametrize("gate", ["causal_open", " CAUSAL_OPEN "])
def test_framework_endpoint_also_honours_the_capability_table(monkeypatch, gate) -> None:
    """PATH3: `run_portfolio_backtest_e2e` must guard independently.

    ``factors/backtest/portfolio.py`` reaches the engine as
    ``build_portfolio_backtest_input`` + ``run_portfolio_backtest_e2e`` without
    passing ``validate_portfolio_v1_eval_requirements``, so the endpoint itself
    has to enforce the declared capability list. Build the input exactly the way
    that path does, skipping the config-time validator.
    """
    from factor_kernel.backtest_api import contracts
    from factor_kernel.portfolio import interface

    execution, benchmark, prediction, reference = _two_session_inputs()
    config = interface.resolve_portfolio_v1_backtest_defaults(_eval_config(gate))
    backtest_input = interface.build_portfolio_backtest_input(
        prediction_df=prediction.rename(columns={"score": "pred"}).assign(target=0.0, horizon="1d"),
        execution_panel_df=execution,
        backtest_cfg=config,
        metric_names=None,
        benchmark_panel_df=benchmark,
        reference_frame=reference,
        check_adv_warmup=False,
    )
    assert backtest_input.limit_gate_mode == gate.strip().lower()

    narrowed = dict(contracts.SUPPORTED_LIMIT_GATE_MODES)
    narrowed[contracts.PORTFOLIO_V1_BACKEND] = ("legacy_close",)
    monkeypatch.setattr(contracts, "SUPPORTED_LIMIT_GATE_MODES", narrowed)

    with pytest.raises(ValueError, match=r"not declared by the portfolio_v1 backend"):
        interface.run_portfolio_backtest_e2e(backtest_input)


@pytest.mark.parametrize("gate", [" LEGACY_CLOSE ", " CAUSAL_OPEN "])
@pytest.mark.parametrize("source", ["config", "direct"])
@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_framework_endpoint_normalizes_limit_gate_mode(gate, source, execution_backend) -> None:
    """Accepted mode spellings must preserve real orders, fills and accounting."""
    from factor_kernel.portfolio import interface

    execution, benchmark, prediction, reference = _two_session_inputs()
    canonical_gate = gate.strip().lower()
    config = interface.resolve_portfolio_v1_backtest_defaults(_eval_config(canonical_gate))
    config["execution"]["execution_backend"] = execution_backend
    baseline_input = interface.build_portfolio_backtest_input(
        prediction_df=prediction.rename(columns={"score": "pred"}).assign(target=0.0, horizon="1d"),
        execution_panel_df=execution,
        backtest_cfg=config,
        metric_names=None,
        benchmark_panel_df=benchmark,
        reference_frame=reference,
    )
    if source == "config":
        config["execution"]["limit_gate_mode"] = gate
        interface.validate_portfolio_v1_eval_requirements(config, load_feature_panel=True)
        candidate_input = interface.build_portfolio_backtest_input(
            prediction_df=baseline_input.prediction_df,
            execution_panel_df=execution,
            backtest_cfg=config,
            metric_names=None,
            benchmark_panel_df=benchmark,
            reference_frame=reference,
        )
    else:
        # Directly constructed inputs must get the same normalization as configs.
        candidate_input = replace(baseline_input, limit_gate_mode=gate)

    baseline = interface.run_portfolio_backtest_e2e(baseline_input)
    actual = interface.run_portfolio_backtest_e2e(candidate_input)
    assert actual.fills["fill_notional"].gt(0.0).any()
    assert candidate_input.limit_gate_mode == gate  # The caller's input is unchanged.
    for name in ("orders", "fills", "portfolio_curve", "holdings", "account"):
        pd.testing.assert_frame_equal(
            getattr(actual, name), getattr(baseline, name), check_exact=True
        )
    assert actual.reference_manifest == baseline.reference_manifest


@pytest.mark.parametrize("gate", [" UNKNOWN_MODE ", " "])
def test_framework_endpoint_still_rejects_unknown_limit_gate_mode(gate) -> None:
    from factor_kernel.portfolio import interface

    execution, benchmark, prediction, reference = _two_session_inputs()
    config = interface.resolve_portfolio_v1_backtest_defaults(_eval_config(gate))
    backtest_input = interface.build_portfolio_backtest_input(
        prediction_df=prediction.rename(columns={"score": "pred"}).assign(target=0.0, horizon="1d"),
        execution_panel_df=execution,
        backtest_cfg=config,
        metric_names=None,
        benchmark_panel_df=benchmark,
        reference_frame=reference,
    )
    with pytest.raises(ValueError, match="not declared by the portfolio_v1 backend"):
        interface.run_portfolio_backtest_e2e(backtest_input)


@pytest.mark.spec("SPEC-0009")
@pytest.mark.parametrize("gate", ["legacy_close", "causal_open"])
def test_portfolio_request_checks_capability_during_construction(monkeypatch, gate):
    from factor_kernel.backtest_api import contracts

    existing_request = _request(gate)
    narrowed = dict(contracts.SUPPORTED_LIMIT_GATE_MODES)
    narrowed[contracts.PORTFOLIO_V1_BACKEND] = ("legacy_close",) if gate == "causal_open" else ()
    monkeypatch.setattr(contracts, "SUPPORTED_LIMIT_GATE_MODES", narrowed)
    with pytest.raises(ValueError, match=r"portfolio_v1.*limit_gate_mode.*supported:"):
        _request(gate)
    # Requests built before a capability change must still fail before execution.
    execution, benchmark, prediction, reference = _two_session_inputs()
    with pytest.raises(ValueError, match=r"portfolio_v1.*limit_gate_mode.*supported:"):
        run_daily_backtest(
            existing_request,
            prediction,
            execution_panel=execution,
            benchmark_panel=benchmark,
            reference_panel=reference,
        )


@pytest.mark.parametrize("source", ["inline", "separate"])
def test_causal_open_retains_and_audits_limit_basis(source) -> None:
    from factor_kernel.portfolio.reference import prepare_reference_panel

    reference = _reference()
    panel = _panel()
    if source == "inline":
        panel = reference.copy()
        reference = None
    else:
        # An explicit source must replace stale inline labels as well as flags.
        panel["limit_exempt_basis"] = "bar_breach"
    out, manifest = prepare_reference_panel(
        panel,
        reference_frame=reference,
        mode="required",
        limit_gate_mode="causal_open",
    )
    assert out["limit_exempt_basis"].eq("none_unchecked").all()
    audit = manifest["coverage"]["limit_exempt_basis"]
    assert audit["required_rows"] == 2
    assert audit["valid_rows"] == 2
    assert audit["fallback_rows"] == 0
    assert audit["source"] == (
        "inline_execution_panel" if source == "inline" else "reference_frame"
    )
    assert manifest["timing"]["availability_verified"] is False


@pytest.mark.parametrize("basis", ["vendor_sentinel", "listing_rule", "none_unchecked"])
def test_causal_open_accepts_consistent_vendor_listing_and_unchecked_pairs(basis):
    from factor_kernel.portfolio.reference import prepare_reference_panel

    reference = _reference().assign(
        limit_exempt_basis=basis, limit_exempt=basis != "none_unchecked"
    )
    out, audit = prepare_reference_panel(
        _panel(), reference, mode="required", limit_gate_mode="causal_open"
    )
    assert out.limit_exempt_basis.eq(basis).all()
    assert audit["timing"]["availability_verified"] is False


def test_causal_open_accepts_none_bar_checked_when_not_exempt():
    from factor_kernel.portfolio.reference import prepare_reference_panel

    reference = _reference().assign(limit_exempt_basis="none_bar_checked", limit_exempt=False)
    out, audit = prepare_reference_panel(
        _panel(), reference, mode="required", limit_gate_mode="causal_open"
    )
    assert out.limit_exempt_basis.eq("none_bar_checked").all()
    assert out.limit_exempt.eq(False).all()
    assert audit["timing"]["availability_verified"] is False


@pytest.mark.parametrize(
    "basis,exempt",
    [
        ("bar_breach", False),
        ("bar_breach", True),
        ("none_bar_checked", True),
        ("", False),
        ("future_rule", False),
        (None, False),
    ],
)
def test_causal_open_rejects_posterior_or_inconsistent_basis(basis, exempt):
    from factor_kernel.portfolio.reference import prepare_reference_panel

    reference = _reference().assign(limit_exempt_basis=basis, limit_exempt=exempt)
    with pytest.raises(ValueError, match="limit_exempt_basis rejected"):
        prepare_reference_panel(_panel(), reference, mode="required", limit_gate_mode="causal_open")
