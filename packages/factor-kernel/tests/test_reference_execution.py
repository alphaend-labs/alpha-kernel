from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from factor_kernel.portfolio.market import prepare_execution_panel

pytestmark = pytest.mark.spec("SPEC-0009")


def _panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": ["2024-01-02"] * 6,
            "instrument": ["MAIN", "GROWTH", "STAR", "STOCK", "PAUSED", "NO_BAR"],
            # close is deliberately adjusted / otherwise different from the raw close.
            "open": [1000.0, 20.0, 30.0, 10.0, 12.0, 13.0],
            "close": [1100.0, 20.0, 30.0, 10.0, 12.0, 13.0],
            "amount": [100_000.0] * 6,
        }
    )


def _reference() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": ["2024-01-02"] * 6,
            "instrument": ["MAIN", "GROWTH", "STAR", "STOCK", "PAUSED", "NO_BAR"],
            "paused": [0, 0, 0, 0, 1, 0],
            "has_bar": [1, 1, 1, 1, 1, 0],
            "is_st": [0, 0, 0, 1, 0, 0],
            "limit_exempt": [0, 0, 1, 0, 0, 0],
            "high_limit": [1100.0, 24.0, np.nan, 11.0, 13.2, np.nan],
            "low_limit": [900.0, 16.0, np.nan, 9.0, 10.8, np.nan],
            "close_raw": [1100.0, 24.0, 30.0, 10.0, 12.0, np.nan],
            "pre_close": [1000.0, 20.0, 30.0, 10.0, 12.0, np.nan],
            "adj_factor": [1.1, 1.0, 1.0, 1.0, 1.0, np.nan],
        }
    )


def test_required_reference_uses_raw_prices_and_status_fields() -> None:
    out = prepare_execution_panel(
        _panel(),
        reference_frame=_reference(),
        reference_mode="required",
        reference_min_match_ratio=1.0,
    )
    flags = out.set_index("instrument")

    assert bool(flags.loc["MAIN", "is_limit_up_flag"])
    assert bool(flags.loc["GROWTH", "is_limit_up_flag"])
    assert not bool(flags.loc["STAR", "is_limit_up_down_flag"])
    assert bool(flags.loc["STOCK", "is_st_flag"])
    assert bool(flags.loc["PAUSED", "is_suspended_flag"])
    assert bool(flags.loc["NO_BAR", "is_suspended_flag"])
    assert flags.loc["MAIN", "close_raw"] == pytest.approx(1100.0)


def test_required_reference_fails_closed_for_unknown_status() -> None:
    ref = _reference()
    ref.loc[ref["instrument"] == "MAIN", "paused"] = np.nan
    with pytest.raises(ValueError, match="required field 'paused'.*unknown"):
        prepare_execution_panel(_panel(), reference_frame=ref, reference_mode="required")


def test_required_reference_fails_closed_for_missing_rows() -> None:
    ref = _reference().iloc[:-1].copy()
    with pytest.raises(ValueError, match="coverage .*below min_match_ratio"):
        prepare_execution_panel(_panel(), reference_frame=ref, reference_mode="required")


def test_optional_reference_records_coverage_and_keeps_legacy_fallback() -> None:
    ref = _reference().iloc[:1].copy()
    out = prepare_execution_panel(_panel(), reference_frame=ref, reference_mode="optional")
    stats = out.attrs["reference_manifest"]
    assert stats["enabled"] is True
    assert stats["matched_rows"] == 1
    assert stats["missing_rows"] == 5
    # Unmatched rows remain representable, but are not silently claimed as reference-covered.
    assert out["is_limit_up_flag"].dtype == bool


def test_inline_reference_columns_are_consumed_without_a_second_frame() -> None:
    panel = _panel().join(
        _reference().drop(columns=["datetime", "instrument"]).set_axis(_panel().index)
    )
    out = prepare_execution_panel(panel, reference_mode="required")
    stats = out.attrs["reference_manifest"]
    assert stats["enabled"] is True
    assert stats["matched_ratio"] == 1.0
    assert out["is_suspended_flag"].sum() == 2


def test_public_portfolio_api_records_reference_manifest() -> None:
    from factor_kernel.backtest_api import (
        DailyBacktestRequest,
        DailyExecutionSpec,
        MarketDataSpec,
        TopkDropoutStrategySpec,
        run_daily_backtest,
    )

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
                "trade_factor": 1.0,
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
        high_limit=11.0,
        low_limit=9.0,
        close_raw=10.0,
    )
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

    assert result.manifest["reference"]["matched_ratio"] == 1.0
    assert any("internal issue #333" in gap for gap in result.manifest["capability_gaps"])


def test_qlib_backend_rejects_non_legacy_reference_mode() -> None:
    from factor_kernel.backtest_api import (
        DailyBacktestRequest,
        DailyExecutionSpec,
        MarketDataSpec,
        TopkDropoutStrategySpec,
    )

    with pytest.raises(ValueError, match="does not consume explicit daily reference status"):
        DailyBacktestRequest(
            market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300"),
            start_time="2024-01-02",
            end_time="2024-01-03",
            benchmark="SH000300",
            strategy=TopkDropoutStrategySpec(topk=1, n_drop=1),
            execution=DailyExecutionSpec(reference_mode="required"),
        )


def test_provided_and_loaded_panel_paths_share_reference_flags() -> None:
    from factor_kernel.backtest_api import (
        DailyBacktestRequest,
        DailyExecutionSpec,
        MarketDataSpec,
        TopkDropoutStrategySpec,
        run_daily_backtest,
    )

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
                "trade_factor": 1.0,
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
        high_limit=11.0,
        low_limit=9.0,
        close_raw=10.0,
    )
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

    provided = run_daily_backtest(
        request,
        signal,
        execution_panel=execution,
        benchmark_panel=benchmark,
        reference_panel=reference,
    )

    def loader(_request, _scores):
        return execution.copy(), benchmark.copy()

    loaded = run_daily_backtest(
        request,
        signal,
        reference_panel=reference,
        execution_panel_loader=loader,
        qlib_initializer=lambda *_: None,
    )

    assert provided.manifest["reference"] == loaded.manifest["reference"]
    assert (
        provided.raw_indicator.fills["status"].tolist()
        == loaded.raw_indicator.fills["status"].tolist()
    )


def test_reference_limits_override_stale_precomputed_flags() -> None:
    from factor_kernel.backtest_api.runner import _add_qlib_limit_flags

    # Panel has stale limit flags derived from Qlib 9.5% change rule:
    # AAA gained 15% (on ChiNext: 20% limit, so not limit up).
    # BBB fell 6% (on ST: 5% limit, so limit down).
    execution = pd.DataFrame(
        [
            {
                "datetime": "2024-01-02",
                "instrument": "AAA",
                "$change": 0.15,
                "open": 10.0,
                "close": 11.5,
                "amount": 10_000.0,
            },
            {
                "datetime": "2024-01-02",
                "instrument": "BBB",
                "$change": -0.06,
                "open": 10.0,
                "close": 9.4,
                "amount": 10_000.0,
            },
        ]
    )
    execution = _add_qlib_limit_flags(execution, 0.095)
    assert bool(execution.loc[execution["instrument"] == "AAA", "is_limit_up_flag"].iloc[0])
    assert not bool(execution.loc[execution["instrument"] == "BBB", "is_limit_down_flag"].iloc[0])

    reference = pd.DataFrame(
        [
            {
                "datetime": "2024-01-02",
                "instrument": "AAA",
                "paused": 0,
                "has_bar": 1,
                "is_st": 0,
                "limit_exempt": 0,
                "high_limit": 12.0,  # 20% ChiNext limit
                "low_limit": 8.0,
                "close_raw": 11.5,  # 15% < 20%: not limit up!
            },
            {
                "datetime": "2024-01-02",
                "instrument": "BBB",
                "paused": 0,
                "has_bar": 1,
                "is_st": 1,
                "limit_exempt": 0,
                "high_limit": 10.5,
                "low_limit": 9.5,  # 5% ST limit
                "close_raw": 9.4,  # <= 9.5: is limit down!
            },
        ]
    )

    out = prepare_execution_panel(execution, reference_frame=reference, reference_mode="required")
    flags = out.set_index("instrument")
    # Reference limits must supersede stale flags:
    assert not bool(flags.loc["AAA", "is_limit_up_flag"])
    assert bool(flags.loc["BBB", "is_limit_down_flag"])


def test_prepare_reference_panel_direct_call_accepts_string_dates_and_aliases() -> None:
    from factor_kernel.portfolio.reference import prepare_reference_panel

    df = pd.DataFrame(
        {
            "trade_date": ["2024-01-02"],
            "wind_code": [" 000001.SZ "],
            "close": [10.0],
            "raw_close": [10.0],
        }
    )
    ref = pd.DataFrame(
        {
            "datetime": ["2024-01-02"],
            "instrument": ["000001.SZ"],
            "paused": [0],
            "has_bar": [1],
            "is_st": [0],
            "limit_exempt": [0],
            "high_limit": [11.0],
            "low_limit": [9.0],
            "close_raw": [10.0],
        }
    )

    res, stats = prepare_reference_panel(df, ref, mode="required")
    assert stats["matched_ratio"] == 1.0
    assert res["datetime"].iloc[0] == pd.Timestamp("2024-01-02")
    assert res["instrument"].iloc[0] == "000001.SZ"
    assert not bool(res["is_limit_up_flag"].iloc[0])


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_portfolio_backtest_drops_st_candidates_via_reference(execution_backend) -> None:
    from factor_kernel.portfolio.engine import run_portfolio_backtest

    dates = ["2024-01-02", "2024-01-03"]
    prediction = pd.DataFrame(
        [
            {
                "datetime": dates[0],
                "instrument": "AAA",
                "pred": 2.0,
                "target": 0.0,
                "horizon": "1d",
            },
            {
                "datetime": dates[0],
                "instrument": "ST_STOCK",
                "pred": 3.0,
                "target": 0.0,
                "horizon": "1d",
            },  # highest score
            {
                "datetime": dates[1],
                "instrument": "AAA",
                "pred": 2.0,
                "target": 0.0,
                "horizon": "1d",
            },
            {
                "datetime": dates[1],
                "instrument": "ST_STOCK",
                "pred": 3.0,
                "target": 0.0,
                "horizon": "1d",
            },
        ]
    )
    execution = pd.DataFrame(
        [
            {
                "datetime": d,
                "instrument": inst,
                "open": 10.0,
                "close": 10.0,
                "volume": 1_000.0,
                "amount": 10_000.0,
                "trade_factor": 1.0,
            }
            for d in dates
            for inst in ("AAA", "ST_STOCK")
        ]
    )
    reference = pd.DataFrame(
        [
            {
                "datetime": d,
                "instrument": inst,
                "paused": 0,
                "has_bar": 1,
                "is_st": 1 if inst == "ST_STOCK" else 0,
                "limit_exempt": 0,
                "high_limit": 11.0,
                "low_limit": 9.0,
                "close_raw": 10.0,
            }
            for d in dates
            for inst in ("AAA", "ST_STOCK")
        ]
    )
    benchmark = pd.DataFrame(
        {
            "datetime": dates,
            "instrument": ["SH000300", "SH000300"],
            "open": [100.0, 100.0],
            "close": [100.0, 100.0],
        }
    )

    res = run_portfolio_backtest(
        prediction_df=prediction,
        execution_panel_df=execution,
        benchmark_panel_df=benchmark,
        reference_frame=reference,
        reference_mode="required",
        top_k=1,
        drop_n=1,
        drop_st=True,
        execution_backend=execution_backend,
        initial_cash=1000.0,
    )

    # ST_STOCK has higher score but must be excluded because drop_st=True
    assert not res.holdings.empty
    assert set(res.holdings["instrument"]) == {"AAA"}


@pytest.mark.parametrize("column", ["paused", "has_bar", "is_st", "limit_exempt"])
@pytest.mark.parametrize("value", ["unknown", "", 2, -1, np.inf])
def test_required_rejects_invalid_status_encoding(column, value) -> None:
    ref = _reference().assign(**{column: value})
    with pytest.raises(ValueError, match="required field.*unknown"):
        prepare_execution_panel(_panel(), reference_frame=ref, reference_mode="required")


@pytest.mark.parametrize(
    "columns", [["high_limit"], ["low_limit"], ["high_limit", "low_limit"], ["close_raw"]]
)
def test_required_rejects_missing_limit_columns_even_with_legacy_flags(columns) -> None:
    panel = _panel().assign(is_limit_up_flag=False, is_limit_down_flag=False)
    with pytest.raises(ValueError, match="high_limit/low_limit/close_raw.*unknown"):
        prepare_execution_panel(
            panel, reference_frame=_reference().drop(columns=columns), reference_mode="required"
        )


@pytest.mark.parametrize(
    "field", ["paused", "has_bar", "is_st", "limit_exempt", "high_limit", "low_limit"]
)
def test_required_does_not_borrow_missing_reference_fields_from_execution_panel(field) -> None:
    reference = (
        _reference()
        .iloc[:1]
        .assign(
            paused=0,
            has_bar=1,
            is_st=0,
            limit_exempt=0,
            high_limit=11.0,
            low_limit=9.0,
            close_raw=10.0,
        )
    )
    panel = _panel().iloc[:1].assign(**{field: reference[field].iloc[0]})
    with pytest.raises(ValueError, match="required field.*unknown|high_limit/low_limit/close_raw"):
        prepare_execution_panel(
            panel, reference_frame=reference.drop(columns=field), reference_mode="required"
        )


def test_reference_manifest_reports_field_sources_and_missing_rows() -> None:
    panel = _panel().iloc[:1].assign(close_raw=1100.0)
    reference = _reference().iloc[:1].drop(columns=["close_raw"])
    out = prepare_execution_panel(panel, reference_frame=reference, reference_mode="required")
    coverage = out.attrs["reference_manifest"]["coverage"]
    assert coverage["high_limit"]["source"] == "reference_frame"
    assert coverage["close_raw"]["source"] == "execution_panel"
    assert coverage["close_raw"]["missing_rows"] == 0
    assert out.attrs["reference_manifest"]["field_sources"]["paused"] == "reference_frame"


@pytest.mark.parametrize("column", ["high_limit", "low_limit", "close_raw"])
@pytest.mark.parametrize("value", [np.inf, -np.inf, 0, -1, "invalid"])
def test_required_rejects_invalid_limit_prices(column, value) -> None:
    ref = _reference().assign(**{column: value})
    with pytest.raises(ValueError, match="high_limit/low_limit/close_raw.*unknown|invalid"):
        prepare_execution_panel(_panel(), reference_frame=ref, reference_mode="required")


def test_required_rejects_inverted_price_limits() -> None:
    ref = _reference().assign(high_limit=1.0, low_limit=2.0)
    with pytest.raises(ValueError, match="invalid"):
        prepare_execution_panel(_panel(), reference_frame=ref, reference_mode="required")


@pytest.mark.parametrize("paused,exempt", [(1, 0), (0, 1)])
@pytest.mark.parametrize("keep_limit_columns", [True, False])
def test_inactive_reference_rows_do_not_require_raw_close(
    paused, exempt, keep_limit_columns
) -> None:
    panel = _panel().iloc[:1].copy()
    ref = _reference().iloc[:1].assign(paused=paused, limit_exempt=exempt)
    ref = ref.drop(columns=["close_raw"])
    if keep_limit_columns:
        ref = ref.assign(high_limit=np.nan, low_limit=np.nan)
    else:
        ref = ref.drop(columns=["high_limit", "low_limit"])
    out = prepare_execution_panel(panel, reference_frame=ref, reference_mode="required")
    assert bool(out["is_suspended_flag"].iloc[0]) == bool(paused)
    assert not out["is_limit_up_down_flag"].any()


def test_optional_preserves_flags_for_unmatched_reference_rows() -> None:
    columns = ["is_suspended_flag", "is_st_flag", "is_limit_up_flag", "is_limit_down_flag"]
    panel = _panel().assign(
        is_suspended_flag=False, is_st_flag=True, is_limit_up_flag=True, is_limit_down_flag=True
    )
    out = prepare_execution_panel(
        panel, reference_frame=_reference().iloc[:1], reference_mode="optional"
    ).set_index("instrument")
    expected = panel.set_index("instrument")[columns].drop(index="MAIN").sort_index()
    pd.testing.assert_frame_equal(out.loc[expected.index, columns], expected)
    assert out.attrs["reference_manifest"]["unknown_status_rows"] == 5
    assert out.attrs["reference_manifest"]["fallback_rows"] == 5


def test_optional_st_only_reference_preserves_other_flags() -> None:
    panel = _panel().assign(is_suspended_flag=True, is_limit_up_flag=True, is_limit_down_flag=False)
    ref = _reference()[["datetime", "instrument", "is_st"]]
    out = prepare_execution_panel(panel, reference_frame=ref, reference_mode="optional")
    assert out["is_suspended_flag"].all()
    assert out["is_limit_up_flag"].all()
    assert not out["is_limit_down_flag"].any()
    assert out.attrs["reference_manifest"]["unknown_status_rows"] == len(panel)


def test_optional_status_gap_is_counted_in_field_audit() -> None:
    panel = _panel().iloc[:1]
    reference = _reference().iloc[:1].drop(columns=["has_bar", "limit_exempt"])
    out = prepare_execution_panel(panel, reference_frame=reference, reference_mode="optional")
    manifest = out.attrs["reference_manifest"]
    assert manifest["unknown_status_rows"] == 1
    assert manifest["fallback_rows"] == 1
    assert manifest["coverage"]["has_bar"]["source"] is None
    assert manifest["coverage"]["has_bar"]["missing_rows"] == 1
    assert manifest["coverage"]["limit_exempt"]["missing_rows"] == 1


def test_optional_invalid_status_preserves_existing_suspension() -> None:
    panel = _panel().iloc[:1].assign(is_suspended_flag=True)
    ref = _reference().iloc[:1].assign(paused="unknown")
    out = prepare_execution_panel(panel, reference_frame=ref, reference_mode="optional")
    assert out["is_suspended_flag"].all()
    assert out.attrs["reference_manifest"]["unknown_status_rows"] == 1


def _public_case(mode="required", execution_backend="pandas"):
    from factor_kernel.backtest_api import (
        DailyBacktestRequest,
        DailyExecutionSpec,
        MarketDataSpec,
        TopkDropoutStrategySpec,
    )

    dates = pd.date_range("2024-01-01", periods=3)
    request = DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/tmp/qlib", market="csi300", instruments=("AAA",)),
        start_time="2024-01-02",
        end_time="2024-01-03",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=1, n_drop=1, risk_degree=1.0),
        execution=DailyExecutionSpec(
            account=1000.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            min_cost=0.0,
            trade_unit=100.0,
            reference_mode=mode,
            execution_backend=execution_backend,
        ),
        backend="portfolio_v1",
    )
    execution = pd.DataFrame(
        {
            "datetime": dates,
            "instrument": "AAA",
            "open": 10.0,
            "close": 10.0,
            "volume": 1000.0,
            "amount": 10000.0,
            "trade_factor": 1.0,
            "$change": 0.0,
        }
    )
    reference = execution[["datetime", "instrument"]].assign(
        paused=0,
        has_bar=1,
        is_st=0,
        limit_exempt=0,
        high_limit=11.0,
        low_limit=9.0,
        close_raw=[10.0, 10.0, 11.0],
    )
    benchmark = pd.DataFrame(
        {"datetime": dates, "instrument": "SH000300", "open": 100.0, "close": 100.0}
    )
    signal = pd.DataFrame({"datetime": [dates[1]], "instrument": ["AAA"], "score": [1.0]})
    return request, signal, execution, reference, benchmark


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_actual_qlib_loader_and_provided_panel_apply_reference_identically(
    monkeypatch, execution_backend
) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    import qlib.data

    from factor_kernel.backtest_api import run_daily_backtest

    request, signal, execution, reference, benchmark = _public_case(
        execution_backend=execution_backend
    )
    # Prove the same signal/account creates a real holding without reference
    # gating; otherwise lot rounding or idle dates could make this test vacuous.
    legacy_request = replace(request, execution=replace(request.execution, reference_mode="legacy"))
    legacy = run_daily_backtest(
        legacy_request, signal, execution_panel=execution, benchmark_panel=benchmark
    )
    assert set(legacy.positions["instrument"]) == {"AAA"}
    assert legacy.positions["end_notional"].gt(0.0).all()
    calls = []

    def features(codes, fields, **kwargs):
        calls.append(tuple(codes))
        frame = benchmark if codes == [request.benchmark] else execution
        rename = {
            "open": "$open",
            "close": "$close",
            "volume": "$volume",
            "amount": "$amount",
            "trade_factor": "$factor",
        }
        return frame.rename(columns=rename).set_index(["instrument", "datetime"])[fields]

    monkeypatch.setattr(
        qlib.data,
        "D",
        SimpleNamespace(
            calendar=lambda *args, **kwargs: execution["datetime"].to_numpy(), features=features
        ),
    )
    provided = run_daily_backtest(
        request,
        signal,
        execution_panel=execution,
        benchmark_panel=benchmark,
        reference_panel=reference,
    )
    loaded = run_daily_backtest(
        request, signal, reference_panel=reference, qlib_initializer=lambda *_: None
    )
    assert calls == [("AAA",), ("SH000300",)]
    for result in [provided, loaded]:
        assert not result.positions["instrument"].eq("AAA").any()
        assert result.manifest["reference"]["derived_flags"]["limit_up"] == 1
        assert any("internal issue #333" in gap for gap in result.manifest["capability_gaps"])
    pd.testing.assert_frame_equal(provided.daily_report, loaded.daily_report)
    pd.testing.assert_frame_equal(provided.raw_indicator.fills, loaded.raw_indicator.fills)
    assert provided.manifest["reference"] == loaded.manifest["reference"]


def test_partial_reference_is_reported_as_degraded_in_public_manifest() -> None:
    from factor_kernel.backtest_api import run_daily_backtest

    request, signal, execution, reference, benchmark = _public_case(mode="optional")
    reference = reference[["datetime", "instrument", "is_st"]]
    result = run_daily_backtest(
        request,
        signal,
        execution_panel=execution,
        benchmark_panel=benchmark,
        reference_panel=reference,
    )
    assert result.manifest["capability_gaps"]
    assert result.manifest["reference"]["unknown_status_rows"] == len(execution)
    assert result.manifest["reference"]["fallback_rows"] == len(execution)


def test_qlib_rejects_reference_input_even_in_legacy_mode_before_initialization() -> None:
    from dataclasses import replace

    from factor_kernel.backtest_api import run_daily_backtest

    request, signal, _, reference, _ = _public_case(mode="legacy")
    request = replace(request, backend="qlib_daily_v1")

    def fail_if_initialized(*args):
        raise AssertionError("Qlib must reject the unsupported input before initialization")

    with pytest.raises(ValueError, match="does not consume reference_panel"):
        run_daily_backtest(
            request, signal, reference_panel=reference, qlib_initializer=fail_if_initialized
        )


def test_reference_enabled_result_cannot_claim_qlib_reconcilable_in_legacy_mode() -> None:
    from factor_kernel.backtest_api import run_daily_backtest

    request, signal, execution, reference, benchmark = _public_case(mode="legacy")
    assert request.qlib_reconcilable
    result = run_daily_backtest(
        request,
        signal,
        execution_panel=execution,
        benchmark_panel=benchmark,
        reference_panel=reference,
    )
    assert result.manifest["qlib_reconcilable"] is False


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_legacy_inline_reference_is_marked_non_reconcilable(execution_backend) -> None:
    from factor_kernel.backtest_api import run_daily_backtest

    request, signal, execution, reference, benchmark = _public_case(
        mode="legacy", execution_backend=execution_backend
    )
    inline_execution = execution.join(
        reference.drop(columns=["datetime", "instrument"]).set_axis(execution.index)
    )
    result = run_daily_backtest(
        request, signal, execution_panel=inline_execution, benchmark_panel=benchmark
    )
    prepared = prepare_execution_panel(inline_execution, reference_mode="legacy")
    assert prepared["is_limit_up_flag"].tolist() == [False, False, True]
    assert result.manifest["reference"]["coverage"]["paused"]["source"] == "inline_execution_panel"
    assert result.manifest["reference"]["enabled"] is True
    assert result.manifest["qlib_reconcilable"] is False


def test_inline_raw_close_alias_and_execution_attrs_are_preserved() -> None:
    panel = (
        _panel()
        .join(_reference().drop(columns=["datetime", "instrument"]).set_axis(_panel().index))
        .rename(columns={"close_raw": "raw_close"})
    )
    panel.attrs["source"] = "frozen-test-fixture"
    out = prepare_execution_panel(panel, reference_mode="required")
    assert out.attrs["source"] == "frozen-test-fixture"
    assert out.attrs["reference_manifest"]["source"] == "frozen-test-fixture"
    assert out["is_limit_up_flag"].sum() == 2


@pytest.mark.parametrize(
    "has_bar,expected", [(None, True), ("unknown", True), (True, False), (False, True)]
)
def test_optional_clearing_old_suspension_requires_both_status_anchors(has_bar, expected) -> None:
    panel = _panel().iloc[:1].assign(is_suspended_flag=True)
    reference = _reference().iloc[:1].assign(paused=0, has_bar=has_bar)
    out = prepare_execution_panel(panel, reference_frame=reference, reference_mode="optional")
    assert bool(out["is_suspended_flag"].iloc[0]) is expected


@pytest.mark.parametrize("paused,exempt", [(1, 0), (0, 1)])
def test_inactive_reference_clears_existing_limit_flags(paused, exempt) -> None:
    panel = (
        _panel()
        .iloc[:1]
        .assign(is_limit_up_flag=True, is_limit_down_flag=True, is_limit_up_down_flag=True)
    )
    reference = _reference().iloc[:1].assign(paused=paused, limit_exempt=exempt)
    out = prepare_execution_panel(panel, reference_frame=reference, reference_mode="required")
    assert not out[["is_limit_up_flag", "is_limit_down_flag", "is_limit_up_down_flag"]].any().any()


@pytest.mark.parametrize("mode", ["optional", "legacy"])
def test_partial_explicit_reference_ignores_stale_status_and_limit_columns(mode) -> None:
    panel = _panel().iloc[:1].assign(paused=1, high_limit=1100.0, low_limit=900.0, close_raw=1100.0)
    reference = (
        _reference().iloc[:1].drop(columns=["paused", "high_limit", "low_limit", "close_raw"])
    )
    out = prepare_execution_panel(panel, reference_frame=reference, reference_mode=mode)
    assert not out["is_suspended_flag"].any()
    assert not out["is_limit_up_flag"].any()
    audit = out.attrs["reference_manifest"]["coverage"]
    assert audit["paused"]["source"] is None
    assert audit["paused"]["missing_rows"] == 1
    assert audit["high_limit"]["source"] is None
    assert audit["high_limit"]["missing_rows"] == 1
    assert audit["close_raw"]["source"] == "execution_panel"


@pytest.mark.parametrize("column", ["paused", "high_limit", "close_raw"])
def test_field_audit_distinguishes_missing_invalid_and_usable_values(column) -> None:
    panel = pd.concat([_panel().iloc[:1]] * 3, ignore_index=True)
    panel["instrument"] = ["A", "B", "C"]
    reference = pd.concat([_reference().iloc[:1]] * 3, ignore_index=True)
    reference["instrument"] = panel["instrument"]
    reference[column] = [None, "unknown", 0 if column == "paused" else 1100.0]
    out = prepare_execution_panel(panel, reference_frame=reference, reference_mode="optional")
    audit = out.attrs["reference_manifest"]["coverage"][column]
    assert audit["source"] == "reference_frame"
    assert audit["non_null_rows"] == 2
    assert audit["missing_rows"] == 1
    assert audit["invalid_rows"] == 1
    assert audit["valid_rows"] == 1
    assert audit["fallback_rows"] == 2


@pytest.mark.parametrize("mode", ["optional", "legacy"])
def test_flag_fallback_counts_partial_inputs_and_excludes_inactive_rows(mode) -> None:
    instruments = ["UNKNOWN_SUSPENSION", "UNKNOWN_ST", "MISSING_PRICES", "SUSPENDED", "EXEMPT"]
    panel = pd.concat([_panel().iloc[:1]] * len(instruments), ignore_index=True)
    panel["instrument"] = instruments
    flags = ["is_suspended_flag", "is_st_flag", "is_limit_up_flag", "is_limit_down_flag"]
    panel[flags] = True
    reference = pd.DataFrame(
        {
            "datetime": panel["datetime"],
            "instrument": instruments,
            "paused": [None, False, False, True, False],
            "has_bar": True,
            "is_st": [False, None, None, False, False],
            "limit_exempt": [False, False, False, False, True],
            "high_limit": [11.0, 11.0, None, None, None],
            "low_limit": [9.0, 9.0, None, None, None],
            "close_raw": [10.0, 10.0, None, None, None],
        }
    )

    out = prepare_execution_panel(panel, reference_frame=reference, reference_mode=mode)

    assert out.attrs["reference_manifest"]["flag_fallback_rows"] == {
        "is_suspended_flag": 1,
        "is_st_flag": 2,
        "is_limit_up_flag": 1,
        "is_limit_down_flag": 1,
    }
    assert out.set_index("instrument")[flags].T.to_dict("list") == {
        "UNKNOWN_SUSPENSION": [True, False, False, False],
        "UNKNOWN_ST": [False, True, False, False],
        "MISSING_PRICES": [False, True, True, True],
        "SUSPENDED": [True, False, False, False],
        "EXEMPT": [False, False, False, False],
    }


@pytest.mark.parametrize(
    "column", ["high_limit", "low_limit", "close_raw", "pre_close", "adj_factor"]
)
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_field_audit_counts_nonpositive_prices_as_invalid(column, value) -> None:
    reference = _reference().iloc[:1].copy()
    reference[column] = value
    if column == "high_limit":
        # Keep limits ordered so this case isolates nonpositive-price validation.
        reference["low_limit"] = value

    out = prepare_execution_panel(
        _panel().iloc[:1], reference_frame=reference, reference_mode="optional"
    )

    audit = out.attrs["reference_manifest"]["coverage"][column]
    assert audit["source"] == "reference_frame"
    assert audit["non_null_rows"] == 1
    assert audit["missing_rows"] == 0
    assert audit["invalid_rows"] == 1
    assert audit["valid_rows"] == 0
    if column in {"pre_close", "adj_factor"}:
        assert audit["required_rows"] == 0
        assert audit["fallback_rows"] == 0
    else:
        assert audit["required_rows"] == 1
        assert audit["fallback_rows"] == 1


def test_audit_does_not_count_unneeded_prices_as_execution_fallback() -> None:
    reference = (
        _reference()
        .iloc[:1]
        .assign(paused=1)
        .drop(columns=["high_limit", "low_limit", "close_raw", "pre_close", "adj_factor"])
    )
    out = prepare_execution_panel(
        _panel().iloc[:1], reference_frame=reference, reference_mode="required"
    )
    manifest = out.attrs["reference_manifest"]
    for field in ["high_limit", "low_limit", "close_raw", "pre_close", "adj_factor"]:
        assert manifest["coverage"][field]["missing_rows"] == 1
        assert manifest["coverage"][field]["required_rows"] == 0
        assert manifest["coverage"][field]["fallback_rows"] == 0
    assert manifest["fallback_rows"] == 0
    assert manifest["flag_fallback_rows"]["is_limit_up_flag"] == 0


def test_explicit_null_close_does_not_fall_back_to_execution_observation() -> None:
    panel = _panel().iloc[:1].assign(close_raw=1100.0)
    reference = _reference().iloc[:1].assign(close_raw=np.nan)
    with pytest.raises(ValueError, match="high_limit/low_limit/close_raw"):
        prepare_execution_panel(panel, reference_frame=reference, reference_mode="required")


def test_undocumented_reference_close_does_not_bypass_raw_close_contract() -> None:
    panel = _panel().iloc[:1].assign(reference_close=1100.0)
    reference = _reference().iloc[:1].drop(columns=["close_raw"])
    with pytest.raises(ValueError, match="high_limit/low_limit/close_raw"):
        prepare_execution_panel(panel, reference_frame=reference, reference_mode="required")


def test_execution_raw_close_observation_matches_by_daily_key() -> None:
    panel = _panel().iloc[:2].assign(close_raw=[1100.0, 24.0])
    panel.index = [8, 2]
    reference = _reference().iloc[:2].drop(columns="close_raw").iloc[::-1]
    out = prepare_execution_panel(panel, reference_frame=reference, reference_mode="required")
    assert out.set_index("instrument")["close_raw"].to_dict() == {"MAIN": 1100.0, "GROWTH": 24.0}
    assert out["is_limit_up_flag"].all()


def test_inverted_price_group_is_reported_invalid_by_field() -> None:
    reference = _reference().iloc[:1].assign(high_limit=900.0, low_limit=1100.0)
    out = prepare_execution_panel(
        _panel().iloc[:1], reference_frame=reference, reference_mode="optional"
    )
    for field in ["high_limit", "low_limit"]:
        assert out.attrs["reference_manifest"]["coverage"][field]["invalid_rows"] == 1
        assert out.attrs["reference_manifest"]["coverage"][field]["fallback_rows"] == 1


def test_disabled_reference_also_reports_missing_field_and_flag_scope() -> None:
    out = prepare_execution_panel(_panel(), reference_mode="legacy")
    manifest = out.attrs["reference_manifest"]
    assert manifest["enabled"] is False
    assert manifest["coverage"]["paused"]["missing_rows"] == len(out)
    assert manifest["coverage"]["paused"]["source"] is None
    assert manifest["coverage"]["pre_close"]["fallback_rows"] == 0
    assert manifest["flag_fallback_rows"]["is_suspended_flag"] == len(out)


def _attrs_case():
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    instruments = ("AAA", "BBB")
    prediction = pd.DataFrame(
        [
            {"datetime": d, "instrument": inst, "pred": score, "target": 0.0, "horizon": "1d"}
            for d in dates
            for inst, score in zip(instruments, (2.0, 1.0), strict=True)
        ]
    )
    execution = pd.DataFrame(
        [
            {
                "datetime": d,
                "instrument": inst,
                "open": 10.0,
                "close": 10.0,
                "volume": 1_000.0,
                "amount": 10_000.0,
                "trade_factor": 1.0,
            }
            for d in dates
            for inst in instruments
        ]
    )
    execution.attrs["source"] = "frozen-test-fixture"
    reference = execution[["datetime", "instrument"]].assign(
        paused=0,
        has_bar=1,
        is_st=0,
        limit_exempt=0,
        high_limit=11.0,
        low_limit=9.0,
        close_raw=10.0,
    )
    return prediction, execution, reference


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
@pytest.mark.parametrize("mode", ["legacy", "optional", "required"])
def test_day_loop_panel_carries_no_attrs_and_manifest_is_unchanged(
    monkeypatch, mode, execution_backend
) -> None:
    # pandas deep-copies attrs into every derived frame; the day loop must not
    # pay that per trading day, while the result keeps the same manifest (internal #390).
    import factor_kernel.portfolio.engine as engine

    prediction, execution, reference = _attrs_case()
    reference_frame = None if mode == "legacy" else reference
    expected = prepare_execution_panel(
        execution, reference_frame=reference_frame, reference_mode=mode
    ).attrs["reference_manifest"]

    seen: list[pd.DataFrame] = []
    original = engine.prepare_execution_panel

    def capture(*args, **kwargs):
        prepared = original(*args, **kwargs)
        seen.append(prepared)
        return prepared

    monkeypatch.setattr(engine, "prepare_execution_panel", capture)
    result = engine.run_portfolio_backtest(
        prediction_df=prediction,
        execution_panel_df=execution,
        reference_frame=reference_frame,
        reference_mode=mode,
        top_k=1,
        drop_n=1,
        execution_backend=execution_backend,
        initial_cash=1000.0,
    )

    assert len(seen) == 1
    assert seen[0].attrs == {}
    assert execution.attrs == {"source": "frozen-test-fixture"}

    # The engine annotates the prepared manifest; everything else must be the
    # manifest prepare_execution_panel produced.
    manifest = copy.deepcopy(result.reference_manifest)
    assert "capability_gaps" in manifest
    manifest.pop("capability_gaps")
    expected.pop("capability_gaps", None)
    if mode != "legacy":
        assert manifest["timing"].pop("requested_deal_price") == "close"
    assert manifest == expected


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
@pytest.mark.parametrize("mode", ["legacy", "optional", "required"])
def test_day_loop_entries_receive_panels_without_attrs(
    monkeypatch, mode, execution_backend
) -> None:
    # The final-state check above passes even if the attrs are cleared only at
    # the result exit. Check the frames each day-loop entry actually receives,
    # at the time it receives them (internal #390, internal #391 review).
    import factor_kernel.portfolio.engine as engine

    prediction, execution, reference = _attrs_case()
    reference_frame = None if mode == "legacy" else reference
    seen: dict[str, list[dict]] = {}

    def spy(name: str, frame_kwarg: str):
        original = getattr(engine, name)

        def wrapped(*args, **kwargs):
            seen.setdefault(name, []).append(copy.deepcopy(kwargs[frame_kwarg].attrs))
            return original(*args, **kwargs)

        monkeypatch.setattr(engine, name, wrapped)

    mark = (
        "mark_holdings_to_qlib_bar_close_numpy"
        if execution_backend == "numpy"
        else "mark_holdings_to_qlib_bar_close"
    )
    spy("execute_pandas_daily_intents", "execution_market_df")
    spy(mark, "execution_market_df")
    expected_entries = {"execute_pandas_daily_intents", mark}

    engine.run_portfolio_backtest(
        prediction_df=prediction,
        execution_panel_df=execution,
        reference_frame=reference_frame,
        reference_mode=mode,
        top_k=1,
        drop_n=1,
        execution_backend=execution_backend,
        initial_cash=1000.0,
    )

    assert set(seen) == expected_entries
    for name, attrs_seen in seen.items():
        assert attrs_seen, name
        assert all(attrs == {} for attrs in attrs_seen), (name, attrs_seen)
