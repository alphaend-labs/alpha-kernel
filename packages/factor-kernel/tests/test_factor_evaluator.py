from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pandas as pd
import pytest

from factor_kernel.data.qlib import QlibMarketUniverse
from factor_kernel.factors import (
    FactorEvaluationPolicy,
    FactorRunSpec,
    FactorSpec,
    apply_cross_sectional_mean,
    apply_cross_sectional_rank,
    apply_cross_sectional_std,
    apply_cross_sectional_std_sample,
    apply_cross_sectional_zscore,
    apply_cross_sectional_zscore_population,
    evaluate_factor,
    evaluate_factor_batch,
    evaluate_factor_expression,
)
from factor_kernel.factors.expr import evaluator as evaluator_module
from factor_kernel.factors.expr.capabilities import NUMERIC_BACKEND_CAPABILITIES
from factor_kernel.factors.panel import PanelValue


@pytest.fixture(autouse=True)
def _fixed_instrument_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """The provider fakes here serve a fixed instrument set with no membership spans.

    Membership-aware provider behaviour is pinned in ``test_node_definedness.py``.
    """

    def universe(run_spec: FactorRunSpec, state=None):
        empty = QlibMarketUniverse(
            run_spec.market,
            str(run_spec.start_time),
            str(run_spec.end_time),
            pd.DatetimeIndex([]),
            {},
        )
        return empty, None

    monkeypatch.setattr(evaluator_module, "_provider_universe", universe)


def _run_spec() -> FactorRunSpec:
    return FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-03",
    )


def _value_frame(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]),
            "instrument": ["AAA", "BBB", "AAA", "BBB"],
            "value": values,
        }
    )


def _value_frame_3d(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-03",
                ]
            ),
            "instrument": ["AAA", "BBB", "AAA", "BBB", "AAA", "BBB"],
            "value": values,
        }
    )


def _fake_qlib_evaluator(expression: str, _: FactorRunSpec) -> pd.DataFrame:
    frames = {
        "$close": _value_frame([1.0, 2.0, 4.0, 8.0]),
        "$volume": _value_frame([10.0, 20.0, 30.0, 40.0]),
        "Mean($close, 5)": _value_frame([1.0, 2.0, 4.0, 8.0]),
    }
    if expression not in frames:
        raise KeyError(expression)
    return frames[expression]


def _assert_batch_matches_single_factor_results(
    specs: list[FactorSpec],
    run_spec: FactorRunSpec,
    qlib_evaluator: Callable[[str, FactorRunSpec], pd.DataFrame],
) -> None:
    expected = [evaluate_factor(spec, run_spec, qlib_evaluator=qlib_evaluator) for spec in specs]
    actual = evaluate_factor_batch(specs, run_spec, qlib_evaluator=qlib_evaluator)

    assert len(actual.results) == len(expected)
    for expected_result, actual_result in zip(expected, actual.results, strict=True):
        assert actual_result.spec == expected_result.spec
        assert actual_result.status == expected_result.status
        assert actual_result.error == expected_result.error
        if expected_result.panel is None:
            assert actual_result.panel is None
        else:
            assert actual_result.panel is not None
            pd.testing.assert_frame_equal(actual_result.panel, expected_result.panel)
    assert actual.stats["frame_node_cache_resident_bytes"] == 0
    assert actual.stats["matrix_node_cache_resident_bytes"] == 0


def test_apply_cross_sectional_rank() -> None:
    ranked = apply_cross_sectional_rank(_value_frame([1.0, 2.0, 4.0, 8.0]))

    assert ranked["value"].tolist() == [0.5, 1.0, 0.5, 1.0]


def test_apply_cross_sectional_zscore_uses_sample_std_and_preserves_degenerate_nan() -> None:
    zscored = apply_cross_sectional_zscore(_value_frame([1.0, 3.0, 2.0, 2.0]))

    assert zscored["value"].iloc[:2].tolist() == pytest.approx([-(2**-0.5), 2**-0.5])
    assert zscored["value"].iloc[2:].isna().all()


def test_apply_cross_sectional_zscore_population_is_explicit_variant() -> None:
    zscored = apply_cross_sectional_zscore_population(_value_frame([1.0, 3.0, 2.0, 2.0]))

    assert zscored["value"].iloc[:2].tolist() == [-1.0, 1.0]
    assert zscored["value"].iloc[2:].isna().all()


@pytest.mark.parametrize(
    "apply",
    [apply_cross_sectional_zscore, apply_cross_sectional_zscore_population],
)
def test_cross_sectional_zscore_masks_constant_groups_before_parent_evaluation(apply) -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02"] * 3),
            "instrument": ["AAA", "BBB", "CCC"],
            # mean is not bit-exactly equal to this decimal float for n=3.
            "value": [179.55, 179.55, 179.55],
        }
    )

    out = apply(frame)

    assert out["value"].isna().all()


def test_cross_sectional_zscore_does_not_leak_infinity_into_nested_rank() -> None:
    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02"] * 3),
                "instrument": ["AAA", "BBB", "CCC"],
                "value": [179.55, 179.55, 179.55],
            }
        )

    out = evaluate_factor_expression("RANK(ZSCORE($close))", _run_spec(), qlib_evaluator=_backend)

    assert out["value"].isna().all()


def test_evaluate_factor_expression_routes_cross_sectional_zscore_variants() -> None:
    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return _value_frame([1.0, 3.0, 2.0, 2.0])

    default = evaluate_factor_expression("ZSCORE($close)", _run_spec(), qlib_evaluator=_backend)
    sample = evaluate_factor_expression(
        "ZSCORE_SAMPLE($close)", _run_spec(), qlib_evaluator=_backend
    )
    population = evaluate_factor_expression(
        "ZSCORE_POPULATION($close)", _run_spec(), qlib_evaluator=_backend
    )

    assert default["value"].iloc[:2].tolist() == pytest.approx([-(2**-0.5), 2**-0.5])
    pd.testing.assert_frame_equal(default, sample)
    assert population["value"].iloc[:2].tolist() == [-1.0, 1.0]
    assert default["value"].iloc[2:].isna().all()
    assert population["value"].iloc[2:].isna().all()


def test_cross_sectional_materializer_uses_capability_handler_alias(monkeypatch) -> None:
    received: list[int] = []
    original = evaluator_module.matrix_cross_sectional_zscore

    def _recording_apply(source: PanelValue, *, ddof: int = 1) -> PanelValue:
        received.append(ddof)
        return original(source, ddof=ddof)

    monkeypatch.setattr(evaluator_module, "matrix_cross_sectional_zscore", _recording_apply)
    evaluate_factor_expression("ZSCORE($close)", _run_spec(), qlib_evaluator=_fake_qlib_evaluator)

    assert received == [1]


def test_hybrid_provider_window_requests_plan_lookback_and_crops_public_output() -> None:
    received_specs: list[FactorRunSpec] = []
    dates = pd.date_range("2023-12-26", "2024-01-03", freq="B")

    def _backend(expression: str, spec: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        received_specs.append(spec)
        return pd.DataFrame(
            {
                "datetime": list(dates) * 2,
                "instrument": ["AAA"] * len(dates) + ["BBB"] * len(dates),
                "value": list(range(len(dates))) + list(range(10, 10 + len(dates))),
            }
        )

    out = evaluate_factor_expression(
        "TS_MEAN(RANK($close), 5)", _run_spec(), qlib_evaluator=_backend
    )

    # Injected evaluators do not expose an exchange calendar.  The fallback
    # intentionally over-fetches calendar days so holidays cannot erase the
    # four required prior observations.
    assert received_specs[0].start_time == "2023-12-10"
    assert out["datetime"].min() == pd.Timestamp("2024-01-01")
    assert out["datetime"].max() == pd.Timestamp("2024-01-03")


def test_injected_hybrid_window_overfetches_across_exchange_holiday() -> None:
    received_specs: list[FactorRunSpec] = []
    dates = pd.to_datetime(["2024-09-30", "2024-10-08", "2024-10-09", "2024-10-10"])
    run_spec = replace(_run_spec(), start_time="2024-10-08", end_time="2024-10-10")

    def _backend(expression: str, spec: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        received_specs.append(spec)
        return pd.DataFrame(
            {
                "datetime": list(dates) * 2,
                "instrument": ["AAA"] * len(dates) + ["BBB"] * len(dates),
                "value": [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
            }
        )

    out = evaluate_factor_expression("TS_MEAN(RANK($close), 5)", run_spec, qlib_evaluator=_backend)

    # Four BDays before 10-08 would land inside the 10-01..07 closure.  The
    # injected path has no calendar API, so it must request a safe buffer.
    assert received_specs[0].start_time == "2024-09-16"
    assert out["datetime"].tolist() == [
        pd.Timestamp("2024-10-08"),
        pd.Timestamp("2024-10-08"),
        pd.Timestamp("2024-10-09"),
        pd.Timestamp("2024-10-09"),
        pd.Timestamp("2024-10-10"),
        pd.Timestamp("2024-10-10"),
    ]


def test_injected_hybrid_window_uses_conservative_long_window_buffer() -> None:
    received_specs: list[FactorRunSpec] = []
    run_spec = replace(_run_spec(), start_time="2025-02-10", end_time="2025-02-11")

    def _backend(expression: str, spec: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        received_specs.append(spec)
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2025-02-10", "2025-02-11"] * 2),
                "instrument": ["AAA", "AAA", "BBB", "BBB"],
                "value": [1.0, 2.0, 10.0, 20.0],
            }
        )

    evaluate_factor_expression("TS_MEAN(RANK($close), 250)", run_spec, qlib_evaluator=_backend)

    # 8/5 plus a 15-day holiday allowance remains above the empirically
    # observed A-share calendar-day/trading-day ratio for long windows.
    assert pd.Timestamp(run_spec.start_time) - pd.Timestamp(received_specs[0].start_time) == (
        pd.Timedelta(days=414)
    )


def test_provider_history_start_uses_exchange_calendar_not_weekday_arithmetic(monkeypatch) -> None:
    class _Calendar:
        @staticmethod
        def calendar(**_: object) -> list[str]:
            # 2024-10-01 through 07 is the National Day closure; a weekday
            # offset from 08 would incorrectly land inside that closure.
            return ["2024-09-26", "2024-09-27", "2024-09-30"]

    import qlib.data

    monkeypatch.setattr(evaluator_module, "init_qlib", lambda **_: None)
    monkeypatch.setattr(qlib.data, "D", _Calendar)

    run_spec = replace(_run_spec(), start_time="2024-10-08")
    assert evaluator_module._provider_history_start_time(run_spec, 3) == "2024-09-26"


def test_provider_history_start_clamps_when_calendar_has_no_prior_data(monkeypatch) -> None:
    class _Calendar:
        @staticmethod
        def calendar(**_: object) -> list[str]:
            return []

    import qlib.data

    monkeypatch.setattr(evaluator_module, "init_qlib", lambda **_: None)
    monkeypatch.setattr(qlib.data, "D", _Calendar)

    assert evaluator_module._provider_history_start_time(_run_spec(), 5) == "2024-01-01"


def test_apply_cross_sectional_mean_and_std() -> None:
    meaned = apply_cross_sectional_mean(_value_frame([1.0, 3.0, 2.0, 6.0]))
    population = apply_cross_sectional_std(_value_frame([1.0, 3.0, 2.0, 6.0]))
    sample = apply_cross_sectional_std_sample(_value_frame([1.0, 3.0, 2.0, 6.0]))

    assert meaned["value"].tolist() == [2.0, 2.0, 4.0, 4.0]
    assert population["value"].tolist() == [1.0, 1.0, 2.0, 2.0]
    assert sample["value"].tolist() == pytest.approx([2**0.5, 2**0.5, 2 * (2**0.5), 2 * (2**0.5)])


def test_evaluate_factor_expression_routes_cross_sectional_std_variants() -> None:
    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return _value_frame([1.0, 3.0, 2.0, 6.0])

    default = evaluate_factor_expression("CS_STD($close)", _run_spec(), qlib_evaluator=_backend)
    sample = evaluate_factor_expression(
        "CS_STD_SAMPLE($close)", _run_spec(), qlib_evaluator=_backend
    )
    population = evaluate_factor_expression(
        "CS_STD_POPULATION($close)", _run_spec(), qlib_evaluator=_backend
    )

    assert default["value"].tolist() == pytest.approx([2**0.5, 2**0.5, 2 * (2**0.5), 2 * (2**0.5)])
    pd.testing.assert_frame_equal(default, sample)
    assert population["value"].tolist() == [1.0, 1.0, 2.0, 2.0]


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_evaluate_factor_expression_routes_cross_sectional_quantile(
    execution_backend: str,
) -> None:
    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return _value_frame([1.0, 3.0, 2.0, 6.0])

    run_spec = replace(_run_spec(), execution_backend=execution_backend)
    result = evaluate_factor_expression(
        "CS_QUANTILE($close, 0.25)",
        run_spec,
        qlib_evaluator=_backend,
    )

    assert result["value"].tolist() == [1.5, 1.5, 3.0, 3.0]


@pytest.mark.parametrize("operator", ["TS_SLOPE", "TS_RSQUARE", "TS_RESI"])
def test_evaluate_factor_expression_materializes_issue225_time_regression(operator: str) -> None:
    run_spec = replace(
        _run_spec(),
        execution_backend="numpy",
        history_policy="instrument_observation_continuity",
        history_start_time="2023-12-01",
    )

    result = evaluate_factor_expression(
        f"{operator}($close, 2)",
        run_spec,
        qlib_evaluator=_fake_qlib_evaluator,
    )

    assert len(result) == 4
    assert result["value"].iloc[2:].notna().all()


@pytest.mark.parametrize(
    "symbol",
    [
        "_evaluate_plan_node",
        "_evaluate_plan_node_uncached",
        "_FRAME_MATERIALIZER_HANDLERS",
        "_merge_value_frames",
        "_normalize_value_frame",
    ],
)
def test_legacy_frame_evaluator_symbols_are_removed(symbol: str) -> None:
    assert not hasattr(evaluator_module, symbol)


def test_batch_state_has_only_the_panel_node_cache() -> None:
    fields = evaluator_module._BatchEvaluationState.__dataclass_fields__

    assert "node_values" in fields
    assert "node_value_bytes" in fields
    assert "frame_node_values" not in fields
    assert "frame_node_value_bytes" not in fields


def test_declared_panel_handlers_are_implemented_once() -> None:
    """Every panel capability dispatches through the shared handler registry."""
    declared = frozenset(
        capability.handler_key
        for capability in NUMERIC_BACKEND_CAPABILITIES
        if capability.value_contract == "panel"
    )

    assert frozenset(evaluator_module._PANEL_MATERIALIZER_HANDLERS) == declared


def test_evaluate_factor_expression_handles_cross_sectional_mixed_expression() -> None:
    out = evaluate_factor_expression(
        "RANK($close) - RANK($volume)",
        _run_spec(),
        qlib_evaluator=_fake_qlib_evaluator,
    )

    assert out["value"].tolist() == [0.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    "expression", ["rank($close)", "Zscore($close)", "ts_mean(rank($close), 2)"]
)
def test_evaluate_factor_expression_normalizes_registered_operator_casing(expression: str) -> None:
    out = evaluate_factor_expression(expression, _run_spec(), qlib_evaluator=_fake_qlib_evaluator)

    assert len(out) == 4


def test_qlib_rolling_extreme_alias_does_not_become_canonical_elementwise_extreme() -> None:
    qlib_spelling = evaluate_factor_expression(
        "Max(RANK($close), 2)", _run_spec(), qlib_evaluator=_fake_qlib_evaluator
    )
    canonical_rolling = evaluate_factor_expression(
        "TS_MAX(RANK($close), 2)", _run_spec(), qlib_evaluator=_fake_qlib_evaluator
    )
    canonical_elementwise = evaluate_factor_expression(
        "MAX(RANK($close), 2)", _run_spec(), qlib_evaluator=_fake_qlib_evaluator
    )

    assert qlib_spelling["value"].equals(canonical_rolling["value"])
    assert not qlib_spelling["value"].equals(canonical_elementwise["value"])


@pytest.mark.parametrize(
    "expression",
    [
        "SUM(RANK($close), 2)",
        "VAR(RANK($close), 2)",
        "MEAN(RANK($close), 2)",
        "STD(RANK($close), 2)",
        "MAX(RANK($close), 0)",
        "MIN(RANK($close), 0)",
        "POW(RANK($close), 2)",
    ],
)
def test_evaluate_factor_expression_materializes_ready_hybrid_operators(
    expression: str,
) -> None:
    """Every ready hybrid operator must execute after RANK creates a frame."""
    out = evaluate_factor_expression(expression, _run_spec(), qlib_evaluator=_fake_qlib_evaluator)

    assert len(out) == 4
    assert out["value"].notna().any()


def test_evaluate_factor_expression_rejects_ambiguous_unary_mean() -> None:
    with pytest.raises(ValueError, match="invalid_operator_arity"):
        evaluate_factor_expression("TS_MEAN($return - MEAN($return), 40)", _run_spec())


def test_evaluate_factor_expression_handles_nested_local_functions() -> None:
    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        # The resolved plan keeps this fully Qlib-compatible subtree as one
        # backend boundary instead of inventing temporary expression strings.
        assert expression == "Power((Abs($close - $open)), 0.5)"
        return _value_frame([2.0, 3.0, 4.0, 5.0])

    out = evaluate_factor_expression(
        "SQRT(ABS($close - $open))",
        _run_spec(),
        qlib_evaluator=_backend,
    )

    assert out["value"].tolist() == [2.0, 3.0, 4.0, 5.0]


def test_evaluate_factor_expression_handles_logical_ternary_after_cross_sectional_calls() -> None:
    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        frames = {
            "$close": _value_frame([1.0, 3.0, 5.0, 2.0]),
            "$open": _value_frame([0.0, 4.0, 2.0, 1.0]),
            "$volume": _value_frame([20.0, 5.0, 10.0, 30.0]),
        }
        return frames[expression]

    out = evaluate_factor_expression(
        "(($close > $open) && ($volume > 10)) ? (RANK($close)) : (ZSCORE($close))",
        _run_spec(),
        qlib_evaluator=_backend,
    )

    assert out["value"].tolist() == pytest.approx([0.5, 2**-0.5, 2**-0.5, 0.5])


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_function_style_syntax_matches_canonical_execution(execution_backend: str) -> None:
    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        frames = {
            "$close": _value_frame([1.0, 3.0, 4.0, 8.0]),
            "$open": _value_frame([2.0, 2.0, 5.0, 1.0]),
            "($close) + ($open)": _value_frame([3.0, 5.0, 9.0, 9.0]),
            "($close) - ($open)": _value_frame([-1.0, 1.0, -1.0, 7.0]),
            "($close + $open)": _value_frame([3.0, 5.0, 9.0, 9.0]),
            "($close - $open)": _value_frame([-1.0, 1.0, -1.0, 7.0]),
            "$close + $open": _value_frame([3.0, 5.0, 9.0, 9.0]),
            "$close - $open": _value_frame([-1.0, 1.0, -1.0, 7.0]),
        }
        return frames[expression]

    run_spec = replace(_run_spec(), execution_backend=execution_backend)
    function_style = evaluate_factor_expression(
        "WHERE(AND(GT($close, $open), NE($close, 2)), ADD($close, $open), SUBTRACT($close, $open))",
        run_spec,
        qlib_evaluator=_backend,
    )
    canonical = evaluate_factor_expression(
        "(($close > $open) && ($close != 2)) ? ($close + $open) : ($close - $open)",
        run_spec,
        qlib_evaluator=_backend,
    )

    pd.testing.assert_frame_equal(function_style, canonical)


def test_evaluate_factor_expression_normalizes_single_logical_alias_for_hybrid_condition() -> None:
    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        frames = {
            "$close": _value_frame([1.0, 3.0, 5.0, 2.0]),
            "$open": _value_frame([0.0, 4.0, 2.0, 1.0]),
            "$volume": _value_frame([20.0, 5.0, 10.0, 30.0]),
        }
        return frames[expression]

    single_alias = evaluate_factor_expression(
        "((RANK($close) > 0.5) & ($volume > 10)) ? ($close) : ($open)",
        _run_spec(),
        qlib_evaluator=_backend,
    )
    canonical_alias = evaluate_factor_expression(
        "((RANK($close) > 0.5) && ($volume > 10)) ? ($close) : ($open)",
        _run_spec(),
        qlib_evaluator=_backend,
    )

    pd.testing.assert_frame_equal(single_alias, canonical_alias)


def test_evaluate_factor_expression_handles_unary_not_for_hybrid_condition() -> None:
    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        frames = {
            "$close": _value_frame([1.0, 3.0, 5.0, 2.0]),
            "$open": _value_frame([0.0, 4.0, 2.0, 1.0]),
        }
        return frames[expression]

    out = evaluate_factor_expression(
        "!(RANK($close) > 0.5) ? ($close) : ($open)",
        _run_spec(),
        qlib_evaluator=_backend,
    )

    assert out["value"].tolist() == [1.0, 4.0, 2.0, 2.0]


@pytest.mark.parametrize(
    ("expression", "parenthesized", "expected"),
    [
        (
            "!($close > $open) && ($volume > 10)",
            "((!($close > $open)) && ($volume > 10))",
            [0.0, 4.0, 2.0, 1.0],
        ),
        (
            "!($close > $open) || ($volume > 10)",
            "((!($close > $open)) || ($volume > 10))",
            [1.0, 3.0, 2.0, 2.0],
        ),
        (
            "!!($close > $open)",
            "!!($close > $open)",
            [1.0, 4.0, 5.0, 2.0],
        ),
        (
            "!(($close > $open) && ($volume > 10))",
            "!(($close > $open) && ($volume > 10))",
            [0.0, 3.0, 5.0, 1.0],
        ),
    ],
)
def test_evaluate_factor_expression_respects_unary_not_precedence_in_hybrid_conditions(
    expression: str,
    parenthesized: str,
    expected: list[float],
) -> None:
    def _backend(raw: str, _: FactorRunSpec) -> pd.DataFrame:
        frames = {
            "$close": _value_frame([1.0, 3.0, 5.0, 2.0]),
            "$open": _value_frame([0.0, 4.0, 2.0, 1.0]),
            "$volume": _value_frame([20.0, 5.0, 8.0, 30.0]),
        }
        return frames[raw]

    raw = f"({expression}) ? ($close) : ($open)"
    explicit = f"({parenthesized}) ? ($close) : ($open)"
    out = evaluate_factor_expression(raw, _run_spec(), qlib_evaluator=_backend)
    expected_out = evaluate_factor_expression(explicit, _run_spec(), qlib_evaluator=_backend)

    assert out["value"].tolist() == expected
    pd.testing.assert_frame_equal(out, expected_out)


def test_evaluate_factor_expression_respects_unary_not_precedence_after_rank_materialization() -> (
    None
):
    def _backend(raw: str, _: FactorRunSpec) -> pd.DataFrame:
        frames = {
            "$close": _value_frame([1.0, 3.0, 5.0, 2.0]),
            "$open": _value_frame([0.0, 4.0, 2.0, 1.0]),
            "$volume": _value_frame([20.0, 5.0, 8.0, 30.0]),
        }
        return frames[raw]

    raw = "(!(RANK($close) > 0.5) && ($volume > 10)) ? ($close) : ($open)"
    explicit = "((!(RANK($close) > 0.5)) && ($volume > 10)) ? ($close) : ($open)"
    out = evaluate_factor_expression(raw, _run_spec(), qlib_evaluator=_backend)
    expected_out = evaluate_factor_expression(explicit, _run_spec(), qlib_evaluator=_backend)

    assert out["value"].tolist() == [1.0, 4.0, 2.0, 2.0]
    pd.testing.assert_frame_equal(out, expected_out)


def test_evaluate_factor_expression_handles_ternary_over_nested_window_comparison() -> None:
    """Regression for internal #93: a window call nested inside a logical comparison inside a ternary."""

    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        frames = {
            "$close": _value_frame([1.0, 3.0, 5.0, 2.0]),
            "$open": _value_frame([0.0, 4.0, 2.0, 1.0]),
            "$volume": _value_frame([20.0, 5.0, 30.0, 5.0]),
            "Mean($volume, 20)": _value_frame([10.0, 10.0, 10.0, 10.0]),
        }
        return frames[expression]

    out = evaluate_factor_expression(
        "(($close > $open) && ($volume > TS_MEAN($volume, 20)))"
        " ? (RANK($close)) : (ZSCORE($close))",
        _run_spec(),
        qlib_evaluator=_backend,
    )

    # Rows 0/2 satisfy both comparisons and take RANK; rows 1/3 fall through to ZSCORE.
    assert out["value"].tolist() == pytest.approx([0.5, 2**-0.5, 1.0, -(2**-0.5)])


def test_evaluate_factor_expression_broadcasts_numeric_nan_sentinel_in_ternary() -> None:
    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        frames = {
            "$close": _value_frame([2.0, 1.0, 2.0, 1.0]),
            "$open": _value_frame([1.0, 2.0, 1.0, 2.0]),
        }
        return frames[expression]

    out = evaluate_factor_expression(
        "($close > $open) ? 1 : DIVIDE(0.0, 0.0)",
        _run_spec(),
        qlib_evaluator=_backend,
    )

    assert out["value"].iloc[0] == 1.0
    assert pd.isna(out["value"].iloc[1])
    assert out["value"].iloc[2] == 1.0
    assert pd.isna(out["value"].iloc[3])


def test_evaluate_factor_expression_handles_scalar_and_scientific_literals() -> None:
    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        if expression == "$volume / ($volume + 1e-8)":
            return _value_frame([1.0, 2.0, 3.0, 4.0])
        if expression == "(0 - (1)) * Mean($volume, 20)":
            return _value_frame([-2.0, -2.0, -2.0, -2.0])
        raise KeyError(expression)

    out = evaluate_factor_expression(
        "-1 * Mean($volume, 20) * RANK($volume / ($volume + 1e-8))",
        _run_spec(),
        qlib_evaluator=_backend,
    )

    assert out["value"].tolist() == [-1.0, -2.0, -1.0, -2.0]


def test_evaluate_factor_expression_does_not_treat_ts_zscore_as_cross_sectional() -> None:
    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression.startswith("(($volume) - Mean(($volume), 20)) / Std(($volume), 20)")
        assert "1e-12" not in expression
        return _value_frame([1.0, 2.0, 3.0, 4.0])

    out = evaluate_factor_expression(
        "TS_ZSCORE($volume, 20)",
        _run_spec(),
        qlib_evaluator=_backend,
    )

    assert out["value"].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_evaluate_factor_expression_preserves_qlib_elementwise_extreme_semantics() -> None:
    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "Greater(($close / Ref($close, 1) - 1), 0)"
        return _value_frame([float("nan"), 0.2, 0.0, 0.1])

    out = evaluate_factor_expression(
        "MAX($return, 0)",
        _run_spec(),
        qlib_evaluator=_backend,
    )

    assert pd.isna(out["value"].iloc[0])
    assert out["value"].iloc[1:].tolist() == [0.2, 0.0, 0.1]


@pytest.mark.parametrize(
    "expression,reason_code",
    [
        ("TS_QUANTILE_FULL_DOMAIN($close, 0.5)", "planned_operator"),
        ("SEQUENCE(3)", "planned_operator"),
        ("ABS(SEQUENCE(3))", "planned_operator"),
    ],
)
def test_evaluate_factor_expression_blocks_planned_native_operators(
    expression: str,
    reason_code: str,
) -> None:
    with pytest.raises(ValueError, match=reason_code):
        evaluate_factor_expression(expression, _run_spec(), qlib_evaluator=_fake_qlib_evaluator)


def test_evaluate_factor_blocks_planned_multivariate_regression_residual() -> None:
    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        raise AssertionError(f"planned regression should not be evaluated: {expression}")

    result = evaluate_factor(
        FactorSpec(
            "factor_001",
            "regression_residual",
            "REGRESSION_RESIDUAL($close, $open, $high, $low, 3)",
        ),
        _run_spec(),
        qlib_evaluator=_backend,
    )

    assert result.status == "planned_operator"
    assert result.error is not None
    assert "REGRESSION_RESIDUAL" in result.error


def test_evaluate_factor_returns_formal_panel() -> None:
    spec = FactorSpec("factor_001", "CloseRank", "RANK($close)")

    result = evaluate_factor(spec, _run_spec(), qlib_evaluator=_fake_qlib_evaluator)

    assert result.status == "success"
    assert result.panel is not None
    assert result.panel.columns.tolist() == [
        "datetime",
        "instrument",
        "factor_id",
        "factor_name",
        "factor_value",
    ]
    assert result.panel["factor_id"].unique().tolist() == ["factor_001"]
    assert result.stats["num_rows"] == 4


def test_evaluate_factor_uses_factor_spec_expression_language() -> None:
    received: list[str] = []

    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        received.append(expression)
        return _value_frame([1.0, 2.0, 3.0, 4.0])

    result = evaluate_factor(
        FactorSpec(
            "factor_001",
            "qlib_ref",
            "Ref($close, 1)",
            metadata={"expression_language": "qlib"},
        ),
        _run_spec(),
        qlib_evaluator=_backend,
    )

    assert result.status == "success"
    assert received == ["Ref($close, 1)"]
    assert result.stats["execution_plan"]["expression_language"] == "qlib"


def test_evaluate_factor_reports_the_normalized_expression_cache_key(tmp_path) -> None:
    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        return {
            "($close) / ($open)": _value_frame([1.0, 2.0, 2.0, 2.0]),
        }[expression]

    run_spec = _run_spec()
    spec = FactorSpec("factor_001", "ratio", "DIVIDE($close, $open)")
    prepared = evaluator_module._prepare_factor_evaluation(
        spec,
        run_spec,
        registry=evaluator_module.DEFAULT_OPERATOR_REGISTRY,
        source_profile=None,
    )
    assert prepared.resolved_plan is not None
    missing_semantics_contract = evaluator_module._execution_missing_semantics_contract(
        prepared.resolved_plan.root
    )
    result = evaluate_factor(spec, run_spec, qlib_evaluator=_backend, cache_dir=tmp_path)
    normalized = result.stats["execution_plan"]["normalized_expression"]

    assert result.status == "success"
    assert result.stats["cache_key"] == evaluator_module._expression_cache_key(
        normalized,
        run_spec,
        expression_language="canonical",
        missing_semantics_contract=missing_semantics_contract,
    )
    assert result.stats["cache_key"] != evaluator_module._expression_cache_key(
        spec.expression,
        run_spec,
        expression_language="canonical",
        missing_semantics_contract=missing_semantics_contract,
    )


def test_batch_node_signature_isolated_by_missing_semantics_contract() -> None:
    prepared = evaluator_module._prepare_factor_evaluation(
        FactorSpec("factor_001", "mean", "TS_MEAN($close, 2)"),
        _run_spec(),
        registry=evaluator_module.DEFAULT_OPERATOR_REGISTRY,
        source_profile=None,
    )
    assert prepared.resolved_plan is not None
    root = prepared.resolved_plan.root
    assert root.missing_semantics is not None
    changed = replace(
        root,
        missing_semantics=replace(root.missing_semantics, output="require_current"),
    )

    assert evaluator_module._execution_node_signature(root) != (
        evaluator_module._execution_node_signature(changed)
    )


def test_expression_cache_key_isolated_by_missing_semantics_contract() -> None:
    expression = "TS_MEAN($close, 2)"
    run_spec = _run_spec()
    emit_reduction = {
        "operator": "TS_MEAN",
        "missing_semantics": {"output": "emit_reduction"},
        "children": [],
    }
    require_current = {
        "operator": "TS_MEAN",
        "missing_semantics": {"output": "require_current"},
        "children": [],
    }

    assert evaluator_module._expression_cache_key(
        expression,
        run_spec,
        missing_semantics_contract=emit_reduction,
    ) != evaluator_module._expression_cache_key(
        expression,
        run_spec,
        missing_semantics_contract=require_current,
    )


def test_expression_cache_key_isolated_from_pre_constant_division_semantics(
    monkeypatch, tmp_path
) -> None:
    expression = "$close"
    run_spec = _run_spec()
    current_key = evaluator_module._expression_cache_key(expression, run_spec)
    current_path = evaluator_module._expression_cache_path(
        expression, run_spec, tmp_path, expression_language="canonical"
    )
    monkeypatch.setattr(evaluator_module, "_FACTOR_EVALUATOR_CACHE_VERSION", "factor_evaluator_v5")
    previous_key = evaluator_module._expression_cache_key(expression, run_spec)
    previous_path = evaluator_module._expression_cache_path(
        expression, run_spec, tmp_path, expression_language="canonical"
    )

    assert current_key != previous_key
    assert current_path != previous_path


def test_expression_cache_key_isolated_from_pre_fp64_value_boundary(monkeypatch, tmp_path) -> None:
    expression = "$close"
    run_spec = _run_spec()
    current_key = evaluator_module._expression_cache_key(expression, run_spec)
    current_path = evaluator_module._expression_cache_path(
        expression, run_spec, tmp_path, expression_language="canonical"
    )
    monkeypatch.setattr(evaluator_module, "_FACTOR_EVALUATOR_CACHE_VERSION", "factor_evaluator_v4")
    pre_fp64_key = evaluator_module._expression_cache_key(expression, run_spec)
    pre_fp64_path = evaluator_module._expression_cache_path(
        expression, run_spec, tmp_path, expression_language="canonical"
    )

    assert current_key != pre_fp64_key
    assert current_path != pre_fp64_path


def test_evaluate_factor_materializes_lag_after_hybrid_child() -> None:
    result = evaluate_factor(
        FactorSpec("factor_001", "delayed_rank", "DELAY(RANK($close), 1)"),
        _run_spec(),
        qlib_evaluator=_fake_qlib_evaluator,
    )

    assert result.status == "success"
    assert result.panel is not None
    assert result.panel["factor_value"].isna().tolist() == [True, True, False, False]
    assert result.panel["factor_value"].dropna().tolist() == [0.5, 1.0]


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("DELAY(RANK($close), 0)", [0.5, 1.0, 0.5, 1.0]),
        ("DELTA(RANK($close), 0)", [0.0, 0.0, 0.0, 0.0]),
    ],
)
def test_evaluate_factor_normalizes_zero_lag_before_hybrid_execution(
    expression: str,
    expected: list[float],
) -> None:
    result = evaluate_factor(
        FactorSpec("factor_001", "zero_lag_rank", expression),
        _run_spec(),
        qlib_evaluator=_fake_qlib_evaluator,
    )

    assert result.status == "success"
    assert result.panel is not None
    assert result.panel["factor_value"].tolist() == expected


def test_evaluate_factor_reports_unknown_operator_without_calling_backend() -> None:
    spec = FactorSpec("factor_001", "Bad", "CUSTOM_OP($close, 20)")

    result = evaluate_factor(spec, _run_spec(), qlib_evaluator=_fake_qlib_evaluator)

    assert result.status == "unknown_operator"
    assert result.error is not None
    assert "CUSTOM_OP" in result.error
    assert result.panel is None


def test_evaluate_factor_batch_continues_on_error() -> None:
    specs = [
        FactorSpec("factor_001", "Ok", "RANK($close)"),
        FactorSpec("factor_002", "Bad", "TS_MAD($close, 20)"),
    ]

    result = evaluate_factor_batch(specs, _run_spec(), qlib_evaluator=_fake_qlib_evaluator)

    assert result.success_count == 1
    assert result.failure_count == 1


def test_evaluate_factor_batch_shares_exact_provider_leaf_and_preserves_results() -> None:
    specs = [
        FactorSpec("factor_001", "Rank", "RANK($close)"),
        FactorSpec("factor_002", "Zscore", "ZSCORE($close)"),
        FactorSpec("factor_003", "Cross-sectional std", "CS_STD($close)"),
        FactorSpec("factor_004", "Second rank", "RANK($close)"),
    ]
    calls: list[tuple[str, str]] = []

    def counting_qlib(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
        calls.append((expression, run_spec.start_time))
        return _fake_qlib_evaluator(expression, run_spec)

    expected = [evaluate_factor(spec, _run_spec(), qlib_evaluator=counting_qlib) for spec in specs]
    assert calls == [("$close", "2024-01-01")] * len(specs)

    calls.clear()
    actual = evaluate_factor_batch(specs, _run_spec(), qlib_evaluator=counting_qlib)

    assert calls == [("$close", "2024-01-01")]
    assert actual.success_count == len(specs)
    for expected_result, actual_result in zip(expected, actual.results, strict=True):
        assert expected_result.status == actual_result.status == "success"
        assert expected_result.panel is not None
        assert actual_result.panel is not None
        pd.testing.assert_frame_equal(actual_result.panel, expected_result.panel)


def test_evaluate_factor_batch_fuses_distinct_provider_leaves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = [
        FactorSpec("factor_001", "Close rank", "RANK($close)"),
        FactorSpec("factor_002", "Volume rank", "RANK($volume)"),
    ]
    run_spec = replace(
        _run_spec(),
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    calls: list[tuple[tuple[str, ...], str]] = []

    def batch_qlib(
        expressions: list[str],
        provider_run_spec: FactorRunSpec,
        state: object,
    ) -> dict[str, object]:
        calls.append((tuple(expressions), provider_run_spec.start_time))
        return {
            expression: evaluator_module.panel_value_from_long(
                _fake_qlib_evaluator(expression, provider_run_spec),
                interner=state.domain_interner,
            )
            for expression in expressions
        }

    monkeypatch.setattr(evaluator_module, "_evaluate_qlib_panel_values", batch_qlib)
    result = evaluate_factor_batch(specs, run_spec)

    assert result.success_count == len(specs)
    assert calls == [(("$close", "$volume"), "2024-01-01")]
    assert result.stats["provider_scope_groups"] == 1
    assert result.stats["provider_physical_calls"] == 1
    assert result.stats["provider_multi_field_calls"] == 1
    assert result.stats["provider_single_field_calls"] == 0
    assert result.stats["provider_expressions_requested"] == 2
    assert result.stats["provider_expressions_fused"] == 2
    assert result.stats["provider_cache_misses"] == 2
    assert result.stats["provider_cache_hits"] == 0
    assert result.stats["provider_response_bytes"] > 0


def test_batch_provider_prefetches_cold_cache_misses_and_skips_warm_hits(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = [
        FactorSpec("factor_001", "Close rank", "RANK($close)"),
        FactorSpec("factor_002", "Volume rank", "RANK($volume)"),
    ]
    run_spec = replace(
        _run_spec(),
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    calls: list[tuple[str, ...]] = []

    def batch_qlib(
        expressions: list[str],
        provider_run_spec: FactorRunSpec,
        state: object,
    ) -> dict[str, object]:
        calls.append(tuple(expressions))
        return {
            expression: evaluator_module.panel_value_from_long(
                _fake_qlib_evaluator(expression, provider_run_spec),
                interner=state.domain_interner,
            )
            for expression in expressions
        }

    monkeypatch.setattr(evaluator_module, "_evaluate_qlib_panel_values", batch_qlib)

    cold = evaluate_factor_batch(specs, run_spec, cache_dir=tmp_path)

    assert cold.success_count == len(specs)
    assert calls == [("$close", "$volume")]
    assert cold.stats["provider_expressions_requested"] == 2
    assert cold.stats["provider_multi_field_calls"] == 1

    calls.clear()
    warm = evaluate_factor_batch(specs, run_spec, cache_dir=tmp_path)

    assert warm.success_count == len(specs)
    assert calls == []
    assert warm.stats["provider_expressions_requested"] == 0
    assert warm.stats["provider_physical_calls"] == 0
    assert warm.stats["batch_graph_nodes"] == 0


def test_provider_panel_batch_builds_one_shared_factual_domain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03"]),
            "instrument": ["AAA", "BBB", "AAA"],
            "$close": [1.0, float("nan"), 3.0],
            "$volume": [10.0, 20.0, float("nan")],
        }
    )

    def load_features(**_kwargs: object) -> pd.DataFrame:
        return provider_frame.copy()

    monkeypatch.setattr(evaluator_module, "load_qlib_features", load_features)
    state = evaluator_module._BatchEvaluationState()
    values = evaluator_module._evaluate_qlib_panel_values(
        ["$close", "$volume"],
        _run_spec(),
        state,
    )

    assert values["$close"].domain is values["$volume"].domain
    assert values["$close"].domain.observation_mask.sum() == 3
    assert state.provider_domain_builds == 1
    assert state.provider_domain_cache_misses == 1
    assert len(state.domain_interner) == 1
    assert pd.isna(values["$close"].to_long(value_name="value").loc[1, "value"])


def test_numpy_root_stays_panel_native_until_one_public_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    original_to_long = PanelValue.to_long

    def counting_to_long(
        self: PanelValue,
        *,
        value_name: str = "factor_value",
    ) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        return original_to_long(self, value_name=value_name)

    def reject_frame_normalization(_frame: pd.DataFrame) -> pd.DataFrame:
        raise AssertionError("NumPy root must not enter the legacy frame normalization path")

    monkeypatch.setattr(PanelValue, "to_long", counting_to_long)
    monkeypatch.setattr(
        evaluator_module, "_normalize_boundary_value_frame", reject_frame_normalization
    )
    run_spec = replace(_run_spec(), execution_backend="numpy")

    actual = evaluate_factor_expression(
        "RANK($close)",
        run_spec,
        qlib_evaluator=_fake_qlib_evaluator,
    )

    assert calls == 1
    assert actual.columns.tolist() == ["datetime", "instrument", "value"]


@pytest.mark.parametrize(
    ("panel_alignment", "expected_dates", "expected_values"),
    [
        ("outer_union", ["2024-01-01", "2024-01-02", "2024-01-03"], [None, 2.0, None]),
        ("inner_intersection", ["2024-01-02"], [2.0]),
    ],
)
def test_numpy_binary_aligns_distinct_factual_domains_by_current_policy(
    panel_alignment: str,
    expected_dates: list[str],
    expected_values: list[float | None],
) -> None:
    frames = {
        "$close": pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                "instrument": ["AAA", "AAA"],
                "value": [1.0, 2.0],
            }
        ),
        "$open": pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                "instrument": ["AAA", "AAA"],
                "value": [20.0, 30.0],
            }
        ),
    }

    def distinct_domains(expression: str, _run_spec: FactorRunSpec) -> pd.DataFrame:
        return frames[expression].copy()

    policy = replace(FactorEvaluationPolicy(), panel_alignment=panel_alignment)
    run_spec = replace(
        _run_spec(),
        start_time="2024-01-01",
        execution_backend="numpy",
        evaluation_policy=policy,
    )
    actual = evaluate_factor_expression(
        "RANK($close) + RANK($open)",
        run_spec,
        qlib_evaluator=distinct_domains,
    )

    assert actual["datetime"].tolist() == [pd.Timestamp(value) for value in expected_dates]
    assert actual["instrument"].tolist() == ["AAA"] * len(expected_dates)
    expected = pd.Series(expected_values, dtype=float)
    pd.testing.assert_series_equal(
        actual["value"].reset_index(drop=True), expected, check_names=False
    )


def test_provider_fusion_skips_runtime_blocked_qlib_roots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = [
        FactorSpec("factor_001", "Close rank", "RANK($close)"),
        FactorSpec("factor_002", "Volume rank", "RANK($volume)"),
        FactorSpec(
            "factor_003",
            "Qlib ref",
            "Ref($close, 1)",
            metadata={"expression_language": "qlib"},
        ),
        FactorSpec(
            "factor_004",
            "Qlib mean",
            "Mean($volume, 5)",
            metadata={"expression_language": "qlib"},
        ),
    ]
    run_spec = replace(
        _run_spec(),
        history_policy="instrument_observation_continuity",
        history_start_time="2023-01-02",
    )
    calls: list[tuple[tuple[str, ...], str]] = []

    def batch_qlib(
        expressions: list[str],
        provider_run_spec: FactorRunSpec,
        state: object,
    ) -> dict[str, object]:
        calls.append((tuple(expressions), provider_run_spec.start_time))
        return {
            expression: evaluator_module.panel_value_from_long(
                _fake_qlib_evaluator(expression, provider_run_spec),
                interner=state.domain_interner,
            )
            for expression in expressions
        }

    monkeypatch.setattr(evaluator_module, "_evaluate_qlib_panel_values", batch_qlib)
    result = evaluate_factor_batch(specs, run_spec)

    assert result.success_count == 2
    assert result.failure_count == 2
    assert calls == [(("$close", "$volume"), "2023-01-02")]
    assert result.stats["provider_scope_groups"] == 1
    assert result.stats["provider_physical_calls"] == 1
    assert result.stats["provider_multi_field_calls"] == 1
    assert result.stats["provider_expressions_requested"] == 2
    for factor_result in result.results[2:]:
        assert factor_result.status == "evaluation_error"
        assert factor_result.error is not None
        assert "history_policy_not_qlib_passthrough_compatible" in factor_result.error


def test_qlib_multi_expression_loader_maps_exact_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wide = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "instrument": ["AAA", "AAA"],
            "$close": [1.0, float("nan")],
            "Ref($close, 1)": [float("nan"), 1.0],
        }
    )
    monkeypatch.setattr(
        evaluator_module,
        "load_qlib_features",
        lambda **_: wide,
    )

    result = evaluator_module._evaluate_qlib_expressions(
        ["$close", "Ref($close, 1)"],
        _run_spec(),
    )

    assert list(result) == ["$close", "Ref($close, 1)"]
    assert result["$close"]["value"].isna().tolist() == [False, True]
    assert result["Ref($close, 1)"]["value"].isna().tolist() == [True, False]


def test_qlib_multi_expression_loader_rejects_ambiguous_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wide = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02"]),
            "instrument": ["AAA"],
            "$close": [1.0],
        }
    )
    monkeypatch.setattr(
        evaluator_module,
        "load_qlib_features",
        lambda **_: wide,
    )

    with pytest.raises(ValueError, match="cannot be mapped exactly"):
        evaluator_module._evaluate_qlib_expressions(
            ["$close", "$volume"],
            _run_spec(),
        )


def test_evaluate_factor_batch_isolates_failed_fused_expression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = [
        FactorSpec("factor_001", "Close rank", "RANK($close)"),
        FactorSpec("factor_002", "Volume rank", "RANK($volume)"),
        FactorSpec("factor_003", "Missing rank", "RANK($missing)"),
    ]
    run_spec = replace(
        _run_spec(),
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    calls: list[tuple[str, ...]] = []

    def batch_qlib(
        expressions: list[str],
        provider_run_spec: FactorRunSpec,
        state: object,
    ) -> dict[str, object]:
        calls.append(tuple(expressions))
        if "$missing" in expressions:
            raise KeyError("$missing")
        return {
            expression: evaluator_module.panel_value_from_long(
                _fake_qlib_evaluator(expression, provider_run_spec),
                interner=state.domain_interner,
            )
            for expression in expressions
        }

    monkeypatch.setattr(evaluator_module, "_evaluate_qlib_panel_values", batch_qlib)
    result = evaluate_factor_batch(specs, run_spec)

    assert result.success_count == 2
    assert result.failure_count == 1
    assert calls == [
        ("$close", "$volume", "$missing"),
        ("$close",),
        ("$volume", "$missing"),
        ("$volume",),
        ("$missing",),
    ]
    assert result.results[2].error is not None
    assert "KeyError" in result.results[2].error
    assert result.stats["provider_physical_calls"] == 5
    assert result.stats["provider_multi_field_calls"] == 2
    assert result.stats["provider_single_field_calls"] == 3
    assert result.stats["provider_split_retry_calls"] == 4
    assert result.stats["provider_single_fallback_calls"] == 3
    assert result.stats["provider_expressions_fused"] == 0
    assert result.stats["provider_cache_misses"] == 2


def test_provider_fusion_keeps_resolved_history_scopes_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = [
        FactorSpec("factor_001", "Short mean", "RANK(TS_MEAN($close, 2))"),
        FactorSpec(
            "factor_002",
            "Mixed lookbacks",
            "RANK(TS_MEAN($close, 2) + TS_MEAN($close, 3))",
        ),
    ]
    run_spec = replace(
        _run_spec(),
        evaluation_policy=FactorEvaluationPolicy(rolling_min_periods="window"),
    )
    calls: list[tuple[str, str]] = []

    monkeypatch.setattr(
        evaluator_module,
        "_provider_history_start_time",
        lambda _run_spec, lookback: f"2023-12-{31 - lookback:02d}",
    )

    def load_features(**kwargs: object) -> pd.DataFrame:
        expression = str(kwargs["fields"][0])
        provider_run_spec = replace(
            run_spec,
            start_time=str(kwargs["start_time"]),
            end_time=str(kwargs["end_time"]),
        )
        calls.append((expression, provider_run_spec.start_time))
        return _fake_qlib_evaluator(expression, provider_run_spec)

    monkeypatch.setattr(evaluator_module, "load_qlib_features", load_features)
    result = evaluate_factor_batch(specs, run_spec)

    assert result.success_count == len(specs)
    assert [expression for expression, _ in calls] == ["$close", "$close"]
    assert calls[0][1] != calls[1][1]
    assert result.stats["provider_scope_groups"] == 2
    assert result.stats["provider_expressions_requested"] == 2
    assert result.stats["provider_physical_calls"] == 2
    assert result.stats["provider_single_field_calls"] == 2
    assert result.stats["provider_multi_field_calls"] == 0


def test_provider_fusion_does_not_prefetch_when_stopping_on_first_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = [
        FactorSpec("factor_001", "Missing rank", "RANK($missing)"),
        FactorSpec("factor_002", "Close rank", "RANK($close)"),
    ]
    run_spec = replace(
        _run_spec(),
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    unary_calls: list[str] = []

    def load_features(**kwargs: object) -> pd.DataFrame:
        expression = str(kwargs["fields"][0])
        provider_run_spec = replace(
            run_spec,
            start_time=str(kwargs["start_time"]),
            end_time=str(kwargs["end_time"]),
        )
        unary_calls.append(expression)
        return _fake_qlib_evaluator(expression, provider_run_spec)

    monkeypatch.setattr(evaluator_module, "load_qlib_features", load_features)
    result = evaluate_factor_batch(
        specs,
        run_spec,
        continue_on_error=False,
    )

    assert len(result.results) == 1
    assert result.failure_count == 1
    assert unary_calls == ["$missing"]
    assert result.stats["provider_scope_groups"] == 0
    assert result.stats["provider_physical_calls"] == 1
    assert result.stats["provider_single_field_calls"] == 1
    assert result.stats["provider_multi_field_calls"] == 0


@pytest.mark.parametrize(
    ("execution_backend", "cache_prefix"),
    [("pandas", "matrix"), ("numpy", "matrix")],
)
def test_evaluate_factor_batch_reuses_structurally_identical_local_subtrees(
    execution_backend: str,
    cache_prefix: str,
) -> None:
    specs = [
        FactorSpec("factor_001", "Rank mean", "RANK(TS_MEAN($close, 2))"),
        FactorSpec("factor_002", "Zscore mean", "ZSCORE(TS_MEAN($close,2))"),
    ]
    run_spec = replace(
        _run_spec(),
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        execution_backend=execution_backend,
    )
    calls: list[str] = []

    def counting_qlib(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
        calls.append(expression)
        return _fake_qlib_evaluator(expression, run_spec)

    expected = [
        evaluate_factor(spec, run_spec, qlib_evaluator=_fake_qlib_evaluator) for spec in specs
    ]
    result = evaluate_factor_batch(specs, run_spec, qlib_evaluator=counting_qlib)

    assert result.success_count == len(specs)
    assert calls == ["$close"]
    for expected_result, actual_result in zip(expected, result.results, strict=True):
        assert expected_result.panel is not None
        assert actual_result.panel is not None
        pd.testing.assert_frame_equal(actual_result.panel, expected_result.panel)
    assert result.stats["shared_node_candidates"] == 1
    assert result.stats[f"{cache_prefix}_node_cache_hits"] == 1
    assert result.stats[f"{cache_prefix}_node_cache_misses"] == 1
    assert result.stats[f"{cache_prefix}_node_cache_entries"] == 0
    assert result.stats[f"{cache_prefix}_node_cache_resident_bytes"] == 0
    peak_resident_bytes = result.stats[f"{cache_prefix}_node_cache_peak_resident_bytes"]
    assert result.stats[f"{cache_prefix}_node_cache_peak_entries"] > 0
    assert peak_resident_bytes > 0
    if execution_backend == "numpy":
        assert result.stats["node_value_cache_hits"] == result.stats["matrix_node_cache_hits"]
        assert result.stats["node_value_cache_misses"] == result.stats["matrix_node_cache_misses"]
        assert result.stats["node_value_cache_entries"] == 0
        assert result.stats["node_value_cache_resident_bytes"] == 0
    other_cache_prefix = "matrix" if cache_prefix == "frame" else "frame"
    assert result.stats[f"{other_cache_prefix}_node_cache_resident_bytes"] == 0
    assert result.stats[f"{other_cache_prefix}_node_cache_peak_resident_bytes"] == 0
    assert result.stats["node_cache_resident_bytes"] == 0
    assert result.stats["node_cache_peak_resident_bytes"] == peak_resident_bytes
    assert result.stats["batch_graph_nodes"] == 4
    assert result.stats["batch_graph_edges"] == 3
    assert result.stats["batch_graph_roots"] == 2
    assert result.stats["batch_graph_executed_nodes"] == 4
    assert result.to_dict()["stats"] == result.stats


def test_generic_pandas_batch_graph_reuses_panel_values_and_releases_residency() -> None:
    specs = [
        FactorSpec("factor_001", "Rank plus", "RANK($close) + 1"),
        FactorSpec("factor_002", "Rank minus", "RANK($close) - 1"),
    ]
    calls: list[str] = []

    def counting_qlib(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
        calls.append(expression)
        return _fake_qlib_evaluator(expression, run_spec)

    result = evaluate_factor_batch(specs, _run_spec(), qlib_evaluator=counting_qlib)

    assert result.success_count == len(specs)
    assert calls == ["$close"]
    assert result.stats["shared_node_candidates"] == 1
    assert result.stats["matrix_node_cache_hits"] == 1
    assert result.stats["matrix_node_cache_misses"] == 1
    assert result.stats["matrix_node_cache_peak_resident_bytes"] > 0
    assert result.stats["matrix_node_cache_resident_bytes"] == 0
    assert result.stats["frame_node_cache_hits"] == 0
    assert result.stats["frame_node_cache_misses"] == 0
    assert result.stats["frame_node_cache_peak_resident_bytes"] == 0
    assert result.stats["frame_node_cache_resident_bytes"] == 0


@pytest.mark.parametrize(
    ("execution_backend", "cache_prefix"),
    [("pandas", "matrix"), ("numpy", "matrix")],
)
def test_lowered_bollinger_roots_share_primitive_batch_nodes(
    execution_backend: str,
    cache_prefix: str,
) -> None:
    specs = [
        FactorSpec("factor_001", "Middle", "BB_MIDDLE($close, 2)"),
        FactorSpec("factor_002", "Upper", "BB_UPPER($close, 2)"),
        FactorSpec("factor_003", "Lower", "BB_LOWER($close, 2)"),
    ]
    run_spec = replace(
        _run_spec(),
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        execution_backend=execution_backend,
    )
    calls: list[str] = []

    def counting_qlib(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
        calls.append(expression)
        return _fake_qlib_evaluator(expression, run_spec)

    result = evaluate_factor_batch(specs, run_spec, qlib_evaluator=counting_qlib)

    assert result.success_count == len(specs)
    assert calls == ["$close"]
    assert result.stats["shared_node_candidates"] == 2
    assert result.stats[f"{cache_prefix}_node_cache_hits"] == 3
    assert result.stats[f"{cache_prefix}_node_cache_misses"] == 2
    assert result.stats["batch_graph_nodes"] == 5
    assert result.stats["batch_graph_edges"] == 6
    assert result.stats["batch_graph_executed_nodes"] == 5
    assert result.stats["node_cache_resident_bytes"] == 0
    assert result.stats[f"{cache_prefix}_node_cache_peak_resident_bytes"] > 0


@pytest.mark.parametrize(
    ("execution_backend", "cache_prefix"),
    [("pandas", "matrix"), ("numpy", "matrix")],
)
def test_batch_graph_counts_consumers_from_unique_parents(
    execution_backend: str,
    cache_prefix: str,
) -> None:
    specs = [
        FactorSpec("factor_001", "Rank abs mean", "RANK(ABS(TS_MEAN($close, 2)))"),
        FactorSpec("factor_002", "Zscore abs mean", "ZSCORE(ABS(TS_MEAN($close, 2)))"),
    ]
    run_spec = replace(
        _run_spec(),
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        execution_backend=execution_backend,
    )

    result = evaluate_factor_batch(specs, run_spec, qlib_evaluator=_fake_qlib_evaluator)

    assert result.success_count == len(specs)
    # ABS has two unique parents.  TS_MEAN has only the one unique ABS parent,
    # even though that parent appears below both factor roots in the source trees.
    assert result.stats["shared_node_candidates"] == 1
    assert result.stats[f"{cache_prefix}_node_cache_hits"] == 1
    assert result.stats[f"{cache_prefix}_node_cache_misses"] == 1
    assert result.stats["batch_graph_nodes"] == 5
    assert result.stats["batch_graph_edges"] == 4
    assert result.stats[f"{cache_prefix}_node_cache_entries"] == 0


@pytest.mark.parametrize(
    "factor_order",
    [
        pytest.param(
            ("sibling", "deep", "repeat", "composite", "root", "alias", "rank", "missing"),
            id="shallow-before-deep-before-repeat",
        ),
        pytest.param(
            ("missing", "rank", "alias", "root", "repeat", "deep", "sibling", "composite"),
            id="reverse-with-failure-first",
        ),
        pytest.param(
            ("root", "missing", "deep", "alias", "sibling", "rank", "repeat", "composite"),
            id="interleaved-consumers-and-failure",
        ),
    ],
)
@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_batch_graph_matches_single_factor_results_across_batch_shapes(
    factor_order: tuple[str, ...],
    execution_backend: str,
) -> None:
    shared_mean = "TS_MEAN($close, 20)"
    factors = {
        "root": FactorSpec("root", "Shared root", shared_mean),
        "alias": FactorSpec("alias", "Shared root alias", shared_mean),
        "rank": FactorSpec("rank", "Shared child", f"RANK({shared_mean})"),
        "sibling": FactorSpec(
            "sibling",
            "Different leaf",
            f"{shared_mean} + TS_MEAN($open, 20)",
        ),
        "deep": FactorSpec("deep", "Longer lookback", f"TS_STD({shared_mean}, 30)"),
        "repeat": FactorSpec(
            "triple",
            "Repeated subtree",
            f"({shared_mean} + {shared_mean}) / ({shared_mean} + 1)",
        ),
        "composite": FactorSpec(
            "composite",
            "Lowered composite",
            "BB_UPPER($close, 20) - BB_LOWER($close, 20)",
        ),
        "missing": FactorSpec("missing", "Failed provider", "RANK($missing)"),
    }
    specs = [factors[name] for name in factor_order]
    run_spec = replace(
        _run_spec(),
        start_time="2024-02-20",
        end_time="2024-03-15",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        execution_backend=execution_backend,
    )
    dates = pd.date_range("2024-01-01", "2024-03-15", freq="D")

    def history_qlib(expression: str, provider_run_spec: FactorRunSpec) -> pd.DataFrame:
        scales = {"$close": 1.0, "$open": 2.0}
        if expression not in scales:
            raise KeyError(expression)
        scale = scales[expression]
        frame = pd.DataFrame(
            {
                "datetime": dates,
                "instrument": "AAA",
                "value": [(index + 1) * scale for index in range(len(dates))],
            }
        )
        return frame.loc[
            frame["datetime"].between(
                pd.Timestamp(provider_run_spec.start_time),
                pd.Timestamp(provider_run_spec.end_time),
            )
        ]

    _assert_batch_matches_single_factor_results(specs, run_spec, history_qlib)


def test_factor_batch_prepares_execution_and_audit_views_once_per_factor(monkeypatch) -> None:
    specs = [
        FactorSpec("factor_001", "Rank", "RANK($close)"),
        FactorSpec("factor_002", "Zscore", "ZSCORE($close)"),
        FactorSpec("factor_003", "Std", "CS_STD($close)"),
    ]
    build_calls: list[str] = []
    analysis_calls: list[str] = []
    build_execution_plan = evaluator_module.build_execution_plan
    analyze_operator_usage = evaluator_module.analyze_operator_usage

    def counting_build(expression: str, **kwargs):
        build_calls.append(expression)
        return build_execution_plan(expression, **kwargs)

    def counting_analysis(expression: str, **kwargs):
        analysis_calls.append(expression)
        return analyze_operator_usage(expression, **kwargs)

    monkeypatch.setattr(evaluator_module, "build_execution_plan", counting_build)
    monkeypatch.setattr(evaluator_module, "analyze_operator_usage", counting_analysis)

    result = evaluate_factor_batch(specs, _run_spec(), qlib_evaluator=_fake_qlib_evaluator)

    assert result.success_count == len(specs)
    assert build_calls == [spec.expression for spec in specs]
    assert len(analysis_calls) == len(specs)


def test_batch_graph_releases_a_shared_factor_root_after_its_last_consumer() -> None:
    specs = [
        FactorSpec("factor_001", "First alias", "RANK(TS_MEAN($close, 2))"),
        FactorSpec("factor_002", "Second alias", "RANK(TS_MEAN($close, 2))"),
    ]
    calls: list[str] = []

    def counting_qlib(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
        calls.append(expression)
        return _fake_qlib_evaluator(expression, run_spec)

    run_spec = replace(
        _run_spec(),
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    result = evaluate_factor_batch(specs, run_spec, qlib_evaluator=counting_qlib)

    assert result.success_count == len(specs)
    assert calls == ["$close"]
    assert result.stats["shared_node_candidates"] == 1
    assert result.stats["matrix_node_cache_hits"] == 1
    assert result.stats["matrix_node_cache_misses"] == 1
    assert result.stats["matrix_node_cache_entries"] == 0
    assert result.stats["matrix_node_cache_resident_bytes"] == 0
    assert result.stats["matrix_node_cache_peak_resident_bytes"] > 0
    assert result.stats["frame_node_cache_hits"] == 0
    assert result.stats["frame_node_cache_misses"] == 0
    assert result.results[0].panel is not None
    assert result.results[1].panel is not None
    pd.testing.assert_frame_equal(
        result.results[0].panel.drop(columns=["factor_id", "factor_name"]),
        result.results[1].panel.drop(columns=["factor_id", "factor_name"]),
    )


def test_evaluate_factor_batch_does_not_share_provider_leaf_across_history_scopes() -> None:
    specs = [
        FactorSpec("factor_001", "Short mean", "RANK(TS_MEAN($close, 2))"),
        FactorSpec(
            "factor_002",
            "Mixed lookbacks",
            "RANK(TS_MEAN($close, 2) + TS_MEAN($close, 3))",
        ),
    ]
    run_spec = replace(
        _run_spec(),
        evaluation_policy=FactorEvaluationPolicy(rolling_min_periods="window"),
    )
    calls: list[tuple[str, str]] = []

    def counting_qlib(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
        calls.append((expression, run_spec.start_time))
        return _fake_qlib_evaluator(expression, run_spec)

    result = evaluate_factor_batch(specs, run_spec, qlib_evaluator=counting_qlib)

    assert result.success_count == len(specs)
    assert [expression for expression, _ in calls] == ["$close", "$close"]
    assert calls[0][1] != calls[1][1]
    assert result.stats["shared_node_candidates"] == 0
    assert result.stats["frame_node_cache_hits"] == 0


def test_evaluate_factor_batch_does_not_share_provider_leaf_across_source_profiles() -> None:
    specs = [
        FactorSpec("factor_001", "Canonical", "RANK($close)"),
        FactorSpec(
            "factor_002",
            "Profiled",
            "RANK($close)",
            metadata={"source_profile": "gtja191_dolphindb_v1"},
        ),
    ]
    calls: list[str] = []

    def counting_qlib(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
        calls.append(expression)
        return _fake_qlib_evaluator(expression, run_spec)

    result = evaluate_factor_batch(specs, _run_spec(), qlib_evaluator=counting_qlib)

    assert result.success_count == len(specs)
    assert calls == ["$close", "$close"]
    assert result.stats["frame_node_cache_hits"] == 0


def test_evaluate_factor_batch_does_not_cache_failed_provider_leaf() -> None:
    specs = [
        FactorSpec("factor_001", "Missing one", "RANK($missing)"),
        FactorSpec("factor_002", "Missing two", "RANK($missing)"),
    ]
    calls: list[str] = []

    def failing_qlib(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        calls.append(expression)
        raise KeyError(expression)

    result = evaluate_factor_batch(specs, _run_spec(), qlib_evaluator=failing_qlib)

    assert result.failure_count == len(specs)
    assert calls == ["$missing", "$missing"]
    assert result.stats["frame_node_cache_hits"] == 0
    assert result.stats["frame_node_cache_entries"] == 0


def test_evaluate_factor_batch_can_stop_on_error() -> None:
    specs = [
        FactorSpec("factor_001", "Bad", "TS_MAD($close, 20)"),
        FactorSpec("factor_002", "Ok", "RANK($close)"),
    ]

    result = evaluate_factor_batch(
        specs,
        _run_spec(),
        continue_on_error=False,
        qlib_evaluator=_fake_qlib_evaluator,
    )

    assert len(result.results) == 1
    assert result.failure_count == 1


def test_evaluate_factor_captures_backend_error() -> None:
    spec = FactorSpec("factor_001", "Missing", "RANK($open)")

    result = evaluate_factor(spec, _run_spec(), qlib_evaluator=_fake_qlib_evaluator)

    assert result.status == "evaluation_error"
    assert "KeyError" in result.error


def test_evaluate_factor_returns_parse_error_without_calling_backend() -> None:
    spec = FactorSpec("factor_001", "Malformed", "TS_MEAN($close, 20")

    result = evaluate_factor(spec, _run_spec(), qlib_evaluator=_fake_qlib_evaluator)

    assert result.status == "parse_error"
    assert "Expected ')'" in str(result.error)
    assert result.stats["execution_plan"]["root"]["reason_code"] == "parse_error"


def test_evaluate_factor_expression_rejects_bare_literal() -> None:
    with pytest.raises(ValueError, match="missing_field_dependency"):
        evaluate_factor_expression("1.0", _run_spec(), qlib_evaluator=_fake_qlib_evaluator)


def test_evaluate_factor_expression_uses_cache_with_default_backend(
    tmp_path,
    monkeypatch,
) -> None:
    import factor_kernel.factors.expr.evaluator as evaluator

    calls = {"count": 0}

    def _backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        calls["count"] += 1
        assert expression == "$close"
        return _value_frame([1.0, 2.0, 3.0, 4.0])

    monkeypatch.setattr(evaluator, "_evaluate_qlib_expression", _backend)

    first = evaluate_factor_expression("$close", _run_spec(), cache_dir=tmp_path)
    second = evaluate_factor_expression("$close", _run_spec(), cache_dir=tmp_path)

    assert calls["count"] == 1
    assert first.equals(second)
    assert len(list(tmp_path.glob("*.parquet"))) == 1
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_expression_cache_writer_accepts_canonical_boundary_frame_without_normalizing(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _fake_qlib_evaluator("$close", _run_spec())

    def reject_normalization(_frame: pd.DataFrame) -> pd.DataFrame:
        raise AssertionError("canonical execution output must not be normalized again")

    monkeypatch.setattr(evaluator_module, "_normalize_boundary_value_frame", reject_normalization)

    evaluator_module._write_expression_cache(
        frame,
        "$close",
        _run_spec(),
        tmp_path,
        expression_language="canonical",
        source_profile=None,
        source_profile_version=None,
        source_profile_fingerprint=None,
    )

    path = evaluator_module._expression_cache_path(
        "$close",
        _run_spec(),
        tmp_path,
        expression_language="canonical",
    )
    pd.testing.assert_frame_equal(pd.read_parquet(path), frame.reset_index(drop=True))
