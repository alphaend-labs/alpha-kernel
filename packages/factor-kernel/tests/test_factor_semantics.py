from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from factor_kernel.conformance import FactorCase, HarnessConfig, run_factor_harness
from factor_kernel.factors import (
    FactorRunSpec,
    FactorSpec,
    evaluate_factor,
    evaluate_factor_batch,
    evaluate_factor_expression,
)
from factor_kernel.factors.expr.evaluator import ExpressionEvaluationBlockedError
from factor_kernel.semantics import (
    CANONICAL_DAILY_V1,
    STRICT_WINDOW_DAILY_V1,
    FactorEvaluationPolicy,
)

# Verifies SPEC-0005; see specs/SPEC-0005-factor-evaluation-policy.md
pytestmark = pytest.mark.spec("SPEC-0005")


def _run_spec(*, policy: FactorEvaluationPolicy = CANONICAL_DAILY_V1) -> FactorRunSpec:
    return FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-03",
        evaluation_policy=policy,
    )


def _fake_qlib(_: str, __: FactorRunSpec) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "instrument": ["AAA", "AAA"],
            "value": [1.0, np.inf],
        }
    )


def test_canonical_daily_policy_matches_catalog_contract() -> None:
    assert CANONICAL_DAILY_V1.min_periods_for(20) == 1
    assert CANONICAL_DAILY_V1.qlib_expression_compatible
    assert CANONICAL_DAILY_V1.to_formula_policy_dict()["rolling_min_periods"] == 1


def test_run_spec_serializes_evaluation_policy_for_cache_and_manifest_identity() -> None:
    run_spec = _run_spec()

    assert run_spec.to_dict()["evaluation_policy"] == CANONICAL_DAILY_V1.to_dict()
    assert run_spec.to_dict()["history_policy"] == "provider_extended_window"
    assert run_spec.to_dict()["history_start_time"] is None
    assert run_spec.to_dict()["execution_backend"] == "pandas"
    assert replace(run_spec, execution_backend="numpy").to_dict() != run_spec.to_dict()


@pytest.mark.parametrize("backend", ["polars", "kunquant"])
def test_run_spec_rejects_unknown_execution_backend(backend: str) -> None:
    with pytest.raises(ValueError, match="execution_backend"):
        replace(_run_spec(), execution_backend=backend)


def test_observation_continuity_requires_explicit_history_start() -> None:
    with pytest.raises(ValueError, match="requires an explicit history_start_time"):
        FactorRunSpec(
            provider_uri="/tmp/qlib",
            market="csi300",
            start_time="2024-01-03",
            end_time="2024-01-05",
            history_policy="instrument_observation_continuity",
        )


def test_observation_continuity_materializes_over_observed_rows_then_crops_output() -> None:
    calls: list[tuple[str, str]] = []

    def observed_rows(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
        calls.append((expression, run_spec.start_time))
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-05"]),
                "instrument": ["AAA", "AAA", "AAA"],
                "value": [1.0, 3.0, 5.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-03",
        end_time="2024-01-05",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    out = evaluate_factor_expression("TS_MEAN($close, 2)", run_spec, qlib_evaluator=observed_rows)

    assert calls == [("$close", "2024-01-01")]
    assert out["datetime"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-03", "2024-01-05"]
    assert out["value"].tolist() == [2.0, 4.0]


def test_count_condition_qlib_and_frame_paths_match_numerically() -> None:
    raw = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]),
            "instrument": ["AAA"] * 4,
            "value": [10.0, 11.0, 9.0, 12.0],
        }
    )
    expected = pd.DataFrame(
        {
            "datetime": raw["datetime"],
            "instrument": raw["instrument"],
            "value": [0.0, 1.0, 1.0, 2.0],
        }
    )

    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        if expression == "$close":
            return raw
        assert expression == "Sum((If(($close > Ref($close, 1)), (1), (0))), 3)"
        return expected

    expression = "COUNT($close > DELAY($close, 1), 3)"
    qlib_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-04",
        evaluation_policy=CANONICAL_DAILY_V1,
    )
    frame_spec = replace(
        qlib_spec,
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    qlib_output = evaluate_factor_expression(expression, qlib_spec, qlib_evaluator=observed_rows)
    frame_output = evaluate_factor_expression(expression, frame_spec, qlib_evaluator=observed_rows)

    pd.testing.assert_frame_equal(qlib_output, expected)
    pd.testing.assert_frame_equal(frame_output, expected)


def test_returns_lowering_preserves_compound_argument_precedence() -> None:
    values = {
        "$close": [10.0, 11.0, 12.0],
        "$open": [2.0, 3.0, 4.0],
    }

    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
                "instrument": ["AAA", "AAA", "AAA"],
                "value": values[expression],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-02",
        end_time="2024-01-03",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    actual = evaluate_factor_expression(
        "RETURNS($close + $open)",
        run_spec,
        qlib_evaluator=observed_rows,
    )

    assert actual["value"].tolist() == pytest.approx([2.0 / 12.0, 2.0 / 14.0])


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
@pytest.mark.parametrize(
    ("composite", "primitive"),
    [
        ("BB_MIDDLE($close, 2)", "TS_MEAN($close, 2)"),
        ("BB_UPPER($close, 2)", "TS_MEAN($close, 2) + TS_STD($close, 2)"),
        (
            "BB_UPPER($close, 2) * 2",
            "(TS_MEAN($close, 2) + TS_STD($close, 2)) * 2",
        ),
        ("BB_LOWER($close, 2)", "TS_MEAN($close, 2) - TS_STD($close, 2)"),
        ("MACD($close, 2, 3)", "EMA($close, 2) - EMA($close, 3)"),
        (
            "RSI_EMA_SPAN($close, 3)",
            "(100 * EMA(MAX(DELTA($close, 1), 0), 3)) / "
            "(EMA(MAX(DELTA($close, 1), 0), 3) + "
            "EMA(MAX(0 - DELTA($close, 1), 0), 3))",
        ),
    ],
)
def test_alphaloop_composite_lowerings_match_explicit_primitives_on_sparse_history(
    execution_backend: str,
    composite: str,
    primitive: str,
) -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    [
                        "2024-01-01",
                        "2024-01-03",
                        "2024-01-05",
                        "2024-01-01",
                        "2024-01-05",
                    ]
                ),
                "instrument": ["AAA", "AAA", "AAA", "BBB", "BBB"],
                "value": [1.0, np.nan, 5.0, 10.0, 30.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-05",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        execution_backend=execution_backend,
    )

    actual = evaluate_factor_expression(composite, run_spec, qlib_evaluator=observed_rows)
    expected = evaluate_factor_expression(primitive, run_spec, qlib_evaluator=observed_rows)

    pd.testing.assert_frame_equal(actual, expected)


def _wilder_rma_reference(values: np.ndarray, window: int) -> np.ndarray:
    result = np.full(values.shape, np.nan, dtype=np.float64)
    seed: list[float] = []
    state: float | None = None
    for index, value in enumerate(values):
        if not np.isfinite(value):
            continue
        if state is None:
            seed.append(float(value))
            if len(seed) < window:
                continue
            state = float(np.mean(seed))
        else:
            state = (state * (window - 1) + float(value)) / window
        result[index] = state
    return result


def _wilder_rsi_reference(prices: np.ndarray, window: int) -> np.ndarray:
    delta = np.full(prices.shape, np.nan, dtype=np.float64)
    delta[1:] = prices[1:] - prices[:-1]
    finite = np.isfinite(delta)
    gain = np.where(finite, np.maximum(delta, 0.0), np.nan)
    loss = np.where(finite, np.maximum(-delta, 0.0), np.nan)
    average_gain = _wilder_rma_reference(gain, window)
    average_loss = _wilder_rma_reference(loss, window)
    denominator = average_gain + average_loss
    result = np.full(prices.shape, np.nan, dtype=np.float64)
    ready = np.isfinite(denominator)
    flat = ready & (denominator == 0.0)
    result[flat] = 0.0
    np.divide(100.0 * average_gain, denominator, out=result, where=ready & ~flat)
    return result


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_canonical_rsi_matches_wilder_seed_and_recursive_reference(
    execution_backend: str,
) -> None:
    dates = pd.date_range("2024-01-01", periods=8, freq="D")
    histories = {
        "UP": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "DOWN": [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        "FLAT": [7.0] * 8,
        "MIXED": [2.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0],
        "GAP": [1.0, 2.0, 3.0, np.nan, 4.0, 5.0, 6.0, 5.0],
    }
    source = pd.DataFrame(
        [
            (date, instrument, histories[instrument][offset])
            for offset, date in enumerate(dates)
            for instrument in histories
        ],
        columns=["datetime", "instrument", "value"],
    )

    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return source.copy()

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time=str(dates[0].date()),
        end_time=str(dates[-1].date()),
        history_policy="instrument_observation_continuity",
        history_start_time=str(dates[0].date()),
        execution_backend=execution_backend,
    )

    actual = evaluate_factor_expression(
        "RSI($close, 3)",
        run_spec,
        qlib_evaluator=observed_rows,
    )
    expected_parts = []
    for instrument, prices in histories.items():
        expected_parts.append(
            pd.DataFrame(
                {
                    "datetime": dates,
                    "instrument": instrument,
                    "value": _wilder_rsi_reference(
                        np.asarray(prices, dtype=np.float64),
                        3,
                    ),
                }
            )
        )
    expected = (
        pd.concat(expected_parts, ignore_index=True)
        .sort_values(["datetime", "instrument"])
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-13, atol=1e-13)
    seeded = actual.loc[actual["datetime"] == dates[3]].set_index("instrument")["value"]
    assert seeded["UP"] == 100.0
    assert seeded["DOWN"] == 0.0
    assert seeded["FLAT"] == 0.0
    assert seeded["MIXED"] == 75.0
    gap = actual.loc[actual["instrument"] == "GAP"].set_index("datetime")["value"]
    assert np.isnan(gap.loc[dates[3]])
    assert np.isnan(gap.loc[dates[4]])
    assert gap.loc[dates[5]] == 100.0

    strict = evaluate_factor_expression(
        "RSI($close, 3)",
        replace(run_spec, evaluation_policy=STRICT_WINDOW_DAILY_V1),
        qlib_evaluator=observed_rows,
    )
    strict_gap = strict.loc[strict["instrument"] == "GAP"].set_index("datetime")["value"]
    assert np.isnan(strict_gap.loc[dates[5]])
    assert np.isnan(strict_gap.loc[dates[6]])
    assert np.isfinite(strict_gap.loc[dates[7]])


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_rsi_ema_span_matches_alphaloop_reference_and_zero_loss_boundaries(
    execution_backend: str,
) -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="2D")
    histories = {
        "UP": [1.0, 2.0, 3.0, 4.0, 5.0],
        "DOWN": [5.0, 4.0, 3.0, 2.0, 1.0],
        "FLAT": [7.0, 7.0, 7.0, 7.0, 7.0],
        "MIXED": [2.0, np.nan, 3.0, 1.0, 4.0],
        "GAPPED": [2.0, 3.0, 1.0, np.nan, 4.0],
    }
    source = pd.DataFrame(
        [
            (date, instrument, histories[instrument][offset])
            for offset, date in enumerate(dates)
            for instrument in histories
        ],
        columns=["datetime", "instrument", "value"],
    )

    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return source.copy()

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time=str(dates[0].date()),
        end_time=str(dates[-1].date()),
        history_policy="instrument_observation_continuity",
        history_start_time=str(dates[0].date()),
        execution_backend=execution_backend,
    )

    actual = evaluate_factor_expression(
        "RSI_EMA_SPAN($close, 3)",
        run_spec,
        qlib_evaluator=observed_rows,
    )

    values = source.set_index(["datetime", "instrument"])["value"]
    delta = values.groupby(level="instrument", sort=False).diff()
    gain = (delta > 0) * delta
    loss = (delta < 0) * delta.abs()
    average_gain = gain.groupby(level="instrument", sort=False).transform(
        lambda series: series.ewm(span=3, min_periods=1).mean()
    )
    average_loss = loss.groupby(level="instrument", sort=False).transform(
        lambda series: series.ewm(span=3, min_periods=1).mean()
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        reference = 100.0 - (100.0 / (1.0 + average_gain / average_loss))
    expected = source[["datetime", "instrument"]].copy()
    expected["value"] = reference.to_numpy(dtype=np.float64)
    expected = expected.sort_values(["datetime", "instrument"]).reset_index(drop=True)

    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-13, atol=1e-13)
    terminal = actual.loc[actual["datetime"] == dates[-1]].set_index("instrument")["value"]
    assert terminal["UP"] == 100.0
    assert terminal["DOWN"] == 0.0
    assert np.isnan(terminal["FLAT"])
    gapped = actual.loc[actual["instrument"] == "GAPPED"].set_index("datetime")["value"]
    assert gapped.loc[dates[3]] == pytest.approx(gapped.loc[dates[2]])
    assert gapped.loc[dates[4]] == pytest.approx(gapped.loc[dates[2]])


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_arg_position_family_preserves_sparse_rows_ties_and_offsets(
    execution_backend: str,
) -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    [
                        "2024-01-01",
                        "2024-01-03",
                        "2024-01-05",
                        "2024-01-07",
                        "2024-01-01",
                        "2024-01-05",
                        "2024-01-07",
                    ]
                ),
                "instrument": ["AAA", "AAA", "AAA", "AAA", "BBB", "BBB", "BBB"],
                "value": [3.0, 5.0, 5.0, 2.0, 4.0, np.nan, 1.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-07",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        execution_backend=execution_backend,
    )
    expected = {
        "TS_ARGMAX": [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0],
        "TS_ARGMIN": [0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0],
        "HIGHDAY": [1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
        "LOWDAY": [1.0, 1.0, 2.0, 3.0, 2.0, 1.0, 1.0],
    }

    for operator, values in expected.items():
        actual = evaluate_factor_expression(
            f"{operator}($close, 3)", run_spec, qlib_evaluator=observed_rows
        )
        assert actual["value"].tolist() == values


def test_arg_position_family_obeys_strict_window_policy() -> None:
    def observed_rows(_: str, __: FactorRunSpec) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
                ),
                "instrument": "AAA",
                "value": [3.0, np.nan, 5.0, 2.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-04",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        evaluation_policy=STRICT_WINDOW_DAILY_V1,
    )

    actual = evaluate_factor_expression(
        "TS_ARGMAX($close, 3)", run_spec, qlib_evaluator=observed_rows
    )

    assert actual["value"].isna().all()


def test_panel_arg_position_route_preserves_observed_history_semantics() -> None:
    def observed_rows(_: str, __: FactorRunSpec) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    [
                        "2024-01-01",
                        "2024-01-03",
                        "2024-01-05",
                        "2024-01-01",
                        "2024-01-03",
                        "2024-01-05",
                    ]
                ),
                "instrument": ["AAA", "AAA", "AAA", "BBB", "BBB", "BBB"],
                "value": [3.0, 5.0, 2.0, 4.0, 1.0, 6.0],
            }
        )

    actual = evaluate_factor_expression(
        "TS_ARGMAX($close, 3)",
        _run_spec(),
        qlib_evaluator=observed_rows,
    )

    # The shared test run ends on 2024-01-03, so the final date is cropped.
    assert actual["value"].tolist() == [0.0, 0.0, 0.0, 1.0]


def test_numpy_matrix_backend_matches_pandas_for_observed_history_composite() -> None:
    calls: list[str] = []

    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        calls.append(expression)
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    [
                        "2024-01-01",
                        "2024-01-03",
                        "2024-01-05",
                        "2024-01-01",
                        "2024-01-05",
                    ]
                ),
                "instrument": ["AAA", "AAA", "AAA", "BBB", "BBB"],
                # BBB has no 2024-01-03 key; AAA has one real missing value.
                "value": [1.0, float("nan"), 5.0, 10.0, 30.0],
            }
        )

    base = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-03",
        end_time="2024-01-05",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    expression = "TS_MEAN($close, 2) - DELAY($close, 1)"
    expected = evaluate_factor_expression(expression, base, qlib_evaluator=observed_rows)
    actual = evaluate_factor_expression(
        expression,
        replace(base, execution_backend="numpy"),
        qlib_evaluator=observed_rows,
    )

    pd.testing.assert_frame_equal(actual, expected)
    # Both panel runs evaluate the repeated `$close` leaf once.
    assert calls == ["$close", "$close"]


def test_numpy_matrix_backend_falls_back_for_a_frame_portion_without_matrix_handler() -> None:
    expression = "WMA_EXP_DECAY($close, 2, 0.9)"
    expected = evaluate_factor_expression(expression, _run_spec(), qlib_evaluator=_fake_qlib)
    actual = evaluate_factor_expression(
        expression,
        replace(_run_spec(), execution_backend="numpy"),
        qlib_evaluator=_fake_qlib,
    )

    pd.testing.assert_frame_equal(actual, expected)


def test_numpy_matrix_backend_matches_pandas_for_cross_sectional_rank_with_sparse_keys() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    ["2024-01-01", "2024-01-02", "2024-01-01", "2024-01-02", "2024-01-01"]
                ),
                "instrument": ["AAA", "AAA", "BBB", "BBB", "CCC"],
                # The first date contains a tie and a real NaN; CCC has no
                # second-date key, which is distinct from a missing value.
                "value": [1.0, 4.0, 1.0, 2.0, np.nan],
            }
        )

    base = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-02",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    expression = "RANK(TS_MEAN($close, 2))"

    expected = evaluate_factor_expression(expression, base, qlib_evaluator=observed_rows)
    actual = evaluate_factor_expression(
        expression,
        replace(base, execution_backend="numpy"),
        qlib_evaluator=observed_rows,
    )

    pd.testing.assert_frame_equal(actual, expected)
    assert actual["instrument"].tolist() == ["AAA", "BBB", "CCC", "AAA", "BBB"]


def test_numpy_matrix_backend_matches_pandas_for_rolling_statistics() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    [
                        "2024-01-01",
                        "2024-01-02",
                        "2024-01-03",
                        "2024-01-04",
                        "2024-01-01",
                        "2024-01-03",
                        "2024-01-04",
                    ]
                ),
                "instrument": ["AAA", "AAA", "AAA", "AAA", "BBB", "BBB", "BBB"],
                "value": [2.0, 2.0, np.nan, 5.0, -1.0, 4.0, 4.0],
            }
        )

    base = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-04",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    expression = "RANK(TS_ZSCORE($close, 3) + TS_STD($close, 3) + TS_VAR($close, 3) + TS_MAX($close, 3) - TS_MIN($close, 3))"

    expected = evaluate_factor_expression(expression, base, qlib_evaluator=observed_rows)
    actual = evaluate_factor_expression(
        expression,
        replace(base, execution_backend="numpy"),
        qlib_evaluator=observed_rows,
    )

    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-10, atol=1e-12)


def test_numpy_matrix_backend_passes_factor_harness_without_mutating_shared_context() -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-01", "2024-01-05"]),
            "instrument": ["AAA", "AAA", "BBB", "BBB"],
            "value": [1.0, 5.0, 10.0, 30.0],
        }
    )
    original = frame.copy(deep=True)
    rng = np.random.default_rng(20260817)
    index_dates = pd.bdate_range("2024-01-02", periods=41)
    index_frame = pd.DataFrame(
        [
            {"datetime": date, "instrument": f"S{row}", "value": value / 100.0}
            for row, values in enumerate(
                350_000 + rng.integers(-3_000, 3_001, size=(4, len(index_dates)))
            )
            for date, value in zip(index_dates, values, strict=True)
        ]
    )
    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-05",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    class EvaluatorAdapter:
        def __init__(self, name: str, execution_backend: str) -> None:
            self.name = name
            self.execution_backend = execution_backend

        def evaluate_factor(self, case: FactorCase) -> pd.DataFrame:
            def in_memory_qlib(expression: str, _: FactorRunSpec) -> pd.DataFrame:
                assert expression == "$close"
                return case.context["frame"].copy()

            return evaluate_factor_expression(
                case.expression,
                replace(case.context["run_spec"], execution_backend=self.execution_backend),
                qlib_evaluator=in_memory_qlib,
            )

    records = run_factor_harness(
        [
            FactorCase(
                "observed_history_mean_delay",
                "TS_MEAN($close, 2) - DELAY($close, 1)",
                {"frame": frame, "run_spec": run_spec},
            ),
            FactorCase(
                "observed_history_rank",
                "RANK(TS_MEAN($close, 2))",
                {"frame": frame, "run_spec": run_spec},
            ),
            FactorCase(
                "observed_history_rolling_statistics",
                "RANK(TS_STD($close, 2) + TS_VAR($close, 2) + TS_MAX($close, 2) - TS_MIN($close, 2))",
                {"frame": frame, "run_spec": run_spec},
            ),
            FactorCase(
                "index_scale_rolling_variance",
                "TS_VAR($close, 20)",
                {"frame": index_frame, "run_spec": run_spec},
            ),
            FactorCase(
                "index_scale_rolling_standard_deviation",
                "TS_STD($close, 20)",
                {"frame": index_frame, "run_spec": run_spec},
            ),
        ],
        reference=EvaluatorAdapter("pandas_evaluator", "pandas"),
        candidate=EvaluatorAdapter("numpy_matrix_evaluator", "numpy"),
        config=HarnessConfig(atol=1e-12, rtol=1e-10, warmup_runs=0, timed_runs=2),
    )

    assert [record.status for record in records] == ["success"] * 5
    assert all(record.comparison is not None and record.comparison.passed for record in records)
    pd.testing.assert_frame_equal(frame, original)


def test_factor_harness_reports_rank_tie_amplification_after_rolling() -> None:
    """A tolerated rolling drift can change a subsequent average-tie rank."""
    rng = np.random.default_rng(20260817)
    dates = pd.bdate_range("2024-01-02", periods=50)
    rows: list[dict[str, object]] = []
    for number in range(12):
        values = rng.integers(500, 3000, size=len(dates)).astype(float) / 100.0
        # Equal trailing windows form a pandas tie; distinct prior histories
        # make cumulative-sum subtraction expose fp64 rounding differences.
        if number < 5:
            values[-20:] = 19.99
        rows.extend(
            {"datetime": date, "instrument": f"S{number:02d}", "value": value}
            for date, value in zip(dates, values, strict=True)
        )
    frame = pd.DataFrame(rows)
    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-02",
        end_time="2024-04-30",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-02",
    )

    class EvaluatorAdapter:
        def __init__(self, name: str, execution_backend: str) -> None:
            self.name = name
            self.execution_backend = execution_backend

        def evaluate_factor(self, case: FactorCase) -> pd.DataFrame:
            def in_memory_qlib(expression: str, _: FactorRunSpec) -> pd.DataFrame:
                assert expression == "$close"
                return case.context["frame"].copy()

            return evaluate_factor_expression(
                case.expression,
                replace(case.context["run_spec"], execution_backend=self.execution_backend),
                qlib_evaluator=in_memory_qlib,
            )

    records = run_factor_harness(
        [
            FactorCase(
                "rank_after_rolling_tie_amplification",
                "RANK(TS_MEAN($close, 20))",
                {"frame": frame, "run_spec": run_spec},
            )
        ],
        reference=EvaluatorAdapter("pandas_evaluator", "pandas"),
        candidate=EvaluatorAdapter("numpy_matrix_evaluator", "numpy"),
        config=HarnessConfig(atol=1e-12, rtol=1e-10, warmup_runs=0, timed_runs=2),
    )

    comparison = records[0].comparison
    assert records[0].status == "mismatch"
    assert comparison is not None and not comparison.passed
    assert comparison.values.numeric_mismatch_count >= 5


def test_numpy_matrix_backend_outer_aligns_binary_operands_with_different_domains() -> None:
    def mismatched_leaves(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        if expression == "$close":
            return pd.DataFrame(
                {
                    "datetime": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                    "instrument": ["AAA", "AAA"],
                    "value": [1.0, 2.0],
                }
            )
        if expression == "$open":
            return pd.DataFrame(
                {
                    "datetime": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                    "instrument": ["BBB", "BBB"],
                    "value": [3.0, 4.0],
                }
            )
        raise AssertionError(expression)

    actual = evaluate_factor_expression(
        "TS_MEAN($close, 2) - DELAY($open, 1)",
        replace(
            _run_spec(),
            execution_backend="numpy",
            history_policy="instrument_observation_continuity",
            history_start_time="2024-01-01",
        ),
        qlib_evaluator=mismatched_leaves,
    )

    assert actual[["datetime", "instrument"]].to_dict("records") == [
        {"datetime": pd.Timestamp("2024-01-01"), "instrument": "AAA"},
        {"datetime": pd.Timestamp("2024-01-01"), "instrument": "BBB"},
        {"datetime": pd.Timestamp("2024-01-02"), "instrument": "AAA"},
        {"datetime": pd.Timestamp("2024-01-02"), "instrument": "BBB"},
    ]
    assert actual["value"].isna().all()


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
@pytest.mark.parametrize(
    ("operator", "expected"),
    [
        (">", [1.0, 0.0, 0.0, 0.0]),
        ("<", [0.0, 0.0, 0.0, 0.0]),
        (">=", [1.0, 0.0, 1.0, 0.0]),
        ("<=", [0.0, 0.0, 1.0, 0.0]),
        ("==", [0.0, 0.0, 1.0, 0.0]),
        ("!=", [1.0, 1.0, 0.0, 1.0]),
    ],
)
def test_panel_generic_comparisons_preserve_two_valued_missing_semantics(
    execution_backend: str,
    operator: str,
    expected: list[float],
) -> None:
    def fields(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        values = {
            "$close": [1.0, np.nan, 2.0, np.nan],
            "$open": [0.0, 1.0, 2.0, np.nan],
        }
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]
                ),
                "instrument": ["AAA", "BBB", "AAA", "BBB"],
                "value": values[expression],
            }
        )

    run_spec = replace(
        _run_spec(),
        execution_backend=execution_backend,
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    actual = evaluate_factor_expression(f"$close {operator} $open", run_spec, qlib_evaluator=fields)

    assert actual["value"].tolist() == expected


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("($close > 0) && ($open > 0)", [1.0, np.nan, 0.0, np.nan]),
        ("($close > 0) || ($open > 0)", [1.0, 1.0, np.nan, 1.0]),
        ("!($close > 0)", [0.0, 0.0, 1.0, np.nan]),
    ],
)
def test_panel_generic_logical_kernels_follow_kleene_rules(
    execution_backend: str,
    expression: str,
    expected: list[float],
) -> None:
    def fields(raw_expression: str, _: FactorRunSpec) -> pd.DataFrame:
        values = {
            "$close": [1.0, 1.0, -1.0, np.nan],
            "$open": [1.0, np.nan, np.nan, 1.0],
        }
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]
                ),
                "instrument": ["AAA", "BBB", "AAA", "BBB"],
                "value": values[raw_expression],
            }
        )

    run_spec = replace(
        _run_spec(policy=FactorEvaluationPolicy(condition_missing="propagate")),
        execution_backend=execution_backend,
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    actual = evaluate_factor_expression(expression, run_spec, qlib_evaluator=fields)

    np.testing.assert_allclose(actual["value"], expected, equal_nan=True)


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
@pytest.mark.parametrize(
    ("panel_alignment", "expected_dates", "expected_values"),
    [
        (
            "outer_union",
            ["2024-01-01", "2024-01-02", "2024-01-03"],
            [np.nan, np.nan, 30.0],
        ),
        ("inner_intersection", ["2024-01-03"], [30.0]),
    ],
)
def test_panel_generic_ternary_aligns_condition_and_both_sparse_branch_domains(
    execution_backend: str,
    panel_alignment: str,
    expected_dates: list[str],
    expected_values: list[float],
) -> None:
    def sparse_fields(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        dates, values = {
            "$close": (
                ["2024-01-01", "2024-01-02", "2024-01-03"],
                [1.0, -1.0, -1.0],
            ),
            "$open": (["2024-01-02", "2024-01-03"], [20.0, 30.0]),
            "$volume": (["2024-01-01", "2024-01-03"], [10.0, 30.0]),
        }[expression]
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(dates),
                "instrument": "AAA",
                "value": values,
            }
        )

    policy = FactorEvaluationPolicy(panel_alignment=panel_alignment)
    run_spec = replace(
        _run_spec(policy=policy),
        execution_backend=execution_backend,
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    actual = evaluate_factor_expression(
        "$close > 0 ? $open : $volume", run_spec, qlib_evaluator=sparse_fields
    )

    assert actual["datetime"].dt.strftime("%Y-%m-%d").tolist() == expected_dates
    np.testing.assert_allclose(actual["value"], expected_values, equal_nan=True)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("DELAY($close, 1)", [1.0, 3.0]),
        ("DELTA($close, 1)", [2.0, 2.0]),
    ],
)
def test_observation_continuity_materializes_lag_over_observed_rows(
    expression: str,
    expected: list[float],
) -> None:
    calls: list[tuple[str, str]] = []

    def observed_rows(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
        calls.append((expression, run_spec.start_time))
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-05"]),
                "instrument": ["AAA", "AAA", "AAA"],
                "value": [1.0, 3.0, 5.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-03",
        end_time="2024-01-05",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    out = evaluate_factor_expression(expression, run_spec, qlib_evaluator=observed_rows)

    assert calls == [("$close", "2024-01-01")]
    assert out["datetime"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-03", "2024-01-05"]
    assert out["value"].tolist() == expected


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("TS_MEDIAN($close, 2)", [2.0, 4.0]),
        ("TS_QUANTILE($close, 2, 0.75)", [2.5, 4.5]),
        ("PERCENTILE($close, 0.75, 2)", [2.5, 4.5]),
        ("TS_ZSCORE($close, 2)", [2**-0.5, 2**-0.5]),
        ("TS_PCTCHANGE($close, 1)", [2.0, 2.0 / 3.0]),
    ],
)
def test_observation_continuity_materializes_canonical_rolling_statistics(
    expression: str,
    expected: list[float],
    execution_backend: str,
) -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-05"]),
                "instrument": ["AAA", "AAA", "AAA"],
                "value": [1.0, 3.0, 5.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-03",
        end_time="2024-01-05",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        execution_backend=execution_backend,
    )
    out = evaluate_factor_expression(expression, run_spec, qlib_evaluator=observed_rows)

    assert out["datetime"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-03", "2024-01-05"]
    np.testing.assert_allclose(out["value"], expected)


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("FILTER($close, $close > 0)", [1.0, 0.0, 3.0, 4.0]),
        ("SUMIF($close, 2, $close > 0)", [1.0, 1.0, 3.0, 7.0]),
        ("SUMAC($close, 2)", [1.0, -1.0, 1.0, 7.0]),
    ],
)
def test_alphaloop_composite_aggregates_reuse_canonical_panel_primitives(
    execution_backend: str,
    expression: str,
    expected: list[float],
) -> None:
    def observed_rows(field: str, _: FactorRunSpec) -> pd.DataFrame:
        assert field == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=4),
                "instrument": ["AAA"] * 4,
                "value": [1.0, -2.0, 3.0, 4.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-04",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        execution_backend=execution_backend,
    )

    out = evaluate_factor_expression(expression, run_spec, qlib_evaluator=observed_rows)

    np.testing.assert_allclose(out["value"], expected)


def test_rolling_zscore_keeps_zero_variance_windows_as_nan() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
                "instrument": ["AAA", "AAA", "AAA"],
                "value": [2.0, 2.0, 3.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-03",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    out = evaluate_factor_expression("TS_ZSCORE($close, 2)", run_spec, qlib_evaluator=observed_rows)

    assert out["value"].isna().tolist() == [True, True, False]


def test_pct_change_zero_fill_is_an_explicit_alphaloop_compatibility_variant() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
                "instrument": ["AAA", "AAA", "AAA"],
                "value": [np.nan, 3.0, 6.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-03",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    strict = evaluate_factor_expression(
        "TS_PCTCHANGE($close, 1)", run_spec, qlib_evaluator=observed_rows
    )
    compat = evaluate_factor_expression(
        "TS_PCTCHANGE_ZERO_FILL($close, 1)", run_spec, qlib_evaluator=observed_rows
    )

    assert strict["value"].isna().tolist() == [True, True, False]
    assert compat["value"].tolist() == [0.0, 0.0, 1.0]


def test_median_mad_is_an_explicit_alphaloop_compatibility_variant() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
                "instrument": ["AAA", "AAA", "AAA"],
                "value": [1.0, 3.0, 5.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-03",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    canonical = evaluate_factor_expression(
        "TS_MAD($close, 3)", run_spec, qlib_evaluator=observed_rows
    )
    compat = evaluate_factor_expression(
        "TS_MAD_MEDIAN($close, 3)", run_spec, qlib_evaluator=observed_rows
    )

    np.testing.assert_allclose(canonical["value"], [0.0, 1.0, 4.0 / 3.0])
    np.testing.assert_allclose(compat["value"], [0.0, 1.0, 2.0])


def test_ts_kurt_variants_freeze_unbiased_and_alphaloop_biased_semantics() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        dates = pd.date_range("2024-01-01", periods=5)
        base = 1e12
        step = np.spacing(base)
        return pd.DataFrame(
            {
                "datetime": list(dates) * 3,
                "instrument": ["AAA"] * 5 + ["BBB"] * 5 + ["CCC"] * 5,
                "value": (
                    [1.0, 2.0, 4.0, np.nan, 8.0]
                    + [5.0] * 5
                    + [base + offset * step for offset in range(5)]
                ),
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-05",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    canonical = evaluate_factor_expression(
        "TS_KURT($close, 5)", run_spec, qlib_evaluator=observed_rows
    )
    biased = evaluate_factor_expression(
        "TS_KURT_BIASED($close, 5)", run_spec, qlib_evaluator=observed_rows
    )

    canonical_expected = [np.nan, np.nan, np.nan, np.nan, 0.7576559546313799]
    biased_expected = [np.nan, np.nan, np.nan, np.nan, -1.0989792060491494]
    np.testing.assert_allclose(
        canonical.loc[canonical["instrument"] == "AAA", "value"],
        canonical_expected,
        rtol=1e-14,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        biased.loc[biased["instrument"] == "AAA", "value"],
        biased_expected,
        rtol=1e-14,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        canonical.loc[canonical["instrument"] == "BBB", "value"],
        [np.nan, np.nan, np.nan, -3.0, -3.0],
    )
    assert biased.loc[biased["instrument"] == "BBB", "value"].isna().all()
    assert biased.loc[biased["instrument"] == "CCC", "value"].isna().all()


def test_ts_kurt_variants_honor_strict_window_policy() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=5),
                "instrument": ["AAA"] * 5,
                "value": [1.0, 2.0, 3.0, np.nan, 5.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-05",
        evaluation_policy=FactorEvaluationPolicy(rolling_min_periods="window"),
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    for expression in ("TS_KURT($close, 5)", "TS_KURT_BIASED($close, 5)"):
        out = evaluate_factor_expression(expression, run_spec, qlib_evaluator=observed_rows)
        assert out["value"].isna().all()


def test_ts_skew_variants_freeze_sample_and_alphaloop_biased_semantics() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        dates = pd.date_range("2024-01-01", periods=5)
        base = 1e12
        step = np.spacing(base)
        return pd.DataFrame(
            {
                "datetime": list(dates) * 3,
                "instrument": ["AAA"] * 5 + ["BBB"] * 5 + ["CCC"] * 5,
                "value": (
                    [1.0, 2.0, 4.0, np.nan, 8.0]
                    + [5.0] * 5
                    + [base + offset * step for offset in range(5)]
                ),
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-05",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    canonical = evaluate_factor_expression(
        "TS_SKEW($close, 4)", run_spec, qlib_evaluator=observed_rows
    )
    biased = evaluate_factor_expression(
        "TS_SKEW_BIASED($close, 4)", run_spec, qlib_evaluator=observed_rows
    )

    canonical_expected = [
        np.nan,
        np.nan,
        0.9352195295828237,
        0.9352195295828237,
        0.9352195295828237,
    ]
    biased_expected = [
        np.nan,
        np.nan,
        0.3818017741606059,
        0.3818017741606059,
        0.3818017741606059,
    ]
    np.testing.assert_allclose(
        canonical.loc[canonical["instrument"] == "AAA", "value"],
        canonical_expected,
        rtol=1e-14,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        biased.loc[biased["instrument"] == "AAA", "value"],
        biased_expected,
        rtol=1e-14,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        canonical.loc[canonical["instrument"] == "BBB", "value"],
        [np.nan, np.nan, 0.0, 0.0, 0.0],
    )
    assert biased.loc[biased["instrument"] == "BBB", "value"].isna().all()
    assert biased.loc[biased["instrument"] == "CCC", "value"].isna().all()


def test_ts_skew_variants_honor_strict_window_policy() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=4),
                "instrument": ["AAA"] * 4,
                "value": [1.0, 2.0, np.nan, 4.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-04",
        evaluation_policy=FactorEvaluationPolicy(rolling_min_periods="window"),
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    for expression in ("TS_SKEW($close, 4)", "TS_SKEW_BIASED($close, 4)"):
        out = evaluate_factor_expression(expression, run_spec, qlib_evaluator=observed_rows)
        assert out["value"].isna().all()


def test_exponential_decay_wma_matches_compatibility_alias_under_default_policy() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
                "instrument": ["AAA", "AAA", "AAA"],
                "value": [1.0, 3.0, 5.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-03",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    canonical = evaluate_factor_expression("WMA($close, 3)", run_spec, qlib_evaluator=observed_rows)
    compat = evaluate_factor_expression(
        "WMA_EXP_DECAY_0P9($close, 3)", run_spec, qlib_evaluator=observed_rows
    )
    generic = evaluate_factor_expression(
        "WMA_EXP_DECAY($close, 3, 0.9)", run_spec, qlib_evaluator=observed_rows
    )

    np.testing.assert_allclose(canonical["value"], [1.0, 7.0 / 3.0, 11.0 / 3.0])
    np.testing.assert_allclose(compat["value"], [1.0, (0.9 + 3.0) / 1.9, (0.81 + 2.7 + 5.0) / 2.71])
    pd.testing.assert_frame_equal(compat, generic)


def test_exponential_decay_wma_alias_honors_strict_window_policy() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=6),
                "instrument": ["AAA"] * 6,
                "value": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-06",
        evaluation_policy=STRICT_WINDOW_DAILY_V1,
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    alias = evaluate_factor_expression(
        "WMA_EXP_DECAY_0P9($close, 3)", run_spec, qlib_evaluator=observed_rows
    )
    generic = evaluate_factor_expression(
        "WMA_EXP_DECAY($close, 3, 0.9)", run_spec, qlib_evaluator=observed_rows
    )

    assert alias["value"].iloc[:5].isna().all()
    np.testing.assert_allclose(alias["value"].iloc[5], (4.0 * 0.81 + 5.0 * 0.9 + 6.0) / 2.71)
    pd.testing.assert_frame_equal(alias, generic)


def test_exponential_decay_wma_accepts_a_non_alphaloop_decay() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
                "instrument": ["AAA", "AAA", "AAA"],
                "value": [1.0, 3.0, 5.0],
            }
        )

    out = evaluate_factor_expression(
        "WMA_EXP_DECAY($close, 3, 0.5)",
        FactorRunSpec(
            provider_uri="/tmp/qlib",
            market="csi300",
            start_time="2024-01-01",
            end_time="2024-01-03",
            history_policy="instrument_observation_continuity",
            history_start_time="2024-01-01",
        ),
        qlib_evaluator=observed_rows,
    )

    np.testing.assert_allclose(out["value"], [1.0, 7.0 / 3.0, 27.0 / 7.0])


def test_exponential_decay_wma_alias_applies_run_wide_missing_policy() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
                "instrument": ["AAA", "AAA", "AAA"],
                "value": [1.0, np.nan, 3.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-03",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    alias = evaluate_factor_expression(
        "WMA_EXP_DECAY_0P9($close, 3)",
        run_spec,
        qlib_evaluator=observed_rows,
    )
    generic = evaluate_factor_expression(
        "WMA_EXP_DECAY($close, 3, 0.9)",
        run_spec,
        qlib_evaluator=observed_rows,
    )

    np.testing.assert_allclose(alias["value"], [1.0, 1.0, 3.81 / 1.81])
    pd.testing.assert_frame_equal(alias, generic)


def test_log1p_is_an_explicit_alphaloop_compatibility_variant() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$volume"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                "instrument": ["AAA", "AAA"],
                "value": [0.0, np.e - 1.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-02",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    out = evaluate_factor_expression("LOG1P($volume)", run_spec, qlib_evaluator=observed_rows)

    np.testing.assert_allclose(out["value"], [0.0, 1.0])


def test_log1p_uses_fp64_value_frame_boundary_for_float32_source() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$volume"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01"]),
                "instrument": ["AAA"],
                "value": np.array([1_234_567.0], dtype=np.float32),
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-01",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    out = evaluate_factor_expression("LOG1P($volume)", run_spec, qlib_evaluator=observed_rows)

    expected = np.log(np.array([1_234_567.0], dtype=np.float64) + 1.0)
    assert out["value"].dtype == np.float64
    np.testing.assert_array_equal(out["value"].to_numpy(), expected)


def test_float32_source_arithmetic_is_evaluated_at_the_fp64_value_boundary() -> None:
    source = np.array([100.3, 101.7, 99.8], dtype=np.float32)

    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
                "instrument": ["AAA", "AAA", "AAA"],
                "value": source,
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-03",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    out = evaluate_factor_expression(
        "DELTA($close, 1) / DELAY($close, 1)", run_spec, qlib_evaluator=observed_rows
    )

    expected = np.concatenate(
        (
            np.array([np.nan]),
            (source[1:].astype(np.float64) - source[:-1].astype(np.float64))
            / source[:-1].astype(np.float64),
        )
    )
    assert out["value"].dtype == np.float64
    np.testing.assert_array_equal(out["value"].to_numpy(), expected)


def test_observation_continuity_executes_resolved_arithmetic_and_rank_from_field_leaves() -> None:
    calls: list[str] = []

    def observed_fields(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        calls.append(expression)
        values = {
            "$close": [2.0, 4.0, 8.0],
            "$open": [1.0, 2.0, 4.0],
        }
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-05"]),
                "instrument": "AAA",
                "value": values[expression],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-03",
        end_time="2024-01-05",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    out = evaluate_factor_expression(
        "RANK(($close - $open) / $open)", run_spec, qlib_evaluator=observed_fields
    )

    # Every backend boundary is an atomic field, and the panel-native executor
    # reuses the repeated $open leaf within this expression.
    assert calls == ["$close", "$open"]
    assert out["value"].tolist() == [1.0, 1.0]


def test_observation_continuity_rejects_qlib_passthrough_without_local_ast() -> None:
    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-03",
        end_time="2024-01-05",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )

    with pytest.raises(
        ExpressionEvaluationBlockedError, match="history_policy_not_qlib_passthrough_compatible"
    ):
        evaluate_factor_expression("Mean($close, 2)", run_spec, expression_language="qlib")


def test_strict_window_policy_keeps_non_rolling_qlib_nodes_executable() -> None:
    assert STRICT_WINDOW_DAILY_V1.min_periods_for(20) == 20
    assert not STRICT_WINDOW_DAILY_V1.qlib_expression_compatible

    calls: list[str] = []

    def recording_qlib(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
        calls.append(expression)
        return _fake_qlib(expression, run_spec)

    out = evaluate_factor_expression(
        "DELAY($close, 1)",
        _run_spec(policy=STRICT_WINDOW_DAILY_V1),
        qlib_evaluator=recording_qlib,
    )

    assert calls == ["Ref($close, 1)"]
    assert len(out) == 2


def test_strict_window_policy_is_not_silently_collapsed_in_formula_projection() -> None:
    with pytest.raises(ValueError, match="can represent only rolling_min_periods='one'"):
        STRICT_WINDOW_DAILY_V1.to_formula_policy_dict()


def test_default_policy_coerces_non_finite_backend_output_once_at_public_boundary() -> None:
    out = evaluate_factor_expression("$close", _run_spec(), qlib_evaluator=_fake_qlib)

    assert out["value"].tolist()[0] == 1.0
    assert np.isnan(out["value"].tolist()[1])


def test_policy_can_explicitly_preserve_non_finite_output() -> None:
    preserve = FactorEvaluationPolicy(non_finite_output="preserve")

    out = evaluate_factor_expression(
        "$close", _run_spec(policy=preserve), qlib_evaluator=_fake_qlib
    )

    assert np.isinf(out["value"].tolist()[1])


def test_inner_panel_alignment_materializes_nested_binary_operands_before_rolling() -> None:
    calls: list[str] = []

    def sparse_fields(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        calls.append(expression)
        values = {
            "$close": (["2024-01-01", "2024-01-02"], [1.0, 2.0]),
            "$open": (["2024-01-02", "2024-01-03"], [10.0, 20.0]),
        }
        dates, value = values[expression]
        return pd.DataFrame(
            {"datetime": pd.to_datetime(dates), "instrument": "AAA", "value": value}
        )

    policy = FactorEvaluationPolicy(panel_alignment="inner_intersection")
    out = evaluate_factor_expression(
        "TS_MEAN($close + $open, 2)", _run_spec(policy=policy), qlib_evaluator=sparse_fields
    )

    assert calls == ["$close", "$open"]
    assert out[["datetime", "instrument", "value"]].to_dict("records") == [
        {"datetime": pd.Timestamp("2024-01-02"), "instrument": "AAA", "value": 12.0}
    ]


def test_inner_panel_alignment_materializes_pair_rolling_call_operands() -> None:
    calls: list[str] = []

    def sparse_fields(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        calls.append(expression)
        values = {
            "$close": (["2024-01-01", "2024-01-02"], [1.0, 2.0]),
            "$open": (["2024-01-02", "2024-01-03"], [10.0, 20.0]),
        }
        dates, value = values[expression]
        return pd.DataFrame(
            {"datetime": pd.to_datetime(dates), "instrument": "AAA", "value": value}
        )

    out = evaluate_factor_expression(
        "TS_CORR($close, $open, 3)",
        _run_spec(policy=FactorEvaluationPolicy(panel_alignment="inner_intersection")),
        qlib_evaluator=sparse_fields,
    )

    # The pair rolling operator owns the alignment boundary; Qlib receives
    # atomic fields rather than a whole Corr(...) expression with its own join
    # semantics.  One intersected observation is insufficient for correlation.
    assert calls == ["$close", "$open"]
    assert out[["datetime", "instrument"]].to_dict("records") == [
        {"datetime": pd.Timestamp("2024-01-02"), "instrument": "AAA"}
    ]
    assert np.isnan(out["value"].iloc[0])


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("TS_CORR($close, $open, 2)", [np.nan, 1.0, 1.0]),
        ("TS_COVARIANCE($close, $open, 2)", [np.nan, 1.0, 1.0]),
    ],
)
def test_pair_rolling_handles_a_single_instrument_with_multiple_observations(
    expression: str,
    expected: list[float],
) -> None:
    def fields(field: str, _: FactorRunSpec) -> pd.DataFrame:
        values = {"$close": [1.0, 2.0, 3.0], "$open": [2.0, 4.0, 6.0]}
        return pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=3),
                "instrument": ["AAA"] * 3,
                "value": values[field],
            }
        )

    out = evaluate_factor_expression(
        expression,
        FactorRunSpec(
            provider_uri="/tmp/qlib",
            market="csi300",
            start_time="2024-01-01",
            end_time="2024-01-03",
            history_policy="instrument_observation_continuity",
            history_start_time="2024-01-01",
        ),
        qlib_evaluator=fields,
    )

    np.testing.assert_allclose(out["value"], expected, equal_nan=True)


def test_pair_rolling_preserves_instrument_observation_rows_without_global_calendar_gaps() -> None:
    def sparse_fields(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        values = {
            "$close": pd.DataFrame(
                {
                    "datetime": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-02"]),
                    "instrument": ["AAA", "AAA", "BBB"],
                    "value": [1.0, 2.0, 5.0],
                }
            ),
            "$open": pd.DataFrame(
                {
                    "datetime": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-02"]),
                    "instrument": ["AAA", "AAA", "BBB"],
                    "value": [2.0, 4.0, 7.0],
                }
            ),
        }
        return values[expression]

    out = evaluate_factor_expression(
        "TS_CORR($close, $open, 2)",
        FactorRunSpec(
            provider_uri="/tmp/qlib",
            market="csi300",
            start_time="2024-01-01",
            end_time="2024-01-03",
            history_policy="instrument_observation_continuity",
            history_start_time="2024-01-01",
        ),
        qlib_evaluator=sparse_fields,
    )

    # A global date grid would insert AAA/2024-01-02 as a fake missing row and
    # make AAA/2024-01-03 lack two observations.  Pair rolling must instead
    # use the two observed AAA rows, just like AlphaLoop's groupby rolling.
    assert out[["datetime", "instrument"]].to_dict("records") == [
        {"datetime": pd.Timestamp("2024-01-01"), "instrument": "AAA"},
        {"datetime": pd.Timestamp("2024-01-02"), "instrument": "BBB"},
        {"datetime": pd.Timestamp("2024-01-03"), "instrument": "AAA"},
    ]
    assert out["value"].iloc[:2].isna().all()
    assert out["value"].iloc[2] == 1.0


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_sequence_pair_rolling_uses_per_instrument_observation_ordinals(
    execution_backend: str,
) -> None:
    calls: list[str] = []

    def sparse_field(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        calls.append(expression)
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    ["2024-01-01", "2024-01-03", "2024-01-04", "2024-01-02", "2024-01-04"]
                ),
                "instrument": ["AAA", "AAA", "AAA", "BBB", "BBB"],
                "value": [1.0, 4.0, 9.0, 2.0, 6.0],
            }
        )

    out = evaluate_factor_expression(
        "TS_CORR($close, SEQUENCE(3), 99)",
        FactorRunSpec(
            provider_uri="/tmp/qlib",
            market="csi300",
            start_time="2024-01-01",
            end_time="2024-01-04",
            history_policy="instrument_observation_continuity",
            history_start_time="2024-01-01",
            execution_backend=execution_backend,
        ),
        qlib_evaluator=sparse_field,
    )

    assert calls == ["$close"]
    expected_aaa = np.corrcoef([1.0, 4.0, 9.0], [1.0, 2.0, 3.0])[0, 1]
    assert out["value"].iloc[:2].isna().all()
    assert out["value"].iloc[2] == pytest.approx(1.0)
    assert out["value"].iloc[3] == pytest.approx(expected_aaa)
    assert out["value"].iloc[4] == pytest.approx(1.0)


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
@pytest.mark.parametrize(
    ("source_profile", "bias"),
    [(None, False), ("alphaloop_function_lib_v1", True)],
)
def test_cross_sectional_skew_routes_canonical_and_alphaloop_bias_explicitly(
    execution_backend: str,
    source_profile: str | None,
    bias: bool,
) -> None:
    from scipy.stats import skew as scipy_skew

    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(
                ["2024-01-02", "2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]
            ),
            "instrument": ["AAA", "BBB", "CCC", "AAA", "CCC"],
            "value": [1.0, 2.0, 5.0, 3.0, 7.0],
        }
    )

    def values(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "($close / Ref($close, 1) - 1)"
        return frame

    out = evaluate_factor_expression(
        "SKEW($return)",
        replace(_run_spec(), execution_backend=execution_backend),
        source_profile=source_profile,
        qlib_evaluator=values,
    )

    expected = scipy_skew([1.0, 2.0, 5.0], bias=bias, nan_policy="omit")
    np.testing.assert_allclose(out["value"].iloc[:3], expected, rtol=1e-14, atol=1e-14)
    assert out["value"].iloc[3:].isna().all()


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_cross_sectional_aggregate_gaps_match_declared_semantics(execution_backend: str) -> None:
    from scipy.stats import kurtosis

    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02"] * 4 + ["2024-01-03"] * 4),
            "instrument": ["AAA", "BBB", "CCC", "DDD"] * 2,
            "value": [1.0, 2.0, 4.0, 8.0, -2.0, 0.0, 3.0, 9.0],
        }
    )

    def values(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return frame

    run_spec = replace(_run_spec(), execution_backend=execution_backend)
    canonical_kurt = evaluate_factor_expression("KURT($close)", run_spec, qlib_evaluator=values)
    source_kurt = evaluate_factor_expression(
        "KURT($close)",
        run_spec,
        source_profile="alphaloop_function_lib_v1",
        qlib_evaluator=values,
    )
    median = evaluate_factor_expression("MEDIAN($close)", run_spec, qlib_evaluator=values)
    scale = evaluate_factor_expression("SCALE($close, 2)", run_spec, qlib_evaluator=values)
    canonical_scale = evaluate_factor_expression(
        "CS_SCALE($close)", run_spec, qlib_evaluator=values
    )

    expected_canonical = [
        kurtosis(values_, fisher=True, bias=False)
        for values_ in ([1.0, 2.0, 4.0, 8.0], [-2.0, 0.0, 3.0, 9.0])
    ]
    expected_biased = [
        kurtosis(values_, fisher=True, bias=True)
        for values_ in ([1.0, 2.0, 4.0, 8.0], [-2.0, 0.0, 3.0, 9.0])
    ]
    np.testing.assert_allclose(
        canonical_kurt["value"], np.repeat(expected_canonical, 4), rtol=1e-14, atol=1e-14
    )
    np.testing.assert_allclose(
        source_kurt["value"], np.repeat(expected_biased, 4), rtol=1e-14, atol=1e-14
    )
    np.testing.assert_allclose(median["value"], [3.0] * 4 + [1.5] * 4)
    np.testing.assert_allclose(
        scale["value"],
        np.array([1.0, 2.0, 4.0, 8.0, -2.0, 0.0, 3.0, 9.0])
        * np.repeat([2.0 / 15.0, 2.0 / 14.0], 4),
    )
    np.testing.assert_allclose(canonical_scale["value"], scale["value"] / 2.0)


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_product_aliases_share_run_wide_missing_policy(execution_backend: str) -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"] * 2),
            "instrument": ["AAA"] * 3 + ["BBB"] * 3,
            "value": [2.0, 3.0, 4.0, 5.0, np.nan, 7.0],
        }
    )

    def values(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return frame

    run_spec = replace(_run_spec(), execution_backend=execution_backend)
    canonical = evaluate_factor_expression("TS_PRODUCT($close, 2)", run_spec, qlib_evaluator=values)
    alias = evaluate_factor_expression("PROD($close, 2)", run_spec, qlib_evaluator=values)

    np.testing.assert_allclose(canonical["value"], [2.0, 5.0, 6.0, 5.0, 12.0, 7.0])
    np.testing.assert_allclose(alias["value"], canonical["value"])


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_sequence_and_skew_batch_match_standalone_results(execution_backend: str) -> None:
    specs = [
        FactorSpec("sequence", "sequence", "TS_CORR($close, SEQUENCE(3), 3)"),
        FactorSpec(
            "skew",
            "skew",
            "SKEW($return)",
            metadata={"source_profile": "alphaloop_function_lib_v1"},
        ),
    ]
    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-04",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        execution_backend=execution_backend,
    )

    def values(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression in {"$close", "($close / Ref($close, 1) - 1)"}
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"] * 3
                ),
                "instrument": ["AAA"] * 4 + ["BBB"] * 4 + ["CCC"] * 4,
                "value": [1.0, 2.0, 4.0, 8.0, 2.0, 3.0, 5.0, 9.0, 5.0, 4.0, 2.0, 1.0],
            }
        )

    expected = [evaluate_factor(spec, run_spec, qlib_evaluator=values) for spec in specs]
    actual = evaluate_factor_batch(specs, run_spec, qlib_evaluator=values)

    assert actual.success_count == len(specs)
    for standalone, batched in zip(expected, actual.results, strict=True):
        assert standalone.panel is not None
        assert batched.panel is not None
        pd.testing.assert_frame_equal(batched.panel, standalone.panel)


def test_propagating_condition_missing_keeps_unknown_ternary_result_unknown() -> None:
    def values(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        values_by_expression = {
            "$close": [np.nan, 1.0],
            # Default policy delegates the complete ternary to Qlib.  The
            # injected backend models Qlib's two-valued comparison result;
            # the propagate profile instead evaluates the raw field locally.
            "If($close > 0, 1, 2)": [2.0, 1.0],
        }
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                "instrument": ["AAA", "AAA"],
                "value": values_by_expression[expression],
            }
        )

    default_out = evaluate_factor_expression(
        "$close > 0 ? 1 : 2",
        _run_spec(),
        qlib_evaluator=values,
    )
    propagated_out = evaluate_factor_expression(
        "$close > 0 ? 1 : 2",
        _run_spec(policy=FactorEvaluationPolicy(condition_missing="propagate")),
        qlib_evaluator=values,
    )

    assert default_out["value"].tolist() == [2.0, 1.0]
    assert np.isnan(propagated_out["value"].tolist()[0])
    assert propagated_out["value"].tolist()[1] == 1.0


def test_rewritten_condition_calls_materialize_under_observed_history() -> None:
    calls: list[str] = []

    def raw_fields(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        calls.append(expression)
        values = {
            "$close": [2.0, 1.0],
            "$open": [1.0, 2.0],
            "$volume": [1.0, 3.0],
        }
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                "instrument": ["AAA", "AAA"],
                "value": values[expression],
            }
        )

    run_spec = replace(
        _run_spec(),
        history_policy="instrument_observation_continuity",
        history_start_time="2023-11-01",
    )
    if_out = evaluate_factor_expression(
        "IF($close > $open, $close, 0)", run_spec, qlib_evaluator=raw_fields
    )
    count_out = evaluate_factor_expression(
        "COUNT($volume > TS_MEAN($volume, 20), 5)",
        run_spec,
        qlib_evaluator=raw_fields,
    )

    assert if_out["value"].tolist() == [2.0, 0.0]
    assert count_out["value"].tolist() == [0.0, 1.0]
    assert set(calls) == {"$close", "$open", "$volume"}


def test_rewritten_count_honors_nondefault_condition_policy() -> None:
    calls: list[str] = []

    def raw_volume(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        calls.append(expression)
        values = {
            "$volume": [1.0, 3.0],
            "Mean($volume, 20)": [1.0, 2.0],
        }
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                "instrument": ["AAA", "AAA"],
                "value": values[expression],
            }
        )

    output = evaluate_factor_expression(
        "COUNT($volume > TS_MEAN($volume, 20), 5)",
        _run_spec(policy=FactorEvaluationPolicy(condition_missing="propagate")),
        qlib_evaluator=raw_volume,
    )

    assert output["value"].tolist() == [0.0, 1.0]
    assert calls == ["$volume", "Mean($volume, 20)"]


def test_numpy_matrix_backend_matches_pandas_for_nested_cross_sectional_zscore() -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    [
                        "2024-01-01",
                        "2024-01-02",
                        "2024-01-01",
                        "2024-01-02",
                        "2024-01-01",
                    ]
                ),
                "instrument": ["AAA", "AAA", "BBB", "BBB", "CCC"],
                "value": [3500.0, 2.0, 3530.0, 2.0, 3470.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-02",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    expression = "ZSCORE(RANK($close))"
    expected = evaluate_factor_expression(expression, run_spec, qlib_evaluator=observed_rows)
    actual = evaluate_factor_expression(
        expression,
        replace(run_spec, execution_backend="numpy"),
        qlib_evaluator=observed_rows,
    )

    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("expression", ["ZSCORE_SAMPLE($close)", "ZSCORE_POPULATION($close)"])
def test_numpy_matrix_backend_matches_pandas_for_zscore_aliases(expression: str) -> None:
    def observed_rows(raw_expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert raw_expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01"] * 3),
                "instrument": ["AAA", "BBB", "CCC"],
                "value": [3500.0, 3530.0, 3470.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-01",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    expected = evaluate_factor_expression(expression, run_spec, qlib_evaluator=observed_rows)
    actual = evaluate_factor_expression(
        expression,
        replace(run_spec, execution_backend="numpy"),
        qlib_evaluator=observed_rows,
    )

    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize(
    "expression",
    [
        "ABS($close)",
        "SIGN($close)",
        "LOG($close)",
        "LOG1P($close)",
        "SQRT($close)",
        "EXP($close)",
        "INV($close)",
        "FLOOR($close)",
        "POW($close, 2)",
        "MAX($close, 0)",
        "MIN($close, 0)",
    ],
)
def test_numpy_matrix_backend_matches_pandas_for_elementwise_calls_with_sparse_non_finite_values(
    expression: str,
) -> None:
    def observed_rows(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    ["2024-01-01", "2024-01-02", "2024-01-01", "2024-01-02", "2024-01-01"]
                ),
                "instrument": ["AAA", "AAA", "BBB", "BBB", "CCC"],
                # CCC has no second-date key; AAA has a real missing value.
                "value": [-2.3, np.nan, -np.inf, 2.7, -0.0],
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-02",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
    )
    expected = evaluate_factor_expression(expression, run_spec, qlib_evaluator=observed_rows)
    actual = evaluate_factor_expression(
        expression,
        replace(run_spec, execution_backend="numpy"),
        qlib_evaluator=observed_rows,
    )

    pd.testing.assert_frame_equal(actual, expected)
    assert actual["instrument"].tolist() == ["AAA", "BBB", "CCC", "AAA", "BBB"]
    if expression == "INV($close)":
        np.testing.assert_allclose(
            actual["value"].to_numpy(),
            [1.0 / -2.3, -0.0, np.nan, np.nan, 1.0 / 2.7],
            equal_nan=True,
        )
    elif expression == "FLOOR($close)":
        np.testing.assert_allclose(
            actual["value"].to_numpy(),
            [-3.0, np.nan, -0.0, np.nan, 2.0],
            equal_nan=True,
        )


def _sma_close_field(expression: str, _: FactorRunSpec) -> pd.DataFrame:
    assert expression == "$close"
    values = [10.0, 11.0, 13.0, 12.0, 15.0, 14.0, 18.0, 17.0]
    return pd.DataFrame(
        {
            "datetime": pd.to_datetime([f"2024-01-{day:02d}" for day in range(1, 9)]),
            "instrument": ["AAA"] * 8,
            "value": values,
        }
    )


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_canonical_sma_matches_the_documented_recursion_end_to_end(
    execution_backend: str,
) -> None:
    out = evaluate_factor_expression(
        "SMA($close, 3, 2)",
        FactorRunSpec(
            provider_uri="/tmp/qlib",
            market="csi300",
            start_time="2024-01-01",
            end_time="2024-01-08",
            history_policy="instrument_observation_continuity",
            history_start_time="2024-01-01",
            execution_backend=execution_backend,
        ),
        qlib_evaluator=_sma_close_field,
    )

    values = [10.0, 11.0, 13.0, 12.0, 15.0, 14.0, 18.0, 17.0]
    state = values[0]
    expected = [state]
    for value in values[1:]:
        state = (state * (3 - 2) + 2 * value) / 3.0
        expected.append(state)

    np.testing.assert_allclose(
        out["value"].to_numpy(dtype=np.float64), expected, rtol=0.0, atol=1e-12
    )
    # The canonical contract is exactly pandas' unadjusted EWM.
    np.testing.assert_allclose(
        out["value"].to_numpy(dtype=np.float64),
        pd.Series(values).ewm(alpha=2 / 3, adjust=False).mean().to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_pandas_and_numpy_backends_agree_on_both_sma_variants(execution_backend: str) -> None:
    spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-08",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        execution_backend=execution_backend,
    )
    canonical = evaluate_factor_expression(
        "SMA($close, 4, 1)", spec, qlib_evaluator=_sma_close_field
    )
    adjusted = evaluate_factor_expression(
        "SMA_EWM_ADJUSTED($close, 4, 1)", spec, qlib_evaluator=_sma_close_field
    )

    values = [10.0, 11.0, 13.0, 12.0, 15.0, 14.0, 18.0, 17.0]
    expected_adjusted = pd.Series(values).ewm(alpha=0.25, adjust=True).mean()
    np.testing.assert_allclose(
        adjusted["value"].to_numpy(dtype=np.float64),
        expected_adjusted.to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=1e-12,
    )
    # The two conventions must not be interchangeable, or the variant is pointless.
    # Both now start at the first observation, so they agree at t=0 by
    # construction; the divergence shows up from the second observation on.
    canonical_values = canonical["value"].to_numpy(dtype=np.float64)
    adjusted_values = adjusted["value"].to_numpy(dtype=np.float64)
    assert canonical_values[0] == pytest.approx(adjusted_values[0])
    assert not np.allclose(canonical_values[1:5], adjusted_values[1:5])


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_adjusted_sma_matches_source_gap_emission_end_to_end(execution_backend: str) -> None:
    dates = pd.date_range("2024-01-01", periods=8)
    values = [10.0, 11.0, 13.0, np.nan, np.nan, 14.0, 18.0, 17.0]

    def close_field(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {"datetime": dates, "instrument": ["AAA"] * len(dates), "value": values}
        )

    spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-08",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        execution_backend=execution_backend,
    )
    actual = evaluate_factor_expression(
        "SMA_EWM_ADJUSTED($close, 4, 1)", spec, qlib_evaluator=close_field
    )["value"].to_numpy(dtype=np.float64)
    expected = (
        pd.Series(values)
        .ewm(alpha=0.25, adjust=True, ignore_na=False, min_periods=1)
        .mean()
        .to_numpy(dtype=np.float64)
    )

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)
    assert actual[3] == pytest.approx(actual[2])
    assert actual[4] == pytest.approx(actual[2])


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
@pytest.mark.parametrize("expression", ["DECAY_LINEAR($close, 5)", "DECAYLINEAR($close, 5)"])
def test_linear_decay_spellings_match_source_weighting_end_to_end(
    execution_backend: str,
    expression: str,
) -> None:
    spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-08",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        execution_backend=execution_backend,
    )

    out = evaluate_factor_expression(expression, spec, qlib_evaluator=_sma_close_field)

    values = pd.Series([10.0, 11.0, 13.0, 12.0, 15.0, 14.0, 18.0, 17.0])
    weights = np.arange(1, 6, dtype=np.float64)
    weights /= weights.sum()
    expected = values.rolling(5, min_periods=1).apply(
        lambda frame: np.sum(frame * weights[: len(frame)]),
        raw=True,
    )
    np.testing.assert_allclose(
        out["value"].to_numpy(dtype=np.float64),
        expected.to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_linear_decay_honours_strict_window_policy_end_to_end(execution_backend: str) -> None:
    spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-08",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        execution_backend=execution_backend,
        evaluation_policy=STRICT_WINDOW_DAILY_V1,
    )

    out = evaluate_factor_expression(
        "DECAY_LINEAR($close, 5)",
        spec,
        qlib_evaluator=_sma_close_field,
    )

    assert out["value"].iloc[:4].isna().all()
    assert out["value"].iloc[4:].notna().all()


def _issue93_regression_field(expression: str, _: FactorRunSpec) -> pd.DataFrame:
    assert expression in {"$close", "$open"}
    rows = []
    for instrument_index, instrument in enumerate(["AAA", "BBB"]):
        for day_index, date in enumerate(pd.date_range("2024-01-01", periods=5)):
            independent = float(instrument_index + day_index + 1)
            rows.append(
                {
                    "datetime": date,
                    "instrument": instrument,
                    "value": independent if expression == "$open" else 2.0 * independent + 3.0,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_issue93_regression_gaps_execute_pair_and_sequence_paths(
    execution_backend: str,
) -> None:
    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-05",
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        execution_backend=execution_backend,
    )
    outputs = {
        "beta": evaluate_factor_expression(
            "REGBETA($close, $open, 3)",
            run_spec,
            qlib_evaluator=_issue93_regression_field,
        ),
        "residual": evaluate_factor_expression(
            "REGRESI($close, $open, 3)",
            run_spec,
            qlib_evaluator=_issue93_regression_field,
        ),
        "sequence_beta": evaluate_factor_expression(
            "REGBETA($close, SEQUENCE(5), 3)",
            run_spec,
            qlib_evaluator=_issue93_regression_field,
        ),
        "sequence_residual": evaluate_factor_expression(
            "REGRESI($close, SEQUENCE(5), 3)",
            run_spec,
            qlib_evaluator=_issue93_regression_field,
        ),
    }

    for name in ("beta", "sequence_beta"):
        grouped = (
            outputs[name].sort_values(["instrument", "datetime"]).groupby("instrument")["value"]
        )
        assert grouped.head(1).isna().all()
        np.testing.assert_allclose(grouped.tail(4), 2.0, atol=1e-13)
    for name in ("residual", "sequence_residual"):
        grouped = (
            outputs[name].sort_values(["instrument", "datetime"]).groupby("instrument")["value"]
        )
        assert grouped.head(1).isna().all()
        np.testing.assert_allclose(grouped.tail(4), 0.0, atol=1e-13)
