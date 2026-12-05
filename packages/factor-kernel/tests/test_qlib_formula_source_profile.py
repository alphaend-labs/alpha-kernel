"""The built-in ``qlib_formula_v1`` profile and the Qlib spellings it relies on.

Three things are pinned here:

- every profile mapping, written the way Qlib spells it;
- the Qlib spellings the shared normalizer owns instead of the profile
  (``Sub`` / ``Mul`` / ``Div`` and the case-sensitive ``Max`` / ``Min`` /
  ``Rank`` / ``Mad``), which must keep their meaning with the profile on;
- ``TS_ARGMAX_FROM_START`` / ``TS_ARGMIN_FROM_START``, the targets of Qlib's
  ``IdxMax`` / ``IdxMin``, against a direct implementation of Qlib's definition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.factors import (
    QLIB_FORMULA_V1,
    SOURCE_PROFILES,
    FactorRunSpec,
    build_execution_plan,
    evaluate_factor_expression,
)
from factor_kernel.factors.expr.matrix_materializer import (
    matrix_rolling_argmax,
    matrix_rolling_argmax_from_start,
    matrix_rolling_argmin_from_start,
)
from factor_kernel.factors.panel import panel_value_from_long
from factor_kernel.kernel_capabilities import get_kernel_capabilities
from factor_kernel.semantics import STRICT_WINDOW_DAILY_V1

pytestmark = pytest.mark.spec("SPEC-0005")

PROFILE = QLIB_FORMULA_V1.name
BACKENDS = ("pandas", "numpy")


def _profiled(expression: str, *, source_profile: str | None = PROFILE) -> str:
    return build_execution_plan(expression, source_profile=source_profile).normalized_expression


def _run_spec(*, end: str, backend: str = "pandas", **overrides) -> FactorRunSpec:
    return FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time=end,
        history_policy="instrument_observation_continuity",
        history_start_time="2024-01-01",
        execution_backend=backend,
        **overrides,
    )


def _leaf_frame(values: dict[str, list[float]]) -> pd.DataFrame:
    length = len(next(iter(values.values())))
    dates = pd.bdate_range("2024-01-01", periods=length)
    return pd.DataFrame(
        [
            {"datetime": date, "instrument": instrument, "value": series[index]}
            for instrument, series in values.items()
            for index, date in enumerate(dates)
        ]
    )


def _evaluate(
    expression: str,
    values: dict[str, list[float]],
    *,
    backend: str = "pandas",
    source_profile: str | None = PROFILE,
    **overrides,
) -> pd.DataFrame:
    frame = _leaf_frame(values)

    def leaf(_: str, __: FactorRunSpec) -> pd.DataFrame:
        return frame

    end = frame["datetime"].max().strftime("%Y-%m-%d")
    result = evaluate_factor_expression(
        expression,
        _run_spec(end=end, backend=backend, **overrides),
        source_profile=source_profile,
        qlib_evaluator=leaf,
    )
    return result.sort_values(["instrument", "datetime"]).reset_index(drop=True)


def _qlib_idx_oracle(values: list[float], window: int, *, maximum: bool) -> list[float]:
    """Qlib's ``IdxMax`` / ``IdxMin``: ``rolling(n, min_periods=1).apply(argmax + 1)``."""
    reducer = np.argmax if maximum else np.argmin
    return (
        pd.Series(values, dtype="float64")
        .rolling(window, min_periods=1)
        .apply(lambda window_values: reducer(window_values) + 1, raw=True)
        .tolist()
    )


def test_profile_is_built_in_and_declared_in_capabilities() -> None:
    assert SOURCE_PROFILES[PROFILE] is QLIB_FORMULA_V1

    capabilities = get_kernel_capabilities()
    declared = {profile["name"]: profile for profile in capabilities["source_profiles"]}
    assert declared[PROFILE]["fingerprint"] == QLIB_FORMULA_V1.fingerprint
    operators = {operator["name"]: operator for operator in capabilities["operators"]}
    for name in ("TS_ARGMAX_FROM_START", "TS_ARGMIN_FROM_START"):
        for backend in BACKENDS:
            assert operators[name]["backends"][backend]["executable"], (name, backend)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Ref($close, 1)", "DELAY($close, 1)"),
        ("Corr($close, $open, 10)", "TS_CORR($close, $open, 10)"),
        ("Cov($close, $open, 10)", "TS_COVARIANCE($close, $open, 10)"),
        ("Quantile($close, 10, 0.8)", "TS_QUANTILE($close, 10, 0.8)"),
        ("Slope($close, 10)", "TS_SLOPE($close, 10)"),
        ("Rsquare($close, 10)", "TS_RSQUARE($close, 10)"),
        ("Resi($close, 10)", "TS_RESI($close, 10)"),
        ("Skew($close, 10)", "TS_SKEW($close, 10)"),
        ("Kurt($close, 10)", "TS_KURT($close, 10)"),
        ("Med($close, 10)", "TS_MEDIAN($close, 10)"),
        ("Power($close, 2)", "POW($close, 2)"),
        ("Greater($close, $open)", "MAX($close, $open)"),
        ("Less($close, $open)", "MIN($close, $open)"),
        ("IdxMax($close, 10)", "TS_ARGMAX_FROM_START($close, 10)"),
        ("IdxMin($close, 10)", "TS_ARGMIN_FROM_START($close, 10)"),
    ],
)
def test_each_qlib_spelling_maps_to_its_canonical_operator(source: str, expected: str) -> None:
    assert _profiled(source) == expected


def test_profile_mappings_are_exactly_the_tested_spellings() -> None:
    # A mapping added without a row in the test above would ship unpinned.
    assert {mapping.mapping_id for mapping in QLIB_FORMULA_V1.call_mappings} == {
        "REF/2->DELAY",
        "CORR/3->TS_CORR",
        "COV/3->TS_COVARIANCE",
        "QUANTILE/3->TS_QUANTILE",
        "SLOPE/2->TS_SLOPE",
        "RSQUARE/2->TS_RSQUARE",
        "RESI/2->TS_RESI",
        "SKEW/2->TS_SKEW",
        "KURT/2->TS_KURT",
        "MED/2->TS_MEDIAN",
        "POWER/2->POW",
        "GREATER/2->MAX",
        "LESS/2->MIN",
        "IDXMAX/2->TS_ARGMAX_FROM_START",
        "IDXMIN/2->TS_ARGMIN_FROM_START",
    }


@pytest.mark.parametrize("spelling", ["Ref", "REF", "ref"])
def test_matching_ignores_case_of_qlib_names(spelling: str) -> None:
    assert _profiled(f"{spelling}($close, 1)") == "DELAY($close, 1)"


def test_qlib_spellings_are_not_rewritten_without_the_profile() -> None:
    plan = build_execution_plan("Ref($close, 1)").resolve(_run_spec(end="2024-01-31"))

    assert plan.normalized_expression == "Ref($close, 1)"
    assert plan.status == "unsupported"


def test_mixed_canonical_and_qlib_spellings_rewrite_only_the_qlib_calls() -> None:
    assert _profiled("TS_SUM($close, 5) / Ref($close, 5) + IdxMax(TS_MEAN($close, 3), 5)") == (
        "TS_SUM($close, 5) / DELAY($close, 5) + TS_ARGMAX_FROM_START(TS_MEAN($close, 3), 5)"
    )


@pytest.mark.parametrize("source_profile", [None, PROFILE])
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Sub($close, $open)", "($close) - ($open)"),
        ("Mul($close, 2)", "($close) * (2)"),
        ("Div($close, $open)", "($close) / ($open)"),
        (
            "Div(Sub($close, Ref($close, 1)), Mul(Ref($close, 1), 2))",
            "(($close) - (Ref($close, 1))) / ((Ref($close, 1)) * (2))",
        ),
        ("Sub($close, $open) * 2", "(($close) - ($open)) * 2"),
    ],
)
def test_sub_mul_div_are_source_call_syntax_with_or_without_the_profile(
    source: str,
    expected: str,
    source_profile: str | None,
) -> None:
    if source_profile is not None:
        expected = expected.replace("Ref($close, 1)", "DELAY($close, 1)")
    assert _profiled(source, source_profile=source_profile) == expected


@pytest.mark.parametrize("backend", BACKENDS)
def test_sub_mul_div_evaluate_like_infix_arithmetic(backend: str) -> None:
    values = {"AAA": [1.0, 2.0, 4.0, 3.0], "BBB": [5.0, 4.0, 6.0, 8.0]}
    lowered = _evaluate(
        "Div(Sub($close, Ref($close, 1)), Mul(Ref($close, 1), 2))", values, backend=backend
    )
    infix = _evaluate(
        "($close - DELAY($close, 1)) / (DELAY($close, 1) * 2)",
        values,
        backend=backend,
        source_profile=None,
    )
    pd.testing.assert_frame_equal(lowered, infix)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # Title case is Qlib's rolling form; all caps is canonical and different.
        ("Max($close, 20)", "TS_MAX($close, 20)"),
        ("MAX($close, $open)", "MAX($close, $open)"),
        ("Min($close, 20)", "TS_MIN($close, 20)"),
        ("MIN($close, $open)", "MIN($close, $open)"),
        ("Rank($close, 20)", "TS_RANK($close, 20)"),
        ("RANK($close)", "RANK($close)"),
        ("Mad($close, 20)", "TS_MAD($close, 20)"),
        # Only the two-argument Skew / Kurt are rolling.
        ("SKEW($close)", "SKEW($close)"),
        ("KURT($close)", "KURT($close)"),
    ],
)
def test_case_sensitive_spellings_keep_their_meaning_with_the_profile(
    source: str,
    expected: str,
) -> None:
    assert _profiled(source) == expected
    assert _profiled(source, source_profile=None) == expected


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("maximum", [True, False])
def test_idx_extremum_matches_qlib_definition_including_short_windows_and_ties(
    backend: str,
    maximum: bool,
) -> None:
    # No NaN here: on finite windows the run policy and Qlib agree on which
    # windows emit, so the comparison covers the short windows at the start.
    values = {
        "RISE": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "FALL": [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        "TIES": [5.0, 5.0, 1.0, 5.0, 1.0, 1.0, 5.0, 5.0],
        "ZIGZAG": [3.0, -1.0, 4.0, 1.5, 9.0, 2.6, 5.0, -3.5],
    }
    window = 4
    name = "IdxMax" if maximum else "IdxMin"

    actual = _evaluate(f"{name}($close, {window})", values, backend=backend)

    for instrument, series in values.items():
        observed = actual.loc[actual["instrument"] == instrument, "value"].tolist()
        assert observed == _qlib_idx_oracle(series, window, maximum=maximum), instrument


@pytest.mark.parametrize("backend", BACKENDS)
def test_idx_extremum_counts_the_window_actually_used(backend: str) -> None:
    values = {"AAA": [3.0, 1.0, 2.0, 5.0, 4.0, 0.0]}
    window = 4

    from_start = _evaluate("IdxMax($close, 4)", values, backend=backend)["value"]
    periods_since = _evaluate("TS_ARGMAX($close, 4)", values, backend=backend)["value"]
    rows_in_window = np.minimum(np.arange(1, len(values["AAA"]) + 1), window)

    # rows - TS_ARGMAX holds for every window; window - TS_ARGMAX only once full.
    np.testing.assert_array_equal(from_start, rows_in_window - periods_since)
    assert from_start.tolist()[:3] == [1.0, 1.0, 1.0]
    assert (window - periods_since).tolist()[:3] == [4.0, 3.0, 2.0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_idx_extremum_obeys_the_strict_window_policy(backend: str) -> None:
    values = {"AAA": [3.0, 1.0, 2.0, 5.0, 4.0, 0.0]}

    actual = _evaluate(
        "IdxMin($close, 3)",
        values,
        backend=backend,
        evaluation_policy=STRICT_WINDOW_DAILY_V1,
    )["value"].tolist()

    assert actual[:2] == [pytest.approx(np.nan, nan_ok=True)] * 2
    assert actual[2:] == [2.0, 1.0, 1.0, 3.0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_idx_extremum_skips_nan_but_counts_its_row(backend: str) -> None:
    # NaN takes no part in choosing the extreme (arg-position NaN policy), yet
    # keeps its row, so positions after it are not compressed. Qlib's raw
    # numpy argmax would pick the NaN instead; that is a documented difference.
    values = {"AAA": [1.0, np.nan, 0.5, 2.0]}

    maxima = _evaluate("IdxMax($close, 3)", values, backend=backend)["value"].tolist()
    minima = _evaluate("IdxMin($close, 3)", values, backend=backend)["value"].tolist()

    assert maxima == [1.0, 1.0, 1.0, 3.0]
    assert minima == [1.0, 1.0, 3.0, 2.0]


@pytest.mark.parametrize("maximum", [True, False])
def test_from_start_kernel_matches_slow_oracle_across_blocks(maximum: bool) -> None:
    rng = np.random.default_rng(20261205)
    values = np.round(rng.standard_normal((4, 29)), decimals=1)
    values[rng.random(values.shape) < 0.15] = np.nan
    dates = pd.bdate_range("2024-01-01", periods=values.shape[1])
    frame = pd.DataFrame(
        [
            {"datetime": date, "instrument": f"I{row}", "value": values[row, column]}
            for row in range(values.shape[0])
            for column, date in enumerate(dates)
        ]
    )
    source = panel_value_from_long(frame)
    kernel = matrix_rolling_argmax_from_start if maximum else matrix_rolling_argmin_from_start

    for window in (1, 2, 5, 8, 29, 40):
        for min_periods in sorted({1, min(3, window), window}):
            actual = (
                kernel(source, window, min_periods=min_periods)
                .to_long(value_name="value")
                .sort_values(["instrument", "datetime"])["value"]
                .to_numpy()
                .reshape(values.shape)
            )
            expected = np.full(values.shape, np.nan)
            for row in range(values.shape[0]):
                for end in range(values.shape[1]):
                    start = max(0, end - window + 1)
                    current = values[row, start : end + 1]
                    valid = np.flatnonzero(np.isfinite(current))
                    if valid.size < min_periods:
                        continue
                    pick = np.argmax if maximum else np.argmin
                    expected[row, end] = valid[pick(current[valid])] + 1
            np.testing.assert_array_equal(actual, expected, err_msg=f"{window=} {min_periods=}")

            if maximum:
                full = matrix_rolling_argmax(source, window, min_periods=window)
                full_values = (
                    full.to_long(value_name="value")
                    .sort_values(["instrument", "datetime"])["value"]
                    .to_numpy()
                    .reshape(values.shape)
                )
                # On full windows the two directions are exact complements.
                if min_periods == window:
                    np.testing.assert_array_equal(actual, window - full_values)
