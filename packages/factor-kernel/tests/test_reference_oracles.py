from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd

from factor_kernel.conformance import (
    OperatorCase,
    RationalRollingReferenceAdapter,
    StableRollingReferenceAdapter,
)


def test_stable_reference_matches_exact_fraction_on_ill_conditioned_variance() -> None:
    values = 1e8 + np.linspace(-0.026, 0.026, 41, dtype=np.float64)
    case = OperatorCase("ill_conditioned", "TS_VAR", args=(values[None, :], 20))

    actual = StableRollingReferenceAdapter().evaluate_operator(case)[0, -1]
    window = [Fraction.from_float(float(value)) for value in values[-20:]]
    mean = sum(window, Fraction()) / len(window)
    expected = float(sum((value - mean) ** 2 for value in window) / (len(window) - 1))

    assert actual == expected


def test_ill_conditioned_fixture_rejects_pandas_as_the_variance_oracle() -> None:
    values = 1e8 + np.linspace(-0.026, 0.026, 41, dtype=np.float64)
    case = OperatorCase("ill_conditioned", "TS_VAR", args=(values[None, :], 20))
    stable = StableRollingReferenceAdapter().evaluate_operator(case)[0, -1]
    pandas_value = pd.Series(values).rolling(20, min_periods=1).var().iloc[-1]

    assert abs(float(pandas_value) - stable) > 1e-10


def test_stable_reference_keeps_absent_keys_distinct_from_observed_nan() -> None:
    values = np.array([[1.0, np.nan, 4.0], [1.0, np.nan, 4.0]])
    case = OperatorCase(
        "observed_domain",
        "TS_MEAN",
        args=(values, 2),
        kwargs={"min_periods": 1},
        metadata={"observation_mask": [[True, True, True], [True, False, True]]},
    )

    actual = StableRollingReferenceAdapter().evaluate_operator(case)

    # An observed NaN remains an output key and can still have a valid rolling
    # result from the preceding finite value; an absent key stays outside the
    # computation and the output domain.
    np.testing.assert_allclose(actual[0], [1.0, 1.0, 4.0], equal_nan=True)
    np.testing.assert_allclose(actual[1], [1.0, np.nan, 2.5], equal_nan=True)


def test_rational_reference_matches_exact_fraction_for_variance_family() -> None:
    values = np.array([[0.1, 0.2, 0.4, 0.8]], dtype=np.float64)
    adapter = RationalRollingReferenceAdapter()
    window = [Fraction.from_float(float(value)) for value in values[0, -3:]]
    mean = sum(window, Fraction()) / len(window)
    variance = sum(((value - mean) ** 2 for value in window), Fraction()) / 2

    variance_actual = adapter.evaluate_operator(
        OperatorCase("rational_var", "TS_VAR", args=(values, 3))
    )[0, -1]
    std_actual = adapter.evaluate_operator(
        OperatorCase("rational_std", "TS_STD", args=(values, 3))
    )[0, -1]
    zscore_actual = adapter.evaluate_operator(
        OperatorCase("rational_zscore", "TS_ZSCORE", args=(values, 3))
    )[0, -1]

    assert variance_actual == float(variance)
    assert std_actual == np.sqrt(float(variance))
    assert zscore_actual == (float(window[-1] - mean) / np.sqrt(float(variance)))


def test_rational_reference_does_not_accept_non_finite_cells_as_rationals() -> None:
    values = np.array([[1.0, np.nan, 3.0]], dtype=np.float64)
    actual = RationalRollingReferenceAdapter().evaluate_operator(
        OperatorCase("rational_nan", "TS_MEAN", args=(values, 2), kwargs={"min_periods": 1})
    )

    np.testing.assert_allclose(actual, [[1.0, 1.0, 3.0]], equal_nan=True)


def test_pair_references_match_exact_covariance_and_correlation() -> None:
    left = np.array([[0.1, 0.2, 0.4, 0.8]], dtype=np.float64)
    right = np.array([[0.3, 0.1, 0.7, 0.2]], dtype=np.float64)
    left_window = [Fraction.from_float(float(value)) for value in left[0, -3:]]
    right_window = [Fraction.from_float(float(value)) for value in right[0, -3:]]
    left_mean = sum(left_window, Fraction()) / len(left_window)
    right_mean = sum(right_window, Fraction()) / len(right_window)
    cross = sum(
        (
            (x - left_mean) * (y - right_mean)
            for x, y in zip(left_window, right_window, strict=True)
        ),
        Fraction(),
    )
    left_ss = sum(((value - left_mean) ** 2 for value in left_window), Fraction())
    right_ss = sum(((value - right_mean) ** 2 for value in right_window), Fraction())
    expected_covariance = float(cross / (len(left_window) - 1))
    expected_correlation = float(cross) / np.sqrt(float(left_ss * right_ss))

    for adapter, exact in (
        (StableRollingReferenceAdapter(), False),
        (RationalRollingReferenceAdapter(), True),
    ):
        covariance = adapter.evaluate_operator(
            OperatorCase("pair_cov", "TS_COVARIANCE", args=(left, right, 3))
        )[0, -1]
        correlation = adapter.evaluate_operator(
            OperatorCase("pair_corr", "TS_CORR", args=(left, right, 3))
        )[0, -1]

        if exact:
            assert covariance == expected_covariance
            assert correlation == expected_correlation
        else:
            np.testing.assert_allclose(covariance, expected_covariance, rtol=1e-15, atol=0.0)
            np.testing.assert_allclose(correlation, expected_correlation, rtol=1e-15, atol=0.0)


def test_pair_reference_preserves_observed_nan_and_absent_keys() -> None:
    left = np.array([[1.0, 2.0, np.nan, 4.0], [1.0, 2.0, np.nan, 4.0]])
    right = np.array([[2.0, 4.0, np.nan, 8.0], [2.0, 4.0, np.nan, 8.0]])
    case = OperatorCase(
        "pair_domain",
        "TS_CORR",
        args=(left, right, 3),
        kwargs={"min_periods": 2},
        metadata={
            "observation_mask": [
                [True, True, True, True],
                [True, True, False, True],
            ]
        },
    )

    actual = RationalRollingReferenceAdapter().evaluate_operator(case)

    np.testing.assert_allclose(actual[0], [np.nan, 1.0, 1.0, 1.0], equal_nan=True)
    np.testing.assert_allclose(actual[1], [np.nan, 1.0, np.nan, 1.0], equal_nan=True)


def test_pair_reference_rejects_mismatched_shapes() -> None:
    case = OperatorCase(
        "pair_shape",
        "TS_COVARIANCE",
        args=(np.ones((1, 4)), np.ones((2, 4)), 3),
    )

    with np.testing.assert_raises_regex(ValueError, "same shape"):
        RationalRollingReferenceAdapter().evaluate_operator(case)
