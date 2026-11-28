from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.factors import (
    NATIVE_OPERATOR_NAMES,
    FixedPanel,
    native_cross_sectional_skew,
    native_percentile,
    native_regresi,
    native_sequence,
    native_sumac,
    native_sumif,
)


def test_native_operator_registry_exposes_gap_implementations() -> None:
    assert NATIVE_OPERATOR_NAMES == {
        "SEQUENCE",
        "SKEW",
    }


def test_native_sumif_uses_false_and_missing_conditions_as_zero() -> None:
    values = np.array(
        [
            [1.0, -2.0, 3.0, 4.0],
            [np.nan, 2.0, -1.0, 5.0],
        ]
    )
    condition = np.array(
        [
            [1.0, 0.0, 1.0, 1.0],
            [np.nan, 1.0, 1.0, 0.0],
        ]
    )

    out = native_sumif(values, 3, condition)

    np.testing.assert_allclose(out, [[1.0, 1.0, 4.0, 7.0], [0.0, 2.0, 1.0, 1.0]])


def test_native_sumac_uses_rolling_sum_semantics() -> None:
    values = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [1.0, np.nan, 5.0, 9.0],
        ]
    )

    out = native_sumac(values, 2)

    np.testing.assert_allclose(out, [[1.0, 3.0, 5.0, 7.0], [1.0, 1.0, 5.0, 14.0]])


def test_native_rolling_operators_accept_one_shared_min_periods_policy() -> None:
    values = np.array([[1.0, 2.0, 3.0]])
    condition = np.ones_like(values)

    sumif = native_sumif(values, 3, condition, min_periods=3)
    sumac = native_sumac(values, 3, min_periods=3)
    percentile = native_percentile(values, 0.5, 3, min_periods=3)

    assert np.isnan(sumif[0, :2]).all()
    assert np.isnan(sumac[0, :2]).all()
    assert np.isnan(percentile[0, :2]).all()
    np.testing.assert_allclose(sumif[0, 2], 6.0)
    np.testing.assert_allclose(sumac[0, 2], 6.0)
    np.testing.assert_allclose(percentile[0, 2], 2.0)


def test_native_percentile_matches_rolling_quantile_semantics() -> None:
    values = np.array(
        [
            [1.0, 3.0, 5.0, 7.0],
            [1.0, np.nan, 5.0, 9.0],
        ]
    )

    out = native_percentile(values, 0.5, 2)

    np.testing.assert_allclose(out, [[1.0, 2.0, 4.0, 6.0], [1.0, 1.0, 5.0, 7.0]])


def test_native_sequence_broadcasts_date_ordinals() -> None:
    panel = FixedPanel(
        fields={"close": np.ones((2, 4))},
        dates=pd.date_range("2024-01-02", periods=4),
        instruments=pd.Index(["AAA", "BBB"]),
    )

    out = native_sequence(panel, window=3)

    np.testing.assert_allclose(out, [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]])


def test_native_cross_sectional_skew_broadcasts_by_date() -> None:
    values = np.array(
        [
            [1.0, 1.0, np.nan],
            [2.0, 1.0, 5.0],
            [3.0, 1.0, 7.0],
        ]
    )

    out = native_cross_sectional_skew(values)

    np.testing.assert_allclose(out[:, 0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(out[:, 1], [0.0, 0.0, 0.0])
    assert np.isnan(out[:, 2]).all()


def test_native_regresi_returns_current_rolling_residual() -> None:
    x = np.array([[1.0, 2.0, 3.0, 4.0]])
    y = 2.0 * x + 1.0

    out = native_regresi(y, x, 3)

    assert np.isnan(out[0, 0])
    np.testing.assert_allclose(out[0, 1:], [0.0, 0.0, 0.0], atol=1e-12)


def test_native_regresi_handles_degenerate_windows_as_missing() -> None:
    x = np.array([[1.0, 1.0, 1.0]])
    y = np.array([[2.0, 3.0, 4.0]])

    out = native_regresi(y, x, 3)

    assert np.isnan(out).all()


def test_native_operators_reject_bad_inputs() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        native_sumif(np.ones((1, 2)), 0, np.ones((1, 2), dtype=bool))
    with pytest.raises(ValueError, match="within \\[0, 1\\]"):
        native_percentile(np.ones((1, 2)), 1.5, 2)
    with pytest.raises(ValueError, match="expected"):
        native_regresi(np.ones((1, 2)), np.ones((2, 2)), 2)
