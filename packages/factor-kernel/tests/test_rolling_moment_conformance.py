"""SPEC-0005: rolling skewness and kurtosis, adjudicated by exact arithmetic.

``TS_SKEW`` / ``TS_KURT`` used pandas' ``rolling().skew()`` / ``.kurt()``, which
keep raw power sums over the whole history.  On a near-constant window the
fourth central moment is a tiny difference of large sums, and after an extreme
value leaves the window its rounding residue stays in the sums.  On CSI300
history this gave relative errors up to 6% on ``$close`` and an excess kurtosis
of 14.75 where the window's value is 1.62 on ``$volume``.

Both backends now share ``rolling_standardized_moment_values``: each window's
central moments are built from that window's own rows only.  The verdict here
comes from ``RationalRollingReferenceAdapter`` (exact rational arithmetic on the
input floats), never from pandas; pandas' error is reported next to it so a
reader can see why pandas cannot be the gate on these fixtures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.conformance import OperatorCase, RationalRollingReferenceAdapter
from factor_kernel.conformance.adapters import (
    MatrixRollingOperatorAdapter,
    PandasRollingOperatorAdapter,
)
from factor_kernel.factors import FactorRunSpec, evaluate_factor_expression
from factor_kernel.factors.expr.matrix_materializer import rolling_standardized_moment_values

pytestmark = pytest.mark.spec("SPEC-0005")

OPERATORS = ("TS_SKEW", "TS_KURT", "TS_SKEW_BIASED", "TS_KURT_BIASED")
# |kernel - exact| <= TOLERANCE * max(1, |exact|): an absolute bound where the
# exact value is near zero (a symmetric window has zero skewness), a relative
# one elsewhere.  The kernel's worst case on these fixtures is ~1e-14.
TOLERANCE = 1e-12


def _fixtures() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20261205)
    normal = rng.normal(size=(3, 90))
    normal[rng.random(normal.shape) < 0.1] = np.nan
    spikes = rng.lognormal(10.0, 1.0, size=(2, 90))
    spikes[:, ::17] = 1e12
    return {
        # Adjusted prices quoted near 0.42, the shape of the first failure.
        "near_constant": 0.425 + rng.normal(size=(3, 90)) * 1e-4,
        "high_baseline": 1e9 + rng.integers(0, 4, size=(3, 90)) * 1e-3,
        "trend_then_flat": np.concatenate(
            [np.linspace(1e6, 1.0, 45)[None].repeat(2, 0), 0.42 + rng.normal(size=(2, 45)) * 1e-3],
            axis=1,
        ),
        "volume_spikes": spikes,
        "normal_with_gaps": normal,
    }


def _case(operator: str, values: np.ndarray, window: int, min_periods: int, **metadata):
    return OperatorCase(
        f"{operator}-{window}",
        operator,
        args=(values, window),
        kwargs={"min_periods": min_periods},
        metadata=metadata,
    )


def _worst_error(actual: np.ndarray, exact: np.ndarray) -> float:
    both = np.isfinite(actual) & np.isfinite(exact)
    if not both.any():
        return 0.0
    scale = np.maximum(1.0, np.abs(exact[both]))
    return float(np.max(np.abs(actual[both] - exact[both]) / scale))


@pytest.mark.parametrize("operator", OPERATORS)
@pytest.mark.parametrize("window", [4, 5, 10, 20])
@pytest.mark.parametrize("fixture", sorted(_fixtures()))
def test_kernel_matches_exact_arithmetic(fixture: str, window: int, operator: str) -> None:
    values = _fixtures()[fixture]
    for min_periods in (1, window):
        case = _case(operator, values, window, min_periods)
        exact = RationalRollingReferenceAdapter().evaluate_operator(case)
        actual = MatrixRollingOperatorAdapter().evaluate_operator(case)
        assert np.array_equal(np.isnan(actual), np.isnan(exact)), (fixture, min_periods)
        assert _worst_error(actual, exact) <= TOLERANCE, (fixture, min_periods)


@pytest.mark.parametrize("operator", ["TS_SKEW", "TS_KURT"])
def test_pandas_is_not_the_gate_on_ill_conditioned_windows(operator: str) -> None:
    """Report, next to the kernel's, the error that disqualifies pandas."""
    values = _fixtures()["near_constant"]
    case = _case(operator, values, 5, 1)
    exact = RationalRollingReferenceAdapter().evaluate_operator(case)
    kernel = _worst_error(MatrixRollingOperatorAdapter().evaluate_operator(case), exact)
    pandas = _worst_error(PandasRollingOperatorAdapter().evaluate_operator(case), exact)
    assert kernel <= TOLERANCE
    assert pandas > 1e-3 > 1e6 * kernel


@pytest.mark.parametrize("operator", OPERATORS)
@pytest.mark.parametrize("window", [5, 10])
def test_a_value_outside_the_window_does_not_reach_it(operator: str, window: int) -> None:
    """Two histories that differ only in one extreme value give equal windows.

    Every window that excludes the extreme must come out bit-for-bit equal in
    the two histories, and equal to the exact value.  The extreme is placed in
    each position of a block, so it is sometimes in the same block as a later
    window's suffix and sometimes in the block before.
    """
    rng = np.random.default_rng(7)
    length = 6 * window
    calm = 0.425 + rng.normal(size=length) * 3e-3
    for spike in range(window, 3 * window):
        spiked = calm.copy()
        spiked[spike] = 1e12
        values = np.vstack([calm, spiked])
        case = _case(operator, values, window, 1)
        actual = MatrixRollingOperatorAdapter().evaluate_operator(case)
        clear = np.arange(length) >= spike + window
        np.testing.assert_array_equal(actual[1, clear], actual[0, clear], err_msg=str(spike))
    exact = RationalRollingReferenceAdapter().evaluate_operator(
        _case(operator, calm[None], window, 1)
    )
    assert _worst_error(actual[:1], exact) <= TOLERANCE


def test_pandas_keeps_an_extreme_value_after_it_leaves() -> None:
    """The failure the kernel replaces: pandas' later windows change."""
    rng = np.random.default_rng(7)
    calm = 0.425 + rng.normal(size=60) * 3e-3
    spiked = calm.copy()
    spiked[12] = 1e12
    later = slice(30, None)
    before = pd.Series(calm).rolling(10).kurt().to_numpy()[later]
    after = pd.Series(spiked).rolling(10).kurt().to_numpy()[later]
    assert not np.allclose(before, after, rtol=1e-6, equal_nan=True)


def test_degenerate_and_constant_windows() -> None:
    base = 1e12
    step = np.spacing(base)
    rows = np.array(
        [
            [5.0] * 6,
            # Distinct values, but spread at the rounding level of the mean.
            [base + offset * step for offset in range(6)],
            [1.0, 2.0, 4.0, np.nan, 8.0, 9.0],
        ]
    )

    def run(order: int, biased: bool) -> np.ndarray:
        return rolling_standardized_moment_values(
            rows, 6, min_periods=1, order=order, biased=biased
        )

    # Bias-corrected forms keep pandas' and Qlib's constant-window values.
    assert run(3, False)[0, 2:].tolist() == [0.0] * 4
    assert run(4, False)[0, 3:].tolist() == [-3.0] * 3
    # A biased standardized moment is undefined on a constant window.
    assert np.isnan(run(3, True)[0]).all() and np.isnan(run(4, True)[0]).all()
    # A spread at the mean's rounding level has no shape in any form.
    for order in (3, 4):
        for biased in (False, True):
            assert np.isnan(run(order, biased)[1]).all()
    # Too few members: skewness needs 3, kurtosis 4.
    assert np.isnan(run(3, False)[2, :2]).all() and np.isfinite(run(3, False)[2, 2])
    assert np.isnan(run(4, False)[2, :4]).all() and np.isfinite(run(4, False)[2, 4])


@pytest.mark.parametrize("expression", [f"{op}($close, 5)" for op in OPERATORS])
def test_both_backends_share_one_kernel(expression: str) -> None:
    values = _fixtures()["near_constant"].copy()
    values[:, 7::11] = np.nan
    dates = pd.bdate_range("2024-01-01", periods=values.shape[1])
    frame = pd.DataFrame(
        {
            "datetime": np.tile(dates, values.shape[0]),
            "instrument": np.repeat([f"S{i}" for i in range(values.shape[0])], len(dates)),
            "value": values.ravel(),
        }
    )
    # Drop some keys so the observation domains have holes as well as NaNs.
    frame = frame.drop(index=frame.index[5::13]).reset_index(drop=True)

    def evaluator(field: str, _: FactorRunSpec) -> pd.DataFrame:
        assert field.strip() == "$close"
        return frame

    outputs = []
    for backend in ("pandas", "numpy"):
        run_spec = FactorRunSpec(
            provider_uri="/tmp/qlib",
            market="csi300",
            start_time=str(dates[0].date()),
            end_time=str(dates[-1].date()),
            history_policy="instrument_observation_continuity",
            history_start_time=str(dates[0].date()),
            execution_backend=backend,
        )
        outputs.append(evaluate_factor_expression(expression, run_spec, qlib_evaluator=evaluator))
    pd.testing.assert_frame_equal(outputs[0], outputs[1], check_exact=True)
    assert outputs[0]["value"].notna().sum() > 100


def test_instrument_chunks_do_not_change_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    from factor_kernel.factors.expr import matrix_materializer

    values = np.vstack(list(_fixtures().values()))
    whole = rolling_standardized_moment_values(values, 7, min_periods=1, order=4, biased=False)
    monkeypatch.setattr(matrix_materializer, "_MOMENT_ROW_CHUNK", 2)
    chunked = rolling_standardized_moment_values(values, 7, min_periods=1, order=4, biased=False)
    np.testing.assert_array_equal(chunked, whole)
