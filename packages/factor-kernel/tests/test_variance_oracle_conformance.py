"""SPEC-0005: adjudicate the variance family with an independent oracle.

The oracles in ``factor_kernel.conformance.reference_oracles`` were only ever
compared against exact arithmetic or against pandas.  Nothing connected them to
the production matrix kernel they exist to arbitrate, so the clause requiring
that ``TS_VAR`` / ``TS_STD`` / ``TS_ZSCORE`` / ``TS_COVARIANCE`` / ``TS_CORR``
not be gated on pandas alone had no implementation.

These cases drive the real entry point -- ``run_multi_backend_operator_harness``
with ``oracle=`` -- rather than a private two-way comparison, so what they assert
is the same ``status`` / ``oracle_comparisons`` that ``backend_oracle_precision``
reports to a reader.

Two properties are deliberately kept apart:

* a **pass/fail verdict** against the shipped tolerance is fixture-dependent, and
  not only through conditioning.  ``compare_matrices`` tests
  ``|a-b| <= atol + rtol*|b|``, and a rolling variance here is ~1e-4 while its
  standard deviation is ~1e-2, so ``atol/|b|`` dominates ``rtol`` and does so
  100x differently for the two operators.  A fixture tuned until pandas fails on
  ``TS_VAR`` pushes the matrix kernel off ``TS_STD``; no single fixture makes the
  verdict clean for both.
* the **ordering** -- how far each implementation sits from exact arithmetic --
  is stable.  Over baseline, jitter, window and seed, pandas' worst-case
  deviation never came within 2x of the matrix kernel's for ``TS_VAR`` and
  ``TS_STD`` (median ~1.9e4x).  That is the invariant worth pinning.

Asserting "matrix is closer in every cell" would be the fixture-specific version
of the second property: it holds on the fixture below but only 97/120 across
that sweep.
"""

from __future__ import annotations

import numpy as np
import pytest

from factor_kernel.conformance import (
    HarnessConfig,
    OperatorCase,
    RationalRollingReferenceAdapter,
    compare_matrices,
    run_multi_backend_operator_harness,
)
from factor_kernel.conformance.adapters import (
    MatrixRollingOperatorAdapter,
    PandasRollingOperatorAdapter,
)

pytestmark = pytest.mark.spec("SPEC-0005")

WINDOW = 20
SHIPPED = HarnessConfig(atol=1e-12, rtol=1e-10, warmup_runs=0, timed_runs=2)
EXACT, PANDAS, MATRIX = "exact", "pandas", "matrix"


def _adapters() -> dict:
    return {
        EXACT: RationalRollingReferenceAdapter(),
        PANDAS: PandasRollingOperatorAdapter(),
        MATRIX: MatrixRollingOperatorAdapter(),
    }


def _ill_conditioned_values() -> np.ndarray:
    """35,000 baseline with a 0.01 jitter and a slow drift; window cv ~3e-7.

    Not exotic: a 35,000-point index quoted to two decimals in a quiet session
    lands here.  ``TS_STD`` is the operator whose verdict is stable on it --
    over 30 seeds the matrix kernel passed 30/30 and pandas 0/30, while for
    ``TS_VAR`` pandas passed 21/30 on the same draws.
    """
    rng = np.random.default_rng(20260821)
    length = 60
    series = 35_000.0 + np.arange(length) * 0.001 + rng.normal(0.0, 0.01, length)
    return series[None, :]


def _sparse_fixture() -> tuple[np.ndarray, np.ndarray]:
    """Ill-conditioned values on an observation domain with real holes.

    Carries all four states internal #163 asks for: provider rows the panel never
    observed, an observed row whose value is NaN (not the same thing), distinct
    observation positions per instrument, and a ``min_periods`` below the window
    so partial windows are exercised.
    """
    rng = np.random.default_rng(20260822)
    rows, columns = 3, 40
    values = 35_000.0 + rng.normal(0.0, 0.01, (rows, columns)) + np.arange(columns) * 0.001
    mask = np.ones((rows, columns), dtype=bool)
    mask[1, [3, 4, 11, 19, 20, 21, 33]] = False
    mask[2, [1, 7, 8, 9, 15, 27, 28, 36, 37]] = False
    values[2, [12, 13]] = np.nan
    return values, mask


def _case(operator: str, *, sparse: bool = False, min_periods: int | None = None) -> OperatorCase:
    if sparse:
        values, mask = _sparse_fixture()
        # Same window as the dense fixture on purpose: the two then differ only
        # by the mask, so a verdict that changes between them is attributable to
        # the observation domain.  An earlier draft used window 10 here and the
        # TS_STD verdict flipped -- which turned out to track the window, not
        # the holes (see the characterization case below).
        return OperatorCase(
            f"sparse_{operator.lower()}",
            operator,
            args=(values, WINDOW),
            kwargs={"min_periods": min_periods or WINDOW},
            metadata={"observation_mask": mask},
        )
    return OperatorCase(
        f"ill_conditioned_{operator.lower()}",
        operator,
        args=(_ill_conditioned_values(), WINDOW),
        kwargs={"min_periods": min_periods or WINDOW},
    )


def _pair_case(operator: str, *, sparse: bool = False) -> OperatorCase:
    rng = np.random.default_rng(20260827)
    columns = 40
    left = 20.0 + rng.normal(0.0, 1.0, (2, columns)).cumsum(axis=1)
    right = -3.0 + 0.7 * left + rng.normal(0.0, 0.5, (2, columns))
    metadata = {}
    if sparse:
        mask = np.ones_like(left, dtype=bool)
        mask[0, [3, 9, 17, 18, 31]] = False
        mask[1, [1, 7, 8, 22, 35]] = False
        left[0, 13] = np.nan
        right[1, 15] = np.nan
        metadata = {"observation_mask": mask}
    return OperatorCase(
        f"pair_{operator.lower()}",
        operator,
        args=(left, right, 10),
        kwargs={"min_periods": 5},
        metadata=metadata,
    )


def _records(
    cases: list[OperatorCase],
    *,
    oracle: str | None = EXACT,
    allow_unadjudicated: bool = False,
):
    return run_multi_backend_operator_harness(
        cases,
        adapters=_adapters(),
        oracle=oracle,
        allow_unadjudicated=allow_unadjudicated,
        config=SHIPPED,
    )


def _outputs(case: OperatorCase) -> dict[str, np.ndarray]:
    return {name: adapter.evaluate_operator(case) for name, adapter in _adapters().items()}


def _worst_deviation(case: OperatorCase) -> dict[str, float]:
    values = _outputs(case)
    exact = values[EXACT]
    out = {}
    for name in (MATRIX, PANDAS):
        usable = np.isfinite(exact) & np.isfinite(values[name]) & (np.abs(exact) > 0.0)
        out[name] = float(np.max(np.abs(values[name][usable] - exact[usable])))
    return out


def test_variance_family_requires_an_oracle_by_default() -> None:
    """Forgetting the oracle is a caller error rather than a false gate."""
    with pytest.raises(ValueError, match="require an explicit oracle"):
        _records([_case("TS_STD")], oracle=None)


def test_variance_family_can_explicitly_request_an_unadjudicated_report() -> None:
    """Diagnostic pairwise/timing runs remain available by explicit opt-in.

    Comparing two backends to each other yields no verdict for this family --
    the harness says so itself rather than reporting a pass.
    """
    (record,) = _records(
        [_case("TS_STD")],
        oracle=None,
        allow_unadjudicated=True,
    )

    assert record.status == "unadjudicated"
    assert record.oracle is None
    assert record.oracle_comparisons == {}
    # The pairwise view still exists; it just does not decide anything here.
    assert set(record.pairwise_comparisons)


@pytest.mark.parametrize("operator", ["TS_VAR", "TS_STD"])
def test_exact_oracle_certifies_the_matrix_kernel(operator: str) -> None:
    """An absolute conformance gate, not a comparison against pandas.

    "closer to exact than pandas" would still be satisfied with both sides out
    of tolerance, so it cannot stand in for this.  Margins differ a lot between
    the two operators and both are pinned: TS_VAR clears the tolerance by ~44x
    (ratio 0.023), TS_STD by ~2x (ratio 0.51).
    """
    (record,) = _records([_case(operator)])

    assert record.oracle == EXACT
    assert record.backend_status == {EXACT: "success", PANDAS: "success", MATRIX: "success"}
    comparison = record.oracle_comparisons[MATRIX]
    assert comparison.passed is True
    assert comparison.numeric_mismatch_count == 0
    assert comparison.nan_mismatch_count == 0


def test_exact_oracle_rejects_pandas_on_this_fixture() -> None:
    """TS_STD only, and deliberately so.

    Over 30 seeds of this construction pandas failed TS_STD 30/30 but TS_VAR
    only 9/30, so requiring the rejection for TS_VAR would pin a draw rather
    than a property.  The matrix kernel's own conformance is asserted for both
    operators above, where it is stable.
    """
    (record,) = _records([_case("TS_STD")])

    assert record.oracle_comparisons[PANDAS].passed is False
    # A family whose oracle rejects one backend is a mismatch, not a pass: the
    # report must not read as green while a shipped backend is off the truth.
    assert record.status == "mismatch"


def test_the_pandas_gate_would_have_rejected_the_more_accurate_side() -> None:
    """internal #163 in one place: the shipped reference fails the closer implementation."""
    case = _case("TS_STD")
    values = _outputs(case)

    against_pandas = compare_matrices(values[PANDAS], values[MATRIX], atol=1e-12, rtol=1e-10)
    assert against_pandas.passed is False

    deviation = _worst_deviation(case)
    assert deviation[PANDAS] > 2.0 * deviation[MATRIX]


@pytest.mark.parametrize("operator", ["TS_VAR", "TS_STD"])
@pytest.mark.parametrize("baseline", [35_000.0, 350_000.0])
@pytest.mark.parametrize("jitter", [0.01, 0.001])
def test_matrix_kernel_stays_closer_to_exact_than_pandas(
    operator: str, baseline: float, jitter: float
) -> None:
    """The ordering survives where the pass/fail line does not.

    Sweeping baseline and jitter moves the verdict around -- that is why the
    tests above pin one named fixture -- but the matrix kernel's worst-case
    deviation stayed at least 2x below pandas' in every combination tried.
    """
    rng = np.random.default_rng(11)
    series = (baseline + np.arange(60) * jitter * 0.1 + rng.normal(0.0, jitter, 60))[None, :]
    case = OperatorCase("sweep", operator, args=(series, WINDOW), kwargs={"min_periods": WINDOW})

    deviation = _worst_deviation(case)
    assert deviation[PANDAS] > 2.0 * deviation[MATRIX], deviation


def test_exact_oracle_certifies_rolling_zscore() -> None:
    """The stable current-minus-mean path clears the absolute oracle gate."""
    (record,) = _records([_case("TS_ZSCORE")])

    assert record.oracle_comparisons[MATRIX].passed is True


def test_rolling_zscore_stable_delta_removes_the_known_deviation() -> None:
    """Pin the internal #163 regression fixture independently of harness status."""
    case = _case("TS_ZSCORE")
    outputs = _outputs(case)

    comparison = compare_matrices(outputs[EXACT], outputs[MATRIX], atol=1e-12, rtol=1e-10)
    assert comparison.passed is True
    assert comparison.numeric_mismatch_count == 0
    assert comparison.max_tolerance_ratio is not None
    assert comparison.max_tolerance_ratio <= 1.0


@pytest.mark.parametrize("operator", ["TS_COVARIANCE", "TS_CORR"])
@pytest.mark.parametrize("sparse", [False, True])
def test_pair_variance_family_has_an_independent_oracle(operator: str, sparse: bool) -> None:
    """Pair reductions use the same exact adjudication contract as unary moments."""
    case = _pair_case(operator, sparse=sparse)
    adapters = {
        EXACT: RationalRollingReferenceAdapter(),
        PANDAS: PandasRollingOperatorAdapter(),
    }

    (record,) = run_multi_backend_operator_harness(
        [case], adapters=adapters, oracle=EXACT, config=SHIPPED
    )

    assert record.backend_status == {EXACT: "success", PANDAS: "success"}
    comparison = record.oracle_comparisons[PANDAS]
    assert comparison.passed is True
    assert comparison.nan_mismatch_count == 0
    assert record.errors == {}


def test_sparse_observation_domain_is_adjudicated_the_same_way() -> None:
    """The code path internal #163 actually reproduced on: a panel with holes.

    The dense fixtures above never pass a mask, so the adapter's compressed
    observed-history semantics went unexercised -- and internal #163's real reproduction
    only showed a mismatch once coverage dropped to ~0.81.
    """
    values, mask = _sparse_fixture()
    assert mask.mean() < 0.9, "fixture must actually be sparse"

    for operator in ("TS_MEAN", "TS_VAR", "TS_STD"):
        case = _case(operator, sparse=True)
        outputs = _outputs(case)
        variance_family = operator != "TS_MEAN"

        # Where a value exists must agree across all three, cell for cell: the
        # adapters compress to observed positions independently, so a mismatch
        # here would mean the candidate and its oracle disagree about the
        # domain rather than about arithmetic.
        for name in (MATRIX, PANDAS):
            assert np.array_equal(np.isnan(outputs[EXACT]), np.isnan(outputs[name])), (
                f"{operator}/{name}: NaN 形态不一致"
            )

        # Unobserved cells stay unobserved in the output.
        assert np.all(np.isnan(outputs[MATRIX][~mask]))

        deviation = _worst_deviation(case)
        if variance_family:
            # The accuracy gap is a variance-family property: it comes from the
            # bounded-moment formula, not from anything about the panel.  On a
            # plain rolling mean pandas is marginally the closer of the two, so
            # asserting the gap there would pin an accident.
            assert deviation[PANDAS] > 2.0 * deviation[MATRIX], (operator, deviation)
        else:
            scale = np.nanmax(np.abs(outputs[EXACT]))
            assert deviation[MATRIX] / scale < 1e-14, (operator, deviation)
            assert deviation[PANDAS] / scale < 1e-14, (operator, deviation)


@pytest.mark.parametrize("operator", ["TS_MEAN", "TS_VAR", "TS_STD"])
def test_exact_oracle_certifies_the_matrix_kernel_on_a_sparse_domain(operator: str) -> None:
    """The same absolute gate, on the domain shape internal #163 reproduced on.

    Holding the window equal to the dense fixture's makes this a controlled
    comparison: the mask is the only thing that changed, so a passing verdict
    here says the compressed observed-history path does not cost accuracy.
    """
    (record,) = _records([_case(operator, sparse=True)])

    comparison = record.oracle_comparisons[MATRIX]
    assert comparison.passed is True
    assert comparison.numeric_mismatch_count == 0
    assert comparison.nan_mismatch_count == 0


def test_the_std_verdict_tracks_window_length_not_the_observation_domain() -> None:
    """Why the sparse fixture holds the window fixed.

    At window 10 the matrix kernel's TS_STD lands just outside the shipped
    tolerance (ratio ~1.09, one cell) and it does so identically with and
    without the mask -- so a sparse fixture built at window 10 would have looked
    like sparsity broke conformance when the window was doing the work.

    Recorded rather than gated: it is the same point internal #163 makes, that a fixed
    rtol is not a correctness criterion for this family.  TS_STD runs with only
    ~2x of headroom at window 20 and crosses over at window 10.
    """
    values, mask = _sparse_fixture()
    ratios = {}
    for label, metadata in (("sparse", {"observation_mask": mask}), ("dense", {})):
        case = OperatorCase(
            f"window10_{label}",
            "TS_STD",
            args=(values, 10),
            kwargs={"min_periods": 10},
            metadata=metadata,
        )
        outputs = _outputs(case)
        ratios[label] = compare_matrices(
            outputs[EXACT], outputs[MATRIX], atol=1e-12, rtol=1e-10
        ).max_tolerance_ratio

    assert ratios["sparse"] > 1.0
    assert ratios["dense"] > 1.0
    assert abs(ratios["sparse"] - ratios["dense"]) / ratios["dense"] < 0.05


def test_sparse_domain_keeps_the_oracle_wired_through_the_harness() -> None:
    """The sparse cases go through the same adjudication entry point."""
    records = _records([_case(operator, sparse=True) for operator in ("TS_VAR", "TS_STD")])

    for record in records:
        assert record.oracle == EXACT
        assert set(record.oracle_comparisons) == {MATRIX, PANDAS}
        assert record.errors == {}


def test_benign_input_keeps_all_three_implementations_in_agreement() -> None:
    """The disagreement above is conditioning, not a semantic mismatch.

    Same adapters, ordinary series: matrix, pandas and exact arithmetic agree to
    fp64 noise, so ddof and min_periods are aligned across the three.
    """
    rng = np.random.default_rng(7)
    values = (10.0 + rng.normal(0.0, 1.0, 60).cumsum())[None, :]
    for operator in ("TS_VAR", "TS_STD", "TS_ZSCORE"):
        case = OperatorCase(
            f"benign_{operator.lower()}",
            operator,
            args=(values, WINDOW),
            kwargs={"min_periods": WINDOW},
        )
        outputs = _outputs(case)
        exact = outputs[EXACT]
        usable = np.isfinite(exact) & (np.abs(exact) > 0.0)
        scale = np.abs(exact[usable]).max()
        for name in (MATRIX, PANDAS):
            assert np.abs(outputs[name][usable] - exact[usable]).max() / scale < 1e-13, (
                operator,
                name,
            )


@pytest.mark.parametrize("bad_window", [2.5, True, "20", 0, -1])
@pytest.mark.parametrize("adapter_name", [PANDAS, MATRIX, EXACT])
def test_candidate_and_oracle_reject_the_same_arguments(
    adapter_name: str, bad_window: object
) -> None:
    """A candidate must not accept a case its oracle refuses.

    The adapters advertise that they take the same ``OperatorCase`` shape the
    oracles take, so that either side can be swapped in.  A bare ``int()``
    quietly accepted ``2.5``, ``True`` and ``"20"`` while the oracle rejected
    them, which would have let a fixture mean two different things depending on
    which backend read it.
    """
    case = OperatorCase(
        "bad_window",
        "TS_VAR",
        args=(np.ones((1, 30)), bad_window),
        kwargs={},
    )

    with pytest.raises(ValueError, match="positive integer"):
        _adapters()[adapter_name].evaluate_operator(case)
