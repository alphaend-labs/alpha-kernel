"""A numeric subexpression must evaluate wherever a bare literal would.

`-1` parses as `unary(-)` over `literal(1)`, not as a literal leaf.  Literals
only ever obtained their panel domain by borrowing it from a non-literal
sibling, and that borrowing was keyed on ``node_kind == "literal"`` -- so the
`1` inside `-1` had no sibling, no domain, and no way to materialize.  See internal #182.

Every shape is asserted **by value**, and under the history policy that actually
routes it through the frame materializer.  Testing `-1 * $close` under
``provider_extended_window`` alone would pass without exercising anything: that
policy sends the whole expression to Qlib, so the materializer is never reached
and a regression would sail straight through a green test.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from factor_kernel.factors import evaluate_factor_batch, evaluate_factor_expression
from factor_kernel.factors.expr.execution_plan import build_execution_plan
from factor_kernel.factors.specs import FactorRunSpec, FactorSpec

pytestmark = pytest.mark.spec("SPEC-0005")

_DATES = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
_FIELDS = {
    "$close": {"AAA": [10.0, 20.0, 30.0], "BBB": [5.0, 4.0, 3.0]},
    "$open": {"AAA": [1.0, 40.0, 2.0], "BBB": [9.0, 1.0, 8.0]},
}


def _fake_qlib(expression: str, _: FactorRunSpec) -> pd.DataFrame:
    """Serve leaf fields only, so any compound expression reaching Qlib is loud."""
    if expression not in _FIELDS:
        raise AssertionError(f"expected a leaf field request, got {expression!r}")
    series = _FIELDS[expression]
    return pd.DataFrame(
        {
            "datetime": list(_DATES) * len(series),
            "instrument": [name for name in series for _ in _DATES],
            "value": [value for values in series.values() for value in values],
        }
    )


def _run_spec(policy: str = "instrument_observation_continuity") -> FactorRunSpec:
    extra = {"history_start_time": "2024-01-01"} if policy != "provider_extended_window" else {}
    return FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-03",
        history_policy=policy,
        **extra,
    )


def _values(expression: str, run_spec: FactorRunSpec) -> list[float]:
    out = evaluate_factor_expression(expression, run_spec, qlib_evaluator=_fake_qlib)
    return out.sort_values(["instrument", "datetime"])["value"].tolist()


# AAA close = 10, 20, 30 / BBB close = 5, 4, 3
_CONTINUITY_CASES = [
    ("1 * $close", [10.0, 20.0, 30.0, 5.0, 4.0, 3.0]),
    ("-1 * $close", [-10.0, -20.0, -30.0, -5.0, -4.0, -3.0]),
    ("$close * -1", [-10.0, -20.0, -30.0, -5.0, -4.0, -3.0]),
    ("(-1) * $close", [-10.0, -20.0, -30.0, -5.0, -4.0, -3.0]),
    ("-0.5 * $close", [-5.0, -10.0, -15.0, -2.5, -2.0, -1.5]),
    ("$close + -1", [9.0, 19.0, 29.0, 4.0, 3.0, 2.0]),
    ("(0 - 1) * $close", [-10.0, -20.0, -30.0, -5.0, -4.0, -3.0]),
    ("(1 + 2) * $close", [30.0, 60.0, 90.0, 15.0, 12.0, 9.0]),
    ("MAX($close, -1)", [10.0, 20.0, 30.0, 5.0, 4.0, 3.0]),
    ("MIN($close, -1)", [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0]),
    ("-1 * -1 * $close", [10.0, 20.0, 30.0, 5.0, 4.0, 3.0]),
]


@pytest.mark.parametrize(("expression", "expected"), _CONTINUITY_CASES)
def test_numeric_subexpression_evaluates_under_frame_materialization(
    expression: str, expected: list[float]
) -> None:
    assert _values(expression, _run_spec()) == pytest.approx(expected)


@pytest.mark.parametrize(("expression", "expected"), _CONTINUITY_CASES)
def test_numpy_matrix_backend_agrees_on_numeric_subexpressions(
    expression: str, expected: list[float]
) -> None:
    run_spec = replace(_run_spec(), execution_backend="numpy")
    assert _values(expression, run_spec) == pytest.approx(expected)


def test_nan_sentinel_divide_survives_as_an_operand() -> None:
    """AlphaLoop writes DIVIDE(0.0, 0.0) where it wants NaN."""
    out = _values("$close * DIVIDE(0.0, 0.0)", _run_spec())
    assert all(value != value for value in out)


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
@pytest.mark.parametrize(
    "expression",
    ["MIN($close, DIVIDE(1, 0))", "MAX($close, DIVIDE(-1, 0))"],
)
def test_scalar_division_by_zero_follows_the_canonical_nan_contract(
    expression: str,
    execution_backend: str,
) -> None:
    run_spec = replace(_run_spec(), execution_backend=execution_backend)
    out = _values(expression, run_spec)
    assert all(value != value for value in out)


def test_negative_literal_branch_of_a_ternary() -> None:
    # $close > $open per row: AAA 10>1 T, 20>40 F, 30>2 T / BBB 5>9 F, 4>1 T, 3>8 F
    assert _values("($close > $open) ? 1 : -1", _run_spec()) == pytest.approx(
        [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    )


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        # AAA is the higher close on every date, so its cross-sectional rank is
        # 1.0 throughout and BBB's is 0.5.
        ("-1 * RANK($close)", [-1.0, -1.0, -1.0, -0.5, -0.5, -0.5]),
        ("($close > $open) ? 1 : -1", [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]),
    ],
)
def test_default_history_policy_also_materializes_these(
    expression: str, expected: list[float]
) -> None:
    """These need the frame route under BOTH policies, because a cross-sectional
    operator and a ternary are materialized locally regardless of history policy.
    On main they failed here with a leaked ``AttributeError`` from Qlib's engine
    rather than the frame materializer's ``ValueError`` -- same cause, and the
    reason this case is pinned separately."""
    assert _values(expression, _run_spec("provider_extended_window")) == pytest.approx(expected)


def test_an_all_numeric_expression_is_still_rejected() -> None:
    """Widening the operand test must not make a factor without any data field
    look valid: there is no panel to broadcast onto."""
    with pytest.raises(ValueError, match="data field"):
        _values("-1", _run_spec())


def test_batch_evaluation_does_not_schedule_a_numeric_subtree_on_its_own() -> None:
    """The batch path builds a shared execution graph before evaluating.

    That graph hoists shared subtrees into standalone nodes, and a node executed
    on its own has no operand beside it to take a panel domain from.  `-1`
    (a unary over a literal) and `DIVIDE(0.0, 0.0)` (a binary over two literals)
    were hoisted because the exclusion tested `node_kind == "literal"`.

    This is the path the real corpus runs on.  Every other test in this file
    goes through `evaluate_factor_expression`, which never builds a graph -- so
    they all passed while the batch path stayed broken.  Submitting the factors
    together is the point: one at a time would not build a shared graph.
    """
    expressions = [
        "-1 * $close",
        "-1 * RANK($close)",
        "$close * DIVIDE(0.0, 0.0)",
        "MAX($close, -1)",
        "$close",
    ]
    specs = [FactorSpec(f"x{i}", f"x{i}", e) for i, e in enumerate(expressions)]
    out = evaluate_factor_batch(specs, _run_spec(), qlib_evaluator=_fake_qlib)

    failures = {r.spec.expression: r.error for r in out.results if r.status != "success"}
    assert failures == {}

    values = {
        r.spec.expression: r.panel.sort_values(["instrument", "datetime"], kind="mergesort")[
            "factor_value"
        ].tolist()
        for r in out.results
    }
    assert values["-1 * $close"] == pytest.approx([-10.0, -20.0, -30.0, -5.0, -4.0, -3.0])
    assert values["MAX($close, -1)"] == pytest.approx([10.0, 20.0, 30.0, 5.0, 4.0, 3.0])
    assert values["-1 * RANK($close)"] == pytest.approx([-1.0, -1.0, -1.0, -0.5, -0.5, -0.5])
    assert all(v != v for v in values["$close * DIVIDE(0.0, 0.0)"])


def test_batch_evaluation_of_numeric_subtrees_on_the_numpy_backend() -> None:
    expressions = ["-1 * $close", "$close + -1", "(1 + 2) * $close"]
    specs = [FactorSpec(f"x{i}", f"x{i}", e) for i, e in enumerate(expressions)]
    run_spec = replace(_run_spec(), execution_backend="numpy")
    out = evaluate_factor_batch(specs, run_spec, qlib_evaluator=_fake_qlib)

    assert {r.spec.expression: r.error for r in out.results if r.status != "success"} == {}
    values = {
        r.spec.expression: r.panel.sort_values(["instrument", "datetime"], kind="mergesort")[
            "factor_value"
        ].tolist()
        for r in out.results
    }
    assert values["-1 * $close"] == pytest.approx([-10.0, -20.0, -30.0, -5.0, -4.0, -3.0])
    assert values["$close + -1"] == pytest.approx([9.0, 19.0, 29.0, 4.0, 3.0, 2.0])
    assert values["(1 + 2) * $close"] == pytest.approx([30.0, 60.0, 90.0, 15.0, 12.0, 9.0])


_CONSTANT_CALL_NORMALIZATIONS = [
    ("$close * SQRT(4)", "$close * 2.0"),
    ("ABS(-1) * $close", "1.0 * $close"),
    ("SIGN(-1) * $close", "-1.0 * $close"),
    ("$close + LOG(1)", "$close + 0.0"),
    ("$close * MAX(1, 2)", "$close * 2.0"),
    ("MAX(-1, -2) * $close", "-1.0 * $close"),
    ("MAX(ABS(-1), $close)", "MAX(1.0, $close)"),
]


@pytest.mark.parametrize(("expression", "normalized"), _CONSTANT_CALL_NORMALIZATIONS)
def test_finite_constant_calls_fold_before_execution_planning(
    expression: str,
    normalized: str,
) -> None:
    assert build_execution_plan(expression).normalized_expression == normalized


_CONSTANT_CALL_LOCAL_CASES = [
    ("SQRT(4) * RANK($close)", [2.0, 2.0, 2.0, 1.0, 1.0, 1.0]),
    ("ABS(-1) * RANK($close)", [1.0, 1.0, 1.0, 0.5, 0.5, 0.5]),
    ("SIGN(-1) * RANK($close)", [-1.0, -1.0, -1.0, -0.5, -0.5, -0.5]),
    ("LOG(1) + RANK($close)", [1.0, 1.0, 1.0, 0.5, 0.5, 0.5]),
    ("MAX(1, 2) * RANK($close)", [2.0, 2.0, 2.0, 1.0, 1.0, 1.0]),
    ("MAX(-1, -2) * RANK($close)", [-1.0, -1.0, -1.0, -0.5, -0.5, -0.5]),
]


@pytest.mark.parametrize(
    "history_policy", ["provider_extended_window", "instrument_observation_continuity"]
)
@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
@pytest.mark.parametrize(("expression", "expected"), _CONSTANT_CALL_LOCAL_CASES)
def test_constant_calls_share_values_across_routes_and_backends(
    expression: str,
    expected: list[float],
    history_policy: str,
    execution_backend: str,
) -> None:
    run_spec = replace(_run_spec(history_policy), execution_backend=execution_backend)
    assert _values(expression, run_spec) == pytest.approx(expected)


@pytest.mark.parametrize(
    "history_policy", ["provider_extended_window", "instrument_observation_continuity"]
)
@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_batch_dag_does_not_schedule_folded_constant_calls(
    history_policy: str,
    execution_backend: str,
) -> None:
    expressions = [expression for expression, _ in _CONSTANT_CALL_LOCAL_CASES]
    specs = [FactorSpec(f"x{i}", f"x{i}", expression) for i, expression in enumerate(expressions)]
    run_spec = replace(_run_spec(history_policy), execution_backend=execution_backend)
    out = evaluate_factor_batch(specs, run_spec, qlib_evaluator=_fake_qlib)

    assert {
        result.spec.expression: result.error for result in out.results if result.status != "success"
    } == {}
    values = {
        result.spec.expression: result.panel.sort_values(
            ["instrument", "datetime"], kind="mergesort"
        )["factor_value"].tolist()
        for result in out.results
    }
    for expression, expected in _CONSTANT_CALL_LOCAL_CASES:
        assert values[expression] == pytest.approx(expected)


def test_panel_domain_dependent_calls_are_not_constant_folded() -> None:
    assert build_execution_plan("$close + TS_MEAN(1, 3)").normalized_expression == (
        "$close + TS_MEAN(1, 3)"
    )
    assert build_execution_plan("$close + RANK(1)").normalized_expression == "$close + RANK(1)"


def test_constant_folding_does_not_relax_literal_only_arguments() -> None:
    plan = build_execution_plan("TS_MEAN($close, FLOOR(3.7))")
    assert plan.normalized_expression == "TS_MEAN($close, FLOOR(3.7))"
    assert plan.evaluation_status == "blocked"
    assert plan.evaluation_reason_code == "invalid_operator_argument"


def test_an_all_numeric_constant_call_is_still_rejected() -> None:
    plan = build_execution_plan("SQRT(4)")
    assert plan.normalized_expression == "2.0"
    assert plan.evaluation_status == "blocked"
    assert plan.evaluation_reason_code == "missing_field_dependency"
