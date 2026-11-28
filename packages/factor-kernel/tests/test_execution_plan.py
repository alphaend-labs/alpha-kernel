from __future__ import annotations

import pytest

from factor_kernel.factors import (
    SOURCE_CALL_SYNTAX_ALIASES,
    FactorRunSpec,
    OperatorRegistry,
    build_execution_plan,
    translate_expression,
)
from factor_kernel.factors.expr.capabilities import (
    FRAME_MATERIALIZER_CAPABILITIES,
    FRAME_MATERIALIZER_HANDLER_KEYS,
    FRAME_MATERIALIZER_OPERATORS,
    FRAME_ROLLING_OPERATORS,
    NUMERIC_BACKEND_CAPABILITIES,
    frame_materializer_for,
    numeric_backend_capability_for,
)
from factor_kernel.factors.expr.normalizer import normalize_canonical_expression
from factor_kernel.factors.specs import (
    OperatorSpec,
    RecursiveMissingSemantics,
    RollingDropMissingSemantics,
)
from factor_kernel.semantics import (
    CANONICAL_DAILY_V1,
    STRICT_WINDOW_DAILY_V1,
    FactorEvaluationPolicy,
)

# Verifies SPEC-0005; see specs/SPEC-0005-factor-evaluation-policy.md
pytestmark = pytest.mark.spec("SPEC-0005")


def _run_spec(
    *,
    strict: bool = False,
    observation_history: bool = False,
    execution_backend: str = "pandas",
    evaluation_policy: FactorEvaluationPolicy | None = None,
) -> FactorRunSpec:
    return FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-10",
        evaluation_policy=evaluation_policy
        or (STRICT_WINDOW_DAILY_V1 if strict else CANONICAL_DAILY_V1),
        history_policy=(
            "instrument_observation_continuity"
            if observation_history
            else "provider_extended_window"
        ),
        history_start_time="2020-01-01" if observation_history else None,
        execution_backend=execution_backend,
    )


def test_execution_plan_marks_pure_qlib_tree_supported() -> None:
    plan = build_execution_plan("TS_MEAN($close, 20)")

    assert plan.status == "supported"
    assert plan.root.status == "supported"
    assert plan.root.operator == "TS_MEAN"
    assert [child.node_kind for child in plan.root.children] == ["field", "literal"]


def test_execution_plan_resolves_default_direct_and_hybrid_routes() -> None:
    direct = build_execution_plan("TS_MEAN($close, 20)").resolve(_run_spec())
    hybrid = build_execution_plan("RANK(TS_MEAN($close, 20))").resolve(_run_spec())

    assert direct.runtime_status == "ready"
    assert direct.root.runtime_route == "qlib"
    assert direct.root.numeric_backend == "qlib"
    assert direct.local_value_contract is None
    assert hybrid.runtime_status == "ready"
    assert hybrid.root.runtime_route == "frame"
    assert hybrid.root.numeric_backend == "pandas"
    assert hybrid.local_value_contract == "panel"
    assert hybrid.root.children[0].runtime_route == "qlib"
    assert hybrid.root.children[0].numeric_backend == "qlib"


def test_execution_plan_delegates_count_condition_through_group_and_ternary() -> None:
    resolved = build_execution_plan("COUNT($close > DELAY($close, 1), 12) / 12 * 100").resolve(
        _run_spec()
    )

    assert resolved.runtime_status == "ready"
    assert resolved.root.runtime_route == "qlib"
    assert resolved.root.numeric_backend == "qlib"


@pytest.mark.parametrize(
    "expression",
    [
        "TS_SUM(IF($close > DELAY($close, 1), $volume, "
        "IF($close < DELAY($close, 1), -$volume, 0)), 6)",
        "TS_SUM(16 * ($close - DELAY($close, 1) + ($close - $open) / 2 "
        "+ DELAY($close, 1) - DELAY($open, 1)) / "
        "IF(ABS($high - DELAY($close, 1)) > ABS($low - DELAY($close, 1)) "
        "&& ABS($high - DELAY($close, 1)) > ABS($high - DELAY($low, 1)), "
        "ABS($high - DELAY($close, 1)) + ABS($low - DELAY($close, 1)) / 2 "
        "+ ABS(DELAY($close, 1) - DELAY($open, 1)) / 4, "
        "IF(ABS($low - DELAY($close, 1)) > ABS($high - DELAY($low, 1)) "
        "&& ABS($low - DELAY($close, 1)) > ABS($high - DELAY($close, 1)), "
        "ABS($low - DELAY($close, 1)) + ABS($high - DELAY($close, 1)) / 2 "
        "+ ABS(DELAY($close, 1) - DELAY($open, 1)) / 4, "
        "ABS($high - DELAY($low, 1)) + ABS(DELAY($close, 1) - DELAY($open, 1)) / 4)) "
        "* MAX(ABS($high - DELAY($close, 1)), ABS($low - DELAY($close, 1))), 20)",
    ],
)
def test_execution_plan_delegates_nested_condition_arithmetic_shapes(
    expression: str,
) -> None:
    resolved = build_execution_plan(expression).resolve(_run_spec())

    assert resolved.runtime_status == "ready"
    assert resolved.root.runtime_route == "qlib"
    assert resolved.root.numeric_backend == "qlib"


def test_execution_plan_keeps_frame_operator_wrapping_condition_local() -> None:
    resolved = build_execution_plan("TS_RANK(DECAY_LINEAR($close < $open, 15), 19)").resolve(
        _run_spec()
    )

    assert resolved.runtime_status == "ready"
    assert resolved.root.runtime_route == "frame"
    assert resolved.root.numeric_backend == "pandas"
    assert resolved.root.children[0].runtime_route == "frame"
    assert resolved.root.children[0].numeric_backend == "pandas"


def test_execution_plan_resolves_numeric_backend_orthogonally_to_runtime_route() -> None:
    resolved = build_execution_plan("TS_MEAN($close, 2) - DELAY($close, 1)").resolve(
        _run_spec(observation_history=True, execution_backend="numpy")
    )

    assert resolved.runtime_status == resolved.numeric_backend_status == "ready"
    assert resolved.root.runtime_route == "frame"
    assert resolved.root.numeric_backend == "numpy"
    assert resolved.local_value_contract == "panel"
    assert [child.numeric_backend for child in resolved.root.children] == ["numpy", "numpy"]
    assert resolved.root.children[0].children[0].numeric_backend == "qlib"
    assert resolved.to_dict()["root"]["numeric_backend"] == "numpy"
    assert resolved.to_dict()["local_value_contract"] == "panel"


def test_generic_pandas_ast_uses_panel_value_contract_without_changing_backend() -> None:
    resolved = build_execution_plan("IF($close > $open, ABS($close), 0)").resolve(
        _run_spec(observation_history=True)
    )

    assert resolved.runtime_status == resolved.numeric_backend_status == "ready"
    assert resolved.root.runtime_route == "frame"
    assert resolved.root.numeric_backend == "pandas"
    assert resolved.local_value_contract == "panel"
    assert resolved.root.children[0].numeric_backend == "pandas"


def test_execution_plan_falls_back_to_pandas_without_leaving_panel_values() -> None:
    resolved = build_execution_plan("WMA_EXP_DECAY($close, 2, 0.9)").resolve(
        _run_spec(execution_backend="numpy")
    )

    assert resolved.runtime_status == "ready"
    assert resolved.numeric_backend_status == "ready"
    assert resolved.root.numeric_backend == "pandas"
    assert resolved.local_value_contract == "panel"
    assert resolved.numeric_backend_reason_code == "numeric_backend_frame_portion_fallback"


@pytest.mark.parametrize("expression", ["TS_RANK($close, 5)", "EMA($close, 5)"])
def test_pr4_pandas_rolling_portions_use_the_panel_value_contract(expression: str) -> None:
    resolved = build_execution_plan(f"RANK({expression})").resolve(
        _run_spec(observation_history=True, execution_backend="numpy")
    )

    assert resolved.runtime_status == resolved.numeric_backend_status == "ready"
    assert resolved.root.numeric_backend == "pandas"
    assert resolved.local_value_contract == "panel"
    assert resolved.numeric_backend_reason_code == "numeric_backend_frame_portion_fallback"


@pytest.mark.parametrize("operator", ["TS_SLOPE", "TS_RSQUARE", "TS_RESI"])
def test_issue225_time_regression_primitives_resolve_to_local_matrix_capability(
    operator: str,
) -> None:
    resolved = build_execution_plan(f"{operator}($close, 5)").resolve(
        _run_spec(observation_history=True, execution_backend="numpy")
    )

    assert resolved.runtime_status == resolved.numeric_backend_status == "ready"
    assert resolved.root.runtime_route == "frame"
    assert resolved.root.numeric_backend == "numpy"
    assert resolved.local_value_contract == "panel"


def test_execution_plan_does_not_mix_numpy_and_pandas_within_one_frame_portion() -> None:
    resolved = build_execution_plan("TS_MEAN($close, 2) + WMA_EXP_DECAY($close, 2, 0.9)").resolve(
        _run_spec(observation_history=True, execution_backend="numpy")
    )

    assert resolved.numeric_backend_status == "ready"
    assert resolved.root.numeric_backend == "pandas"
    assert resolved.local_value_contract == "panel"
    assert {child.numeric_backend for child in resolved.root.children} == {"pandas"}


def test_execution_plan_reserves_unimplemented_numeric_backend_at_the_same_seam() -> None:
    resolved = build_execution_plan("TS_MEAN($close, 2)").resolve(
        _run_spec(observation_history=True, execution_backend="torch")
    )

    assert resolved.runtime_status == "ready"
    assert resolved.numeric_backend_status == "blocked"
    assert resolved.local_value_contract is None
    assert resolved.numeric_backend_reason_code == "numeric_backend_capability_unavailable"


def test_numeric_backend_capabilities_are_declared_separately_from_frame_handlers() -> None:
    assert NUMERIC_BACKEND_CAPABILITIES
    rank = numeric_backend_capability_for("numpy", "call", "RANK", 1)
    assert rank is not None
    assert rank.value_contract == "panel"
    assert rank.handler_key == "cross_sectional"
    comparison = numeric_backend_capability_for("pandas", "comparison", ">", 2)
    assert comparison is not None
    assert comparison.handler_key == "comparison"
    ternary = numeric_backend_capability_for("pandas", "ternary", "IF", 3)
    assert ternary is not None
    assert ternary.handler_key == "ternary"
    for operator in ("ABS", "SIGN", "LOG", "LOG1P", "SQRT", "EXP"):
        assert numeric_backend_capability_for("numpy", "call", operator, 1) is not None
    for operator in ("POW", "MAX", "MIN"):
        assert numeric_backend_capability_for("numpy", "call", operator, 2) is not None
    assert numeric_backend_capability_for("numpy", "call", "TS_MEAN", 2) is not None
    for operator in ("TS_STD", "TS_VAR", "TS_MAX", "TS_MIN"):
        assert numeric_backend_capability_for("numpy", "call", operator, 2) is not None
    assert numeric_backend_capability_for("numpy", "call", "TS_MEDIAN", 2) is None
    for operator in ("EMA", "TS_RANK", "TS_MEDIAN", "TS_SKEW", "TS_KURT"):
        capability = numeric_backend_capability_for("pandas", "call", operator, 2)
        assert capability is not None
        assert capability.value_contract == "panel"
        assert capability.handler_key == "pandas_rolling"


def test_pandas_rolling_capability_is_projected_from_materializer_declarations() -> None:
    pandas_rolling_operators = {
        operator
        for capability in NUMERIC_BACKEND_CAPABILITIES
        if capability.backend == "pandas" and capability.handler_key == "pandas_rolling"
        for operator in capability.operators
    }

    shared_rolling_operators = {
        operator
        for capability in NUMERIC_BACKEND_CAPABILITIES
        if (
            capability.backend == "pandas"
            and capability.handler_key != "pandas_rolling"
            and capability.min_args == 2
            and capability.max_args == 2
        )
        for operator in capability.operators
        if operator in FRAME_ROLLING_OPERATORS
    }

    assert pandas_rolling_operators == set(FRAME_ROLLING_OPERATORS) - shared_rolling_operators


def test_execution_plan_routes_rank_and_its_matrix_capable_child_to_numpy() -> None:
    resolved = build_execution_plan("RANK(TS_MEAN($close, 2))").resolve(
        _run_spec(observation_history=True, execution_backend="numpy")
    )

    assert resolved.numeric_backend_status == "ready"
    assert resolved.root.numeric_backend == "numpy"
    assert resolved.root.children[0].numeric_backend == "numpy"


@pytest.mark.parametrize(
    "expression",
    [
        "ABS(TS_MEAN($close, 2) - DELAY($close, 1))",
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
def test_execution_plan_routes_matrix_elementwise_calls_without_frame_fallback(
    expression: str,
) -> None:
    resolved = build_execution_plan(expression).resolve(
        _run_spec(observation_history=True, execution_backend="numpy")
    )

    assert resolved.numeric_backend_status == "ready"
    assert resolved.root.numeric_backend == "numpy"


def test_execution_plan_routes_matrix_rolling_statistics_without_frame_fallback() -> None:
    expression = "RANK(TS_ZSCORE($close, 3) + TS_STD($close, 3) + TS_VAR($close, 3) + TS_MAX($close, 3) - TS_MIN($close, 3))"
    resolved = build_execution_plan(expression).resolve(
        _run_spec(observation_history=True, execution_backend="numpy")
    )

    assert resolved.numeric_backend_status == "ready"
    assert resolved.root.numeric_backend == "numpy"


@pytest.mark.parametrize(
    ("expression", "normalized"),
    [
        ("ADV($volume, 20)", "TS_MEAN($volume, 20)"),
        ("BB_LOWER($close, 20)", "(TS_MEAN($close, 20) - TS_STD($close, 20))"),
        ("BB_MIDDLE($close, 20)", "TS_MEAN($close, 20)"),
        ("BB_UPPER($close, 20)", "(TS_MEAN($close, 20) + TS_STD($close, 20))"),
        (
            "COUNT($volume > TS_MEAN($volume, 20), 5)",
            "TS_SUM((($volume > TS_MEAN($volume, 20)) ? (1) : (0)), 5)",
        ),
        ("IF($close > $open, $close, 0)", "(($close > $open) ? ($close) : (0))"),
        ("MACD($close, 12, 26)", "(EMA($close, 12) - EMA($close, 26))"),
        ("RETURNS($close)", "((($close) / DELAY($close, 1)) - 1)"),
        (
            "RSI_EMA_SPAN($close, 14)",
            "((100 * EMA(MAX(DELTA($close, 1), 0), 14)) / "
            "(EMA(MAX(DELTA($close, 1), 0), 14) + "
            "EMA(MAX((0 - DELTA($close, 1)), 0), 14)))",
        ),
        (
            "SIGNED_POWER($close, 2)",
            "(SIGN($close) * POW(ABS($close), 2))",
        ),
    ],
)
def test_execution_plan_lowers_policy_sensitive_rewrites_before_routing(
    expression: str,
    normalized: str,
) -> None:
    plan = build_execution_plan(expression)
    resolved = plan.resolve(_run_spec(observation_history=True))

    assert plan.raw_expression == expression
    assert plan.normalized_expression == normalized
    assert resolved.runtime_status == "ready"
    assert resolved.root.runtime_route == "frame"


@pytest.mark.parametrize(
    ("expression", "normalized"),
    [
        ("ADV($close + $open, 20)", "TS_MEAN($close + $open, 20)"),
        (
            "COUNT($close + $open > 0, 5)",
            "TS_SUM((($close + $open > 0) ? (1) : (0)), 5)",
        ),
        (
            "IF($close + $open > 0, $close + $open, 0)",
            "(($close + $open > 0) ? ($close + $open) : (0))",
        ),
        (
            "RETURNS($close + $open)",
            "((($close + $open) / DELAY($close + $open, 1)) - 1)",
        ),
        (
            "SIGNED_POWER($close + $open, $close - $open)",
            "(SIGN($close + $open) * POW(ABS($close + $open), $close - $open))",
        ),
    ],
)
def test_execution_plan_preserves_compound_rewrite_arguments(
    expression: str,
    normalized: str,
) -> None:
    assert build_execution_plan(expression).normalized_expression == normalized


@pytest.mark.parametrize(
    ("expression", "primitive_operators"),
    [
        ("BB_MIDDLE($close, 20)", {"TS_MEAN"}),
        ("BB_UPPER($close, 20)", {"TS_MEAN", "TS_STD"}),
        ("BB_LOWER($close, 20)", {"TS_MEAN", "TS_STD"}),
        ("MACD($close, 12, 26)", {"EMA"}),
        ("RSI_EMA_SPAN($close, 14)", {"EMA", "MAX", "DELTA"}),
    ],
)
def test_composite_indicator_plans_only_contain_lowered_primitives(
    expression: str,
    primitive_operators: set[str],
) -> None:
    plan = build_execution_plan(expression)

    assert plan.status == "supported"
    assert set(plan.operators) == primitive_operators
    assert not ({"BB_MIDDLE", "BB_UPPER", "BB_LOWER", "MACD", "RSI_EMA_SPAN"} & set(plan.operators))


@pytest.mark.parametrize(
    "expression",
    [
        "BB_MIDDLE($close, 0)",
        "BB_UPPER($close, -1)",
        "MACD($close, 0, 26)",
        "MACD($close, 12, $volume)",
        "RSI($close, 1)",
        "RSI($close, $volume)",
        "RSI_EMA_SPAN($close, 0)",
        "RSI_EMA_SPAN($close, $volume)",
    ],
)
def test_composite_indicator_lowerings_reuse_primitive_window_validation(
    expression: str,
) -> None:
    plan = build_execution_plan(expression)

    def walk(node):
        yield node
        for child in node.children:
            yield from walk(child)

    assert plan.status == "unsupported"
    assert any(node.reason_code == "invalid_operator_argument" for node in walk(plan.root))


@pytest.mark.parametrize(
    "expression",
    [
        "BB_MIDDLE($close)",
        "BB_UPPER($close, 20, 2)",
        "MACD($close, 12)",
        "RSI($close)",
        "RSI($close, 14, 2)",
        "RSI_EMA_SPAN($close)",
        "RSI_EMA_SPAN($close, 14, 2)",
    ],
)
def test_composite_indicator_rewrites_reject_unsupported_arities(expression: str) -> None:
    plan = build_execution_plan(expression)

    assert plan.status == "unsupported"
    assert plan.root.reason_code == "invalid_operator_arity"


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_canonical_rsi_lowers_to_wilder_rma_and_is_ready(execution_backend: str) -> None:
    plan = build_execution_plan("RSI($close, 14)")
    resolved = plan.resolve(
        _run_spec(observation_history=True, execution_backend=execution_backend)
    )

    assert plan.status == "hybrid"
    assert plan.evaluation_status == "ready"
    assert set(plan.operators) == {"RMA", "MAX", "DELTA"}
    assert "RSI" not in plan.operators
    assert plan.required_history_lookback() == 14
    assert resolved.runtime_status == "ready"
    assert resolved.numeric_backend_status == "ready"
    assert resolved.root.numeric_backend == execution_backend


def test_if_lowering_materializes_default_policy_ternary() -> None:
    resolved = build_execution_plan("IF($close > 0, $close, 0)").resolve(_run_spec())

    assert resolved.runtime_status == "ready"
    assert resolved.root.runtime_route == "frame"
    assert resolved.root.numeric_backend == "pandas"


def test_execution_plan_applies_inner_alignment_to_multi_panel_calls() -> None:
    inner_alignment = FactorEvaluationPolicy(panel_alignment="inner_intersection")

    correlation = build_execution_plan("TS_CORR($close, $open, 3)").resolve(
        _run_spec(evaluation_policy=inner_alignment)
    )
    maximum = build_execution_plan("MAX($close, $open)").resolve(
        _run_spec(evaluation_policy=inner_alignment)
    )
    scalar_maximum = build_execution_plan("MAX($close, -1)").resolve(
        _run_spec(evaluation_policy=inner_alignment)
    )

    assert correlation.runtime_status == "ready"
    assert correlation.root.runtime_route == "frame"
    assert (
        correlation.root.runtime_reason_code == "evaluation_policy_requires_local_panel_alignment"
    )
    assert maximum.runtime_status == "ready"
    assert maximum.root.runtime_route == "frame"
    assert scalar_maximum.runtime_status == "ready"
    assert scalar_maximum.root.runtime_route == "qlib"


def test_execution_plan_resolves_policy_and_history_routes_without_changing_static_status() -> None:
    static = build_execution_plan("TS_MEAN($close, 20)")
    strict = static.resolve(_run_spec(strict=True))
    observation = static.resolve(_run_spec(observation_history=True))

    assert static.status == strict.status == observation.status == "supported"
    assert strict.root.runtime_route == "frame"
    assert strict.root.runtime_reason_code == "evaluation_policy_requires_local_rolling"
    assert observation.root.runtime_route == "frame"
    assert observation.root.runtime_reason_code == "history_policy_requires_observed_rows"


def test_execution_plan_resolves_pct_change_under_observation_history() -> None:
    resolved = build_execution_plan("TS_PCTCHANGE($close, 20)").resolve(
        _run_spec(observation_history=True)
    )

    assert resolved.status == "supported"
    assert resolved.runtime_status == "ready"
    assert resolved.root.runtime_route == "frame"
    assert resolved.root.runtime_reason_code == "history_policy_requires_observed_rows"


def test_execution_plan_marks_zero_fill_pct_change_as_explicit_local_compatibility() -> None:
    plan = build_execution_plan("TS_PCTCHANGE_ZERO_FILL($close, 20)")
    resolved = plan.resolve(_run_spec())

    assert plan.status == "hybrid"
    assert plan.evaluation_status == "ready"
    assert resolved.runtime_status == "ready"
    assert resolved.root.runtime_route == "frame"


def test_execution_plan_resolves_strict_rolling_node_after_handler_registration() -> None:
    resolved = build_execution_plan("TS_MEDIAN($close, 20)").resolve(_run_spec(strict=True))

    assert resolved.runtime_status == "ready"
    assert resolved.root.runtime_route == "frame"
    assert resolved.root.runtime_reason_code == "evaluation_policy_requires_local_rolling"


def test_execution_plan_carries_resolved_missing_semantics() -> None:
    rolling = RollingDropMissingSemantics(
        clock="factual_rows",
        output="emit_reduction",
    )
    recursive = RecursiveMissingSemantics(
        transition="decay",
        output="emit_state",
        eligibility="cumulative_valid",
    )

    direct = build_execution_plan("TS_MEAN($close, 20)")
    alias = build_execution_plan("MEAN($close, 20)")
    delegated = build_execution_plan("EMA($close, 20)")

    assert direct.root.missing_semantics == rolling
    assert alias.root.missing_semantics == rolling
    assert delegated.root.missing_semantics == recursive
    assert delegated.root.self_route == "qlib"
    assert direct.root.to_dict()["missing_semantics"] == rolling.to_dict()
    assert direct.resolve(_run_spec(strict=True)).root.missing_semantics == rolling


def test_lowered_dag_carries_semantics_only_on_executable_primitives() -> None:
    plan = build_execution_plan("RSI($close, 14)")
    stack = [plan.root]
    nodes = []
    while stack:
        node = stack.pop()
        nodes.append(node)
        stack.extend(node.children)

    rma_nodes = [node for node in nodes if node.operator == "RMA"]
    assert plan.root.missing_semantics is None
    assert rma_nodes
    assert all(
        node.missing_semantics
        == RecursiveMissingSemantics(
            transition="hold",
            output="mask",
            eligibility="rolling_valid",
        )
        for node in rma_nodes
    )


def test_execution_plan_resolves_missing_semantics_from_custom_registry() -> None:
    declaration = RollingDropMissingSemantics(
        clock="factual_rows",
        output="require_current",
    )
    registry = OperatorRegistry(
        [
            OperatorSpec(
                "CUSTOM_ROLLING",
                "qlib",
                "Mean",
                "binary",
                "native",
                min_args=2,
                max_args=2,
                argument_kinds=("series", "window"),
                window_semantics="rolling",
                missing_semantics=declaration,
            ),
            OperatorSpec(
                "CUSTOM_ALIAS",
                "qlib",
                "Mean",
                "binary",
                "native",
                min_args=2,
                max_args=2,
                argument_kinds=("series", "window"),
                window_semantics="rolling",
                missing_semantics_source="CUSTOM_ROLLING",
            ),
        ]
    )

    plan = build_execution_plan("CUSTOM_ALIAS($close, 20)", registry=registry)

    assert plan.root.missing_semantics is declaration


def test_execution_plan_uses_registry_window_semantics_for_custom_operators() -> None:
    registry = OperatorRegistry(
        [
            OperatorSpec(
                "EXT_ROLLING",
                "qlib",
                "ExtRolling",
                "binary",
                "native",
                min_args=2,
                max_args=2,
                window_semantics="rolling",
            ),
            OperatorSpec(
                "EXT_LAG",
                "qlib",
                "ExtLag",
                "binary",
                "native",
                min_args=2,
                max_args=2,
                window_semantics="lag",
            ),
        ]
    )

    rolling = build_execution_plan("EXT_ROLLING($close, 20)", registry=registry).resolve(
        _run_spec(strict=True)
    )
    lag = build_execution_plan("EXT_LAG($close, 1)", registry=registry).resolve(
        _run_spec(strict=True)
    )

    assert rolling.root.window_semantics == "rolling"
    assert rolling.root.runtime_route == "blocked"
    assert rolling.root.runtime_reason_code == "runtime_route_materializer_unavailable"
    assert lag.root.window_semantics == "lag"
    assert lag.root.runtime_route == "qlib"


def test_execution_plan_does_not_assume_unknown_external_window_semantics_are_safe() -> None:
    registry = OperatorRegistry(
        [
            OperatorSpec(
                "EXTERNAL_WINDOW",
                "qlib",
                "ExternalWindow",
                "binary",
                "native",
                min_args=2,
                max_args=2,
            )
        ]
    )

    resolved = build_execution_plan("EXTERNAL_WINDOW($close, 20)", registry=registry).resolve(
        _run_spec(strict=True)
    )

    assert resolved.root.window_semantics == "unknown"
    assert resolved.root.runtime_route == "blocked"
    assert resolved.root.runtime_reason_code == "runtime_route_materializer_unavailable"
    assert "evaluation_policy_operator_semantics_unresolved" in str(
        resolved.root.runtime_reason_detail
    )


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("observation_history", [False, True])
def test_execution_plan_does_not_assume_full_domain_history_is_finite(
    strict: bool,
    observation_history: bool,
) -> None:
    registry = OperatorRegistry(
        [
            OperatorSpec(
                "FULL_DOMAIN",
                "qlib",
                "FullDomain",
                "unary",
                "native",
                min_args=1,
                max_args=1,
                window_semantics="full_domain",
            )
        ]
    )

    resolved = build_execution_plan("FULL_DOMAIN($close)", registry=registry).resolve(
        _run_spec(strict=strict, observation_history=observation_history)
    )

    expected_requirement = (
        "history_policy_requires_observed_rows"
        if observation_history
        else "evaluation_policy_operator_semantics_unresolved"
    )
    assert resolved.root.window_semantics == "full_domain"
    assert resolved.root.runtime_route == "blocked"
    assert resolved.root.runtime_reason_code == "runtime_route_materializer_unavailable"
    assert expected_requirement in str(resolved.root.runtime_reason_detail)


def test_execution_plan_retains_hybrid_materialization_order() -> None:
    qlib_then_frame = build_execution_plan("RANK(TS_MEAN($close, 20))")
    frame_then_qlib = build_execution_plan("TS_MEAN(RANK($close), 20)")

    assert qlib_then_frame.status == "hybrid"
    assert qlib_then_frame.root.operator == "RANK"
    assert qlib_then_frame.root.status == "hybrid"
    assert qlib_then_frame.root.children[0].operator == "TS_MEAN"
    assert qlib_then_frame.root.children[0].status == "supported"
    assert qlib_then_frame.evaluation_status == "ready"

    assert frame_then_qlib.status == "hybrid"
    assert frame_then_qlib.root.operator == "TS_MEAN"
    assert frame_then_qlib.root.children[0].operator == "RANK"
    assert frame_then_qlib.root.children[0].status == "hybrid"
    assert frame_then_qlib.evaluation_status == "ready"


def test_execution_plan_aggregates_hybrid_history_on_the_longest_path() -> None:
    # The local rank needs no past observations; the outer rolling mean needs
    # four.  Nested windows add along one branch, while sibling branches would
    # take a maximum instead.
    plan = build_execution_plan("TS_MEAN(RANK(TS_MEAN($close, 3)), 5)")

    assert plan.required_history_lookback() == 6


def test_execution_plan_counts_lag_as_a_full_prior_observation_dependency() -> None:
    assert build_execution_plan("DELAY(TS_MEAN($close, 3), 2)").required_history_lookback() == 4


def test_execution_plan_resolves_lag_after_hybrid_child() -> None:
    plan = build_execution_plan("DELAY(RANK($close), 1)")
    resolved = plan.resolve(_run_spec(observation_history=True))

    assert plan.status == "hybrid"
    assert plan.evaluation_status == "ready"
    assert resolved.runtime_status == "ready"
    assert resolved.root.runtime_route == "frame"
    assert resolved.root.runtime_reason_code == "history_policy_requires_observed_rows"


@pytest.mark.parametrize(
    "expression",
    ["TS_ZSCORE($close, 2)", "TS_MEDIAN($close, 2)", "TS_QUANTILE($close, 2, 0.75)"],
)
def test_execution_plan_resolves_canonical_rolling_statistics_over_observed_history(
    expression: str,
) -> None:
    resolved = build_execution_plan(expression).resolve(_run_spec(observation_history=True))

    assert resolved.runtime_status == "ready"
    assert resolved.root.runtime_route == "frame"
    assert resolved.root.runtime_reason_code == "history_policy_requires_observed_rows"


def test_execution_plan_derives_materializer_capabilities_from_evaluator_dispatch() -> None:
    """Planner readiness must share the evaluator's capability declarations."""
    assert FRAME_MATERIALIZER_OPERATORS == frozenset(
        operator
        for capability in FRAME_MATERIALIZER_CAPABILITIES
        if capability.node_kind == "call"
        for operator in capability.operators
    )
    assert FRAME_MATERIALIZER_HANDLER_KEYS == frozenset(
        capability.handler_key for capability in FRAME_MATERIALIZER_CAPABILITIES
    )
    assert frame_materializer_for("call", "TS_MEAN", 2).handler_key == "frame_rolling"
    assert frame_materializer_for("call", "RANK", 1).handler_key == "cross_sectional"
    assert frame_materializer_for("call", "KURT", 1).handler_key == "cross_sectional"
    assert frame_materializer_for("call", "KURT_BIASED", 1).handler_key == "cross_sectional"
    assert frame_materializer_for("call", "MEDIAN", 1).handler_key == "cross_sectional"
    assert frame_materializer_for("call", "SCALE", 1).handler_key == "cross_sectional_scale"
    assert frame_materializer_for("call", "CS_SCALE", 2).handler_key == "cross_sectional_scale"
    assert frame_materializer_for("call", "TS_PRODUCT", 2).handler_key == "rolling_product"
    assert frame_materializer_for("call", "ZSCORE", 1).handler_operator_for("ZSCORE") == (
        "ZSCORE_SAMPLE"
    )
    assert (
        frame_materializer_for("call", "ZSCORE_POPULATION", 1).handler_operator_for(
            "ZSCORE_POPULATION"
        )
        == "ZSCORE_POPULATION"
    )
    assert frame_materializer_for("call", "CS_STD", 1).handler_operator_for("CS_STD") == (
        "CS_STD_SAMPLE"
    )
    assert frame_materializer_for("call", "STD", 1) is None
    assert frame_materializer_for("call", "STD", 2).handler_key == "frame_rolling"
    assert frame_materializer_for("call", "MEAN", 1).handler_key == "cross_sectional"
    assert frame_materializer_for("call", "MEAN", 2).handler_key == "frame_rolling"
    assert frame_materializer_for("call", "TS_MEAN", 2).handler_operator_for("TS_MEAN") == "Mean"
    assert frame_materializer_for("call", "DELAY", 2).handler_key == "lag"
    assert frame_materializer_for("call", "TS_ZSCORE", 2).handler_key == "rolling_zscore"
    assert frame_materializer_for("call", "TS_QUANTILE", 3).handler_key == "rolling_quantile"
    assert frame_materializer_for("call", "TS_MAD_MEDIAN", 2).handler_key == "frame_rolling"
    assert frame_materializer_for("call", "TS_KURT", 2).handler_operator_for("TS_KURT") == "Kurt"
    assert (
        frame_materializer_for("call", "TS_KURT_BIASED", 2).handler_operator_for("TS_KURT_BIASED")
        == "BiasedKurt"
    )
    assert frame_materializer_for("call", "TS_SKEW", 2).handler_operator_for("TS_SKEW") == "Skew"
    assert (
        frame_materializer_for("call", "TS_SKEW_BIASED", 2).handler_operator_for("TS_SKEW_BIASED")
        == "BiasedSkew"
    )
    assert (
        frame_materializer_for("call", "TS_ARGMAX", 2).handler_operator_for("TS_ARGMAX") == "ArgMax"
    )
    assert (
        frame_materializer_for("call", "TS_ARGMIN", 2).handler_operator_for("TS_ARGMIN") == "ArgMin"
    )
    assert frame_materializer_for("call", "WMA_EXP_DECAY", 3).handler_key == (
        "exponential_decay_wma"
    )
    assert frame_materializer_for("call", "WMA_EXP_DECAY", 2) is None
    assert frame_materializer_for("call", "WMA_EXP_DECAY_0P9", 2).handler_key == (
        "exponential_decay_wma_0p9"
    )
    assert frame_materializer_for("call", "WMA_EXP_DECAY_0P9", 3) is None
    assert frame_materializer_for("call", "LOG1P", 1).handler_key == "local_function"
    assert frame_materializer_for("unary", "!").handler_key == "unary_condition"
    assert frame_materializer_for("unary", "~") is None


@pytest.mark.parametrize(
    ("expression", "normalized"),
    [
        ("TS_ARGMAX($close, 5)", "TS_ARGMAX($close, 5)"),
        ("TS_ARGMIN($close, 5)", "TS_ARGMIN($close, 5)"),
        ("HIGHDAY($close, 5)", "(TS_ARGMAX($close, 5) + 1)"),
        ("HIGH_DAY($close, 5)", "(TS_ARGMAX($close, 5) + 1)"),
        ("LOWDAY($close, 5)", "(TS_ARGMIN($close, 5) + 1)"),
        ("LOW_DAY($close, 5)", "(TS_ARGMIN($close, 5) + 1)"),
    ],
)
def test_arg_position_family_resolves_to_local_primitive(
    expression: str,
    normalized: str,
) -> None:
    plan = build_execution_plan(expression)
    resolved = plan.resolve(_run_spec(observation_history=True))

    assert plan.normalized_expression == normalized
    assert plan.evaluation_status == "ready"
    assert resolved.runtime_status == "ready"
    assert resolved.root.runtime_route == "frame"


@pytest.mark.parametrize(
    "expression",
    [
        "TS_ARGMAX($close, 0)",
        "TS_ARGMIN($close, -1)",
        "HIGHDAY($close, 1.5)",
        "LOWDAY($close, $open)",
    ],
)
def test_arg_position_family_rejects_invalid_windows_at_plan_time(expression: str) -> None:
    plan = build_execution_plan(expression)

    assert plan.evaluation_status == "blocked"
    assert plan.evaluation_reason_code == "invalid_operator_argument"


def test_rolling_std_arity_cannot_silently_route_to_cross_sectional_std() -> None:
    plan = build_execution_plan("STD($close)")

    assert plan.evaluation_status == "blocked"
    assert plan.evaluation_reason_code == "invalid_operator_arity"
    assert plan.root.self_route == "unsupported"


def test_execution_plan_accepts_all_canonical_hybrid_materializer_spellings() -> None:
    for expression in (
        "SUM(RANK($close), 3)",
        "VAR(RANK($close), 3)",
        "MEAN(RANK($close), 3)",
        "STD(RANK($close), 3)",
        "MAX(RANK($close), 0)",
        "MIN(RANK($close), 0)",
        "POW(RANK($close), 2)",
    ):
        plan = build_execution_plan(expression)
        assert plan.status == "hybrid"
        assert plan.evaluation_status == "ready"


def test_execution_plan_propagates_unsupported_over_hybrid() -> None:
    plan = build_execution_plan("RANK(UNKNOWN_OP($close))")

    assert plan.status == "unsupported"
    assert plan.root.status == "unsupported"
    assert plan.root.reason_code == "unknown_operator"
    assert plan.root.children[0].status == "unsupported"
    assert plan.root.children[0].reason_code == "unknown_operator"


def test_execution_plan_classifies_contextual_extreme_as_supported() -> None:
    plan = build_execution_plan("MAX($close, $open)")

    assert plan.status == "supported"
    assert plan.root.self_route == "rewrite"


def test_execution_plan_marks_invalid_operator_arity_unsupported() -> None:
    plan = build_execution_plan("TS_PCTCHANGE($close)")

    assert plan.status == "unsupported"
    assert plan.root.reason_code == "invalid_operator_arity"


def test_execution_plan_routes_explicit_compatibility_variants_without_qlib_fallback() -> None:
    median_mad = build_execution_plan("TS_MAD_MEDIAN($close, 20)")
    log1p = build_execution_plan("LOG1P($volume)")
    generic_exponential_wma = build_execution_plan("WMA_EXP_DECAY($close, 20, 0.9)")
    exponential_wma = build_execution_plan("WMA_EXP_DECAY_0P9($close, 20)")

    assert median_mad.status == "hybrid"
    assert median_mad.evaluation_status == "ready"
    assert median_mad.resolve(_run_spec()).root.runtime_route == "frame"
    assert log1p.status == "supported"
    assert log1p.resolve(_run_spec(observation_history=True)).root.runtime_route == "frame"
    assert generic_exponential_wma.status == "hybrid"
    assert generic_exponential_wma.evaluation_status == "ready"
    assert generic_exponential_wma.resolve(_run_spec()).root.runtime_route == "frame"
    assert exponential_wma.status == "hybrid"
    assert exponential_wma.evaluation_status == "ready"
    assert exponential_wma.resolve(_run_spec()).root.runtime_route == "frame"


def test_execution_plan_distinguishes_canonical_and_biased_ts_skew() -> None:
    canonical = build_execution_plan("TS_SKEW($close, 3)")
    biased = build_execution_plan("TS_SKEW_BIASED($close, 3)")

    assert canonical.status == "supported"
    assert canonical.evaluation_status == "ready"
    assert canonical.resolve(_run_spec()).root.runtime_route == "qlib"
    assert canonical.resolve(_run_spec(observation_history=True)).root.runtime_route == "frame"
    assert biased.status == "hybrid"
    assert biased.evaluation_status == "ready"
    assert biased.resolve(_run_spec()).root.runtime_route == "frame"


def test_execution_plan_distinguishes_canonical_and_biased_ts_kurt() -> None:
    canonical = build_execution_plan("TS_KURT($close, 4)")
    biased = build_execution_plan("TS_KURT_BIASED($close, 4)")

    assert canonical.status == "supported"
    assert canonical.evaluation_status == "ready"
    assert canonical.resolve(_run_spec()).root.runtime_route == "qlib"
    assert canonical.resolve(_run_spec(observation_history=True)).root.runtime_route == "frame"
    assert biased.status == "hybrid"
    assert biased.evaluation_status == "ready"
    assert biased.resolve(_run_spec()).root.runtime_route == "frame"


@pytest.mark.parametrize(
    "expression",
    [
        "TS_KURT($close, 1)",
        "TS_KURT($close, 3)",
        "TS_KURT_BIASED($close, 1)",
        "TS_KURT_BIASED($close, 3)",
    ],
)
def test_execution_plan_rejects_ts_kurt_below_its_minimum_window(
    expression: str,
) -> None:
    plan = build_execution_plan(expression)

    assert plan.status == "unsupported"
    assert plan.evaluation_status == "blocked"
    assert plan.root.reason_code == "invalid_operator_argument"
    assert "window literal >= 4" in str(plan.root.reason_detail)


@pytest.mark.parametrize(
    "expression",
    [
        "TS_SKEW($close, 1)",
        "TS_SKEW($close, 2)",
        "TS_SKEW_BIASED($close, 1)",
        "TS_SKEW_BIASED($close, 2)",
    ],
)
def test_execution_plan_rejects_ts_skew_below_its_minimum_window(
    expression: str,
) -> None:
    plan = build_execution_plan(expression)

    assert plan.status == "unsupported"
    assert plan.evaluation_status == "blocked"
    assert plan.root.reason_code == "invalid_operator_argument"
    assert "window literal >= 3" in str(plan.root.reason_detail)


@pytest.mark.parametrize("decay", ["0", "-0.1", "1.1", "foo"])
def test_execution_plan_rejects_invalid_exponential_wma_decay(decay: str) -> None:
    plan = build_execution_plan(f"WMA_EXP_DECAY($close, 20, {decay})")

    assert plan.status == "unsupported"
    assert plan.root.reason_code == "invalid_operator_argument"


@pytest.mark.parametrize(
    ("expression", "normalized"),
    [
        ("DELAY($close, 0)", "($close)"),
        ("DELTA($close, 0.0)", "(($close) - ($close))"),
    ],
)
def test_execution_plan_normalizes_zero_lag_before_route_resolution(
    expression: str,
    normalized: str,
) -> None:
    plan = build_execution_plan(expression)

    assert plan.status == "supported"
    assert plan.evaluation_status == "ready"
    assert plan.normalized_expression == normalized
    assert plan.resolve(_run_spec()).root.runtime_route == "qlib"


@pytest.mark.parametrize(
    "expression",
    [
        "DELAY($close, -1)",
        "DELTA(RANK($close), -1)",
        "TS_PCTCHANGE($close, -1)",
        "TS_PCTCHANGE_ZERO_FILL($close, -1)",
    ],
)
def test_execution_plan_rejects_negative_lag_before_backend_route(expression: str) -> None:
    plan = build_execution_plan(expression)

    assert plan.status == "unsupported"
    assert plan.evaluation_status == "blocked"
    assert plan.root.reason_code == "invalid_operator_argument"
    assert "positive_integer" in str(plan.root.reason_detail)


@pytest.mark.parametrize("expression", ["TS_MEAN($close, -5)", "TS_ZSCORE($close, 0)"])
def test_execution_plan_rejects_non_positive_rolling_window_before_backend_route(
    expression: str,
) -> None:
    plan = build_execution_plan(expression)

    assert plan.status == "unsupported"
    assert plan.evaluation_status == "blocked"
    assert plan.root.reason_code == "invalid_operator_argument"
    assert "window" in str(plan.root.reason_detail)


@pytest.mark.parametrize(
    "expression",
    [
        "TS_QUANTILE($close, 2, -0.1)",
        "TS_QUANTILE($close, 2, 1.1)",
        "PERCENTILE($close, -0.1, 2)",
        "CS_QUANTILE($close, 1.1)",
    ],
)
def test_execution_plan_rejects_quantile_outside_closed_unit_interval(expression: str) -> None:
    plan = build_execution_plan(expression)

    assert plan.status == "unsupported"
    assert plan.root.reason_code == "invalid_operator_argument"
    assert "quantile" in str(plan.root.reason_detail)


def test_percentile_three_argument_shape_lowers_to_canonical_ts_quantile() -> None:
    plan = build_execution_plan("PERCENTILE($close, 0.75, 20)")

    assert plan.normalized_expression == "TS_QUANTILE($close, 20, 0.75)"
    assert plan.evaluation_status == "ready"


def test_execution_plan_accepts_alphaloop_logical_aliases() -> None:
    plan = build_execution_plan("(($close > $open) & ($volume > 0)) | ($return > 0)")

    assert plan.status == "supported"
    assert plan.root.operator == "||"
    assert plan.root.children[0].children[0].operator == "&&"
    assert plan.raw_expression == "(($close > $open) & ($volume > 0)) | ($return > 0)"
    assert plan.normalized_expression == "(($close > $open) && ($volume > 0)) || ($return > 0)"


def test_execution_plan_requires_boolean_operand_for_unary_not() -> None:
    valid = build_execution_plan("!($close > $open)")
    numeric = build_execution_plan("!$close")
    rolling_numeric = build_execution_plan("!TS_MEAN($close, 20)")

    assert valid.status == "supported"
    assert valid.evaluation_status == "ready"
    assert numeric.status == "unsupported"
    assert numeric.root.reason_code == "operand_type_not_boolean"
    assert numeric.evaluation_status == "blocked"
    assert rolling_numeric.status == "unsupported"
    assert rolling_numeric.root.reason_code == "operand_type_not_boolean"


def test_execution_plan_marks_runnable_non_qlib_operator_hybrid() -> None:
    registry = OperatorRegistry(
        [
            OperatorSpec(
                "OWN_FRAME",
                "custom",
                None,
                "unary",
                "native",
                min_args=1,
                max_args=1,
            )
        ]
    )

    plan = build_execution_plan("OWN_FRAME($close)", registry=registry)

    assert plan.status == "hybrid"
    assert plan.root.self_route == "frame"


def test_execution_plan_preserves_qlib_native_passthrough() -> None:
    plan = build_execution_plan("Ref($close, 5) / $close", expression_language="qlib")

    assert plan.status == "supported"
    assert plan.expression_language == "qlib"
    assert plan.root.node_kind == "qlib_expression"
    assert plan.operators == ["Ref"]


@pytest.mark.parametrize(
    ("expression", "normalized"),
    [
        ("ADD($close, $open)", "($close) + ($open)"),
        ("SUBTRACT($close, $open)", "($close) - ($open)"),
        ("MULTIPLY($close, $open)", "($close) * ($open)"),
        ("DIVIDE($close, $open)", "($close) / ($open)"),
        ("GT($close, $open)", "($close) > ($open)"),
        ("LT($close, $open)", "($close) < ($open)"),
        ("GE($close, $open)", "($close) >= ($open)"),
        ("LE($close, $open)", "($close) <= ($open)"),
        ("EQ($close, $open)", "($close) == ($open)"),
        ("NE($close, $open)", "($close) != ($open)"),
        ("AND($close, $open)", "($close) && ($open)"),
        ("OR($close, $open)", "($close) || ($open)"),
        ("WHERE($close, $open, $volume)", "($close) ? ($open) : ($volume)"),
    ],
)
def test_normalizer_lowers_function_style_syntax_aliases(
    expression: str,
    normalized: str,
) -> None:
    assert normalize_canonical_expression(expression) == normalized


@pytest.mark.parametrize(
    ("expression", "normalized", "outer_operator", "grouped_operator"),
    [
        (
            "($high-$low)/MULTIPLY($close,$volume)",
            "($high-$low)/(($close) * ($volume))",
            "/",
            "*",
        ),
        (
            "$close-SUBTRACT($open,$low)",
            "$close-(($open) - ($low))",
            "-",
            "-",
        ),
        (
            "$close/DIVIDE($open,$volume)",
            "$close/(($open) / ($volume))",
            "/",
            "/",
        ),
        (
            "2*ADD($close,$open)",
            "2*(($close) + ($open))",
            "*",
            "+",
        ),
    ],
)
def test_source_call_syntax_preserves_grouping_in_larger_expressions(
    expression: str,
    normalized: str,
    outer_operator: str,
    grouped_operator: str,
) -> None:
    plan = build_execution_plan(expression)

    assert plan.normalized_expression == normalized
    assert plan.root.operator == outer_operator
    assert plan.root.children[1].children[0].operator == grouped_operator


@pytest.mark.parametrize("alias", sorted(SOURCE_CALL_SYNTAX_ALIASES))
def test_every_source_call_alias_is_grouped_when_used_as_an_operand(alias: str) -> None:
    arguments = "$close, $open, $volume" if alias == "WHERE" else "$close, $open"
    expression = f"1 / {alias}({arguments})"

    plan = build_execution_plan(expression)

    assert f"{alias}(" not in plan.normalized_expression
    assert plan.root.operator == "/"
    grouped_operand = plan.root.children[1]
    assert grouped_operand.node_kind == "group"
    assert len(grouped_operand.children) == 1
    lowered_call = grouped_operand.children[0]
    assert lowered_call.node_kind != "field"
    assert lowered_call.children
    assert plan.evaluation_status == "ready"


def test_source_call_comparison_preserves_grouping_and_nested_denominator() -> None:
    comparison = build_execution_plan("GT($close,$open) == 1")
    nested = build_execution_plan(
        "RANK(-(($high-$low)/MULTIPLY($close,$volume)))",
        source_profile="alphaloop_function_lib_v1",
    )

    assert comparison.normalized_expression == "(($close) > ($open)) == 1"
    assert comparison.root.operator == "=="
    assert comparison.root.children[0].children[0].operator == ">"
    assert "(($high-$low)/(($close) * ($volume)))" in nested.normalized_expression
    assert nested.evaluation_status == "ready"


@pytest.mark.parametrize(
    ("expression", "normalized", "operator"),
    [
        (
            "TS_CORR($volume, SEQUENCE(20), 60)",
            "TS_CORR_SEQUENCE($volume, 20)",
            "TS_CORR_SEQUENCE",
        ),
        (
            "TS_COVARIANCE($return, SEQUENCE(5), 10)",
            "TS_COVARIANCE_SEQUENCE($return, 5)",
            "TS_COVARIANCE_SEQUENCE",
        ),
        (
            "REGBETA($close, SEQUENCE(20), 5)",
            "REGRESSION_BETA_SEQUENCE($close, 20, 5)",
            "REGRESSION_BETA_SEQUENCE",
        ),
        (
            "REGRESSION_BETA($close, SEQUENCE(20), 5)",
            "REGRESSION_BETA_SEQUENCE($close, 20, 5)",
            "REGRESSION_BETA_SEQUENCE",
        ),
        (
            "REGRESI($close, SEQUENCE(20), 5)",
            "REGRESSION_RESIDUAL_SEQUENCE($close, 20, 5)",
            "REGRESSION_RESIDUAL_SEQUENCE",
        ),
    ],
)
def test_normalizer_lowers_supported_sequence_contexts_without_promoting_standalone_sequence(
    expression: str,
    normalized: str,
    operator: str,
) -> None:
    plan = build_execution_plan(expression)

    assert normalize_canonical_expression(expression) == normalized
    assert plan.normalized_expression == normalized
    assert plan.operators == [operator]
    assert plan.evaluation_status == "ready"


@pytest.mark.parametrize(
    "expression",
    [
        "REGBETA($close, SEQUENCE(3), 5)",
        "REGRESSION_BETA($close, SEQUENCE(3), 5)",
        "REGRESI($close, SEQUENCE(3), 5)",
    ],
)
def test_sequence_regression_rejects_source_sequence_shorter_than_window(
    expression: str,
) -> None:
    plan = build_execution_plan(expression)

    assert plan.status == "unsupported"
    assert plan.evaluation_status == "blocked"
    assert plan.root.reason_code == "invalid_operator_argument"
    assert "sequence_length" in str(plan.root.reason_detail)


def test_sequence_remains_fail_closed_outside_declared_consumer_contexts() -> None:
    for expression in ("SEQUENCE(20)", "TS_CORR(SEQUENCE(20), $volume, 20)"):
        plan = build_execution_plan(expression)
        assert plan.evaluation_status == "blocked"
        assert plan.evaluation_reason_code == "planned_operator"


@pytest.mark.parametrize(
    ("expression", "expected", "actual"),
    [
        ("ADD($close)", 2, 1),
        ("WHERE($close, $open)", 3, 2),
        ("GT($close, $open, 0)", 2, 3),
        ("AND($close)", 2, 1),
    ],
)
def test_source_call_syntax_reports_invalid_arity(
    expression: str,
    expected: int,
    actual: int,
) -> None:
    assert normalize_canonical_expression(expression) == expression

    plan = build_execution_plan(expression)

    assert plan.status == "unsupported"
    assert plan.evaluation_status == "blocked"
    assert plan.root.reason_code == "invalid_operator_arity"
    assert f"expects {expected} arguments, got {actual}" in str(plan.root.reason_detail)


def test_execution_plan_lowers_nested_function_style_syntax_before_routing() -> None:
    expression = (
        "WHERE("
        "AND(GT(ADD($close, $open), SUBTRACT($high, $low)), "
        "OR(LE(MULTIPLY($volume, 2), DIVIDE($amount, 3)), NE($close, $open))), "
        "GE($close, $open), "
        "OR(EQ($close, $open), LT($low, $high))"
        ")"
    )

    plan = build_execution_plan(expression)

    assert plan.status == "supported"
    assert plan.evaluation_status == "ready"
    assert plan.root.operator == "IF"
    assert all(
        f"{name}(" not in plan.normalized_expression
        for name in (
            "ADD",
            "SUBTRACT",
            "MULTIPLY",
            "DIVIDE",
            "GT",
            "LT",
            "GE",
            "LE",
            "EQ",
            "NE",
            "AND",
            "OR",
            "WHERE",
        )
    )


def test_execution_plan_lowers_legacy_arithmetic_aliases_before_routing() -> None:
    plan = build_execution_plan("DIVIDE($close, MULTIPLY($open, INV($volume)))")

    assert plan.status == "supported"
    assert plan.normalized_expression == "($close) / (($open) * ((1 / ($volume))))"
    assert plan.root.operator == "/"


def test_execution_plan_normalizes_registered_operator_casing_before_routing() -> None:
    plan = build_execution_plan("ts_mean(rank($close), 3)")

    assert plan.normalized_expression == "TS_MEAN(RANK($close), 3)"
    assert plan.status == "hybrid"
    assert plan.evaluation_status == "ready"


def test_execution_plan_preserves_qlib_rolling_extreme_spelling() -> None:
    maximum = build_execution_plan("Max(RANK($close), 3)")
    minimum = build_execution_plan("Min(RANK($close), 3)")

    assert maximum.normalized_expression == "TS_MAX(RANK($close), 3)"
    assert minimum.normalized_expression == "TS_MIN(RANK($close), 3)"
    assert maximum.evaluation_status == minimum.evaluation_status == "ready"


def test_execution_plan_marks_canonical_unary_arithmetic_as_rewrite() -> None:
    plan = build_execution_plan("-($close - $open)")

    assert plan.status == "supported"
    assert plan.root.self_route == "rewrite"


def test_execution_plan_reports_parse_error_without_raising() -> None:
    plan = build_execution_plan("TS_MEAN($close, 20")

    assert plan.status == "unsupported"
    assert plan.root.reason_code == "parse_error"
    assert "Expected ')'" in str(plan.root.reason_detail)


def test_execution_plan_blocks_fieldless_canonical_expression() -> None:
    plan = build_execution_plan("1.0")

    assert plan.status == "supported"
    assert plan.evaluation_status == "blocked"
    assert plan.evaluation_reason_code == "missing_field_dependency"


def test_translate_expression_withholds_qlib_expression_for_hybrid_root() -> None:
    translated = translate_expression("RANK(TS_MEAN($close, 20))")

    assert translated.analysis.support_status == "supported"
    assert translated.execution_plan.status == "hybrid"
    assert translated.qlib_expression is None


@pytest.mark.parametrize(
    "expression",
    [
        "SMA($close, 20, 0)",
        "SMA($close, 20, -1)",
        "SMA($close, 20, 2.5)",
        "SMA($close, 20, $open)",
        "SMA_EWM_ADJUSTED($close, 20, 0)",
    ],
)
def test_execution_plan_rejects_non_positive_integer_smoothing_numerator(expression: str) -> None:
    plan = build_execution_plan(expression)

    assert plan.status == "unsupported"
    assert plan.evaluation_status == "blocked"
    assert plan.root.reason_code == "invalid_operator_argument"
    assert "smoothing_numerator" in str(plan.root.reason_detail)


@pytest.mark.parametrize(
    "expression",
    ["SMA($close, 6, 7)", "SMA($close, 3, 12)", "SMA_EWM_ADJUSTED($close, 6, 7)"],
)
def test_execution_plan_rejects_smoothing_numerator_greater_than_window(expression: str) -> None:
    """alpha = m/n > 1 makes the recursion oscillate; reject it at plan time."""
    plan = build_execution_plan(expression)

    assert plan.status == "unsupported"
    assert plan.evaluation_status == "blocked"
    assert plan.root.reason_code == "invalid_operator_argument"
    assert "smoothing_numerator" in str(plan.root.reason_detail)


@pytest.mark.parametrize(
    "expression",
    ["SMA($close, 20, 1)", "SMA($close, 6, 6)", "SMA_EWM_ADJUSTED($close, 20, 2)"],
)
def test_execution_plan_accepts_smoothing_numerator_within_the_declared_domain(
    expression: str,
) -> None:
    plan = build_execution_plan(expression)

    assert plan.evaluation_status == "ready"
    assert plan.root.reason_code != "invalid_operator_argument"


def test_canonical_two_argument_sma_is_rejected_as_arity_error() -> None:
    """The source two-argument overload is an equal-weight mean, not smoothing.

    Without an explicit source profile it must not be silently reinterpreted.
    """
    plan = build_execution_plan("SMA($close, 20)")

    assert plan.status == "unsupported"
    assert plan.evaluation_status == "blocked"
    assert plan.root.reason_code == "invalid_operator_arity"
