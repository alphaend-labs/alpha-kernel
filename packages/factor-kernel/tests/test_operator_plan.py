from __future__ import annotations

from factor_kernel.factors import OperatorRegistry, build_operator_plan, build_operator_plan_batch
from factor_kernel.factors.specs import OperatorSpec


def test_build_operator_plan_routes_qlib_passthrough_expression() -> None:
    plan = build_operator_plan("TS_MEAN($close, 20) + DELAY($open, 1)")

    assert plan.execution_mode == "qlib"
    assert plan.support_status == "supported"
    assert plan.qlib_passthrough_operators == ["DELAY", "TS_MEAN"]
    assert plan.rewrite_operators == []
    assert plan.native_gap_operators == []
    assert not plan.has_native_gaps
    assert not plan.requires_custom_engine


def test_build_operator_plan_routes_rewrites_without_native_engine() -> None:
    plan = build_operator_plan("TS_ZSCORE($volume, 20) + TS_PCTCHANGE($close, 5)")

    assert plan.execution_mode == "qlib"
    assert plan.rewrite_operators == ["TS_PCTCHANGE", "TS_ZSCORE"]
    assert plan.qlib_passthrough_operators == []
    assert plan.native_gap_operators == []
    assert plan.comparison_candidate_operators == ["TS_PCTCHANGE", "TS_ZSCORE"]


def test_build_operator_plan_routes_hybrid_expression() -> None:
    plan = build_operator_plan("RANK($close) + MAX($return, 0)")

    assert plan.execution_mode == "hybrid"
    assert plan.execution_status == "hybrid"
    assert plan.native_postprocess_operators == ["RANK"]
    assert plan.rewrite_operators == ["MAX"]
    assert plan.mixed_operators == []
    assert plan.native_gap_operators == []
    assert plan.requires_custom_engine
    assert plan.comparison_candidate_operators == ["MAX"]


def test_build_operator_plan_lowers_composite_before_reporting_native_gaps() -> None:
    plan = build_operator_plan("SUMIF($return, 20, $return > 0) + SEQUENCE(20)")

    assert plan.execution_mode == "native_required"
    assert plan.support_status == "planned_operator"
    assert plan.operators == ["SEQUENCE", "TS_SUM"]
    assert plan.native_gap_operators == ["SEQUENCE"]
    assert plan.native_available_operators == ["SEQUENCE"]
    assert plan.has_native_gaps
    assert plan.routes[0].reason == "operator is planned but not executable yet"


def test_build_operator_plan_marks_unknown_operator_as_native_gap() -> None:
    plan = build_operator_plan("CUSTOM_OP($close, 20)")

    assert plan.execution_mode == "native_required"
    assert plan.support_status == "unknown_operator"
    assert plan.native_gap_operators == ["CUSTOM_OP"]
    assert plan.native_available_operators == []
    assert plan.routes[0].backend is None


def test_build_operator_plan_handles_literal_or_field_expression() -> None:
    plan = build_operator_plan("$close / $open - 1")

    assert plan.execution_mode == "literal_or_field"
    assert plan.support_status == "supported"
    assert plan.fields == ["$close", "$open"]
    assert plan.operators == []
    assert plan.routes == []


def test_build_operator_plan_routes_qlib_native_expression() -> None:
    plan = build_operator_plan("Ref($close, 5) / $close", expression_language="qlib")

    assert plan.execution_mode == "qlib"
    assert plan.execution_status == "supported"
    assert plan.evaluation_status == "ready"
    assert plan.qlib_passthrough_operators == ["Ref"]
    assert plan.comparison_candidate_operators == ["Ref"]


def test_build_operator_plan_returns_parse_error_plan_for_malformed_expression() -> None:
    plan = build_operator_plan("TS_MEAN($close, 20")

    assert plan.execution_status == "unsupported"


def test_build_operator_plan_routes_runnable_custom_operator_to_hybrid() -> None:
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

    plan = build_operator_plan("OWN_FRAME($close)", registry=registry)

    assert plan.execution_mode == "hybrid"
    assert plan.execution_status == "hybrid"
    assert plan.native_postprocess_operators == ["OWN_FRAME"]


def test_build_operator_plan_batch_preserves_expression_order() -> None:
    plans = build_operator_plan_batch(
        [
            "TS_MEAN($close, 20)",
            "RANK($close)",
            "SUMIF($return, 20, $return > 0)",
        ]
    )

    assert [plan.execution_mode for plan in plans] == [
        "qlib",
        "hybrid",
        "qlib",
    ]
    assert [plan.expression for plan in plans] == [
        "TS_MEAN($close, 20)",
        "RANK($close)",
        "SUMIF($return, 20, $return > 0)",
    ]
