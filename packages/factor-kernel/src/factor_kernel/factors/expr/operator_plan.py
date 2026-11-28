"""Operator routing plans for hybrid qlib/native factor evaluation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ..specs import ExpressionAnalysis
from .execution_plan import ExecutionPlan, build_execution_plan
from .native_operators import NATIVE_OPERATOR_NAMES
from .operators import DEFAULT_OPERATOR_REGISTRY, OperatorRegistry, analyze_operator_usage
from .source_profiles import SourceProfileRef


@dataclass(frozen=True)
class OperatorRoute:
    """One operator's planned execution route."""

    name: str
    route: str
    backend: str | None
    support_level: str
    qlib_name: str | None = None
    native_available: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "route": self.route,
            "backend": self.backend,
            "support_level": self.support_level,
            "qlib_name": self.qlib_name,
            "native_available": self.native_available,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class FactorOperatorPlan:
    """Static operator routing plan for one expression."""

    expression: str
    fields: list[str]
    operators: list[str]
    routes: list[OperatorRoute]
    qlib_passthrough_operators: list[str]
    rewrite_operators: list[str]
    native_postprocess_operators: list[str]
    mixed_operators: list[str]
    native_gap_operators: list[str]
    native_available_operators: list[str]
    comparison_candidate_operators: list[str]
    execution_mode: str
    support_status: str
    execution_status: str
    evaluation_status: str
    evaluation_reason_code: str | None = None
    evaluation_reason_detail: str | None = None

    @property
    def has_native_gaps(self) -> bool:
        return bool(self.native_gap_operators)

    @property
    def requires_custom_engine(self) -> bool:
        return bool(self.native_postprocess_operators or self.native_gap_operators)

    def to_dict(self) -> dict[str, Any]:
        return {
            "expression": self.expression,
            "fields": self.fields,
            "operators": self.operators,
            "routes": [route.to_dict() for route in self.routes],
            "qlib_passthrough_operators": self.qlib_passthrough_operators,
            "rewrite_operators": self.rewrite_operators,
            "native_postprocess_operators": self.native_postprocess_operators,
            "mixed_operators": self.mixed_operators,
            "native_gap_operators": self.native_gap_operators,
            "native_available_operators": self.native_available_operators,
            "comparison_candidate_operators": self.comparison_candidate_operators,
            "execution_mode": self.execution_mode,
            "support_status": self.support_status,
            "execution_status": self.execution_status,
            "evaluation_status": self.evaluation_status,
            "evaluation_reason_code": self.evaluation_reason_code,
            "evaluation_reason_detail": self.evaluation_reason_detail,
            "has_native_gaps": self.has_native_gaps,
            "requires_custom_engine": self.requires_custom_engine,
        }


def build_operator_plan(
    expression: str,
    *,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
    expression_language: str = "canonical",
    source_profile: SourceProfileRef | None = None,
) -> FactorOperatorPlan:
    """Build a static qlib/native route plan for one factor expression."""
    execution_plan = build_execution_plan(
        expression,
        registry=registry,
        expression_language=expression_language,
        source_profile=source_profile,
    )
    return _build_operator_plan_from_execution_plan(execution_plan, registry=registry)


def _build_operator_plan_from_execution_plan(
    execution_plan: ExecutionPlan,
    *,
    registry: OperatorRegistry,
    analysis: ExpressionAnalysis | None = None,
) -> FactorOperatorPlan:
    """Project operator diagnostics from an already-built execution plan."""
    raw = execution_plan.raw_expression
    normalized = str(execution_plan.normalized_expression or raw)
    if analysis is None:
        analysis = analyze_operator_usage(
            normalized,
            registry=registry,
            expression_language=execution_plan.expression_language,
        )
    routes = (
        []
        if execution_plan.expression_language == "qlib"
        else [_route_operator(op, registry=registry) for op in analysis.operators]
    )

    qlib_passthrough = _names_for_route(routes, "qlib_passthrough")
    rewrites = _names_for_route(routes, "rewrite")
    native_postprocess = _names_for_route(routes, "native_postprocess")
    mixed = _names_for_route(routes, "mixed")
    native_gaps = _names_for_route(routes, "native_gap")
    native_available = sorted(route.name for route in routes if route.native_available)
    execution_mode = _execution_mode(
        qlib_passthrough=qlib_passthrough,
        rewrites=rewrites,
        native_postprocess=native_postprocess,
        mixed=mixed,
        native_gaps=native_gaps,
    )
    if analysis.operators or execution_plan.expression_language != "canonical":
        execution_mode = {
            "supported": "qlib",
            "hybrid": "hybrid",
            "unsupported": "native_required",
        }[execution_plan.status]
    if execution_plan.expression_language == "qlib":
        qlib_passthrough = list(execution_plan.operators)
    comparison_candidates = sorted({*qlib_passthrough, *rewrites, *mixed})
    return FactorOperatorPlan(
        expression=raw,
        fields=analysis.fields,
        operators=analysis.operators,
        routes=routes,
        qlib_passthrough_operators=qlib_passthrough,
        rewrite_operators=rewrites,
        native_postprocess_operators=native_postprocess,
        mixed_operators=mixed,
        native_gap_operators=native_gaps,
        native_available_operators=native_available,
        comparison_candidate_operators=comparison_candidates,
        execution_mode=execution_mode,
        support_status=analysis.support_status,
        execution_status=execution_plan.status,
        evaluation_status=execution_plan.evaluation_status,
        evaluation_reason_code=execution_plan.evaluation_reason_code,
        evaluation_reason_detail=execution_plan.evaluation_reason_detail,
    )


def build_operator_plan_batch(
    expressions: Iterable[str],
    *,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
    expression_language: str = "canonical",
    source_profile: SourceProfileRef | None = None,
) -> list[FactorOperatorPlan]:
    """Build static qlib/native route plans for a batch of expressions."""
    return [
        build_operator_plan(
            expression,
            registry=registry,
            expression_language=expression_language,
            source_profile=source_profile,
        )
        for expression in expressions
    ]


def _route_operator(op: str, *, registry: OperatorRegistry) -> OperatorRoute:
    native_available = op in NATIVE_OPERATOR_NAMES
    spec = registry.get(op)
    if spec is None:
        return OperatorRoute(
            name=op,
            route="native_gap",
            backend=None,
            support_level="unknown",
            native_available=native_available,
            reason="operator is not registered; native implementation or normalizer is required",
        )
    if spec.support_level == "planned":
        return OperatorRoute(
            name=op,
            route="native_gap",
            backend=spec.backend,
            support_level=spec.support_level,
            qlib_name=spec.qlib_name,
            native_available=native_available,
            reason="operator is planned but not executable yet",
        )
    if not spec.is_runnable:
        return OperatorRoute(
            name=op,
            route="native_gap",
            backend=spec.backend,
            support_level=spec.support_level,
            qlib_name=spec.qlib_name,
            native_available=native_available,
            reason="operator is registered but not runnable",
        )
    if spec.backend == "mixed":
        return OperatorRoute(
            name=op,
            route="mixed",
            backend=spec.backend,
            support_level=spec.support_level,
            qlib_name=spec.qlib_name,
            native_available=native_available,
            reason="arity/context determines qlib rewrite versus native handling",
        )
    if spec.execution == "rewrite":
        return OperatorRoute(
            name=op,
            route="rewrite",
            backend=spec.backend,
            support_level=spec.support_level,
            qlib_name=spec.qlib_name,
            native_available=native_available,
            reason="translator rewrites this operator to qlib-compatible primitives",
        )
    if spec.backend == "qlib":
        return OperatorRoute(
            name=op,
            route="qlib_passthrough",
            backend=spec.backend,
            support_level=spec.support_level,
            qlib_name=spec.qlib_name,
            native_available=native_available,
            reason="qlib can remain the primary implementation",
        )
    if spec.backend in {"pandas", "custom", "talib"}:
        return OperatorRoute(
            name=op,
            route="native_postprocess",
            backend=spec.backend,
            support_level=spec.support_level,
            qlib_name=spec.qlib_name,
            native_available=native_available,
            reason="operator requires a non-Qlib materialization backend",
        )
    return OperatorRoute(
        name=op,
        route="native_gap",
        backend=spec.backend,
        support_level=spec.support_level,
        qlib_name=spec.qlib_name,
        native_available=native_available,
        reason=f"unsupported backend route: {spec.backend!r}",
    )


def _names_for_route(routes: list[OperatorRoute], route: str) -> list[str]:
    return sorted(item.name for item in routes if item.route == route)


def _execution_mode(
    *,
    qlib_passthrough: list[str],
    rewrites: list[str],
    native_postprocess: list[str],
    mixed: list[str],
    native_gaps: list[str],
) -> str:
    if native_gaps:
        return "native_required"
    if native_postprocess or mixed:
        return "hybrid"
    if qlib_passthrough or rewrites:
        return "qlib"
    return "literal_or_field"


__all__ = [
    "FactorOperatorPlan",
    "OperatorRoute",
    "build_operator_plan",
    "build_operator_plan_batch",
]
