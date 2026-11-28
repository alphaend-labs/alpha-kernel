"""Factor expression engine.

Self-contained parse → evaluate → translate → operator subsystem. Depends only on
the shared ``factors.specs`` types and ``factors.panel`` runtime; it must not import
higher-level factor concerns (library / portfolio / evaluation / visualization).
This boundary is enforced by ``tests/test_expr_engine_isolation.py``.
"""

from __future__ import annotations

from .evaluator import (
    FactorSpecExecutionContext,
    QlibExpressionEvaluator,
    evaluate_factor,
    evaluate_factor_batch,
    evaluate_factor_expression,
    resolve_factor_spec_execution_context,
)
from .execution_plan import ExecutionPlan, ExecutionPlanNode, build_execution_plan
from .native_operators import (
    NATIVE_OPERATOR_FUNCTIONS,
    NATIVE_OPERATOR_NAMES,
)
from .operator_plan import build_operator_plan, build_operator_plan_batch
from .operators import (
    DEFAULT_OPERATOR_REGISTRY,
    OperatorRegistry,
    analyze_factor_support,
    analyze_factor_support_batch,
    analyze_operator_usage,
)
from .source_profiles import (
    ALPHALOOP_FUNCTION_LIB_V1,
    SOURCE_PROFILES,
    SourceProfile,
    SourceProfileApplication,
    SourceProfileCallMapping,
    SourceProfileDeclaration,
    SourceProfileRef,
    apply_source_profile,
    register_source_profile,
    resolve_bundle_source_profile,
    resolve_source_profile,
    source_profile_declaration,
    source_profile_declaration_from_value,
)
from .translator import translate_expression, translate_to_qlib_expression

__all__ = [
    "DEFAULT_OPERATOR_REGISTRY",
    "ALPHALOOP_FUNCTION_LIB_V1",
    "ExecutionPlan",
    "ExecutionPlanNode",
    "FactorSpecExecutionContext",
    "NATIVE_OPERATOR_FUNCTIONS",
    "NATIVE_OPERATOR_NAMES",
    "OperatorRegistry",
    "SOURCE_PROFILES",
    "SourceProfile",
    "SourceProfileApplication",
    "SourceProfileCallMapping",
    "SourceProfileDeclaration",
    "SourceProfileRef",
    "QlibExpressionEvaluator",
    "analyze_factor_support",
    "analyze_factor_support_batch",
    "analyze_operator_usage",
    "apply_source_profile",
    "register_source_profile",
    "resolve_bundle_source_profile",
    "resolve_source_profile",
    "source_profile_declaration",
    "source_profile_declaration_from_value",
    "build_operator_plan",
    "build_operator_plan_batch",
    "build_execution_plan",
    "evaluate_factor",
    "evaluate_factor_batch",
    "evaluate_factor_expression",
    "resolve_factor_spec_execution_context",
    "translate_expression",
    "translate_to_qlib_expression",
]
