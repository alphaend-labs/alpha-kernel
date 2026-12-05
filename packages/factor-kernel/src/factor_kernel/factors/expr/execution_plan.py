"""Recursive execution planning for factor expressions.

The plan is intentionally independent from a concrete frame backend.  It tells
callers whether a whole expression can be rendered as one Qlib expression, or
where a future hybrid materializer must cross a backend boundary.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Any

from ..external_fields import is_category_field, is_external_field
from ..specs import FactorRunSpec, OperatorMissingSemantics
from .capabilities import (
    frame_materializer_for,
    numeric_backend_capability_for,
    qlib_delegated_missing_semantics_capability_for,
)
from .expression_language import normalize_expression_language
from .normalizer import (
    _source_call_syntax_arity,
    normalize_canonical_expression,
    rewrite_canonical_expression,
)
from .numeric_primitives import elementwise_binary_values, elementwise_unary_values
from .operators import DEFAULT_OPERATOR_REGISTRY, OperatorRegistry
from .source_profiles import SourceProfileRef, apply_source_profile


@dataclass(frozen=True)
class ExecutionPlanNode:
    """One node from ``ExecutionPlan.normalized_expression``.

    ``raw_expression`` and source spans refer to the normalized text consumed by
    the parser.  ``ExecutionPlan.raw_expression`` retains the caller's source
    text for provenance.
    """

    node_kind: str
    raw_expression: str
    source_start: int
    source_end: int
    children: tuple[ExecutionPlanNode, ...] = ()
    operator: str | None = None
    self_route: str = "qlib"
    status: str = "supported"
    reason_code: str | None = None
    reason_detail: str | None = None
    evaluation_status: str = "ready"
    evaluation_reason_code: str | None = None
    evaluation_reason_detail: str | None = None
    runtime_route: str | None = None
    runtime_reason_code: str | None = None
    runtime_reason_detail: str | None = None
    numeric_backend: str | None = None
    numeric_backend_reason_code: str | None = None
    numeric_backend_reason_detail: str | None = None
    window_semantics: str = "none"
    missing_semantics: OperatorMissingSemantics | None = None
    delegated_missing_semantics: OperatorMissingSemantics | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_kind": self.node_kind,
            "raw_expression": self.raw_expression,
            "source_span": [self.source_start, self.source_end],
            "operator": self.operator,
            "self_route": self.self_route,
            "status": self.status,
            "reason_code": self.reason_code,
            "reason_detail": self.reason_detail,
            "evaluation_status": self.evaluation_status,
            "evaluation_reason_code": self.evaluation_reason_code,
            "evaluation_reason_detail": self.evaluation_reason_detail,
            "runtime_route": self.runtime_route,
            "runtime_reason_code": self.runtime_reason_code,
            "runtime_reason_detail": self.runtime_reason_detail,
            "numeric_backend": self.numeric_backend,
            "numeric_backend_reason_code": self.numeric_backend_reason_code,
            "numeric_backend_reason_detail": self.numeric_backend_reason_detail,
            "window_semantics": self.window_semantics,
            "missing_semantics": (
                self.missing_semantics.to_dict() if self.missing_semantics is not None else None
            ),
            "delegated_missing_semantics": (
                self.delegated_missing_semantics.to_dict()
                if self.delegated_missing_semantics is not None
                else None
            ),
            "children": [child.to_dict() for child in self.children],
        }


@dataclass(frozen=True)
class ExecutionPlan:
    """A recursively-routed plan retaining both source and normalized text."""

    raw_expression: str
    root: ExecutionPlanNode
    status: str
    fields: list[str]
    operators: list[str]
    expression_language: str = "canonical"
    normalized_expression: str | None = None
    source_profile: str | None = None
    source_profile_version: str | None = None
    source_profile_fingerprint: str | None = None
    source_profile_mappings: tuple[str, ...] = ()
    plan_version: str = "execution_plan_v10"
    evaluation_status: str = "ready"
    evaluation_reason_code: str | None = None
    evaluation_reason_detail: str | None = None
    runtime_status: str | None = None
    runtime_reason_code: str | None = None
    runtime_reason_detail: str | None = None
    numeric_backend_status: str | None = None
    numeric_backend_reason_code: str | None = None
    numeric_backend_reason_detail: str | None = None
    local_value_contract: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_expression": self.raw_expression,
            "status": self.status,
            "fields": self.fields,
            "operators": self.operators,
            "expression_language": self.expression_language,
            "normalized_expression": self.normalized_expression,
            "source_profile": self.source_profile,
            "source_profile_version": self.source_profile_version,
            "source_profile_fingerprint": self.source_profile_fingerprint,
            "source_profile_mappings": list(self.source_profile_mappings),
            "plan_version": self.plan_version,
            "evaluation_status": self.evaluation_status,
            "evaluation_reason_code": self.evaluation_reason_code,
            "evaluation_reason_detail": self.evaluation_reason_detail,
            "runtime_status": self.runtime_status,
            "runtime_reason_code": self.runtime_reason_code,
            "runtime_reason_detail": self.runtime_reason_detail,
            "numeric_backend_status": self.numeric_backend_status,
            "numeric_backend_reason_code": self.numeric_backend_reason_code,
            "numeric_backend_reason_detail": self.numeric_backend_reason_detail,
            "local_value_contract": self.local_value_contract,
            "root": self.root.to_dict(),
        }

    def resolve(self, run_spec: FactorRunSpec) -> ExecutionPlan:
        """Resolve this static capability tree for one explicit run contract.

        ``status`` and ``evaluation_status`` stay static: they describe the
        expression language and currently registered handlers.  The resolved
        ``runtime_route`` answers the separate question of whether this run may
        delegate a node to Qlib, must materialize it as a frame, or is blocked.
        Keeping both views on this one immutable tree avoids a second planning
        authority in the evaluator.
        """
        if self.expression_language == "qlib":
            resolved = _resolve_qlib_passthrough_plan(self, run_spec)
        else:
            root = _resolve_runtime_node(self.root, run_spec)
            runtime_status = "ready" if root.runtime_route != "blocked" else "blocked"
            resolved = replace(
                self,
                root=root,
                runtime_status=runtime_status,
                runtime_reason_code=root.runtime_reason_code,
                runtime_reason_detail=root.runtime_reason_detail,
            )
        return _resolve_numeric_backend_plan(resolved, run_spec)

    def required_history_lookback(self) -> int:
        """Return the maximum preceding-observation dependency of this plan.

        This is deliberately derived from the parsed, normalized AST rather
        than from the evaluator's materializer handlers.  A hybrid subtree can
        therefore request the same raw-field history regardless of which
        backend eventually materializes the parent.
        """
        return _required_history_lookback(self.root)


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    start: int
    end: int


class _ExpressionParser:
    def __init__(self, expression: str, registry: OperatorRegistry) -> None:
        self.expression = expression
        self.registry = registry
        self.tokens = _tokenize(expression)
        self.position = 0

    def parse(self) -> ExecutionPlanNode:
        node = self._parse_ternary()
        if self._peek().kind != "eof":
            token = self._peek()
            raise ValueError(f"Unexpected token {token.value!r} at offset {token.start}.")
        return node

    def _parse_ternary(self) -> ExecutionPlanNode:
        condition = self._parse_logical_or()
        if not self._accept("?"):
            return condition
        true_value = self._parse_ternary()
        self._expect(":")
        false_value = self._parse_ternary()
        return self._make_node(
            "ternary",
            condition.source_start,
            false_value.source_end,
            (condition, true_value, false_value),
            operator="IF",
        )

    def _parse_logical_or(self) -> ExecutionPlanNode:
        return self._parse_left_associative(self._parse_logical_and, {"||"}, "logical")

    def _parse_logical_and(self) -> ExecutionPlanNode:
        return self._parse_left_associative(self._parse_comparison, {"&&"}, "logical")

    def _parse_comparison(self) -> ExecutionPlanNode:
        return self._parse_left_associative(
            self._parse_add_sub, {">", "<", ">=", "<=", "==", "!="}, "comparison"
        )

    def _parse_add_sub(self) -> ExecutionPlanNode:
        return self._parse_left_associative(self._parse_mul_div, {"+", "-"}, "binary")

    def _parse_mul_div(self) -> ExecutionPlanNode:
        return self._parse_left_associative(self._parse_unary, {"*", "/"}, "binary")

    def _parse_left_associative(
        self,
        parse_operand: Any,
        operators: set[str],
        node_kind: str,
    ) -> ExecutionPlanNode:
        node = parse_operand()
        while self._peek().value in operators:
            token = self._consume()
            right = parse_operand()
            node = self._make_node(
                node_kind,
                node.source_start,
                right.source_end,
                (node, right),
                operator=token.value,
            )
        return node

    def _parse_unary(self) -> ExecutionPlanNode:
        if self._peek().value in {"+", "-", "!"}:
            token = self._consume()
            operand = self._parse_unary()
            if token.value == "!" and not _is_boolean_expression_node(operand):
                return self._make_node(
                    "unary",
                    token.start,
                    operand.source_end,
                    (operand,),
                    operator=token.value,
                    self_route="unsupported",
                    reason_code="operand_type_not_boolean",
                    reason_detail=(
                        "Unary '!' requires a comparison or logical expression; "
                        f"received {operand.node_kind!r}."
                    ),
                )
            return self._make_node(
                "unary",
                token.start,
                operand.source_end,
                (operand,),
                operator=token.value,
                self_route="rewrite" if token.value in {"+", "-"} else "qlib",
            )
        return self._parse_primary()

    def _parse_primary(self) -> ExecutionPlanNode:
        token = self._peek()
        if token.kind in {"field", "number"}:
            self._consume()
            if token.kind == "field" and is_external_field(token.value):
                return self._make_node(
                    "field",
                    token.start,
                    token.end,
                    self_route="frame",
                    reason_code="external_field_input",
                    reason_detail=(
                        f"Field {token.value} is not served by Qlib; the caller supplies it "
                        "through external_fields."
                    ),
                )
            return self._make_node(
                "field" if token.kind == "field" else "literal", token.start, token.end
            )
        if token.kind == "identifier":
            self._consume()
            if not self._accept("("):
                if token.value.lower() in {"true", "false", "nan", "null"}:
                    return self._make_node("literal", token.start, token.end)
                return self._make_node(
                    "identifier",
                    token.start,
                    token.end,
                    self_route="unsupported",
                    reason_code="unknown_identifier",
                    reason_detail=f"Identifier {token.value!r} is not a field or literal.",
                )
            arguments: list[ExecutionPlanNode] = []
            if self._peek().value != ")":
                while True:
                    arguments.append(self._parse_ternary())
                    if not self._accept(","):
                        break
            close = self._expect(")")
            return self._call_node(token, close, tuple(arguments))
        if self._accept("("):
            open_token = token
            child = self._parse_ternary()
            close = self._expect(")")
            return self._make_node(
                "group",
                open_token.start,
                close.end,
                (child,),
                operator=None,
            )
        raise ValueError(f"Expected expression at offset {token.start}, found {token.value!r}.")

    def _call_node(
        self,
        name: _Token,
        close: _Token,
        children: tuple[ExecutionPlanNode, ...],
    ) -> ExecutionPlanNode:
        operator = name.value.upper()
        spec = self.registry.get(operator)
        if spec is None:
            syntax_arity = _source_call_syntax_arity(operator)
            if syntax_arity is not None and len(children) != syntax_arity:
                return self._make_node(
                    "call",
                    name.start,
                    close.end,
                    children,
                    operator=operator,
                    self_route="unsupported",
                    reason_code="invalid_operator_arity",
                    reason_detail=(
                        f"Syntax alias {operator} expects {syntax_arity} arguments, "
                        f"got {len(children)}."
                    ),
                )
            return self._make_node(
                "call",
                name.start,
                close.end,
                children,
                operator=operator,
                self_route="unsupported",
                reason_code="unknown_operator",
                reason_detail=f"Operator {operator} is not registered.",
            )
        if (
            spec.min_args is not None
            and len(children) < spec.min_args
            or spec.max_args is not None
            and len(children) > spec.max_args
        ):
            expected = (
                str(spec.min_args)
                if spec.min_args == spec.max_args
                else f"{spec.min_args}..{spec.max_args}"
            )
            return self._make_node(
                "call",
                name.start,
                close.end,
                children,
                operator=operator,
                self_route="unsupported",
                window_semantics=spec.window_semantics,
                reason_code="invalid_operator_arity",
                reason_detail=(
                    f"Operator {operator} expects {expected} arguments, got {len(children)}."
                ),
            )
        if not spec.is_runnable:
            reason = (
                "planned_operator" if spec.support_level == "planned" else "unsupported_operator"
            )
            return self._make_node(
                "call",
                name.start,
                close.end,
                children,
                operator=operator,
                self_route="unsupported",
                window_semantics=spec.window_semantics,
                reason_code=reason,
                reason_detail=f"Operator {operator} is registered but not runnable.",
            )
        invalid_argument = _first_invalid_literal_argument(
            spec.argument_kinds,
            children,
            min_window=spec.min_window,
        )
        if invalid_argument is not None:
            argument_number, requirement = invalid_argument
            return self._make_node(
                "call",
                name.start,
                close.end,
                children,
                operator=operator,
                self_route="unsupported",
                window_semantics=spec.window_semantics,
                reason_code="invalid_operator_argument",
                reason_detail=(f"Argument {argument_number} for {operator} must be {requirement}."),
            )
        invalid_category = _first_invalid_category_argument(spec.argument_kinds, children)
        if invalid_category is not None:
            argument_number, requirement = invalid_category
            return self._make_node(
                "call",
                name.start,
                close.end,
                children,
                operator=operator,
                self_route="unsupported",
                window_semantics=spec.window_semantics,
                reason_code="invalid_category_field_usage",
                reason_detail=f"Argument {argument_number} for {operator} must be {requirement}.",
            )
        if spec.backend in {"pandas", "custom", "talib"}:
            return self._make_node(
                "call",
                name.start,
                close.end,
                children,
                operator=operator,
                self_route="frame",
                window_semantics=spec.window_semantics,
                reason_code="operator_route_not_qlib",
                reason_detail=(
                    f"Operator {operator} requires a non-Qlib materialization backend "
                    f"({spec.backend})."
                ),
            )
        route = "rewrite" if spec.execution == "rewrite" or spec.backend == "mixed" else "qlib"
        return self._make_node(
            "call",
            name.start,
            close.end,
            children,
            operator=operator,
            self_route=route,
            window_semantics=spec.window_semantics,
        )

    def _make_node(
        self,
        node_kind: str,
        start: int,
        end: int,
        children: tuple[ExecutionPlanNode, ...] = (),
        *,
        operator: str | None = None,
        self_route: str = "qlib",
        window_semantics: str = "none",
        reason_code: str | None = None,
        reason_detail: str | None = None,
    ) -> ExecutionPlanNode:
        if node_kind != "call" and any(_is_category_field_leaf(child) for child in children):
            self_route = "unsupported"
            reason_code = "invalid_category_field_usage"
            reason_detail = (
                "A category field has no numeric value; it may only be the "
                "category_field argument of an operator such as INDUSTRY_NEUTRALIZE."
            )
        status = _resolve_status(self_route, children)
        if status == "unsupported" and self_route != "unsupported":
            inherited = next((child for child in children if child.status == "unsupported"), None)
            if inherited is not None:
                reason_code = inherited.reason_code
                reason_detail = inherited.reason_detail
        if status == "hybrid" and reason_code is None:
            inherited = next((child for child in children if child.status == "hybrid"), None)
            if inherited is not None:
                reason_code = inherited.reason_code
                reason_detail = inherited.reason_detail
        spec = self.registry.get(operator) if operator is not None else None
        missing_semantics = (
            self.registry.resolve_missing_semantics(operator) if spec is not None else None
        )
        delegated_capability = (
            qlib_delegated_missing_semantics_capability_for(spec.qlib_name)
            if spec is not None and spec.backend == "qlib" and spec.qlib_name is not None
            else None
        )
        return ExecutionPlanNode(
            node_kind=node_kind,
            raw_expression=self.expression[start:end],
            source_start=start,
            source_end=end,
            children=children,
            operator=operator,
            self_route=self_route,
            window_semantics=window_semantics,
            missing_semantics=missing_semantics,
            delegated_missing_semantics=(
                delegated_capability.missing_semantics if delegated_capability is not None else None
            ),
            status=status,
            reason_code=reason_code,
            reason_detail=reason_detail,
        )

    def _peek(self) -> _Token:
        return self.tokens[self.position]

    def _consume(self) -> _Token:
        token = self.tokens[self.position]
        self.position += 1
        return token

    def _accept(self, value: str) -> bool:
        if self._peek().value != value:
            return False
        self._consume()
        return True

    def _expect(self, value: str) -> _Token:
        token = self._peek()
        if token.value != value:
            raise ValueError(f"Expected {value!r} at offset {token.start}, found {token.value!r}.")
        return self._consume()


def _is_category_field_leaf(node: ExecutionPlanNode) -> bool:
    return node.node_kind == "field" and is_category_field(node.raw_expression)


def _first_invalid_category_argument(
    argument_kinds: tuple[str, ...],
    children: tuple[ExecutionPlanNode, ...],
) -> tuple[int, str] | None:
    """Keep category fields and ``category_field`` parameters paired one-to-one."""
    for index, child in enumerate(children, start=1):
        kind = argument_kinds[index - 1] if index <= len(argument_kinds) else None
        if kind == "category_field":
            if not _is_category_field_leaf(child):
                return index, "a category field such as $industry"
        elif _is_category_field_leaf(child):
            return index, "a numeric series, not the category field " + child.raw_expression
    return None


def _first_invalid_literal_argument(
    argument_kinds: tuple[str, ...],
    children: tuple[ExecutionPlanNode, ...],
    *,
    min_window: int | None = None,
) -> tuple[int, str] | None:
    """Validate literal-only parameter kinds declared by ``OperatorSpec``.

    The signature registry is the only authority for these constraints.  Most
    kinds describe a semantic role and intentionally accept an expression;
    only kinds registered below require a literal at plan time.
    """
    validators = {
        "positive_integer": _is_positive_integer_literal,
        "window": _is_positive_integer_literal,
        "quantile": _is_unit_interval_literal,
        "decay": _is_open_closed_unit_interval_literal,
        "smoothing_numerator": _is_positive_integer_literal,
        "sequence_length": _is_positive_integer_literal,
    }
    declared_window = _declared_window_literal(argument_kinds, children)
    for index, (kind, child) in enumerate(zip(argument_kinds, children, strict=False), start=1):
        validator = validators.get(kind)
        if validator is not None and not validator(child):
            return index, f"a {kind} literal"
        if kind == "window" and min_window is not None:
            window = int(float(child.raw_expression.strip()))
            if window < min_window:
                return index, f"a window literal >= {min_window}"
        if kind == "smoothing_numerator" and declared_window is not None:
            numerator = int(float(child.raw_expression.strip()))
            if numerator > declared_window:
                # alpha = numerator / window > 1 turns the recursion into a
                # meaningless oscillation, so reject it before backend routing.
                return index, f"a smoothing_numerator literal <= the window {declared_window}"
        if kind == "sequence_length" and declared_window is not None:
            sequence_length = int(float(child.raw_expression.strip()))
            if sequence_length < declared_window:
                return index, f"a sequence_length literal >= the window {declared_window}"
    return None


def _declared_window_literal(
    argument_kinds: tuple[str, ...],
    children: tuple[ExecutionPlanNode, ...],
) -> int | None:
    """Return the positive integer window literal declared by this call, if any."""
    for kind, child in zip(argument_kinds, children, strict=False):
        if kind != "window":
            continue
        if not _is_positive_integer_literal(child):
            return None
        return int(float(child.raw_expression.strip()))
    return None


def _is_positive_integer_literal(node: ExecutionPlanNode) -> bool:
    """Return whether one AST node is a direct positive integer literal."""
    if node.node_kind != "literal":
        return False
    raw = node.raw_expression.strip()
    return bool(re.fullmatch(r"\d+(?:\.0+)?", raw)) and int(float(raw)) > 0


def _is_unit_interval_literal(node: ExecutionPlanNode) -> bool:
    """Return whether one AST node is a numeric literal in the closed unit interval."""
    if node.node_kind != "literal":
        return False
    try:
        value = float(node.raw_expression.strip())
    except ValueError:
        return False
    return 0.0 <= value <= 1.0


def _is_open_closed_unit_interval_literal(node: ExecutionPlanNode) -> bool:
    """Return whether a literal is a finite decay coefficient in ``(0, 1]``."""
    if node.node_kind != "literal":
        return False
    try:
        value = float(node.raw_expression.strip())
    except ValueError:
        return False
    return bool(math.isfinite(value) and 0.0 < value <= 1.0)


def _try_evaluate_numeric_scalar_node(node: ExecutionPlanNode) -> float | None:
    """Reduce a scalar-safe canonical subtree without reparsing its source text."""
    if node.status == "unsupported":
        return None
    if node.node_kind == "literal":
        try:
            return float(node.raw_expression.strip())
        except ValueError:
            return None
    if node.node_kind == "group" and len(node.children) == 1:
        return _try_evaluate_numeric_scalar_node(node.children[0])

    capability = frame_materializer_for(node.node_kind, node.operator, len(node.children))
    if capability is None or capability.scalar_handler_key is None:
        return None
    values = tuple(_try_evaluate_numeric_scalar_node(child) for child in node.children)
    if any(value is None for value in values):
        return None
    operator = capability.handler_operator_for(node.operator or "")
    try:
        if capability.scalar_handler_key == "unary" and len(values) == 1:
            assert values[0] is not None
            return float(elementwise_unary_values(values[0], operator))
        if capability.scalar_handler_key == "binary" and len(values) == 2:
            assert values[0] is not None and values[1] is not None
            return float(elementwise_binary_values(values[0], values[1], operator))
    except (TypeError, ValueError):
        return None
    raise RuntimeError(
        f"Invalid scalar handler declaration for {node.operator or node.node_kind!r}: "
        f"{capability.scalar_handler_key!r}."
    )


def _fold_finite_constant_calls(expression: str, root: ExecutionPlanNode) -> str:
    """Replace maximal finite scalar call subtrees before final planning.

    Calls are folded only when their materializer capability explicitly declares
    scalar semantics. Rolling and cross-sectional calls therefore retain their
    panel-domain requirements. Non-finite results keep their source form so this
    pass never invents an unsupported canonical literal spelling.
    """
    replacements: list[tuple[int, int, str]] = []

    def collect(node: ExecutionPlanNode) -> None:
        if node.status == "unsupported":
            return
        value = _try_evaluate_numeric_scalar_node(node)
        if node.node_kind == "call" and value is not None and math.isfinite(value):
            replacements.append((node.source_start, node.source_end, repr(value)))
            return
        for child in node.children:
            collect(child)

    collect(root)
    folded = expression
    for start, end, replacement in sorted(replacements, reverse=True):
        folded = f"{folded[:start]}{replacement}{folded[end:]}"
    return folded


def build_execution_plan(
    expression: str,
    *,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
    expression_language: str = "canonical",
    source_profile: SourceProfileRef | None = None,
) -> ExecutionPlan:
    """Build a language-aware execution plan for one factor expression.

    ``canonical`` is the AlphaEnd factor DSL (``alphaend_formula/v1``, shared with AlphaLoop) and receives a full
    recursive AST.  ``qlib`` is deliberately a Qlib-native passthrough: public
    Qlib libraries already own that grammar and should not be reinterpreted as
    canonical formulas.  Other source languages are represented as a stable
    translation boundary instead of leaking parser exceptions.
    """
    raw = str(expression).strip()
    if not raw:
        raise ValueError("Empty factor expression.")
    language = normalize_expression_language(expression_language)
    if source_profile is not None and language != "canonical":
        raise ValueError("source_profile is supported only for canonical factor expressions.")
    if language == "qlib":
        return _build_qlib_passthrough_plan(raw)
    if language != "canonical":
        return _build_translation_required_plan(raw, language)
    normalized_source = normalize_canonical_expression(raw, registry=registry)
    profile_application = apply_source_profile(normalized_source, source_profile=source_profile)
    normalized = rewrite_canonical_expression(
        profile_application.profiled_expression,
        registry=registry,
    )
    try:
        root = _ExpressionParser(normalized, registry).parse()
        folded = _fold_finite_constant_calls(normalized, root)
        if folded != normalized:
            normalized = folded
            root = _ExpressionParser(normalized, registry).parse()
    except ValueError as exc:
        return _build_parse_error_plan(
            raw, normalized, exc, profile_application=profile_application
        )
    root = _annotate_evaluation_capability(root)
    if _is_category_field_leaf(root):
        root = replace(
            root,
            evaluation_status="blocked",
            evaluation_reason_code="invalid_category_field_usage",
            evaluation_reason_detail=(
                f"{root.raw_expression} is a category field and has no numeric value."
            ),
        )
    fields, operators = _summarize(root)
    if not fields and root.evaluation_status == "ready":
        root = replace(
            root,
            evaluation_status="blocked",
            evaluation_reason_code="missing_field_dependency",
            evaluation_reason_detail=(
                "A canonical factor expression must reference at least one data field "
                "to materialize a panel."
            ),
        )
    return ExecutionPlan(
        raw_expression=raw,
        root=root,
        status=root.status,
        fields=fields,
        operators=operators,
        expression_language=language,
        normalized_expression=normalized,
        source_profile=profile_application.source_profile,
        source_profile_version=profile_application.source_profile_version,
        source_profile_fingerprint=profile_application.source_profile_fingerprint,
        source_profile_mappings=profile_application.applied_mappings,
        evaluation_status=root.evaluation_status,
        evaluation_reason_code=root.evaluation_reason_code,
        evaluation_reason_detail=root.evaluation_reason_detail,
    )


def _resolve_status(self_route: str, children: tuple[ExecutionPlanNode, ...]) -> str:
    child_statuses = {child.status for child in children}
    if self_route == "unsupported" or "unsupported" in child_statuses:
        return "unsupported"
    if self_route == "frame" or "hybrid" in child_statuses:
        return "hybrid"
    return "supported"


def _is_boolean_expression_node(node: ExecutionPlanNode) -> bool:
    """Return whether a parsed canonical node has boolean-valued semantics."""
    if node.node_kind == "group" and len(node.children) == 1:
        return _is_boolean_expression_node(node.children[0])
    if node.node_kind in {"comparison", "logical"}:
        return True
    return node.node_kind == "unary" and node.operator == "!"


def _annotate_evaluation_capability(node: ExecutionPlanNode) -> ExecutionPlanNode:
    """Attach the public evaluator's actual capability to a routing tree.

    ``status`` deliberately remains a routing property: a ``hybrid`` tree
    needs a backend boundary but may or may not have a materializer today.
    ``evaluation_status`` answers the separate, user-facing question of
    whether :func:`evaluate_factor_expression` can execute it now.
    """
    children = tuple(_annotate_evaluation_capability(child) for child in node.children)
    current = replace(node, children=children)
    if current.status == "unsupported":
        reason_code = current.reason_code or "unsupported_expression"
        reason_detail = current.reason_detail or "Expression is not supported."
        return replace(
            current,
            evaluation_status="blocked",
            evaluation_reason_code=reason_code,
            evaluation_reason_detail=reason_detail,
        )
    if current.status == "supported":
        return replace(current, evaluation_status="ready")

    blocked_child = next((child for child in children if child.evaluation_status != "ready"), None)
    if blocked_child is not None:
        return replace(
            current,
            evaluation_status="blocked",
            evaluation_reason_code=blocked_child.evaluation_reason_code,
            evaluation_reason_detail=blocked_child.evaluation_reason_detail,
        )
    if _node_has_frame_materializer(current):
        return replace(current, evaluation_status="ready")
    operator = current.operator or current.node_kind
    return replace(
        current,
        evaluation_status="blocked",
        evaluation_reason_code="hybrid_materializer_unavailable",
        evaluation_reason_detail=(
            f"The current frame evaluator cannot materialize {operator!r} after a non-Qlib child."
        ),
    )


def _node_has_frame_materializer(node: ExecutionPlanNode) -> bool:
    """Return whether the shared capability table declares this AST shape."""
    return frame_materializer_for(node.node_kind, node.operator, len(node.children)) is not None


def _resolve_qlib_passthrough_plan(
    plan: ExecutionPlan,
    run_spec: FactorRunSpec,
) -> ExecutionPlan:
    """Resolve trusted Qlib source without pretending it has a local AST."""
    if run_spec.history_policy != "provider_extended_window":
        reason_code = "history_policy_not_qlib_passthrough_compatible"
        reason_detail = "instrument_observation_continuity requires canonical parsing and frame materialization."
    elif not run_spec.evaluation_policy.qlib_expression_compatible:
        reason_code = "evaluation_policy_not_qlib_passthrough_compatible"
        reason_detail = (
            "The selected evaluation policy requires canonical parsing and frame materialization."
        )
    else:
        root = replace(plan.root, runtime_route="qlib")
        return replace(plan, root=root, runtime_status="ready")
    root = replace(
        plan.root,
        runtime_route="blocked",
        runtime_reason_code=reason_code,
        runtime_reason_detail=reason_detail,
    )
    return replace(
        plan,
        root=root,
        runtime_status="blocked",
        runtime_reason_code=reason_code,
        runtime_reason_detail=reason_detail,
    )


def _resolve_numeric_backend_plan(
    plan: ExecutionPlan,
    run_spec: FactorRunSpec,
) -> ExecutionPlan:
    """Annotate a runtime-routed tree with its resolved numeric backend.

    A Qlib boundary remains a Qlib boundary regardless of the requested local
    backend.  Only ``runtime_route='frame'`` nodes need a pandas/numpy/etc.
    implementation decision.  A requested NumPy backend is strict within a
    maximal local frame portion: if one node in that portion has no NumPy
    capability, the whole portion resolves to pandas.  This avoids both a
    mixed local numeric backend and rejecting an otherwise runnable factor.
    """
    root = _resolve_numeric_backend_node(plan.root, requested_backend=run_spec.execution_backend)
    status = "ready" if root.numeric_backend != "blocked" else "blocked"
    local_value_contract = _resolve_local_value_contract(root)
    return replace(
        plan,
        root=root,
        numeric_backend_status=status,
        numeric_backend_reason_code=root.numeric_backend_reason_code,
        numeric_backend_reason_detail=root.numeric_backend_reason_detail,
        local_value_contract=local_value_contract,
    )


def _resolve_local_value_contract(root: ExecutionPlanNode) -> str | None:
    """Resolve one maximal local portion's value representation.

    Numeric backend and value representation are separate decisions.  Pandas
    portions remain on the legacy frame contract until their handlers migrate;
    declared numeric capabilities state the contract used by other backends.
    """
    if root.runtime_route in {"qlib", "blocked"}:
        return None
    backend = root.numeric_backend
    if backend == "pandas" and not _frame_portion_supports_backend(root, backend="pandas"):
        return "frame"
    if backend in {None, "blocked", "qlib"}:
        return None

    contracts: set[str] = set()

    def collect(node: ExecutionPlanNode) -> None:
        if node.runtime_route == "qlib":
            return
        capability = numeric_backend_capability_for(
            backend,
            node.node_kind,
            node.operator,
            len(node.children),
        )
        if capability is None:
            raise RuntimeError(
                f"Resolved backend {backend!r} lacks a capability for "
                f"{node.operator or node.node_kind!r}."
            )
        contracts.add(capability.value_contract)
        for child in node.children:
            collect(child)

    collect(root)
    if len(contracts) != 1:
        raise RuntimeError(
            f"A maximal local portion must use one value contract, got {sorted(contracts)!r}."
        )
    return contracts.pop()


def _resolve_numeric_backend_node(
    node: ExecutionPlanNode,
    *,
    requested_backend: str,
) -> ExecutionPlanNode:
    """Resolve numeric execution after runtime routing is fixed.

    ``frame`` nodes are resolved as maximal portions rather than independently.
    The evaluator currently has one local representation per expression, so a
    NumPy request may use the matrix path only when every local node in that
    portion declares a NumPy capability.  Qlib subtrees stay opaque boundaries.
    """
    if node.runtime_route == "qlib":
        return _replace_numeric_backend_subtree(node, "qlib")

    if node.runtime_route == "blocked":
        return replace(
            node,
            numeric_backend="blocked",
            numeric_backend_reason_code=node.runtime_reason_code,
            numeric_backend_reason_detail=node.runtime_reason_detail,
        )

    if node.runtime_route != "frame":
        raise RuntimeError(f"Execution plan node has no runtime route: {node.raw_expression!r}.")
    if requested_backend == "pandas":
        return _resolve_frame_portion(node, backend="pandas")
    if requested_backend == "numpy":
        if _frame_portion_supports_backend(node, backend="numpy"):
            return _resolve_frame_portion(node, backend="numpy")
        return _resolve_frame_portion(
            node,
            backend="pandas",
            root_reason_code="numeric_backend_frame_portion_fallback",
            root_reason_detail=(
                "Requested 'numpy', but one or more nodes in this local frame portion "
                "have no declared NumPy capability; the complete portion uses 'pandas'."
            ),
        )

    return _resolve_numeric_backend_strict_node(node, requested_backend=requested_backend)


def _frame_portion_supports_backend(node: ExecutionPlanNode, *, backend: str) -> bool:
    """Return whether all local nodes in one frame portion support ``backend``."""
    if node.runtime_route == "qlib":
        return True
    if node.runtime_route != "frame":
        return False
    if (
        numeric_backend_capability_for(backend, node.node_kind, node.operator, len(node.children))
        is None
    ):
        return False
    return all(_frame_portion_supports_backend(child, backend=backend) for child in node.children)


def _resolve_frame_portion(
    node: ExecutionPlanNode,
    *,
    backend: str,
    root_reason_code: str | None = None,
    root_reason_detail: str | None = None,
    _is_root: bool = True,
) -> ExecutionPlanNode:
    """Annotate one maximal local frame portion with one numeric backend."""
    if node.runtime_route == "qlib":
        return _replace_numeric_backend_subtree(node, "qlib")
    if node.runtime_route != "frame":
        raise RuntimeError(f"Frame portion contains non-frame node: {node.raw_expression!r}.")
    return replace(
        node,
        children=tuple(
            _resolve_frame_portion(child, backend=backend, _is_root=False)
            for child in node.children
        ),
        numeric_backend=backend,
        numeric_backend_reason_code=root_reason_code if _is_root else None,
        numeric_backend_reason_detail=root_reason_detail if _is_root else None,
    )


def _resolve_numeric_backend_strict_node(
    node: ExecutionPlanNode,
    *,
    requested_backend: str,
) -> ExecutionPlanNode:
    """Keep unimplemented future backends explicitly unavailable."""
    if node.runtime_route == "qlib":
        return _replace_numeric_backend_subtree(node, "qlib")
    children = tuple(
        _resolve_numeric_backend_strict_node(child, requested_backend=requested_backend)
        for child in node.children
    )
    current = replace(node, children=children)
    if current.runtime_route == "blocked":
        return replace(
            current,
            numeric_backend="blocked",
            numeric_backend_reason_code=current.runtime_reason_code,
            numeric_backend_reason_detail=current.runtime_reason_detail,
        )
    blocked_child = next((child for child in children if child.numeric_backend == "blocked"), None)
    if blocked_child is not None:
        return replace(
            current,
            numeric_backend="blocked",
            numeric_backend_reason_code=blocked_child.numeric_backend_reason_code,
            numeric_backend_reason_detail=blocked_child.numeric_backend_reason_detail,
        )
    if current.runtime_route != "frame":
        raise RuntimeError(f"Execution plan node has no runtime route: {current.raw_expression!r}.")
    if (
        numeric_backend_capability_for(
            requested_backend,
            current.node_kind,
            current.operator,
            len(current.children),
        )
        is not None
    ):
        return replace(current, numeric_backend=requested_backend)
    return replace(
        current,
        numeric_backend="blocked",
        numeric_backend_reason_code="numeric_backend_capability_unavailable",
        numeric_backend_reason_detail=(
            f"{requested_backend!r} has no declared numeric capability for "
            f"{current.operator or current.node_kind!r}."
        ),
    )


def _replace_numeric_backend_subtree(
    node: ExecutionPlanNode,
    backend: str,
) -> ExecutionPlanNode:
    """Mark an opaque Qlib subtree without inspecting its local child routes."""
    return replace(
        node,
        children=tuple(_replace_numeric_backend_subtree(child, backend) for child in node.children),
        numeric_backend=backend,
        numeric_backend_reason_code=None,
        numeric_backend_reason_detail=None,
    )


def _resolve_runtime_node(
    node: ExecutionPlanNode,
    run_spec: FactorRunSpec,
) -> ExecutionPlanNode:
    """Resolve one canonical AST node without re-parsing its source text."""
    children = tuple(_resolve_runtime_node(child, run_spec) for child in node.children)
    current = replace(node, children=children)
    static_reason_code = current.evaluation_reason_code or current.reason_code
    static_reason_detail = current.evaluation_reason_detail or current.reason_detail
    if current.evaluation_status != "ready":
        return replace(
            current,
            runtime_route="blocked",
            runtime_reason_code=static_reason_code or "expression_not_evaluable",
            runtime_reason_detail=static_reason_detail or "Expression cannot be evaluated.",
        )

    blocked_child = next((child for child in children if child.runtime_route == "blocked"), None)
    if blocked_child is not None:
        return replace(
            current,
            runtime_route="blocked",
            runtime_reason_code=blocked_child.runtime_reason_code,
            runtime_reason_detail=blocked_child.runtime_reason_detail,
        )

    if current.node_kind == "field":
        if current.self_route == "frame":
            return replace(
                current,
                runtime_route="frame",
                runtime_reason_code="external_field_input",
            )
        return replace(current, runtime_route="qlib")
    if current.node_kind == "literal":
        return replace(current, runtime_route="frame")

    children_need_frame = any(
        child.runtime_route == "frame"
        and child.node_kind != "literal"
        and not _can_delegate_default_condition_child(current, child, run_spec)
        for child in children
    )
    requires_frame, requirement_reason = _runtime_requires_frame(current, run_spec)
    if requires_frame or children_need_frame or current.self_route == "frame":
        if _node_has_frame_materializer(current):
            child_reason = next(
                (
                    child.runtime_reason_code
                    for child in children
                    if child.runtime_route == "frame" and child.node_kind != "literal"
                ),
                None,
            )
            return replace(
                current,
                runtime_route="frame",
                runtime_reason_code=requirement_reason or child_reason,
            )
        return replace(
            current,
            runtime_route="blocked",
            runtime_reason_code="runtime_route_materializer_unavailable",
            runtime_reason_detail=(
                f"{current.operator or current.node_kind!r} requires frame materialization "
                f"for {requirement_reason or 'a materialized child'}, but no handler is registered."
            ),
        )
    return replace(current, runtime_route="qlib")


def _runtime_requires_frame(
    node: ExecutionPlanNode,
    run_spec: FactorRunSpec,
) -> tuple[bool, str | None]:
    """Return whether the run contract changes this node's Qlib semantics."""
    policy = run_spec.evaluation_policy
    # Canonical ternaries and hybrid frame parents retain the established
    # keyed-frame condition semantics.  A direct Qlib/rewrite call may still
    # absorb one of these children under the default two-valued/outer-union
    # profile; see ``_can_delegate_default_condition_child`` below.
    if node.node_kind in {"comparison", "logical", "ternary"} or (
        node.node_kind == "unary" and node.operator == "!"
    ):
        return True, "canonical_condition_materialization"
    if (
        node.node_kind == "call"
        and node.self_route == "qlib"
        and node.missing_semantics is not None
        and node.delegated_missing_semantics != node.missing_semantics
    ):
        return True, "qlib_missing_semantics_capability_mismatch"
    if run_spec.history_policy == "instrument_observation_continuity":
        return True, "history_policy_requires_observed_rows"
    if node.node_kind == "call" and node.window_semantics == "full_domain":
        return True, "evaluation_policy_operator_semantics_unresolved"
    if policy.requires_local_rolling_materialization:
        if _requires_local_window_policy(node):
            return True, "evaluation_policy_requires_local_rolling"
        if node.node_kind == "call" and node.window_semantics in {"unknown", "external"}:
            return True, "evaluation_policy_operator_semantics_unresolved"
    if policy.requires_local_panel_alignment:
        if node.node_kind in {"binary", "comparison", "logical", "ternary"} or (
            node.node_kind == "call" and _call_has_multiple_panel_inputs(node)
        ):
            return True, "evaluation_policy_requires_local_panel_alignment"
    if policy.condition_missing != "two_valued_false" and node.node_kind in {
        "comparison",
        "logical",
        "ternary",
    }:
        return True, "evaluation_policy_requires_local_condition_missing"
    return False, None


def _can_delegate_default_condition_child(
    parent: ExecutionPlanNode,
    child: ExecutionPlanNode,
    run_spec: FactorRunSpec,
) -> bool:
    """Allow a Qlib call to retain default-compatible condition arguments.

    ``IF`` and ``COUNT`` are canonical rewrite calls with complete Qlib
    renderers.  Their comparison argument is locally materialized only to
    support a frame parent or a non-default condition contract.  Treating that
    implementation detail as an unconditional boundary would make the parent
    unavailable despite its direct backend route.
    """
    policy = run_spec.evaluation_policy
    return (
        parent.node_kind == "call"
        and parent.self_route in {"qlib", "rewrite"}
        and child.runtime_reason_code == "canonical_condition_materialization"
        and policy.condition_missing == "two_valued_false"
        and policy.panel_alignment == "outer_union"
        and run_spec.history_policy == "provider_extended_window"
        and _is_qlib_compatible_subtree(child)
    )


def _is_qlib_compatible_subtree(node: ExecutionPlanNode) -> bool:
    """Return whether a subtree can remain inside a Qlib-compatible call.

    Parser scaffolding (groups, arithmetic, conditions, and ternaries) is
    transparent when every descendant is Qlib-compatible. Calls are transparent
    only when their own route is Qlib or a canonical rewrite; a local-only call
    such as DECAY_LINEAR remains a hard boundary.
    """
    if node.node_kind == "field" and node.self_route == "frame":
        return False
    if node.node_kind in {"literal", "field"} or node.runtime_route == "qlib":
        return True
    if node.node_kind in {
        "group",
        "binary",
        "unary",
        "comparison",
        "logical",
        "ternary",
    }:
        return bool(node.children) and all(
            _is_qlib_compatible_subtree(child) for child in node.children
        )
    if node.node_kind == "call":
        return node.self_route in {"qlib", "rewrite"} and all(
            _is_qlib_compatible_subtree(child) for child in node.children
        )
    return False


def _call_has_multiple_panel_inputs(node: ExecutionPlanNode) -> bool:
    """Return whether a call combines at least two non-scalar factor panels.

    Window sizes, quantiles, and scalar constants are literal nodes, so they
    do not create an alignment boundary.  Pair operators such as ``TS_CORR``
    and elementwise ``MAX`` / ``MIN`` do: under ``inner_intersection`` they
    must use the frame materializer instead of inheriting Qlib's join rules.
    """
    return sum(not _is_scalar_expression(child) for child in node.children) >= 2


def _is_scalar_expression(node: ExecutionPlanNode) -> bool:
    """Return whether a parsed node is syntactically a scalar literal.

    Parenthesized and signed constants remain scalar, so ``MAX($close, -1)``
    does not become a multi-panel alignment boundary merely due to its unary
    AST node.
    """
    if node.node_kind == "literal":
        return True
    return (
        node.node_kind in {"group", "unary"}
        and len(node.children) == 1
        and _is_scalar_expression(node.children[0])
    )


def _requires_local_window_policy(node: ExecutionPlanNode) -> bool:
    """Return whether strict window policy changes this operator's contract.

    The classification is copied from the registry into the parsed node.  In
    particular, a fixed lag (``DELAY`` / ``TS_PCTCHANGE``) is not conflated
    with a rolling min-periods operation.
    """
    return node.node_kind == "call" and node.window_semantics in {"rolling", "recursive"}


def _required_history_lookback(node: ExecutionPlanNode) -> int:
    """Aggregate required prior observations along the longest AST path.

    A rolling window of ``n`` consumes ``n - 1`` prior observations, whereas
    a lag of ``n`` consumes ``n``.  Independent input branches share the
    evaluation start, so their requirements take a maximum; a window applied
    to a child adds its own requirement to the child's requirement.
    """
    child_lookback = max((_required_history_lookback(child) for child in node.children), default=0)
    # A full-domain dependency has no finite lookback. Such operators remain
    # runtime-blocked until the history contract can request the complete input domain.
    if node.node_kind != "call" or node.window_semantics not in {"rolling", "recursive", "lag"}:
        return child_lookback
    window = _window_literal(node)
    if window is None:
        return child_lookback
    own_lookback = window if node.window_semantics == "lag" else max(window - 1, 0)
    return child_lookback + own_lookback


def _window_literal(node: ExecutionPlanNode) -> int | None:
    """Read the first positive integral literal after a call's panel inputs.

    Canonical windowed operators put their period before optional scalar
    parameters (for example ``TS_QUANTILE(x, 20, 0.8)`` and
    ``WMA_EXP_DECAY(x, 20, 0.9)``).  Taking the first integral literal keeps
    this fact in the AST contract and avoids evaluator-specific operator lists.
    """
    for child in node.children:
        if child.node_kind != "literal":
            continue
        try:
            value = float(child.raw_expression)
        except ValueError:
            continue
        if math.isfinite(value) and value > 0 and value.is_integer():
            return int(value)
    return None


def _summarize(root: ExecutionPlanNode) -> tuple[list[str], list[str]]:
    fields: list[str] = []
    operators: list[str] = []

    def visit(node: ExecutionPlanNode) -> None:
        if node.node_kind == "field" and node.raw_expression not in fields:
            fields.append(node.raw_expression)
        if (
            node.node_kind == "call"
            and node.operator is not None
            and node.operator not in operators
        ):
            operators.append(node.operator)
        for child in node.children:
            visit(child)

    visit(root)
    return fields, operators


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    index = 0
    while index < len(expression):
        char = expression[index]
        if char.isspace():
            index += 1
            continue
        if char == "$":
            end = index + 1
            while end < len(expression) and (expression[end].isalnum() or expression[end] == "_"):
                end += 1
            if end == index + 1:
                raise ValueError(f"Invalid field reference at offset {index}.")
            tokens.append(_Token("field", expression[index:end], index, end))
            index = end
            continue
        if char.isalpha() or char == "_":
            end = index + 1
            while end < len(expression) and (expression[end].isalnum() or expression[end] == "_"):
                end += 1
            tokens.append(_Token("identifier", expression[index:end], index, end))
            index = end
            continue
        if char.isdigit() or (
            char == "." and index + 1 < len(expression) and expression[index + 1].isdigit()
        ):
            end = index
            while end < len(expression) and expression[end].isdigit():
                end += 1
            if end < len(expression) and expression[end] == ".":
                end += 1
                while end < len(expression) and expression[end].isdigit():
                    end += 1
            if end < len(expression) and expression[end] in {"e", "E"}:
                exponent = end + 1
                if exponent < len(expression) and expression[exponent] in {"+", "-"}:
                    exponent += 1
                digit_start = exponent
                while exponent < len(expression) and expression[exponent].isdigit():
                    exponent += 1
                if exponent == digit_start:
                    raise ValueError(f"Malformed exponent at offset {end}.")
                end = exponent
            tokens.append(_Token("number", expression[index:end], index, end))
            index = end
            continue
        matched = next(
            (op for op in (">=", "<=", "==", "!=", "&&", "||") if expression.startswith(op, index)),
            None,
        )
        if matched is not None:
            tokens.append(_Token("operator", matched, index, index + len(matched)))
            index += len(matched)
            continue
        if char in "&|":
            # AlphaLoop's persisted factor library historically used both
            # ``&``/``|`` and ``&&``/``||`` for logical conjunction/disjunction.
            # Normalize the token spelling at ingress so AST consumers only need
            # to handle the canonical operators.
            tokens.append(_Token("operator", "&&" if char == "&" else "||", index, index + 1))
            index += 1
            continue
        if char in "()+-*/?:,><!":
            tokens.append(_Token("operator", char, index, index + 1))
            index += 1
            continue
        raise ValueError(f"Unexpected character {char!r} at offset {index}.")
    tokens.append(_Token("eof", "", len(expression), len(expression)))
    return tokens


def _build_qlib_passthrough_plan(expression: str) -> ExecutionPlan:
    """Represent a trusted Qlib expression without re-parsing it as canonical DSL."""
    # This is intentionally a trusted boundary: the Qlib runtime owns parsing
    # and validation of Qlib-native expressions.  Do not reuse the canonical
    # tokenizer here, as valid Qlib syntax includes forms such as ``$$field``.
    fields = list(dict.fromkeys(re.findall(r"\${1,2}[A-Za-z_][A-Za-z0-9_]*", expression)))
    deduped_operators = list(
        dict.fromkeys(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression))
    )
    root = ExecutionPlanNode(
        node_kind="qlib_expression",
        raw_expression=expression,
        source_start=0,
        source_end=len(expression),
        self_route="qlib",
        status="supported",
    )
    return ExecutionPlan(
        raw_expression=expression,
        root=root,
        status="supported",
        fields=fields,
        operators=deduped_operators,
        expression_language="qlib",
        normalized_expression=expression,
    )


def _build_translation_required_plan(expression: str, language: str) -> ExecutionPlan:
    root = ExecutionPlanNode(
        node_kind="source_expression",
        raw_expression=expression,
        source_start=0,
        source_end=len(expression),
        self_route="unsupported",
        status="unsupported",
        reason_code="source_language_requires_translation",
        reason_detail=(
            f"Expression language {language!r} requires a dedicated backend or translation "
            "before canonical execution planning."
        ),
        evaluation_status="blocked",
        evaluation_reason_code="source_language_requires_translation",
        evaluation_reason_detail=(
            f"Expression language {language!r} cannot be evaluated by the canonical evaluator."
        ),
    )
    return ExecutionPlan(
        raw_expression=expression,
        root=root,
        status="unsupported",
        fields=[],
        operators=[],
        expression_language=language,
        normalized_expression=expression,
        evaluation_status="blocked",
        evaluation_reason_code="source_language_requires_translation",
        evaluation_reason_detail=root.evaluation_reason_detail,
    )


def _build_parse_error_plan(
    raw_expression: str,
    normalized_expression: str,
    error: ValueError,
    *,
    profile_application: Any,
) -> ExecutionPlan:
    root = ExecutionPlanNode(
        node_kind="parse_error",
        raw_expression=normalized_expression,
        source_start=0,
        source_end=len(normalized_expression),
        self_route="unsupported",
        status="unsupported",
        reason_code="parse_error",
        reason_detail=str(error),
        evaluation_status="blocked",
        evaluation_reason_code="parse_error",
        evaluation_reason_detail=str(error),
    )
    return ExecutionPlan(
        raw_expression=raw_expression,
        root=root,
        status="unsupported",
        fields=[],
        operators=[],
        expression_language="canonical",
        normalized_expression=normalized_expression,
        source_profile=profile_application.source_profile,
        source_profile_version=profile_application.source_profile_version,
        source_profile_fingerprint=profile_application.source_profile_fingerprint,
        source_profile_mappings=profile_application.applied_mappings,
        evaluation_status="blocked",
        evaluation_reason_code="parse_error",
        evaluation_reason_detail=str(error),
    )


def _minimal_operator_probe_expression(
    name: str,
    argument_kinds: tuple[str, ...],
    *,
    min_window: int | None = None,
) -> str:
    """Build a valid smallest call for runtime capability probing."""
    arguments: list[str] = []
    for kind in argument_kinds:
        if kind == "condition":
            arguments.append("($close > $open)")
        elif kind == "quantile":
            arguments.append("0.5")
        elif kind == "decay":
            arguments.append("0.9")
        elif kind == "category_field":
            arguments.append("$industry")
        elif kind == "function_name":
            arguments.append('"SMA"')
        elif kind == "named_argument":
            raise ValueError("named_argument probes require a call-specific fixture")
        elif kind == "window":
            arguments.append(str(min_window if min_window is not None else 2))
        elif kind == "smoothing_numerator":
            arguments.append("1")
        elif kind == "sequence_length":
            arguments.append(str(min_window if min_window is not None else 2))
        elif kind in {"lag", "positive_integer", "number", "span"}:
            arguments.append("2")
        elif kind in {"series", "series_or_number"}:
            arguments.append("$close")
        else:
            raise ValueError(f"Unsupported operator probe argument kind: {kind!r}")
    return f"{name}({', '.join(arguments)})"


def runnable_operator_runtime_gaps(
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
) -> tuple[str, ...]:
    """Return unmaterialized runnable calls under observed-history routing."""
    run_spec = FactorRunSpec(
        provider_uri="/tmp/factor-kernel-contract-probe",
        market="csi300",
        start_time="2023-01-01",
        end_time="2023-01-10",
        history_policy="instrument_observation_continuity",
        history_start_time="2022-12-01",
    )
    gaps: list[str] = []
    for name, spec in registry.items():
        if not spec.is_runnable:
            continue
        try:
            expression = _minimal_operator_probe_expression(
                name,
                spec.argument_kinds,
                min_window=spec.min_window,
            )
        except ValueError as exc:
            raise RuntimeError(
                f"Cannot build a runtime capability probe for {name!r}: {exc}"
            ) from exc
        resolved = build_execution_plan(expression, registry=registry).resolve(run_spec)
        if resolved.runtime_status == "ready":
            continue
        if resolved.runtime_reason_code not in {
            "runtime_route_materializer_unavailable",
            "hybrid_materializer_unavailable",
        }:
            raise RuntimeError(
                "Runtime capability probe did not reach the materializer boundary: "
                f"operator={name!r}, expression={expression!r}, "
                f"status={resolved.runtime_status!r}, "
                f"reason={resolved.runtime_reason_code!r}."
            )
        gaps.append(name)
    return tuple(gaps)


_runtime_gaps = runnable_operator_runtime_gaps()
if _runtime_gaps:
    raise RuntimeError(
        "Runnable operator runtime/materializer contract mismatch: "
        f"blocked under instrument_observation_continuity: {list(_runtime_gaps)!r}."
    )


__all__ = [
    "ExecutionPlan",
    "ExecutionPlanNode",
    "build_execution_plan",
    "runnable_operator_runtime_gaps",
]
