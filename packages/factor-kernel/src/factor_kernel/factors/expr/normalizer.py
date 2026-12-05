"""Lossless-at-source normalization for canonical factor expressions.

The canonical DSL accepts a small set of legacy function spellings, while the
Qlib expression language uses arithmetic symbols.  Normalize aliases before
planning or translation, then structurally lower the policy-sensitive rewrite
subset after source-profile application so planning sees primitive dependencies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..specs import CanonicalRewriteTemplate
from .operators import DEFAULT_OPERATOR_REGISTRY, OperatorRegistry

_QLIB_CASE_SENSITIVE_ALIASES = {
    # Qlib's title-case spellings are semantically distinct from the canonical
    # all-caps operators below: Max/Min/Rank/Mad are rolling functions, while
    # MAX/MIN/RANK are elementwise/cross-sectional canonical operators.
    "Max": "TS_MAX",
    "Min": "TS_MIN",
    "Rank": "TS_RANK",
    "Mad": "TS_MAD",
}

_SOURCE_CALL_SYNTAX_EXPRESSIONS = {
    "ADD": "$0 + $1",
    "SUB": "$0 - $1",
    "SUBTRACT": "$0 - $1",
    "MUL": "$0 * $1",
    "MULTIPLY": "$0 * $1",
    "DIV": "$0 / $1",
    "DIVIDE": "$0 / $1",
    "GT": "$0 > $1",
    "LT": "$0 < $1",
    "GE": "$0 >= $1",
    "LE": "$0 <= $1",
    "EQ": "$0 == $1",
    "NE": "$0 != $1",
    "AND": "$0 and $1",
    "OR": "$0 or $1",
    "WHERE": "IF($0, $1, $2)",
}
_SOURCE_CALL_SYNTAX_LOWERINGS = {
    name: CanonicalRewriteTemplate.from_expression(expression)
    for name, expression in _SOURCE_CALL_SYNTAX_EXPRESSIONS.items()
}
SOURCE_CALL_SYNTAX_ALIASES = frozenset(_SOURCE_CALL_SYNTAX_LOWERINGS)


@dataclass(frozen=True)
class _SourceContextualCallLowering:
    """One source-only nested call shape lowered to a canonical primitive."""

    source_operator: str
    source_arity: int
    nested_argument_index: int
    nested_operator: str
    nested_arity: int
    target_operator: str
    target_arguments: tuple[tuple[str, int], ...]


_SOURCE_CONTEXTUAL_CALL_LOWERINGS = (
    _SourceContextualCallLowering(
        "TS_CORR",
        3,
        1,
        "SEQUENCE",
        1,
        "TS_CORR_SEQUENCE",
        (("outer", 0), ("nested", 0)),
    ),
    _SourceContextualCallLowering(
        "TS_COVARIANCE",
        3,
        1,
        "SEQUENCE",
        1,
        "TS_COVARIANCE_SEQUENCE",
        (("outer", 0), ("nested", 0)),
    ),
    _SourceContextualCallLowering(
        "REGBETA",
        3,
        1,
        "SEQUENCE",
        1,
        "REGRESSION_BETA_SEQUENCE",
        (("outer", 0), ("nested", 0), ("outer", 2)),
    ),
    _SourceContextualCallLowering(
        "REGRESSION_BETA",
        3,
        1,
        "SEQUENCE",
        1,
        "REGRESSION_BETA_SEQUENCE",
        (("outer", 0), ("nested", 0), ("outer", 2)),
    ),
    _SourceContextualCallLowering(
        "REGRESI",
        3,
        1,
        "SEQUENCE",
        1,
        "REGRESSION_RESIDUAL_SEQUENCE",
        (("outer", 0), ("nested", 0), ("outer", 2)),
    ),
)
SOURCE_CONTEXTUAL_CALL_OPERATORS = frozenset(
    lowering.nested_operator for lowering in _SOURCE_CONTEXTUAL_CALL_LOWERINGS
)


def _source_call_syntax_arity(name: str) -> int | None:
    lowering = _SOURCE_CALL_SYNTAX_LOWERINGS.get(str(name).upper())
    return None if lowering is None else lowering.arity


def normalize_canonical_expression(
    expression: str,
    *,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
) -> str:
    """Normalize legacy canonical spellings before planning and translation."""
    normalized = _normalize_segment(str(expression).strip(), registry=registry)
    return _normalize_logical_aliases(normalized)


def rewrite_canonical_expression(
    expression: str,
    *,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
) -> str:
    """Lower rewrite calls that need primitive local-materializer routing.

    The returned expression is still canonical DSL: it uses only registered
    primitives and ternary syntax, rather than Qlib spellings.  This keeps
    history-policy routing, local materialization, and future DAG analysis
    aligned with the expression that will actually execute.  Lowering is one
    pass: a template must not emit another operator that lowers before planning.
    """
    return _rewrite_segment(str(expression).strip(), registry=registry)


def _validate_canonical_rewrite_lowerings(
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
) -> None:
    invalid_route = [
        name
        for name, spec in registry.items()
        if spec.lower_before_planning and spec.execution != "rewrite"
    ]
    if invalid_route:
        raise RuntimeError(
            f"Only rewrite operators may lower before planning: {sorted(invalid_route)!r}."
        )
    invalid_signature = [
        name
        for name, spec in registry.items()
        if spec.canonical_lowering is not None
        and (
            spec.min_args != spec.canonical_lowering.arity
            or spec.max_args != spec.canonical_lowering.arity
            or spec.canonical_lowering.argument_indexes
            != frozenset(range(spec.canonical_lowering.arity))
        )
    ]
    if invalid_signature:
        raise RuntimeError(
            "Pre-planning rewrite template differs from the operator signature: "
            f"{sorted(invalid_signature)!r}."
        )


def _normalize_logical_aliases(expression: str) -> str:
    """Canonicalize both historical logical spellings to ``&&`` / ``||``."""
    sentinel_and = "\u0000AND\u0000"
    sentinel_or = "\u0000OR\u0000"
    return (
        expression.replace("&&", sentinel_and)
        .replace("||", sentinel_or)
        .replace("&", "&&")
        .replace("|", "||")
        .replace(sentinel_and, "&&")
        .replace(sentinel_or, "||")
    )


def _normalize_segment(expression: str, *, registry: OperatorRegistry) -> str:
    output: list[str] = []
    index = 0
    while index < len(expression):
        char = expression[index]
        if not (char.isalpha() or char == "_"):
            output.append(char)
            index += 1
            continue

        name_end = index + 1
        while name_end < len(expression) and (
            expression[name_end].isalnum() or expression[name_end] == "_"
        ):
            name_end += 1
        name = expression[index:name_end]
        open_index = name_end
        while open_index < len(expression) and expression[open_index].isspace():
            open_index += 1
        if open_index >= len(expression) or expression[open_index] != "(":
            output.append(name)
            index = name_end
            continue

        close_index = _matching_close(expression, open_index)
        if close_index is None:
            output.append(name)
            index = name_end
            continue
        arguments = [
            _normalize_segment(argument, registry=registry)
            for argument in _split_top_level_arguments(expression[open_index + 1 : close_index])
        ]
        normalized_call = _normalize_call(name, arguments, registry=registry)
        # A lowered call embedded in infix syntax must remain one operand.
        if _source_call_syntax_arity(name) == len(arguments) and (
            index != 0 or close_index != len(expression) - 1
        ):
            normalized_call = f"({normalized_call})"
        output.append(normalized_call)
        index = close_index + 1
    return "".join(output)


def _normalize_call(name: str, arguments: list[str], *, registry: OperatorRegistry) -> str:
    upper = name.upper()
    lowering = _SOURCE_CALL_SYNTAX_LOWERINGS.get(upper)
    if lowering is not None:
        lowered = lowering.apply(arguments)
        if lowered is not None:
            if not (lowered.startswith("(") and lowered.endswith(")")):
                raise RuntimeError(f"Source-call lowering must have a grouped root: {upper!r}.")
            # The caller adds grouping when this result becomes another operand.
            return lowered[1:-1]
    canonical_name = _QLIB_CASE_SENSITIVE_ALIASES.get(name)
    if canonical_name is None:
        spec = registry.get(name)
        canonical_name = spec.name if spec is not None else name
    contextual = _apply_source_contextual_call_lowering(canonical_name, arguments)
    if contextual is not None:
        return contextual
    if canonical_name == "DELAY" and len(arguments) == 2 and _is_zero_numeric_literal(arguments[1]):
        # Qlib's Ref(x, 0) broadcasts the first row, which is neither a lag
        # identity nor stable across an execution boundary.  Canonical DSL
        # defines zero lag as the identity before routing to any backend.
        return f"({arguments[0]})"
    if canonical_name == "DELTA" and len(arguments) == 2 and _is_zero_numeric_literal(arguments[1]):
        # Retain the input panel's domain and its propagate-missing behavior;
        # this is the executable representation of the canonical zero result.
        return f"(({arguments[0]}) - ({arguments[0]}))"
    return f"{canonical_name}({', '.join(arguments)})"


def _rewrite_segment(expression: str, *, registry: OperatorRegistry) -> str:
    output: list[str] = []
    index = 0
    while index < len(expression):
        char = expression[index]
        if not (char.isalpha() or char == "_"):
            output.append(char)
            index += 1
            continue

        name_end = index + 1
        while name_end < len(expression) and (
            expression[name_end].isalnum() or expression[name_end] == "_"
        ):
            name_end += 1
        name = expression[index:name_end]
        open_index = name_end
        while open_index < len(expression) and expression[open_index].isspace():
            open_index += 1
        if open_index >= len(expression) or expression[open_index] != "(":
            output.append(name)
            index = name_end
            continue

        close_index = _matching_close(expression, open_index)
        if close_index is None:
            output.append(name)
            index = name_end
            continue
        arguments = [
            _rewrite_segment(argument, registry=registry)
            for argument in _split_top_level_arguments(expression[open_index + 1 : close_index])
        ]
        output.append(_rewrite_call(name, arguments, registry=registry))
        index = close_index + 1
    return "".join(output)


def _rewrite_call(name: str, arguments: list[str], *, registry: OperatorRegistry) -> str:
    spec = registry.get(name)
    canonical_name = spec.name if spec is not None else name
    if spec is not None and spec.canonical_lowering is not None:
        lowered = spec.canonical_lowering.apply(arguments)
        if lowered is not None:
            return lowered
    return f"{canonical_name}({', '.join(arguments)})"


def _apply_source_contextual_call_lowering(
    operator: str,
    arguments: list[str],
) -> str | None:
    for lowering in _SOURCE_CONTEXTUAL_CALL_LOWERINGS:
        if lowering.source_operator != operator or lowering.source_arity != len(arguments):
            continue
        nested_arguments = _exact_call_arguments(
            arguments[lowering.nested_argument_index],
            operator=lowering.nested_operator,
        )
        if nested_arguments is None or len(nested_arguments) != lowering.nested_arity:
            continue
        rendered: list[str] = []
        for source, index in lowering.target_arguments:
            values = arguments if source == "outer" else nested_arguments
            rendered.append(values[index])
        return f"{lowering.target_operator}({', '.join(rendered)})"
    return None


def _exact_call_arguments(expression: str, *, operator: str) -> list[str] | None:
    value = expression.strip()
    match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", value)
    if match is None or match.group(1).upper() != operator:
        return None
    open_index = value.find("(", match.start())
    close_index = _matching_close(value, open_index)
    if close_index != len(value) - 1:
        return None
    return _split_top_level_arguments(value[open_index + 1 : close_index])


def _is_zero_numeric_literal(value: str) -> bool:
    """Return whether a normalized call argument is a syntactic numeric zero."""
    return bool(re.fullmatch(r"[+-]?(?:0+(?:\.0*)?|\.0+)", value.strip()))


def _matching_close(expression: str, open_index: int) -> int | None:
    depth = 0
    for index in range(open_index, len(expression)):
        char = expression[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _split_top_level_arguments(arguments: str) -> list[str]:
    if not arguments.strip():
        return []
    parts: list[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(arguments):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(arguments[start:index].strip())
            start = index + 1
    parts.append(arguments[start:].strip())
    return parts


_validate_canonical_rewrite_lowerings()


__all__ = [
    "SOURCE_CALL_SYNTAX_ALIASES",
    "SOURCE_CONTEXTUAL_CALL_OPERATORS",
    "normalize_canonical_expression",
    "rewrite_canonical_expression",
]
