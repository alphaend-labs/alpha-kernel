"""Translate Alpha-style factor expressions to Qlib-compatible expressions."""

from __future__ import annotations

import re

from ..specs import TranslatedExpression
from .execution_plan import build_execution_plan
from .operators import DEFAULT_OPERATOR_REGISTRY, OperatorRegistry, analyze_operator_usage
from .source_profiles import SourceProfileRef


def translate_expression(
    expression: str,
    *,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
    expression_language: str = "canonical",
    source_profile: SourceProfileRef | None = None,
) -> TranslatedExpression:
    """Translate one factor expression and attach static support analysis."""
    raw = str(expression).strip()
    execution_plan = build_execution_plan(
        raw,
        registry=registry,
        expression_language=expression_language,
        source_profile=source_profile,
    )
    normalized = str(execution_plan.normalized_expression or raw)
    analysis = analyze_operator_usage(
        normalized,
        registry=registry,
        expression_language=execution_plan.expression_language,
    )
    return TranslatedExpression(
        raw_expression=raw,
        qlib_expression=(
            translate_to_qlib_expression(
                normalized,
                registry=registry,
                expression_language=execution_plan.expression_language,
            )
            if execution_plan.status == "supported"
            else None
        ),
        analysis=analysis,
        execution_plan=execution_plan,
    )


def translate_to_qlib_expression(
    expression: str,
    *,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
    expression_language: str = "canonical",
    source_profile: SourceProfileRef | None = None,
) -> str:
    """Map supported Alpha-style operators and fields to Qlib-native syntax."""
    raw = str(expression).strip()
    execution_plan = build_execution_plan(
        raw,
        registry=registry,
        expression_language=expression_language,
        source_profile=source_profile,
    )
    if execution_plan.expression_language == "qlib":
        return raw
    expr = str(execution_plan.normalized_expression or raw)
    if not expr:
        raise ValueError("Empty factor expression.")

    if execution_plan.status != "supported":
        blocker = _first_non_supported_node(execution_plan.root)
        detail = blocker.reason_detail if blocker is not None else None
        message = (
            "Expression is not directly executable by the Qlib adapter: " + execution_plan.status
        )
        if detail:
            message += "; " + detail
        raise ValueError(message)

    analysis = analyze_operator_usage(
        expr,
        registry=registry,
        expression_language=execution_plan.expression_language,
    )
    if analysis.unknown_operators:
        raise ValueError("Unknown factor operator(s): " + ", ".join(analysis.unknown_operators))
    blocked = [
        name
        for name in analysis.operators
        if (spec := registry.get(name)) is not None and spec.backend in {"custom", "talib"}
    ]
    if blocked:
        raise ValueError("Operator(s) require a non-Qlib implementation: " + ", ".join(blocked))

    expr = _render_qlib_logical_syntax(execution_plan.root, expr)
    expr = _rewrite_unary_function_negation(expr)
    expr = re.sub(r"\$return\b", "($close / Ref($close, 1) - 1)", expr)
    expr = _convert_ts_pctchange_calls(expr)
    expr = _convert_log1p_calls(expr)
    expr = _convert_zscore_calls(expr, "TS_ZSCORE")
    expr = _convert_zscore_calls(expr, "ZSCORE", only_binary=True)
    expr = _convert_ts_median_calls(expr)
    expr = _convert_exp_calls(expr)
    expr = _convert_sqrt_calls(expr)

    for name, spec in registry.items():
        if spec.backend == "qlib" and spec.qlib_name:
            expr = re.sub(rf"\b{name}\s*\(", f"{spec.qlib_name}(", expr)

    expr = _convert_elementwise_extreme_calls(expr, name="MAX", elementwise_qlib_name="Greater")
    expr = _convert_elementwise_extreme_calls(expr, name="MIN", elementwise_qlib_name="Less")
    return expr


def _render_qlib_logical_syntax(node: object, expression: str) -> str:
    """Render canonical logical and unary arithmetic nodes for Qlib.

    Qlib can also consume parenthesized ``&`` / ``|`` expressions, but rendering
    function calls avoids Python bitwise precedence changing a condition such as
    ``a > b && c > d`` during Qlib's eval-based parse path.
    """
    from .execution_plan import ExecutionPlanNode

    if not isinstance(node, ExecutionPlanNode):
        raise TypeError("Expected an ExecutionPlanNode.")

    def render(current: ExecutionPlanNode) -> str:
        if current.node_kind == "logical" and current.operator in {"&&", "||"}:
            qlib_name = "And" if current.operator == "&&" else "Or"
            return f"{qlib_name}({render(current.children[0])}, {render(current.children[1])})"
        if current.node_kind == "unary" and current.operator == "!":
            return f"Not({render(current.children[0])})"
        if current.node_kind == "ternary":
            condition, true_value, false_value = current.children
            return f"If({render(condition)}, {render(true_value)}, {render(false_value)})"
        if current.node_kind == "unary" and current.operator == "-":
            # Unary negation is canonical compatibility syntax, not Qlib source
            # syntax.  Lower through Qlib's conventional binary subtraction.
            return f"(0 - ({render(current.children[0])}))"
        if current.node_kind == "unary" and current.operator == "+":
            return f"({render(current.children[0])})"

        chunks: list[str] = []
        cursor = current.source_start
        for child in current.children:
            chunks.append(expression[cursor : child.source_start])
            chunks.append(render(child))
            cursor = child.source_end
        chunks.append(expression[cursor : current.source_end])
        return "".join(chunks)

    return render(node)


def _convert_ts_pctchange_calls(expression: str) -> str:
    work = expression
    while True:
        match = _find_call(work, "TS_PCTCHANGE")
        if match is None:
            break
        start, end, args = match
        if len(args) != 2:
            raise ValueError(f"TS_PCTCHANGE() expects 2 arguments: {work[start:end]}")
        value, window = args
        replacement = f"(({value}) / Ref(({value}), {window}) - 1)"
        work = work[:start] + replacement + work[end:]
    return work


def _convert_log1p_calls(expression: str) -> str:
    """Lower the canonical log-one-plus variant to Qlib's unary ``Log``."""
    work = expression
    while True:
        match = _find_call(work, "LOG1P")
        if match is None:
            break
        start, end, args = match
        if len(args) != 1:
            raise ValueError(f"LOG1P() expects 1 argument: {work[start:end]}")
        work = work[:start] + f"Log(({args[0]}) + 1)" + work[end:]
    return work


def _convert_zscore_calls(
    expression: str,
    name: str,
    *,
    only_binary: bool = False,
) -> str:
    work = expression
    while True:
        match = _find_call(work, name)
        if match is None:
            break
        start, end, args = match
        if len(args) == 1 and only_binary:
            break
        if len(args) != 2:
            raise ValueError(f"{name}() expects 2 arguments: {work[start:end]}")
        value, window = args
        replacement = f"(({value}) - Mean(({value}), {window})) / Std(({value}), {window})"
        work = work[:start] + replacement + work[end:]
    return work


def _convert_ts_median_calls(expression: str) -> str:
    work = expression
    while True:
        match = _find_call(work, "TS_MEDIAN")
        if match is None:
            break
        start, end, args = match
        if len(args) != 2:
            raise ValueError(f"TS_MEDIAN() expects 2 arguments: {work[start:end]}")
        value, window = args
        replacement = f"Quantile({value}, {window}, 0.5)"
        work = work[:start] + replacement + work[end:]
    return work


def _convert_exp_calls(expression: str) -> str:
    work = expression
    while True:
        match = _find_call(work, "EXP")
        if match is None:
            break
        start, end, args = match
        if len(args) != 1:
            raise ValueError(f"EXP() expects 1 argument: {work[start:end]}")
        replacement = f"Power(2.718281828459045, ({args[0]}))"
        work = work[:start] + replacement + work[end:]
    return work


def _convert_sqrt_calls(expression: str) -> str:
    """Lower SQRT to Qlib's built-in binary Power operator.

    Qlib releases through v0.9.7 do not register a ``Sqrt`` expression
    operator, while ``Power`` is a stable built-in.  Keeping this as a rewrite
    avoids requiring a non-standard Qlib custom-op registration.
    """
    work = expression
    while True:
        match = _find_call(work, "SQRT")
        if match is None:
            break
        start, end, args = match
        if len(args) != 1:
            raise ValueError(f"SQRT() expects 1 argument: {work[start:end]}")
        work = work[:start] + f"Power(({args[0]}), 0.5)" + work[end:]
    return work


def _rewrite_unary_function_negation(expression: str) -> str:
    work = expression
    idx = 0
    while idx < len(work):
        if work[idx] != "-" or not _is_unary_minus(work, idx):
            idx += 1
            continue
        name_start = idx + 1
        while name_start < len(work) and work[name_start].isspace():
            name_start += 1
        name_match = re.match(r"[A-Z][A-Z0-9_]*\s*\(", work[name_start:])
        if name_match is None:
            idx += 1
            continue
        open_paren = name_start + name_match.group(0).rfind("(")
        close_paren = _find_matching_paren(work, open_paren)
        if close_paren is None:
            idx += 1
            continue
        atom = work[name_start : close_paren + 1]
        replacement = f"(-1 * {atom})"
        work = work[:idx] + replacement + work[close_paren + 1 :]
        idx += len(replacement)
    return work


def _is_unary_minus(expression: str, idx: int) -> bool:
    prev = idx - 1
    while prev >= 0 and expression[prev].isspace():
        prev -= 1
    if prev < 0:
        return True
    return expression[prev] in "(,+-*/?:"


def _convert_elementwise_extreme_calls(
    expression: str,
    *,
    name: str,
    elementwise_qlib_name: str,
) -> str:
    work = expression
    while True:
        match = _find_call(work, name)
        if match is None:
            break
        start, end, args = match
        if len(args) != 2:
            raise ValueError(f"Unsupported {name}() argument count: {work[start:end]}")
        left, right = args
        replacement = f"{elementwise_qlib_name}({left}, {right})"
        work = work[:start] + replacement + work[end:]
    return work


def _find_call(expression: str, name: str, start: int = 0) -> tuple[int, int, list[str]] | None:
    idx = expression.find(f"{name}(", start)
    if idx < 0:
        return None
    open_paren = idx + len(name)
    if open_paren >= len(expression) or expression[open_paren] != "(":
        return None
    close_paren = _find_matching_paren(expression, open_paren)
    if close_paren is None:
        return None
    inner = expression[open_paren + 1 : close_paren]
    return idx, close_paren + 1, _split_call_args(inner)


def _split_call_args(inner: str) -> list[str]:
    parts = _split_top_level(inner, {","})
    if not parts:
        return []
    args = [parts[0].strip()]
    idx = 1
    while idx < len(parts):
        token = parts[idx]
        if token != "," or idx + 1 >= len(parts):
            raise ValueError(f"Malformed call arguments: {inner!r}")
        args.append(parts[idx + 1].strip())
        idx += 2
    return args


def _find_matching_paren(expression: str, open_index: int) -> int | None:
    if expression[open_index] != "(":
        return None
    depth = 0
    for idx in range(open_index, len(expression)):
        char = expression[idx]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return idx
    return None


def _split_top_level(expression: str, delimiters: set[str]) -> list[str]:
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    idx = 0

    while idx < len(expression):
        char = expression[idx]
        if char == "(":
            depth += 1
            current.append(char)
            idx += 1
            continue
        if char == ")":
            depth -= 1
            current.append(char)
            idx += 1
            continue
        if depth == 0:
            matched: str | None = None
            for delim in sorted(delimiters, key=len, reverse=True):
                if not expression.startswith(delim, idx):
                    continue
                if delim in {"+", "-"} and _is_exponent_sign(expression, idx):
                    continue
                matched = delim
                break
            if matched is not None:
                parts.append("".join(current))
                parts.append(matched)
                current = []
                idx += len(matched)
                continue
        current.append(char)
        idx += 1

    parts.append("".join(current))
    return [part for part in parts if part != ""]


def _is_exponent_sign(expression: str, idx: int) -> bool:
    if idx <= 0 or idx + 1 >= len(expression):
        return False
    if expression[idx - 1] not in {"e", "E"}:
        return False
    return (
        bool(re.search(r"\d(?:\.\d*)?[eE]$", expression[:idx].strip()))
        and expression[idx + 1].isdigit()
    )


def _first_non_supported_node(node):
    if node.status == "unsupported":
        for child in node.children:
            found = _first_non_supported_node(child)
            if found is not None:
                return found
        return node
    if node.status == "hybrid":
        for child in node.children:
            found = _first_non_supported_node(child)
            if found is not None:
                return found
        return node
    return None


__all__ = ["translate_expression", "translate_to_qlib_expression"]
