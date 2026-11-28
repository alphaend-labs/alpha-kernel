"""Static executability checks for canonical public-factor formulas.

The checker is deliberately conservative: it validates syntax and metadata without
executing provider data, Qlib, DolphinDB, or TA-Lib.  A successful result therefore
means that the expression has a known execution route, not that its numerical values
have already been reconciled across backends.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

from ..factors.expr.operators import DEFAULT_OPERATOR_REGISTRY
from ..factors.specs import OperatorSpec
from ..formula_language import CANONICAL_FORMULA_LANGUAGE

Classification = Literal[
    "direct_executable",
    "syntax_rewrite_required",
    "custom_implementation_required",
    "unparseable",
]

CLASSIFICATION_LABELS: dict[Classification, str] = {
    "direct_executable": "直接可执行",
    "syntax_rewrite_required": "需要语法改写",
    "custom_implementation_required": "需要自定义实现",
    "unparseable": "无法明确解析",
}

# ``availability`` describes the current qlib_daily_v1 input surface.  Known fields
# outside that surface are not reported as nonexistent; they are reported as known
# external dependencies which need a loader or a derivation step.
FIELD_CAPABILITIES: dict[str, dict[str, str]] = {
    "open": {"dtype": "series_float", "availability": "qlib_daily_v1"},
    "high": {"dtype": "series_float", "availability": "qlib_daily_v1"},
    "low": {"dtype": "series_float", "availability": "qlib_daily_v1"},
    "close": {"dtype": "series_float", "availability": "qlib_daily_v1"},
    "volume": {"dtype": "series_float", "availability": "qlib_daily_v1"},
    "amount": {"dtype": "series_float", "availability": "qlib_daily_v1"},
    "vwap": {"dtype": "series_float", "availability": "qlib_daily_v1"},
    "benchmark_open": {"dtype": "series_float", "availability": "external_loader"},
    "benchmark_close": {"dtype": "series_float", "availability": "external_loader"},
    "industry": {"dtype": "series_category", "availability": "external_loader"},
    "industry_sector": {"dtype": "series_category", "availability": "external_loader"},
    "industry_subindustry": {
        "dtype": "series_category",
        "availability": "external_loader",
    },
    "market_cap": {"dtype": "series_float", "availability": "external_loader"},
    "market_return": {"dtype": "series_float", "availability": "external_loader"},
    "smb": {"dtype": "series_float", "availability": "external_loader"},
    "hml": {"dtype": "series_float", "availability": "external_loader"},
    # MAVP consumes a per-row period series rather than an ordinary OHLCV field.
    "periods": {"dtype": "series_float", "availability": "talib_auxiliary_input"},
}


OperatorSignature = OperatorSpec
OPERATOR_SIGNATURES: dict[str, OperatorSpec] = dict(DEFAULT_OPERATOR_REGISTRY.items())

_TYPO_REWRITES = {"DELAT": "DELTA"}
_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_INTEGER = re.compile(r"^[+]?\d+(?:\.0+)?$")
_FIELD = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)\b")
_IDENTIFIER = re.compile(r"(?<![$A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_])")


@dataclass(frozen=True)
class ParsedCall:
    name: str
    args: tuple[str, ...]
    text: str


def check_factor_executability(factor: dict[str, Any]) -> dict[str, Any]:
    """Run static syntax, dependency, signature, and output checks for one factor."""
    expression = str(factor.get("canonical_formula") or "").strip()
    issues: list[dict[str, Any]] = []

    structure_issues = _validate_structure(expression)
    issues.extend(structure_issues)
    calls = _iter_calls(expression) if not _has_fatal_structure(structure_issues) else []

    fields = sorted(set(_FIELD.findall(expression)))
    unknown_fields = sorted(field for field in fields if field not in FIELD_CAPABILITIES)
    external_fields = sorted(
        field
        for field in fields
        if FIELD_CAPABILITIES.get(field, {}).get("availability") != "qlib_daily_v1"
    )
    declared_fields = {str(field) for field in factor.get("input_fields") or []}
    undeclared_fields = sorted(set(fields) - declared_fields)
    for field in unknown_fields:
        issues.append(_issue("unknown_field", "error", field=field))
    for field in undeclared_fields:
        issues.append(_issue("formula_field_not_declared", "rewrite", field=field))

    operators = sorted({call.name for call in calls})
    unknown_operators: list[str] = []
    custom_operators: list[str] = []
    rewrite_operators: list[str] = []
    for call in calls:
        if call.name in _TYPO_REWRITES:
            rewrite_operators.append(call.name)
            issues.append(
                _issue(
                    "operator_typo",
                    "rewrite",
                    operator=call.name,
                    replacement=_TYPO_REWRITES[call.name],
                )
            )
            continue
        signature = OPERATOR_SIGNATURES.get(call.name)
        if signature is None:
            unknown_operators.append(call.name)
            issues.append(_issue("unsupported_operator", "custom", operator=call.name))
            continue
        if signature.execution in {"custom", "talib"}:
            custom_operators.append(call.name)
        elif signature.execution == "rewrite":
            rewrite_operators.append(call.name)
        issues.extend(_validate_call(call, signature, factor=factor))

    bare_variables = (
        [] if _has_fatal_structure(structure_issues) else _find_bare_variables(expression, calls)
    )
    for variable in bare_variables:
        issues.append(_issue("unknown_variable", "error", variable=variable))

    issues.extend(_validate_output_contract(factor, calls))
    for item in factor.get("canonicalization_issues") or []:
        issues.append(_issue("canonicalization_issue", "error", detail=str(item)))

    issues = _deduplicate_issues(issues)
    classification = _classify(
        factor=factor,
        issues=issues,
        custom_operators=custom_operators,
        unknown_operators=unknown_operators,
        external_fields=external_fields,
        rewrite_operators=rewrite_operators,
    )
    return {
        "classification": classification,
        "classification_label": CLASSIFICATION_LABELS[classification],
        "expression_language": CANONICAL_FORMULA_LANGUAGE,
        "checks": {
            "structure_valid": not any(i["severity"] == "error" for i in structure_issues),
            "fields_valid": not unknown_fields,
            "operators_supported": not unknown_operators,
            "parameters_valid": not any(
                i["severity"] == "error" and i["code"].startswith("argument_") for i in issues
            ),
            "variables_valid": not bare_variables,
            "output_valid": not any(
                i["severity"] == "error" and i["code"].startswith("output_") for i in issues
            ),
        },
        "fields": {
            "referenced": fields,
            "unknown": unknown_fields,
            "external": external_fields,
            "not_declared_in_metadata": undeclared_fields,
        },
        "operators": {
            "referenced": operators,
            "unknown": sorted(set(unknown_operators)),
            "rewrite": sorted(set(rewrite_operators)),
            "custom": sorted(set(custom_operators)),
        },
        "issues": issues,
    }


def summarize_executability(factors: list[dict[str, Any]]) -> dict[str, Any]:
    """Attach stable aggregate counts for a checked catalog."""
    counts = Counter(factor["static_executability"]["classification"] for factor in factors)
    by_source: dict[str, dict[str, int]] = {}
    for factor in factors:
        source = str(factor["source_key"])
        bucket = by_source.setdefault(source, {key: 0 for key in CLASSIFICATION_LABELS})
        bucket[factor["static_executability"]["classification"]] += 1
    return {
        "checker_version": "1.0.0",
        "classification_labels": CLASSIFICATION_LABELS,
        "counts": {key: counts.get(key, 0) for key in CLASSIFICATION_LABELS},
        "by_source": by_source,
        "field_capabilities": FIELD_CAPABILITIES,
        "operator_signatures": {
            name: {
                "min_args": spec.min_args,
                "max_args": spec.max_args,
                "argument_kinds": list(spec.argument_kinds),
                "execution": spec.execution,
            }
            for name, spec in sorted(OPERATOR_SIGNATURES.items())
        },
    }


def _classify(
    *,
    factor: dict[str, Any],
    issues: list[dict[str, Any]],
    custom_operators: list[str],
    unknown_operators: list[str],
    external_fields: list[str],
    rewrite_operators: list[str],
) -> Classification:
    if any(issue["severity"] == "error" for issue in issues):
        return "unparseable"
    if custom_operators or unknown_operators or external_fields:
        return "custom_implementation_required"
    if factor.get("source_key") not in {"alpha158", "alpha360"} or any(
        issue["severity"] == "rewrite" for issue in issues
    ):
        return "syntax_rewrite_required"
    return "direct_executable"


def _validate_structure(expression: str) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    stack: list[tuple[str, int]] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    quote: str | None = None
    escaped = False
    for index, char in enumerate(expression):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
        elif char in "([{":
            stack.append((char, index))
        elif char in ")]}":
            if not stack or stack[-1][0] != pairs[char]:
                issues.append(_issue("unbalanced_delimiter", "error", position=index))
                break
            stack.pop()
    if quote:
        issues.append(_issue("unterminated_string", "error"))
    if stack:
        issues.append(_issue("unbalanced_delimiter", "error", position=stack[-1][1]))
    if ";" in expression:
        issues.append(_issue("statement_separator", "rewrite"))
    if not expression.startswith("TALIB(") and re.search(r"(?<![<>=!])=(?!=)", expression):
        issues.append(_issue("intermediate_assignment", "error"))
    if _contains_tuple(expression):
        issues.append(_issue("tuple_expression", "error"))
    return issues


def _has_fatal_structure(issues: list[dict[str, Any]]) -> bool:
    return any(issue["severity"] == "error" for issue in issues)


def _contains_tuple(expression: str) -> bool:
    for index, char in enumerate(expression):
        if char != "(":
            continue
        prefix = expression[:index].rstrip()
        if prefix and (prefix[-1].isalnum() or prefix[-1] == "_"):
            continue
        close = _matching_delimiter(expression, index)
        if close is not None and len(_split_top_level(expression[index + 1 : close])) > 1:
            return True
    return False


def _iter_calls(expression: str) -> list[ParsedCall]:
    calls: list[ParsedCall] = []
    cursor = 0
    pattern = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    while cursor < len(expression):
        match = pattern.search(expression, cursor)
        if match is None:
            break
        open_index = match.end() - 1
        close_index = _matching_delimiter(expression, open_index)
        if close_index is None:
            break
        inner = expression[open_index + 1 : close_index]
        name = match.group(1).upper()
        calls.append(
            ParsedCall(
                name, tuple(_split_top_level(inner)), expression[match.start() : close_index + 1]
            )
        )
        calls.extend(_iter_calls(inner))
        cursor = close_index + 1
    return calls


def _matching_delimiter(expression: str, open_index: int) -> int | None:
    opener = expression[open_index]
    closer = {"(": ")", "[": "]", "{": "}"}.get(opener)
    if closer is None:
        return None
    depth = 0
    quote: str | None = None
    escaped = False
    for index in range(open_index, len(expression)):
        char = expression[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return index
    return None


def _split_top_level(value: str) -> list[str]:
    if not value.strip():
        return []
    parts: list[str] = []
    stack: list[str] = []
    start = 0
    quote: str | None = None
    escaped = False
    pairs = {")": "(", "]": "[", "}": "{"}
    for index, char in enumerate(value):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
        elif char in "([{":
            stack.append(char)
        elif char in ")]}":
            if stack and stack[-1] == pairs[char]:
                stack.pop()
        elif char == "," and not stack:
            parts.append(value[start:index].strip())
            start = index + 1
    parts.append(value[start:].strip())
    return parts


def _validate_call(
    call: ParsedCall, signature: OperatorSignature, *, factor: dict[str, Any]
) -> list[dict[str, Any]]:
    if call.name == "TALIB":
        return _validate_talib_call(call, factor=factor)
    issues: list[dict[str, Any]] = []
    if not signature.min_args <= len(call.args) <= signature.max_args:
        return [
            _issue(
                "argument_count",
                "error",
                operator=call.name,
                expected=f"{signature.min_args}..{signature.max_args}",
                actual=len(call.args),
            )
        ]
    for index, kind in enumerate(signature.argument_kinds):
        if index >= len(call.args):
            break
        argument = call.args[index]
        if kind == "window":
            if not _is_positive_number(argument):
                issues.append(
                    _issue(
                        "argument_type",
                        "error",
                        operator=call.name,
                        position=index + 1,
                        expected="positive_number_window",
                        actual=argument,
                    )
                )
            elif not _INTEGER.fullmatch(argument.strip()):
                issues.append(
                    _issue(
                        "argument_fractional_window",
                        "rewrite",
                        operator=call.name,
                        position=index + 1,
                        actual=argument,
                    )
                )
        elif kind == "positive_integer" and not (
            _INTEGER.fullmatch(argument.strip()) and float(argument) > 0
        ):
            issues.append(
                _issue(
                    "argument_type",
                    "error",
                    operator=call.name,
                    position=index + 1,
                    expected="positive_integer",
                    actual=argument,
                )
            )
        elif kind == "smoothing_numerator":
            declared_window = _declared_window_argument(signature, call.args)
            valid = _INTEGER.fullmatch(argument.strip()) is not None and float(argument) > 0
            if valid and declared_window is not None:
                # alpha = numerator / window must stay in (0, 1]; a larger
                # numerator turns the recursion into a meaningless oscillation.
                valid = float(argument) <= declared_window
            if not valid:
                issues.append(
                    _issue(
                        "argument_type",
                        "error",
                        operator=call.name,
                        position=index + 1,
                        expected="positive_integer_not_greater_than_window",
                        actual=argument,
                    )
                )
        elif kind == "number" and not _NUMBER.fullmatch(argument.strip()):
            issues.append(
                _issue(
                    "argument_type",
                    "error",
                    operator=call.name,
                    position=index + 1,
                    expected="number",
                    actual=argument,
                )
            )
        elif kind == "quantile" and not (
            _NUMBER.fullmatch(argument.strip()) and 0 <= float(argument) <= 1
        ):
            issues.append(
                _issue(
                    "argument_type",
                    "error",
                    operator=call.name,
                    position=index + 1,
                    expected="number_in_0_1",
                    actual=argument,
                )
            )
        elif kind == "category_field":
            field_match = _FIELD.fullmatch(argument.strip())
            if (
                not field_match
                or FIELD_CAPABILITIES.get(field_match.group(1), {}).get("dtype")
                != "series_category"
            ):
                issues.append(
                    _issue(
                        "argument_type",
                        "error",
                        operator=call.name,
                        position=index + 1,
                        expected="category_field",
                        actual=argument,
                    )
                )
    return issues


def _validate_talib_call(call: ParsedCall, *, factor: dict[str, Any]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if not call.args or not _is_string(call.args[0]):
        issues.append(
            _issue(
                "argument_type",
                "error",
                operator="TALIB",
                position=1,
                expected="function_name_string",
            )
        )
        return issues
    named: dict[str, str] = {}
    for argument in call.args[1:]:
        key_value = _split_named_argument(argument)
        if key_value is None:
            issues.append(
                _issue(
                    "argument_type",
                    "error",
                    operator="TALIB",
                    actual=argument,
                    expected="named_argument",
                )
            )
            continue
        key, value = key_value
        if key in named:
            issues.append(_issue("argument_duplicate_name", "error", operator="TALIB", name=key))
        named[key] = value
    inputs = named.get("inputs")
    if inputs is None or not inputs.startswith("[") or not inputs.endswith("]"):
        issues.append(
            _issue(
                "argument_type",
                "error",
                operator="TALIB",
                name="inputs",
                expected="field_list",
            )
        )
    else:
        for value in _split_top_level(inputs[1:-1]):
            if not _FIELD.fullmatch(value.strip()):
                issues.append(
                    _issue(
                        "argument_type",
                        "error",
                        operator="TALIB",
                        name="inputs",
                        actual=value,
                        expected="field",
                    )
                )
    output = named.get("output")
    if output is None or not _is_string(output):
        issues.append(_issue("output_selector_missing", "error", operator="TALIB"))
    elif _unquote(output) != str(factor.get("output", {}).get("source_column") or ""):
        issues.append(
            _issue(
                "output_selector_mismatch",
                "error",
                operator="TALIB",
                actual=_unquote(output),
            )
        )
    expected_parameters = factor.get("source_metadata", {}).get("parameters") or {}
    if isinstance(expected_parameters, dict):
        actual_parameter_names = set(named) - {"inputs", "output"}
        expected_parameter_names = {str(name) for name in expected_parameters}
        if actual_parameter_names != expected_parameter_names:
            issues.append(
                _issue(
                    "argument_parameter_names",
                    "error",
                    operator="TALIB",
                    expected=sorted(expected_parameter_names),
                    actual=sorted(actual_parameter_names),
                )
            )
        for name, expected in expected_parameters.items():
            actual = named.get(str(name))
            if actual is not None and not _matches_literal_type(actual, expected):
                issues.append(
                    _issue(
                        "argument_type",
                        "error",
                        operator="TALIB",
                        name=str(name),
                        expected=type(expected).__name__,
                        actual=actual,
                    )
                )
    return issues


def _split_named_argument(argument: str) -> tuple[str, str] | None:
    match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", argument, flags=re.DOTALL)
    return (match.group(1), match.group(2).strip()) if match else None


def _find_bare_variables(expression: str, calls: list[ParsedCall]) -> list[str]:
    scrubbed = _scrub_strings(expression)
    call_names = {call.name.lower() for call in calls}
    allowed = {"true", "false", "nan", "inf", "inputs", "output"}
    variables: set[str] = set()
    for match in _IDENTIFIER.finditer(scrubbed):
        token = match.group(1)
        if token.lower() in call_names or token.lower() in allowed:
            continue
        if scrubbed[match.start() - 1 : match.start()] == "$":
            continue
        tail = scrubbed[match.end() :]
        if re.match(r"\s*=", tail):
            continue
        # Scientific notation leaves the exponent marker adjacent to a digit and
        # therefore does not match _IDENTIFIER's boundaries.
        variables.add(token)
    return sorted(variables)


def _validate_output_contract(
    factor: dict[str, Any], calls: list[ParsedCall]
) -> list[dict[str, Any]]:
    output = factor.get("output")
    if not isinstance(output, dict):
        return [_issue("output_contract_missing", "error")]
    source_column = str(output.get("source_column") or "")
    siblings = output.get("sibling_outputs") or []
    issues: list[dict[str, Any]] = []
    if not source_column or source_column not in siblings:
        issues.append(_issue("output_source_not_in_siblings", "error"))
    if bool(output.get("is_multi_output")) != (len(siblings) > 1):
        issues.append(_issue("output_multi_flag_mismatch", "error"))
    if len(siblings) > 1 and not any(call.name == "TALIB" for call in calls):
        issues.append(_issue("output_multi_without_selector_operator", "error"))
    return issues


def _declared_window_argument(signature: Any, args: list[str]) -> float | None:
    """Return the positive integer window argument of this call, if it has one."""
    for position, kind in enumerate(signature.argument_kinds):
        if kind != "window" or position >= len(args):
            continue
        argument = args[position].strip()
        if _INTEGER.fullmatch(argument) is None or float(argument) <= 0:
            return None
        return float(argument)
    return None


def _is_positive_number(value: str) -> bool:
    return bool(_NUMBER.fullmatch(value.strip()) and float(value) > 0)


def _is_string(value: str) -> bool:
    stripped = value.strip()
    return len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in "\"'"


def _matches_literal_type(value: str, expected: Any) -> bool:
    stripped = value.strip()
    if isinstance(expected, bool):
        return stripped.lower() in {"true", "false"}
    if isinstance(expected, (int, float)):
        return bool(_NUMBER.fullmatch(stripped))
    if isinstance(expected, str):
        return _is_string(stripped)
    if isinstance(expected, list):
        return stripped.startswith("[") and stripped.endswith("]")
    if expected is None:
        return stripped.lower() in {"null", "none"}
    return False


def _unquote(value: str) -> str:
    return value.strip()[1:-1]


def _scrub_strings(expression: str) -> str:
    return re.sub(r"(['\"])(?:\\.|(?!\1).)*\1", "", expression)


def _issue(code: str, severity: str, **details: Any) -> dict[str, Any]:
    return {"code": code, "severity": severity, **details}


def _deduplicate_issues(issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for issue in issues:
        key = repr(sorted(issue.items()))
        unique[key] = issue
    order = {"error": 0, "custom": 1, "rewrite": 2, "info": 3}
    return sorted(
        unique.values(),
        key=lambda item: (
            order.get(str(item["severity"]), 9),
            item["code"],
            repr(item),
        ),
    )


__all__ = [
    "CLASSIFICATION_LABELS",
    "FIELD_CAPABILITIES",
    "OPERATOR_SIGNATURES",
    "OperatorSignature",
    "check_factor_executability",
    "summarize_executability",
]
