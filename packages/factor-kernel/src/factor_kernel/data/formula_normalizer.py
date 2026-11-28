"""Normalize public-factor formulas into the canonical formula language (``alphaend_formula/v1``)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from factor_kernel.factors.expr.operators import DEFAULT_OPERATOR_REGISTRY
from factor_kernel.formula_language import CANONICAL_FORMULA_LANGUAGE
from factor_kernel.semantics import CANONICAL_DAILY_V1

CANONICAL_PARAMETER_ORDER = {
    "unary": ["series"],
    "time_series": ["series", "window"],
    "pair_time_series": ["left_series", "right_series", "window"],
    "conditional": ["condition", "true_value", "false_value"],
    "talib": ["function", "inputs", "parameters_sorted_by_name", "output"],
}
MISSING_VALUE_POLICY_ID = CANONICAL_DAILY_V1.policy_id
MISSING_VALUE_POLICY = CANONICAL_DAILY_V1.to_formula_policy_dict()

_FIELD_ALIASES = {
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
    "vol": "volume",
    "vwap": "vwap",
    "amount": "amount",
    "money": "amount",
    "cap": "market_cap",
    "market_cap": "market_cap",
    "indclass": "industry",
    "industry": "industry",
    "industry_sector": "industry_sector",
    "industry_subindustry": "industry_subindustry",
    "index_open": "benchmark_open",
    "benchmarkindexopen": "benchmark_open",
    "banchmarkindexopen": "benchmark_open",
    "index_close": "benchmark_close",
    "benchmarkindexclose": "benchmark_close",
    "banchmarkindexclose": "benchmark_close",
    "mkt": "market_return",
    "smb": "smb",
    "hml": "hml",
}
_RETURN_FIELDS = {"ret", "return", "returns"}
_QLIB_OPERATORS = {
    "ref": "DELAY",
    "sum": "TS_SUM",
    "greater": "MAX",
    "less": "MIN",
    "abs": "ABS",
    "mean": "TS_MEAN",
    "std": "TS_STD",
    "min": "TS_MIN",
    "max": "TS_MAX",
    "quantile": "TS_QUANTILE",
    "idxmax": "TS_ARGMAX",
    "idxmin": "TS_ARGMIN",
    "corr": "TS_CORR",
    "log": "LOG",
    "slope": "TS_SLOPE",
    "rsquare": "TS_RSQUARE",
    "resi": "TS_RESI",
    "rank": "TS_RANK",
}
_ALPHA_OPERATORS = {
    "delay": "DELAY",
    "delta": "DELTA",
    "delat": "DELTA",
    "sum": "TS_SUM",
    "mean": "TS_MEAN",
    "std": "TS_STD",
    "stddev": "TS_STD",
    "tsrank": "TS_RANK",
    "ts_rank": "TS_RANK",
    "tsmax": "TS_MAX",
    "ts_max": "TS_MAX",
    "tsmin": "TS_MIN",
    "ts_min": "TS_MIN",
    "ts_argmax": "TS_ARGMAX",
    "ts_argmin": "TS_ARGMIN",
    "correlation": "TS_CORR",
    "corr": "TS_CORR",
    "covariance": "TS_COVARIANCE",
    "coviance": "TS_COVARIANCE",
    "decaylinear": "DECAY_LINEAR",
    "decay_linear": "DECAY_LINEAR",
    "product": "TS_PRODUCT",
    "prod": "TS_PRODUCT",
    "rank": "RANK",
    "scale": "CS_SCALE",
    "indneutralize": "INDUSTRY_NEUTRALIZE",
    "signedpower": "SIGNED_POWER",
    "abs": "ABS",
    "sign": "SIGN",
    "log": "LOG",
    "count": "COUNT",
    "sumif": "SUMIF",
    "sma": "SMA",
    "smean": "SMA",
    "ma": "TS_MEAN",
    "wma": "WMA",
    "sequence": "SEQUENCE",
    "regbeta": "REGRESSION_BETA",
    "regresi": "REGRESI",
    "sumac": "TS_SUM",
    "filter": "FILTER",
    "highday": "HIGH_DAY",
    "lowday": "LOW_DAY",
    "iif": "IF",
    "pow": "POW",
    "mimax": "TS_ARGMAX",
    "mimin": "TS_ARGMIN",
    "mrank": "TS_RANK",
    "mcorr": "TS_CORR",
    "mstd": "TS_STD",
    "msum": "TS_SUM",
    "mavg": "TS_MEAN",
    "mfirst": "DELAY",
    "rowrank": "RANK",
}
_KNOWN_BARE_IDENTIFIERS = {"true", "false", "nan"}
_NUMBER_PATTERN = re.compile(r"^[+]?(?:\d+(?:\.\d*)?|\.\d+)$")

# These aliases are intentionally allowed to target planned operators because
# they are contextual contracts rather than ordinary runnable calls.
_PLANNED_OPERATOR_ALIAS_EXEMPTIONS = frozenset({"SEQUENCE"})


def validate_operator_alias_targets() -> None:
    """Ensure every formula-dialect alias targets a known runnable operator."""
    errors: list[str] = []
    for dialect, aliases in (("qlib", _QLIB_OPERATORS), ("alpha", _ALPHA_OPERATORS)):
        for source_name, target_name in sorted(aliases.items()):
            target = DEFAULT_OPERATOR_REGISTRY.get(target_name)
            if target is None:
                errors.append(f"{dialect}:{source_name} -> {target_name}: unknown target")
            elif not target.is_runnable and target_name not in _PLANNED_OPERATOR_ALIAS_EXEMPTIONS:
                errors.append(f"{dialect}:{source_name} -> {target_name}: planned target")
    if errors:
        detail = "\n".join(f"- {error}" for error in errors)
        raise RuntimeError(f"Invalid formula operator alias registry:\n{detail}")


validate_operator_alias_targets()


@dataclass(frozen=True)
class CanonicalFormula:
    expression: str
    operators: list[str]
    fields: list[str]
    status: str
    issues: list[str]

    @property
    def expression_hash(self) -> str:
        return hashlib.sha256(self.expression.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_formula": self.expression,
            "canonical_formula_language": CANONICAL_FORMULA_LANGUAGE,
            "canonical_operators": self.operators,
            "canonical_fields": self.fields,
            "canonicalization_status": self.status,
            "canonicalization_issues": self.issues,
            "canonical_formula_hash": self.expression_hash,
            "missing_value_policy": MISSING_VALUE_POLICY_ID,
        }


def normalize_factor_formula(
    item: dict[str, Any],
    *,
    factor_set: str,
    source_formula: str,
) -> CanonicalFormula:
    """Normalize one formula using its source dialect and retain review issues."""
    if factor_set == "talib":
        expression = _normalize_talib(item)
        issues: list[str] = []
    else:
        source_formula, source_issues = _apply_source_repairs(
            source_formula,
            factor_id=str(item.get("factor_id") or ""),
        )
        expression, issues = _normalize_expression(
            source_formula,
            dialect="qlib" if factor_set in {"alpha158", "alpha360"} else "alpha",
            round_fractional_windows=factor_set == "wq101",
        )
        issues.extend(source_issues)
        if item.get("implemented") is False:
            issues.append("source_unimplemented")

    operators = sorted(set(re.findall(r"\b([A-Z][A-Z0-9_]*)\s*\(", expression)))
    fields = sorted(set(re.findall(r"\$([a-z_][a-z0-9_]*)\b", expression)))
    return CanonicalFormula(
        expression=expression,
        operators=operators,
        fields=fields,
        status="normalized" if not issues else "review_required",
        issues=sorted(set(issues)),
    )


def _normalize_expression(
    source: str,
    *,
    dialect: str,
    round_fractional_windows: bool = False,
) -> tuple[str, list[str]]:
    issues: list[str] = []
    work = _clean_source_text(source)
    if work.count("(") != work.count(")"):
        issues.append("unbalanced_parentheses")
    work = _normalize_symbols(work)
    work = _replace_adv_fields(work)
    work = _replace_fields(work)
    aliases = _QLIB_OPERATORS if dialect == "qlib" else _ALPHA_OPERATORS
    work = _normalize_calls(
        work,
        aliases=aliases,
        dialect=dialect,
        round_fractional_windows=round_fractional_windows,
    )
    work = _lower_power_operators(work)
    work = _canonical_spacing(work)
    unknown = _unknown_identifiers(work)
    if unknown:
        issues.append("unknown_identifiers:" + ",".join(unknown))
    return work, issues


def _normalize_talib(item: dict[str, Any]) -> str:
    name = str(item.get("talib_name") or item.get("factor_id") or "UNKNOWN").upper()
    inputs: list[str] = []
    for value in (item.get("input_names") or {}).values():
        for field in value if isinstance(value, list) else [value]:
            inputs.append(f"${_canonical_field(str(field))}")
    args = [json.dumps(name), f"inputs=[{', '.join(inputs)}]"]
    for key in sorted(item.get("parameters") or {}):
        value = item["parameters"][key]
        args.append(f"{key}={json.dumps(value, ensure_ascii=False, sort_keys=True)}")
    output = str(item.get("output_name") or "real")
    args.append(f"output={json.dumps(output)}")
    return f"TALIB({', '.join(args)})"


def _clean_source_text(source: str) -> str:
    lines = []
    for line in str(source).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("@"):
            continue
        lines.append(stripped.split("//", 1)[0].strip())
    return " ".join(lines)


def _normalize_symbols(expression: str) -> str:
    work = expression.translate(
        str.maketrans({"，": ",", "；": ";", "–": "-", "—": "-", "−": "-", "\\": "/"})
    )
    work = work.replace("./", "/").replace(".*", "*").rstrip("; ")
    work = re.sub(r"\bOR\b", "||", work, flags=re.IGNORECASE)
    work = re.sub(r"\bAND\b", "&&", work, flags=re.IGNORECASE)
    work = work.replace("&", "&&").replace("|", "||")
    work = work.replace("||||", "||").replace("&&&&", "&&")
    work = re.sub(r"(?<![<>=!])=(?!=)", "==", work)
    work = re.sub(r"\bSM\s+A\s*\(", "SMA(", work, flags=re.IGNORECASE)
    for broken, repaired in {
        r"\bCLOS\s+E\b": "CLOSE",
        r"\bC\s+LOSE\b": "CLOSE",
        r"\bOP\s+EN\b": "OPEN",
        r"\bD\s+ELAY\b": "DELAY",
        r"\bB\s+ANCHMARKINDEXCLOSE\b": "BANCHMARKINDEXCLOSE",
        r"\bHGIH\b": "HIGH",
    }.items():
        work = re.sub(broken, repaired, work, flags=re.IGNORECASE)
    work = re.sub(
        r"\bIndClass\s*\.\s*subindustry\b",
        "$industry_subindustry",
        work,
        flags=re.IGNORECASE,
    )
    work = re.sub(
        r"\bIndClass\s*\.\s*sector\b",
        "$industry_sector",
        work,
        flags=re.IGNORECASE,
    )
    work = re.sub(
        r"\bIndClass\s*\.\s*industry\b",
        "$industry",
        work,
        flags=re.IGNORECASE,
    )
    return work


def _replace_adv_fields(expression: str) -> str:
    return re.sub(
        r"\badv(\d+)\b",
        lambda match: f"ADV($volume, {int(match.group(1))})",
        expression,
        flags=re.IGNORECASE,
    )


def _replace_fields(expression: str) -> str:
    pattern = re.compile(r"(?<![A-Za-z0-9_])\$?([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_])")

    def replace(match: re.Match[str]) -> str:
        token = match.group(1)
        end = match.end()
        if expression[end:].lstrip().startswith("("):
            return match.group(0)
        key = token.lower()
        if key in _RETURN_FIELDS:
            return "RETURNS($close)"
        canonical = _FIELD_ALIASES.get(key)
        return f"${canonical}" if canonical else match.group(0)

    return pattern.sub(replace, expression)


def _normalize_calls(
    expression: str,
    *,
    aliases: dict[str, str],
    dialect: str,
    round_fractional_windows: bool = False,
) -> str:
    output: list[str] = []
    cursor = 0
    call_pattern = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    while cursor < len(expression):
        match = call_pattern.search(expression, cursor)
        if match is None:
            output.append(expression[cursor:])
            break
        output.append(expression[cursor : match.start()])
        close = _matching_paren(expression, match.end() - 1)
        if close is None:
            output.append(expression[match.start() :])
            break
        raw_name = match.group(1)
        inner = expression[match.end() : close]
        normalized_inner = _normalize_calls(
            inner,
            aliases=aliases,
            dialect=dialect,
            round_fractional_windows=round_fractional_windows,
        )
        args = _split_args(normalized_inner)
        name = aliases.get(raw_name.lower(), raw_name.upper())
        if dialect == "alpha" and raw_name.lower() in {"max", "min"}:
            rolling = len(args) == 2 and _is_positive_number(args[1])
            name = f"TS_{raw_name.upper()}" if rolling else raw_name.upper()
        if name == "DELAY" and len(args) == 1:
            args.append("1")
        if name == "REGRESSION_BETA" and len(args) == 3 and args[1].upper() == "SEQUENCE":
            args[1] = f"SEQUENCE({args[2]})"
        sequence_window = _sequence_window(args[1]) if len(args) == 2 else None
        if name == "REGRESSION_BETA" and sequence_window is not None:
            name = "REGRESSION_BETA_SEQUENCE"
            args = [args[0], sequence_window, sequence_window]
        if round_fractional_windows:
            args = _round_literal_parameters(name, args)
        output.append(f"{name}({', '.join(args)})")
        cursor = close + 1
    return "".join(output)


def _sequence_window(argument: str) -> str | None:
    match = re.fullmatch(r"SEQUENCE\(\s*(\d+)\s*\)", argument, flags=re.IGNORECASE)
    return match.group(1) if match else None


def _round_literal_parameters(name: str, args: list[str]) -> list[str]:
    """Apply the WQ101 source convention for fractional window literals."""
    spec = DEFAULT_OPERATOR_REGISTRY.get(name)
    if spec is None:
        return args
    literal_kinds = {"window", "positive_integer", "sequence_length"}
    rounded = list(args)
    for index, kind in enumerate(spec.argument_kinds):
        if index >= len(rounded) or kind not in literal_kinds:
            continue
        value = rounded[index].strip()
        if not _NUMBER_PATTERN.fullmatch(value) or "." not in value:
            continue
        rounded[index] = str(int(Decimal(value).quantize(Decimal("1"), rounding=ROUND_HALF_UP)))
    return rounded


def _lower_power_operators(expression: str) -> str:
    """Lower source-dialect infix powers to the existing canonical ``POW`` call."""
    work = expression
    while "^" in work:
        operator_index = work.rfind("^")
        left_start = _power_left_operand_start(work, operator_index)
        right_end = _power_right_operand_end(work, operator_index + 1)
        left = work[left_start:operator_index].strip()
        right = work[operator_index + 1 : right_end].strip()
        if not left or not right:
            break
        work = f"{work[:left_start]}POW({left}, {right}){work[right_end:]}"
    return work


def _power_left_operand_start(expression: str, end: int) -> int:
    index = end - 1
    while index >= 0 and expression[index].isspace():
        index -= 1
    if index < 0:
        return end
    if expression[index] == ")":
        start = _matching_open_paren(expression, index)
        if start is None:
            return end
        name_end = start
        name_start = name_end
        while name_start > 0 and (
            expression[name_start - 1].isalnum() or expression[name_start - 1] == "_"
        ):
            name_start -= 1
        return name_start if name_start < name_end else start
    while index >= 0 and (expression[index].isalnum() or expression[index] in {"_", ".", "$"}):
        index -= 1
    return index + 1


def _power_right_operand_end(expression: str, start: int) -> int:
    index = start
    while index < len(expression) and expression[index].isspace():
        index += 1
    if index >= len(expression):
        return start
    if expression[index] in {"+", "-"}:
        index += 1
    if index < len(expression) and expression[index] == "(":
        close = _matching_paren(expression, index)
        return len(expression) if close is None else close + 1
    token_end = index
    while token_end < len(expression) and (
        expression[token_end].isalnum() or expression[token_end] in {"_", ".", "$"}
    ):
        token_end += 1
    call_open = token_end
    while call_open < len(expression) and expression[call_open].isspace():
        call_open += 1
    if call_open < len(expression) and expression[call_open] == "(":
        close = _matching_paren(expression, call_open)
        return len(expression) if close is None else close + 1
    return token_end


def _matching_open_paren(expression: str, close_index: int) -> int | None:
    depth = 0
    for index in range(close_index, -1, -1):
        if expression[index] == ")":
            depth += 1
        elif expression[index] == "(":
            depth -= 1
            if depth == 0:
                return index
    return None


def _matching_paren(expression: str, open_index: int) -> int | None:
    depth = 0
    for index in range(open_index, len(expression)):
        if expression[index] == "(":
            depth += 1
        elif expression[index] == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _split_args(inner: str) -> list[str]:
    if not inner.strip():
        return []
    args: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(inner):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            args.append(inner[start:index].strip())
            start = index + 1
    args.append(inner[start:].strip())
    return args


def _canonical_spacing(expression: str) -> str:
    work = re.sub(r"\s+", " ", expression).strip()
    work = re.sub(r"\s*,\s*", ", ", work)
    work = re.sub(r"\s*([()?:;+*/^<>])\s*", r"\1", work)
    work = re.sub(r"(?<![eE])\s*-\s*", "-", work)
    work = re.sub(r"\s*(==|!=|<=|>=|&&|\|\|)\s*", r"\1", work)
    return work


def _unknown_identifiers(expression: str) -> list[str]:
    unknown: set[str] = set()
    for match in re.finditer(
        r"(?<![$A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_])", expression
    ):
        token = match.group(1)
        tail = expression[match.end() :].lstrip()
        if tail.startswith("(") or token.lower() in _KNOWN_BARE_IDENTIFIERS:
            continue
        unknown.add(token)
    return sorted(unknown)


def _canonical_field(field: str) -> str:
    key = str(field).strip().removeprefix("$").lower()
    return _FIELD_ALIASES.get(key, key)


def _is_positive_number(value: str) -> bool:
    return bool(_NUMBER_PATTERN.fullmatch(value.strip()) and float(value) > 0.0)


def _apply_source_repairs(source: str, *, factor_id: str) -> tuple[str, list[str]]:
    """Expand documented source shorthand without hiding semantic exceptions."""
    work = source
    issues: list[str] = []
    if factor_id == "gtja191_052":
        work = re.sub(r"\bL\b", "LOW", work)
    if factor_id == "gtja191_069":
        dtm = "IF(OPEN<=DELAY(OPEN,1),0,MAX(HIGH-OPEN,OPEN-DELAY(OPEN,1)))"
        dbm = "IF(OPEN>=DELAY(OPEN,1),0,MAX(OPEN-LOW,OPEN-DELAY(OPEN,1)))"
        work = re.sub(r"\bDTM\b", f"({dtm})", work)
        work = re.sub(r"\bDBM\b", f"({dbm})", work)
    if factor_id in {"gtja191_172", "gtja191_186"}:
        hd = "HIGH-DELAY(HIGH,1)"
        ld = "DELAY(LOW,1)-LOW"
        tr = "MAX(MAX(HIGH-LOW,ABS(HIGH-DELAY(CLOSE,1))),ABS(LOW-DELAY(CLOSE,1)))"
        work = re.sub(r"\bHD\b", f"({hd})", work)
        work = re.sub(r"\bLD\b", f"({ld})", work)
        work = re.sub(r"\bTR\b", f"({tr})", work)
    if factor_id == "gtja191_143":
        work = re.sub(r"\bSELF\b", "PREVIOUS_OUTPUT(1)", work)
        issues.append("recursive_semantics_requires_initial_seed")
    return work, issues


__all__ = [
    "CANONICAL_FORMULA_LANGUAGE",
    "CANONICAL_PARAMETER_ORDER",
    "MISSING_VALUE_POLICY",
    "MISSING_VALUE_POLICY_ID",
    "CanonicalFormula",
    "normalize_factor_formula",
]
