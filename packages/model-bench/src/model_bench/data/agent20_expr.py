"""Translate and evaluate AlphaAgent-style factor expressions with Qlib + pandas."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .qlib_alpha158 import _flatten_columns, _normalize_index, init_qlib

_TS_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("TS_QUANTILE", "Quantile"),
    ("TS_CORR", "Corr"),
    ("TS_MEAN", "Mean"),
    ("TS_STD", "Std"),
    ("TS_SUM", "Sum"),
    ("TS_MAX", "Max"),
    ("DELAY", "Ref"),
    ("DELTA", "Delta"),
    ("ABS", "Abs"),
    ("SIGN", "Sign"),
    ("POW", "Power"),
)

_CS_OPERATORS = ("RANK", "ZSCORE")
_VAR_PATTERN = re.compile(r"__v\d+__")


def translate_ts_expression(expression: str) -> str:
    """Map AlphaAgent TS operators and fields to Qlib-native expression syntax."""
    expr = str(expression).strip()
    if not expr:
        raise ValueError("Empty factor expression.")

    expr = re.sub(r"\$return\b", "($close / Ref($close, 1) - 1)", expr)

    for src, dst in _TS_REPLACEMENTS:
        expr = re.sub(rf"\b{src}\s*\(", f"{dst}(", expr)

    expr = _convert_elementwise_max_calls(expr)
    return expr


def evaluate_agent_expression(
    expression: str,
    *,
    provider_uri: str,
    market: str,
    start_time: str,
    end_time: str,
    freq: str = "day",
    region: str = "cn",
) -> pd.DataFrame:
    """Evaluate one AlphaAgent-style expression to a long panel ``[datetime, instrument, value]``."""
    return _evaluate_node(
        str(expression).strip(),
        _EvalContext(
            provider_uri=provider_uri,
            market=market,
            start_time=start_time,
            end_time=end_time,
            freq=freq,
            region=region,
        ),
    )


def _evaluate_node(expression: str, ctx: _EvalContext) -> pd.DataFrame:
    expr = str(expression).strip()
    if not expr:
        raise ValueError("Empty sub-expression.")

    if expr.startswith("(") and expr.endswith(")"):
        inner_paren = _find_matching_paren(expr, 0)
        if inner_paren == len(expr) - 1:
            return _evaluate_node(expr[1:-1], ctx)

    if expr.startswith("-") and not expr.startswith("__v"):
        negated = _evaluate_node(expr[1:].strip(), ctx)
        negated = negated.copy()
        negated["value"] = -negated["value"]
        return negated

    cs_call = _find_innermost_cs_call(expr)
    if cs_call is not None:
        op, inner, start, end = cs_call
        inner_df = _evaluate_node(inner, ctx)
        if op == "RANK":
            ranked = _cross_sectional_rank(inner_df)
        else:
            ranked = _cross_sectional_zscore(inner_df)
        var_name = ctx.register(ranked)
        rewritten = f"{expr[:start]}{var_name}{expr[end:]}"
        return _evaluate_node(rewritten, ctx)

    if _VAR_PATTERN.fullmatch(expr):
        return ctx.get(expr)

    if _is_numeric_literal(expr):
        raise ValueError(f"Bare numeric literal {expr!r} is not a valid standalone expression.")

    if _VAR_PATTERN.search(expr):
        return _evaluate_mixed_expression(expr, ctx)

    qlib_expr = translate_ts_expression(expr)
    return _evaluate_qlib_expression(qlib_expr, ctx)


def _evaluate_mixed_expression(expression: str, ctx: _EvalContext) -> pd.DataFrame:
    """Evaluate arithmetic expressions that combine cached CS variables."""
    return _parse_add_sub(expression.strip(), ctx)


def _parse_add_sub(expression: str, ctx: _EvalContext) -> pd.DataFrame:
    parts = _split_top_level(expression, {"+", "-"})
    if len(parts) == 1:
        return _parse_mul_div(parts[0].strip(), ctx)

    first = parts[0].strip()
    if _is_numeric_literal(first):
        if len(parts) < 3:
            raise ValueError(f"Invalid numeric expression: {expression!r}")
        rhs = _parse_mul_div(parts[2].strip(), ctx)
        acc = _combine_frames(_literal_frame(first, rhs), rhs, parts[1])
        start_idx = 3
    else:
        acc = _parse_mul_div(first, ctx)
        start_idx = 1

    idx = start_idx
    while idx < len(parts):
        op = parts[idx]
        rhs_token = parts[idx + 1].strip()
        if _is_numeric_literal(rhs_token):
            rhs = _literal_frame(rhs_token, acc)
        else:
            rhs = _parse_mul_div(rhs_token, ctx)
        acc = _combine_frames(acc, rhs, op)
        idx += 2
    return acc


def _parse_mul_div(expression: str, ctx: _EvalContext) -> pd.DataFrame:
    parts = _split_top_level(expression, {"*", "/"})
    if len(parts) == 1:
        token = parts[0].strip()
        if _VAR_PATTERN.fullmatch(token):
            return ctx.get(token)
        return _evaluate_node(token, ctx)

    acc = _parse_mul_div(parts[0].strip(), ctx)
    idx = 1
    while idx < len(parts):
        op = parts[idx]
        rhs = _parse_mul_div(parts[idx + 1].strip(), ctx)
        acc = _combine_frames(acc, rhs, op)
        idx += 2
    return acc


def _evaluate_qlib_expression(expression: str, ctx: _EvalContext) -> pd.DataFrame:
    init_qlib(provider_uri=ctx.provider_uri, region=ctx.region)
    from qlib.data import D

    try:
        instruments = D.instruments(market=ctx.market)
    except TypeError:
        instruments = D.instruments(ctx.market)

    field_df = D.features(
        instruments=instruments,
        fields=[expression],
        start_time=ctx.start_time,
        end_time=ctx.end_time,
        freq=ctx.freq,
    )
    if field_df is None or field_df.empty:
        raise ValueError(f"Qlib returned empty result for expression: {expression!r}")

    field_df = _normalize_index(field_df)
    field_df = _flatten_columns(field_df)
    value_col = _resolve_value_column(field_df, expression)
    out = field_df[["datetime", "instrument", value_col]].rename(columns={value_col: "value"})
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    return out.sort_values(["datetime", "instrument"]).reset_index(drop=True)


def _cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["value"] = out.groupby("datetime", sort=False)["value"].rank(pct=True, method="average")
    return out


def _cross_sectional_zscore(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    def _zscore(group: pd.Series) -> pd.Series:
        std = float(group.std(ddof=0))
        if std <= 0 or np.isnan(std):
            return pd.Series(0.0, index=group.index)
        return (group - float(group.mean())) / std

    out["value"] = out.groupby("datetime", sort=False)["value"].transform(_zscore)
    return out


def _combine_frames(left: pd.DataFrame, right: pd.DataFrame, op: str) -> pd.DataFrame:
    merged = left.merge(
        right,
        on=["datetime", "instrument"],
        how="outer",
        suffixes=("_l", "_r"),
        validate="one_to_one",
    )
    lv = merged["value_l"]
    rv = merged["value_r"]
    if op == "+":
        value = lv + rv
    elif op == "-":
        value = lv - rv
    elif op == "*":
        value = lv * rv
    elif op == "/":
        value = lv / rv.replace(0, np.nan)
    else:
        raise ValueError(f"Unsupported arithmetic operator: {op!r}")

    return merged[["datetime", "instrument"]].assign(value=value)


def _convert_elementwise_max_calls(expression: str) -> str:
    """Convert ``MAX(a, b)`` element-wise max to ``If(Gt(a, b), a, b)``."""
    work = expression
    while True:
        match = _find_call(work, "MAX")
        if match is None:
            break
        start, end, args = match
        if len(args) != 2:
            raise ValueError(f"Unsupported MAX() argument count in expression: {work[start:end]}")
        left, right = args
        if _is_window_arg(right):
            replacement = f"Max({left}, {right})"
        else:
            replacement = f"If(Gt({left}, {right}), {left}, {right})"
        work = work[:start] + replacement + work[end:]
    return work


def _find_innermost_cs_call(expression: str) -> tuple[str, str, int, int] | None:
    candidates: list[tuple[str, str, int, int]] = []
    upper = expression
    for op in _CS_OPERATORS:
        search_from = 0
        while True:
            idx = upper.find(f"{op}(", search_from)
            if idx < 0:
                break
            call = _find_call(expression, op, start=idx)
            if call is None:
                break
            start, end, args = call
            if len(args) != 1:
                raise ValueError(f"{op}() expects exactly one argument: {expression[start:end]!r}")
            inner = args[0]
            if not any(token in inner for token in _CS_OPERATORS):
                candidates.append((op, inner, start, end))
            search_from = idx + len(op) + 1

    if not candidates:
        return None
    # Prefer the innermost call (longest inner span) for deterministic rewriting.
    return max(candidates, key=lambda item: len(item[1]))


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
    args = _split_call_args(inner)
    return idx, close_paren + 1, args


def _split_call_args(inner: str) -> list[str]:
    parts = _split_top_level(inner, {","})
    if not parts:
        return []
    if len(parts) == 1:
        return [parts[0].strip()]
    args = [parts[0].strip()]
    idx = 1
    while idx < len(parts):
        token = parts[idx]
        if token == ",":
            if idx + 1 >= len(parts):
                raise ValueError(f"Trailing comma in call arguments: {inner!r}")
            args.append(parts[idx + 1].strip())
            idx += 2
        else:
            raise ValueError(f"Malformed call arguments: {inner!r}")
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
                if delim == "-" and idx == 0:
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


def _is_window_arg(arg: str) -> bool:
    token = arg.strip()
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", token):
        return False
    return float(token) > 0


def _is_numeric_literal(token: str) -> bool:
    return bool(re.fullmatch(r"-?\d+(?:\.\d+)?", token.strip()))


def _literal_frame(value: str, template: pd.DataFrame) -> pd.DataFrame:
    out = template[["datetime", "instrument"]].copy()
    out["value"] = float(value)
    return out


def _resolve_value_column(df: pd.DataFrame, expression: str) -> str:
    candidates = [col for col in df.columns if col not in {"datetime", "instrument"}]
    if not candidates:
        raise ValueError(f"No value column found for expression {expression!r}.")
    if len(candidates) == 1:
        return str(candidates[0])
    normalized = expression.replace("$", "").replace(" ", "").lower()
    for col in candidates:
        if normalized in str(col).replace("$", "").replace(" ", "").lower():
            return str(col)
    return str(candidates[0])


class _EvalContext:
    def __init__(
        self,
        *,
        provider_uri: str,
        market: str,
        start_time: str,
        end_time: str,
        freq: str,
        region: str,
    ) -> None:
        self.provider_uri = provider_uri
        self.market = market
        self.start_time = start_time
        self.end_time = end_time
        self.freq = freq
        self.region = region
        self._vars: dict[str, pd.DataFrame] = {}
        self._counter = 0

    def register(self, df: pd.DataFrame) -> str:
        name = f"__v{self._counter}__"
        self._counter += 1
        self._vars[name] = df
        return name

    def get(self, name: str) -> pd.DataFrame:
        if name not in self._vars:
            raise KeyError(f"Unknown temporary variable {name!r}.")
        return self._vars[name]


__all__ = ["evaluate_agent_expression", "translate_ts_expression"]
