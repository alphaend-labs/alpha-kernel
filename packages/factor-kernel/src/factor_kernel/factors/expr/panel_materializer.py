"""Policy-aware generic AST kernels on immutable keyed panel values."""

from __future__ import annotations

import numpy as np

from ..panel import PanelValue
from .numeric_primitives import elementwise_binary_values, elementwise_unary_values


def panel_binary(left: PanelValue, right: PanelValue, operator: str) -> PanelValue:
    """Apply one arithmetic operator to already-aligned keyed values."""
    _require_same_domain(left, right)
    values = elementwise_binary_values(left.values, right.values, operator)
    if not isinstance(values, np.ndarray):
        raise RuntimeError("Panel arithmetic unexpectedly produced a scalar.")
    return PanelValue(left.domain, values)


def panel_comparison(
    left: PanelValue,
    right: PanelValue,
    operator: str,
    *,
    condition_missing: str,
) -> PanelValue:
    """Compare aligned values using the run's explicit missing-condition policy."""
    _require_same_domain(left, right)
    with np.errstate(invalid="ignore"):
        if operator == ">":
            compared = left.values > right.values
        elif operator == "<":
            compared = left.values < right.values
        elif operator == ">=":
            compared = left.values >= right.values
        elif operator == "<=":
            compared = left.values <= right.values
        elif operator == "==":
            compared = left.values == right.values
        elif operator == "!=":
            compared = left.values != right.values
        else:
            raise ValueError(f"Unsupported panel comparison operator: {operator!r}.")
    values = compared.astype(np.float64)
    if condition_missing == "propagate":
        values[np.isnan(left.values) | np.isnan(right.values)] = np.nan
    elif condition_missing != "two_valued_false":
        raise ValueError(f"Unsupported condition_missing policy: {condition_missing!r}.")
    values[~left.observation_mask] = np.nan
    return PanelValue(left.domain, values)


def panel_condition(source: PanelValue, *, condition_missing: str) -> PanelValue:
    """Normalize numeric values to the evaluator's 0/1/unknown condition domain."""
    values = _condition_values(source.values, condition_missing=condition_missing)
    values[~source.observation_mask] = np.nan
    return PanelValue(source.domain, values)


def panel_logical(
    left: PanelValue,
    right: PanelValue,
    operator: str,
    *,
    condition_missing: str,
) -> PanelValue:
    """Combine two already-aligned conditions with the established Kleene rules."""
    _require_same_domain(left, right)
    left_values = _condition_values(left.values, condition_missing=condition_missing)
    right_values = _condition_values(right.values, condition_missing=condition_missing)
    left_true = left_values == 1.0
    right_true = right_values == 1.0
    if operator == "&&":
        values = (left_true & right_true).astype(np.float64)
        if condition_missing == "propagate":
            indeterminate = (np.isnan(left_values) | np.isnan(right_values)) & ~(
                (left_values == 0.0) | (right_values == 0.0)
            )
            values[indeterminate] = np.nan
    elif operator == "||":
        values = (left_true | right_true).astype(np.float64)
        if condition_missing == "propagate":
            indeterminate = (np.isnan(left_values) | np.isnan(right_values)) & ~(
                (left_values == 1.0) | (right_values == 1.0)
            )
            values[indeterminate] = np.nan
    else:
        raise ValueError(f"Unsupported panel logical operator: {operator!r}.")
    values[~left.observation_mask] = np.nan
    return PanelValue(left.domain, values)


def panel_not(source: PanelValue, *, condition_missing: str) -> PanelValue:
    """Invert one condition while preserving an unknown value when requested."""
    condition = _condition_values(source.values, condition_missing=condition_missing)
    values = 1.0 - condition
    values[~source.observation_mask] = np.nan
    return PanelValue(source.domain, values)


def panel_select(
    condition: PanelValue,
    true_value: PanelValue,
    false_value: PanelValue,
    *,
    condition_missing: str,
) -> PanelValue:
    """Select between two aligned branches using one aligned condition."""
    _require_same_domain(condition, true_value)
    _require_same_domain(condition, false_value)
    condition_values = _condition_values(
        condition.values,
        condition_missing=condition_missing,
    )
    values = np.where(condition_values == 1.0, true_value.values, false_value.values)
    if condition_missing == "propagate":
        values = np.where(np.isnan(condition_values), np.nan, values)
    values[~condition.observation_mask] = np.nan
    return PanelValue(condition.domain, values)


def panel_unary(source: PanelValue, operator: str) -> PanelValue:
    """Apply a numeric unary AST operator."""
    values = elementwise_unary_values(source.values, operator)
    if not isinstance(values, np.ndarray):
        raise RuntimeError("Panel unary arithmetic unexpectedly produced a scalar.")
    return PanelValue(source.domain, values)


def panel_elementwise_unary(source: PanelValue, operator: str) -> PanelValue:
    """Apply a named local unary function without changing the keyed domain."""
    values = elementwise_unary_values(source.values, operator)
    if not isinstance(values, np.ndarray):
        raise RuntimeError("Panel elementwise arithmetic unexpectedly produced a scalar.")
    return PanelValue(source.domain, values)


def _condition_values(values: np.ndarray, *, condition_missing: str) -> np.ndarray:
    known = ~np.isnan(values)
    out = (known & (values != 0.0)).astype(np.float64)
    if condition_missing == "propagate":
        out[~known] = np.nan
    elif condition_missing != "two_valued_false":
        raise ValueError(f"Unsupported condition_missing policy: {condition_missing!r}.")
    return out


def _require_same_domain(left: PanelValue, right: PanelValue) -> None:
    if left.domain is not right.domain:
        raise RuntimeError("Panel operands must be aligned before kernel dispatch.")


__all__ = [
    "panel_binary",
    "panel_comparison",
    "panel_condition",
    "panel_elementwise_unary",
    "panel_logical",
    "panel_not",
    "panel_select",
    "panel_unary",
]
