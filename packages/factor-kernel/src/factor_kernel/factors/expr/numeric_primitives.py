"""Backend-independent numeric primitives for canonical elementwise expressions."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

NumericValue = np.ndarray | float

_ELEMENTWISE_UNARY_TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "+": lambda values: values.copy(),
    "-": np.negative,
    "ABS": np.abs,
    "SIGN": np.sign,
    "LOG": np.log,
    # Preserve the source-profile formula Log(x + 1), not np.log1p(x).
    "LOG1P": lambda values: np.log(values + 1.0),
    "SQRT": np.sqrt,
    "EXP": np.exp,
    "FLOOR": np.floor,
}


def elementwise_unary_values(source: NumericValue, operator: str) -> NumericValue:
    """Apply one canonical unary primitive to scalar or array values."""
    try:
        transform = _ELEMENTWISE_UNARY_TRANSFORMS[operator]
    except KeyError as exc:
        raise ValueError(f"Unsupported elementwise operator: {operator!r}.") from exc
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        values = transform(np.asarray(source, dtype=np.float64))
    return float(values.item()) if values.ndim == 0 else values


def elementwise_binary_values(
    left: NumericValue,
    right: NumericValue,
    operator: str,
) -> NumericValue:
    """Apply one canonical binary primitive to scalar or array values."""
    left_values = np.asarray(left, dtype=np.float64)
    right_values = np.asarray(right, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if operator == "+":
            values = np.add(left_values, right_values)
        elif operator == "-":
            values = np.subtract(left_values, right_values)
        elif operator == "*":
            values = np.multiply(left_values, right_values)
        elif operator == "/":
            shape = np.broadcast_shapes(left_values.shape, right_values.shape)
            values = np.full(shape, np.nan, dtype=np.float64)
            np.divide(left_values, right_values, out=values, where=right_values != 0.0)
        elif operator == "POW":
            values = np.power(left_values, right_values)
        elif operator == "MAX":
            values = np.maximum(left_values, right_values)
        elif operator == "MIN":
            values = np.minimum(left_values, right_values)
        else:
            raise ValueError(f"Unsupported arithmetic operator: {operator!r}.")
    return float(values.item()) if values.ndim == 0 else values


__all__ = ["NumericValue", "elementwise_binary_values", "elementwise_unary_values"]
