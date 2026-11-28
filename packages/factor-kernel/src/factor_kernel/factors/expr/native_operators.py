"""Naive native operators for fixed-shape factor panels."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from ..panel import FixedPanel


def native_sumif(
    values: np.ndarray,
    window: int,
    condition: np.ndarray,
    *,
    min_periods: int = 1,
) -> np.ndarray:
    """Rolling sum of ``values`` where ``condition`` is true."""
    matrix = _as_float_matrix(values, name="values")
    condition_matrix = _as_condition_matrix(
        condition, name="condition", expected_shape=matrix.shape
    )
    n = _parse_positive_window(window)
    selected = np.where(condition_matrix, matrix, 0.0)
    return _rolling_unary(
        selected,
        n,
        lambda s: s.rolling(n, min_periods=min_periods).sum(),
    )


def native_sumac(values: np.ndarray, window: int, *, min_periods: int = 1) -> np.ndarray:
    """Experimental SUMAC helper.

    This helper is intentionally not registered for automatic factor execution
    until the upstream SUMAC semantics are confirmed.
    """
    matrix = _as_float_matrix(values, name="values")
    n = _parse_positive_window(window)
    return _rolling_unary(matrix, n, lambda s: s.rolling(n, min_periods=min_periods).sum())


def native_percentile(
    values: np.ndarray,
    quantile: float,
    window: int,
    *,
    min_periods: int = 1,
) -> np.ndarray:
    """Compute the three-argument PERCENTILE rolling-quantile compatibility form."""
    matrix = _as_float_matrix(values, name="values")
    q = _parse_quantile(quantile)
    n = _parse_positive_window(window)
    return _rolling_unary(
        matrix,
        n,
        lambda s: s.rolling(n, min_periods=min_periods).quantile(q),
    )


def native_sequence(panel: FixedPanel | tuple[int, int], window: int | None = None) -> np.ndarray:
    """Broadcast a date ordinal sequence, intended for rolling pair operators."""
    if isinstance(panel, FixedPanel):
        shape = panel.shape
    else:
        shape = tuple(panel)
    if len(shape) != 2:
        raise ValueError(f"sequence shape must be two-dimensional, got {shape!r}.")
    if window is not None:
        _parse_positive_window(window)
    _, num_dates = shape
    ordinal = np.arange(1.0, float(num_dates) + 1.0, dtype=np.float64)
    return np.broadcast_to(ordinal, shape).copy()


def native_cross_sectional_skew(values: np.ndarray) -> np.ndarray:
    """Broadcast each date's cross-sectional skewness to all instruments."""
    matrix = _as_float_matrix(values, name="values")
    skew = pd.DataFrame(matrix).skew(axis=0, skipna=True).to_numpy(dtype=np.float64)
    return np.broadcast_to(skew, matrix.shape).copy()


def native_regresi(y: np.ndarray, x: np.ndarray, window: int) -> np.ndarray:
    """Experimental rolling OLS residual helper.

    This naive implementation is intentionally not registered for automatic
    factor execution because it is too slow for full-market batch runs.
    """
    y_matrix = _as_float_matrix(y, name="y")
    x_matrix = _as_float_matrix(x, name="x", expected_shape=y_matrix.shape)
    n = _parse_positive_window(window)
    out = np.full(y_matrix.shape, np.nan, dtype=np.float64)
    for row in range(y_matrix.shape[0]):
        for col in range(y_matrix.shape[1]):
            start = max(0, col - n + 1)
            y_window = y_matrix[row, start : col + 1]
            x_window = x_matrix[row, start : col + 1]
            valid = np.isfinite(y_window) & np.isfinite(x_window)
            if (
                valid.sum() < 2
                or not np.isfinite(y_matrix[row, col])
                or not np.isfinite(x_matrix[row, col])
            ):
                continue
            xv = x_window[valid]
            yv = y_window[valid]
            x_var = float(np.var(xv))
            if np.isclose(x_var, 0.0):
                continue
            beta = float(np.mean((xv - xv.mean()) * (yv - yv.mean())) / x_var)
            alpha = float(yv.mean() - beta * xv.mean())
            out[row, col] = y_matrix[row, col] - (alpha + beta * x_matrix[row, col])
    return out


NATIVE_OPERATOR_FUNCTIONS: dict[str, Callable[..., np.ndarray]] = {
    "SEQUENCE": native_sequence,
    "SKEW": native_cross_sectional_skew,
}
NATIVE_OPERATOR_NAMES = frozenset(NATIVE_OPERATOR_FUNCTIONS)


def _rolling_sum(matrix: np.ndarray, window: int) -> np.ndarray:
    cumsum = np.cumsum(matrix, axis=1)
    out = cumsum.copy()
    out[:, window:] = cumsum[:, window:] - cumsum[:, :-window]
    return out


def _rolling_unary(
    matrix: np.ndarray,
    window: int,
    func: Callable[[pd.Series], pd.Series],
) -> np.ndarray:
    out = np.full(matrix.shape, np.nan, dtype=np.float64)
    for row in range(matrix.shape[0]):
        out[row] = func(pd.Series(matrix[row])).to_numpy(dtype=np.float64)
    return out


def _as_float_matrix(
    values: np.ndarray,
    *,
    name: str,
    expected_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional matrix, got shape {matrix.shape}.")
    if expected_shape is not None and matrix.shape != expected_shape:
        raise ValueError(f"{name} has shape {matrix.shape}, expected {expected_shape}.")
    return matrix


def _as_condition_matrix(
    values: np.ndarray,
    *,
    name: str,
    expected_shape: tuple[int, int],
) -> np.ndarray:
    arr = np.asarray(values)
    if arr.shape != expected_shape:
        raise ValueError(f"{name} has shape {arr.shape}, expected {expected_shape}.")
    if arr.dtype == bool:
        return arr
    numeric = np.asarray(values, dtype=np.float64)
    return np.isfinite(numeric) & (numeric != 0.0)


def _parse_quantile(value: float) -> float:
    quantile = float(value)
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"quantile must be within [0, 1], got {value!r}.")
    return quantile


def _parse_positive_window(window: Any) -> int:
    try:
        n = int(window)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"window must be a positive integer, got {window!r}.") from exc
    if n <= 0:
        raise ValueError(f"window must be a positive integer, got {window!r}.")
    return n


__all__ = [
    "NATIVE_OPERATOR_FUNCTIONS",
    "NATIVE_OPERATOR_NAMES",
    "native_cross_sectional_skew",
    "native_percentile",
    "native_regresi",
    "native_sequence",
    "native_sumac",
    "native_sumif",
]
