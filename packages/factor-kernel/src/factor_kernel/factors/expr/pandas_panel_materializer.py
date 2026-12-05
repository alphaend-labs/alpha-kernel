"""Pandas rolling kernels over the shared packed observed-history layout."""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd

from ..panel import PanelValue
from .matrix_materializer import (
    pack_observed_history,
    panel_value_from_packed_history,
    rolling_median_mad_values,
    rolling_standardized_moment_values,
)


def pandas_rolling_unary(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
    operation: str,
) -> PanelValue:
    """Apply one declared pandas rolling primitive without constructing a long frame."""
    kernel = _PANDAS_ROLLING_KERNELS.get(operation)
    if kernel is None:
        raise ValueError(f"Unsupported pandas rolling operation: {operation!r}")
    result = kernel(_packed_frame(source), window, min_periods)
    return _from_packed_frame(source, result)


def pandas_ewm_mean(
    source: PanelValue,
    span: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Apply the canonical pandas EMA on each packed observed history."""
    result = _pandas_ewm_result(_packed_frame(source), span, min_periods)
    return _from_packed_frame(source, result)


def pandas_rolling_quantile(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
    quantile: float,
) -> PanelValue:
    """Apply a linear-interpolated rolling quantile to all packed histories."""
    result = (
        _packed_frame(source)
        .rolling(window, min_periods=min_periods)
        .quantile(
            quantile,
            interpolation="linear",
        )
    )
    return _from_packed_frame(source, result)


def pandas_pair_rolling(
    left: PanelValue,
    right: PanelValue,
    window: int,
    *,
    min_periods: int,
    operation: str,
) -> PanelValue:
    """Apply correlation or covariance to two already-aligned panel values."""
    if left.domain is not right.domain:
        raise RuntimeError("Pair rolling operands must be aligned before kernel dispatch.")
    method = _PANDAS_PAIR_ROLLING_METHODS.get(operation)
    if method is None:
        raise ValueError(f"Unsupported pandas pair rolling operation: {operation!r}")
    left_frame = _packed_frame(left)
    right_frame = _packed_frame(right)
    rolling = left_frame.rolling(window, min_periods=min_periods)
    result = getattr(rolling, method)(right_frame)
    return _from_packed_frame(left, result)


def pandas_pct_change(
    source: PanelValue,
    periods: int,
    *,
    output_policy: str,
) -> PanelValue:
    """Apply the explicit percentage-change missing-output policy."""
    frame = _packed_frame(source)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = frame / frame.shift(periods) - 1.0
    if output_policy == "zero_fill":
        result = result.fillna(0.0)
    elif output_policy != "propagate":
        raise ValueError(f"Unsupported percentage-change output policy: {output_policy!r}")
    return _from_packed_frame(source, result)


def pandas_exponential_decay_wma(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
    decay: float,
) -> PanelValue:
    """Apply one exponential-decay WMA without long-frame group dispatch."""
    result = (
        _packed_frame(source)
        .rolling(window, min_periods=min_periods)
        .apply(
            partial(_rolling_exponential_decay_weighted_mean, decay=decay),
            raw=True,
        )
    )
    return _from_packed_frame(source, result)


def _packed_frame(source: PanelValue) -> pd.DataFrame:
    return pd.DataFrame(pack_observed_history(source).T, copy=False)


def _from_packed_frame(source: PanelValue, frame: pd.DataFrame) -> PanelValue:
    packed = frame.to_numpy(dtype=np.float64, copy=False).T
    return panel_value_from_packed_history(source.domain, packed)


def _rolling_mad(values: np.ndarray) -> float:
    valid = values[~np.isnan(values)]
    if valid.size == 0:
        return float("nan")
    return float(np.mean(np.abs(valid - np.mean(valid))))


def _pandas_rolling_median_mad(
    frame: pd.DataFrame,
    window: int,
    min_periods: int,
) -> pd.DataFrame:
    values = frame.to_numpy(dtype=np.float64, copy=False).T
    result = rolling_median_mad_values(values, window, min_periods=min_periods)
    return pd.DataFrame(result.T, index=frame.index, columns=frame.columns)


def _pandas_rolling_standardized_moment(
    frame: pd.DataFrame,
    window: int,
    min_periods: int,
    *,
    order: int,
    biased: bool,
) -> pd.DataFrame:
    # pandas' own rolling skew / kurt accumulate raw power sums over the whole
    # history and lose precision on near-constant windows and after extreme
    # values leave a window (SPEC-0005); both backends share the matrix kernel.
    values = frame.to_numpy(dtype=np.float64, copy=False).T
    result = rolling_standardized_moment_values(
        values, window, min_periods=min_periods, order=order, biased=biased
    )
    return pd.DataFrame(result.T, index=frame.index, columns=frame.columns)


def _rolling_weighted_mean(values: np.ndarray) -> float:
    valid_mask = ~np.isnan(values)
    if not np.any(valid_mask):
        return float("nan")
    weights = np.arange(len(values), dtype=np.float64) + 1.0
    valid_weights = weights[valid_mask]
    return float(np.sum(valid_weights * values[valid_mask]) / np.sum(valid_weights))


def _rolling_exponential_decay_weighted_mean(
    values: np.ndarray,
    *,
    decay: float,
) -> float:
    valid_mask = ~np.isnan(values)
    if not np.any(valid_mask):
        return float("nan")
    weights = np.power(decay, np.arange(len(values) - 1, -1, -1, dtype=np.float64))
    valid_weights = weights[valid_mask]
    return float(np.sum(values[valid_mask] * valid_weights) / np.sum(valid_weights))


def _pandas_rolling_method(
    frame: pd.DataFrame,
    window: int,
    min_periods: int,
    *,
    method: str,
    kwargs: tuple[tuple[str, object], ...] = (),
) -> pd.DataFrame:
    rolling = frame.rolling(window, min_periods=min_periods)
    return getattr(rolling, method)(**dict(kwargs))


def _pandas_rolling_apply(
    frame: pd.DataFrame,
    window: int,
    min_periods: int,
    *,
    function,
    minimum_periods: int = 0,
) -> pd.DataFrame:
    rolling = frame.rolling(window, min_periods=max(min_periods, minimum_periods))
    return rolling.apply(function, raw=True)


def _pandas_ewm_result(
    frame: pd.DataFrame,
    span: int,
    min_periods: int,
) -> pd.DataFrame:
    return frame.ewm(span=span, min_periods=min_periods).mean()


# Public operators map to these implementation names in capabilities.py.
# Keeping this registry primitive-oriented lets startup audits detect a declared
# operator whose pandas implementation was omitted.
_PANDAS_ROLLING_KERNELS = {
    "EMA": _pandas_ewm_result,
    "Mean": partial(_pandas_rolling_method, method="mean"),
    "Std": partial(_pandas_rolling_method, method="std"),
    "Var": partial(_pandas_rolling_method, method="var"),
    "Sum": partial(_pandas_rolling_method, method="sum"),
    "Max": partial(_pandas_rolling_method, method="max"),
    "Min": partial(_pandas_rolling_method, method="min"),
    "Rank": partial(
        _pandas_rolling_method,
        method="rank",
        kwargs=(("pct", True),),
    ),
    # Keep Median on pandas' rolling C path. MedianMad's outer median depends on
    # each window's inner median, so it cannot reuse that fast rolling result and
    # needs the matrix kernel to avoid per-window Python callbacks.
    "Median": partial(_pandas_rolling_method, method="median"),
    "Skew": partial(_pandas_rolling_standardized_moment, order=3, biased=False),
    "Kurt": partial(_pandas_rolling_standardized_moment, order=4, biased=False),
    "Mad": partial(_pandas_rolling_apply, function=_rolling_mad),
    "MedianMad": _pandas_rolling_median_mad,
    "WMA": partial(_pandas_rolling_apply, function=_rolling_weighted_mean),
    "BiasedSkew": partial(_pandas_rolling_standardized_moment, order=3, biased=True),
    "BiasedKurt": partial(_pandas_rolling_standardized_moment, order=4, biased=True),
}
PANDAS_ROLLING_IMPLEMENTATIONS = frozenset(_PANDAS_ROLLING_KERNELS)
PANDAS_REQUIRE_CURRENT_ROLLING_IMPLEMENTATIONS = frozenset({"Rank"})

_PANDAS_PAIR_ROLLING_METHODS = {
    "corr": "corr",
    "cov": "cov",
}
PANDAS_PAIR_ROLLING_IMPLEMENTATIONS = frozenset(_PANDAS_PAIR_ROLLING_METHODS)


__all__ = [
    "PANDAS_PAIR_ROLLING_IMPLEMENTATIONS",
    "PANDAS_REQUIRE_CURRENT_ROLLING_IMPLEMENTATIONS",
    "PANDAS_ROLLING_IMPLEMENTATIONS",
    "pandas_ewm_mean",
    "pandas_exponential_decay_wma",
    "pandas_pair_rolling",
    "pandas_pct_change",
    "pandas_rolling_quantile",
    "pandas_rolling_unary",
]
