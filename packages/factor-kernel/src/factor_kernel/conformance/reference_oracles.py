"""Independent slow reference adapters for matrix conformance fixtures.

These implementations deliberately do not reuse production rolling kernels.
They are intended for small pathological fixtures where a simple, stable
oracle is more important than throughput.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction

import numpy as np

from .matrix_harness import OperatorCase

_PAIR_OPERATORS = frozenset({"TS_CORR", "TS_COVARIANCE"})
_MOMENT_OPERATORS = frozenset({"TS_SKEW", "TS_KURT", "TS_SKEW_BIASED", "TS_KURT_BIASED"})


class StableRollingReferenceAdapter:
    """Reference adapter for rolling moments using ``math.fsum``.

    Unary ``OperatorCase.args`` contain ``(values, window)``; pair cases contain
    ``(left, right, window)``. ``min_periods`` is read from ``kwargs`` and
    defaults to the full window. An optional boolean ``observation_mask`` in
    metadata preserves the distinction between an absent key and an observed
    NaN.

    This adapter is intentionally slow and is not a production implementation.
    Its independent arithmetic is used to arbitrate numerically ill-conditioned
    fixtures instead of treating pandas' rolling variance as an oracle.
    """

    name = "stable-rolling-fsum-v1"
    _OPERATORS = frozenset({"TS_MEAN", "TS_SUM", "TS_VAR", "TS_STD", "TS_ZSCORE", *_PAIR_OPERATORS})

    def evaluate_operator(self, case: OperatorCase) -> np.ndarray:
        values, right, window, min_periods, observation_mask = _unpack_reference_case(
            case,
            adapter_name=self.name,
            supported=self._OPERATORS,
        )
        if right is not None:
            return _evaluate_stable_pair(
                case.operator,
                values,
                right,
                window,
                min_periods,
                observation_mask,
            )

        output = np.full(values.shape, np.nan, dtype=np.float64)
        for row in range(values.shape[0]):
            positions = np.flatnonzero(observation_mask[row])
            history = values[row, positions]
            for end in range(history.size):
                start = max(0, end + 1 - window)
                finite = [float(value) for value in history[start : end + 1] if np.isfinite(value)]
                if len(finite) < min_periods:
                    continue

                mean = math.fsum(finite) / len(finite)
                if case.operator == "TS_SUM":
                    result = math.fsum(finite)
                elif case.operator == "TS_MEAN":
                    result = mean
                else:
                    if len(finite) < 2:
                        continue
                    variance = math.fsum((value - mean) ** 2 for value in finite) / (
                        len(finite) - 1
                    )
                    if case.operator == "TS_VAR":
                        result = variance
                    elif case.operator == "TS_STD":
                        result = math.sqrt(variance)
                    else:
                        current = history[end]
                        if not np.isfinite(current) or variance <= 0.0:
                            continue
                        result = (float(current) - mean) / math.sqrt(variance)
                output[row, positions[end]] = result
        return output


class RationalRollingReferenceAdapter:
    """Exact rational rolling oracle for small conformance fixtures.

    Finite input cells are converted with ``Fraction.from_float`` and all
    sum/mean/variance arithmetic remains exact until the adapter's fp64 output
    boundary.  ``TS_STD`` and ``TS_ZSCORE`` necessarily perform a final square
    root in floating point; their variance input is still exact.  This adapter
    is deliberately much slower than :class:`StableRollingReferenceAdapter`
    and must not participate in throughput measurements.
    """

    name = "rational-rolling-exact-v1"
    _OPERATORS = StableRollingReferenceAdapter._OPERATORS | _MOMENT_OPERATORS

    def evaluate_operator(self, case: OperatorCase) -> np.ndarray:
        values, right, window, min_periods, observation_mask = _unpack_reference_case(
            case,
            adapter_name=self.name,
            supported=self._OPERATORS,
        )
        if right is not None:
            return _evaluate_rational_pair(
                case.operator,
                values,
                right,
                window,
                min_periods,
                observation_mask,
            )

        output = np.full(values.shape, np.nan, dtype=np.float64)
        for row in range(values.shape[0]):
            positions = np.flatnonzero(observation_mask[row])
            history = values[row, positions]
            for end in range(history.size):
                start = max(0, end + 1 - window)
                finite = [
                    Fraction.from_float(float(value))
                    for value in history[start : end + 1]
                    if np.isfinite(value)
                ]
                if len(finite) < min_periods:
                    continue

                mean = sum(finite, Fraction()) / len(finite)
                if case.operator in _MOMENT_OPERATORS:
                    result = _rational_standardized_moment(case.operator, finite, mean)
                    if result is not None:
                        output[row, positions[end]] = result
                    continue
                if case.operator == "TS_SUM":
                    result = float(sum(finite, Fraction()))
                elif case.operator == "TS_MEAN":
                    result = float(mean)
                else:
                    if len(finite) < 2:
                        continue
                    variance = sum(((value - mean) ** 2 for value in finite), Fraction()) / (
                        len(finite) - 1
                    )
                    if case.operator == "TS_VAR":
                        result = float(variance)
                    else:
                        std = math.sqrt(float(variance))
                        if case.operator == "TS_STD":
                            result = std
                        else:
                            current = history[end]
                            if not np.isfinite(current) or variance <= 0:
                                continue
                            result = (float(Fraction.from_float(float(current)) - mean)) / std
                output[row, positions[end]] = result
        return output


def _rational_standardized_moment(
    operator: str,
    finite: list[Fraction],
    mean: Fraction,
) -> float | None:
    """Skewness or excess kurtosis of one window in exact arithmetic.

    Mirrors the production contract (SPEC-0005): at least 3 (skewness) or 4
    (kurtosis) members; a window whose biased variance is at or below
    ``(eps * mean) ** 2`` has no shape (``None``), except that an exactly
    constant window gives ``0`` / ``-3`` for the bias-corrected forms.  Only the
    final ``m2 ** 1.5`` of skewness leaves exact arithmetic.
    """
    order = 3 if operator.startswith("TS_SKEW") else 4
    biased = operator.endswith("_BIASED")
    n = len(finite)
    if n < order:
        return None
    m2 = sum(((value - mean) ** 2 for value in finite), Fraction()) / n
    if m2 == 0:
        if biased:
            return None
        return 0.0 if order == 3 else -3.0
    resolution = Fraction.from_float(float(np.finfo(np.float64).eps)) * mean
    if m2 <= resolution * resolution:
        return None
    mk = sum(((value - mean) ** order for value in finite), Fraction()) / n
    if order == 3:
        ratio = float(mk) / float(m2) ** 1.5
        return ratio if biased else math.sqrt(n * (n - 1)) / (n - 2) * ratio
    ratio = mk / (m2 * m2)
    if biased:
        return float(ratio - 3)
    return float(((n * n - 1) * ratio - 3 * (n - 1) ** 2) / ((n - 2) * (n - 3)))


def _unpack_reference_case(
    case: OperatorCase,
    *,
    adapter_name: str,
    supported: frozenset[str],
) -> tuple[np.ndarray, np.ndarray | None, int, int, np.ndarray]:
    if case.operator not in supported:
        raise ValueError(
            f"{adapter_name} does not implement operator {case.operator!r}; "
            f"supported={sorted(supported)!r}."
        )
    pair = case.operator in _PAIR_OPERATORS
    required_args = 3 if pair else 2
    if len(case.args) < required_args:
        shape = "(left, right, window)" if pair else "(values, window)"
        raise ValueError(f"rolling reference cases require args={shape}.")

    values = np.asarray(case.args[0], dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"values must be a 2-D matrix, got shape {values.shape}.")
    right = np.asarray(case.args[1], dtype=np.float64) if pair else None
    if right is not None and right.shape != values.shape:
        raise ValueError(
            f"pair values must have the same shape, got {values.shape} and {right.shape}."
        )
    window_arg = case.args[2] if pair else case.args[1]
    window = positive_integer_argument(window_arg, label="window")
    min_periods = positive_integer_argument(
        case.kwargs.get("min_periods", window), label="min_periods"
    )
    if min_periods > window:
        raise ValueError("min_periods must not exceed window.")
    observation_mask = observation_mask_from(case.metadata, values.shape)
    return values, right, window, min_periods, observation_mask


def _evaluate_stable_pair(
    operator: str,
    left: np.ndarray,
    right: np.ndarray,
    window: int,
    min_periods: int,
    observation_mask: np.ndarray,
) -> np.ndarray:
    output = np.full(left.shape, np.nan, dtype=np.float64)
    required = max(min_periods, 2)
    for row in range(left.shape[0]):
        positions = np.flatnonzero(observation_mask[row])
        left_history = left[row, positions]
        right_history = right[row, positions]
        for end in range(positions.size):
            start = max(0, end + 1 - window)
            pairs = [
                (float(x), float(y))
                for x, y in zip(
                    left_history[start : end + 1],
                    right_history[start : end + 1],
                    strict=True,
                )
                if np.isfinite(x) and np.isfinite(y)
            ]
            if len(pairs) < required:
                continue
            left_mean = math.fsum(x for x, _ in pairs) / len(pairs)
            right_mean = math.fsum(y for _, y in pairs) / len(pairs)
            cross = math.fsum((x - left_mean) * (y - right_mean) for x, y in pairs)
            if operator == "TS_COVARIANCE":
                result = cross / (len(pairs) - 1)
            else:
                left_ss = math.fsum((x - left_mean) ** 2 for x, _ in pairs)
                right_ss = math.fsum((y - right_mean) ** 2 for _, y in pairs)
                denominator = math.sqrt(left_ss * right_ss)
                if denominator <= 0.0:
                    continue
                result = cross / denominator
            output[row, positions[end]] = result
    return output


def _evaluate_rational_pair(
    operator: str,
    left: np.ndarray,
    right: np.ndarray,
    window: int,
    min_periods: int,
    observation_mask: np.ndarray,
) -> np.ndarray:
    output = np.full(left.shape, np.nan, dtype=np.float64)
    required = max(min_periods, 2)
    for row in range(left.shape[0]):
        positions = np.flatnonzero(observation_mask[row])
        left_history = left[row, positions]
        right_history = right[row, positions]
        for end in range(positions.size):
            start = max(0, end + 1 - window)
            pairs = [
                (Fraction.from_float(float(x)), Fraction.from_float(float(y)))
                for x, y in zip(
                    left_history[start : end + 1],
                    right_history[start : end + 1],
                    strict=True,
                )
                if np.isfinite(x) and np.isfinite(y)
            ]
            if len(pairs) < required:
                continue
            left_mean = sum((x for x, _ in pairs), Fraction()) / len(pairs)
            right_mean = sum((y for _, y in pairs), Fraction()) / len(pairs)
            cross = sum(
                ((x - left_mean) * (y - right_mean) for x, y in pairs),
                Fraction(),
            )
            if operator == "TS_COVARIANCE":
                result = float(cross / (len(pairs) - 1))
            else:
                left_ss = sum(((x - left_mean) ** 2 for x, _ in pairs), Fraction())
                right_ss = sum(((y - right_mean) ** 2 for _, y in pairs), Fraction())
                denominator = math.sqrt(float(left_ss * right_ss))
                if denominator <= 0.0:
                    continue
                result = float(cross) / denominator
            output[row, positions[end]] = result
    return output


def observation_mask_from(metadata: Mapping[str, object], shape: tuple[int, int]) -> np.ndarray:
    value = metadata.get("observation_mask")
    if value is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(value, dtype=bool)
    if mask.shape != shape:
        raise ValueError(f"observation_mask has shape {mask.shape}, expected {shape}.")
    return mask


def positive_integer_argument(value: object, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{label} must be a positive integer, got {value!r}.")
    return int(value)
