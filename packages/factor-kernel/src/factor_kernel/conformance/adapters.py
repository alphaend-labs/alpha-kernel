"""Reusable adapters for running the factor evaluator through the harness.

These adapters live next to the benchmark harness rather than in production
evaluator code.  They make the pandas/numpy comparison used by the matrix
benchmarks reproducible while keeping the data provider and optional Qlib
boundary injectable through ``FactorCase.context``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from factor_kernel.factors import FactorRunSpec, evaluate_factor_expression

from .matrix_harness import FactorCase, OperatorCase
from .reference_oracles import observation_mask_from, positive_integer_argument

FactorExpressionEvaluator = Callable[..., pd.DataFrame]
_PAIR_ROLLING_OPERATORS = frozenset({"TS_CORR", "TS_COVARIANCE"})
_MOMENT_ROLLING_OPERATORS = frozenset({"TS_SKEW", "TS_KURT", "TS_SKEW_BIASED", "TS_KURT_BIASED"})
# pandas has rolling skewness and kurtosis only in their bias-corrected forms.
_PANDAS_MOMENT_METHODS = {"TS_SKEW": "skew", "TS_KURT": "kurt"}


@dataclass(frozen=True)
class FactorExecutionAdapter:
    """Run one expression evaluator with a selected numeric backend.

    A case must provide a :class:`~factor_kernel.factors.FactorRunSpec` under
    ``context["run_spec"]``.  Optional keyword arguments for the evaluator,
    most commonly an in-memory ``qlib_evaluator`` fixture, can be supplied
    under ``context["evaluator_kwargs"]``.  The context is shared by the
    harness, so the evaluator and its referenced data must be read-only.
    """

    name: str
    execution_backend: str
    evaluator: FactorExpressionEvaluator = evaluate_factor_expression

    def evaluate_factor(self, case: FactorCase) -> pd.DataFrame:
        run_spec = case.context.get("run_spec")
        if not isinstance(run_spec, FactorRunSpec):
            raise ValueError(
                f"FactorCase.context['run_spec'] must be a FactorRunSpec for {self.name!r} adapter."
            )
        evaluator_kwargs = case.context.get("evaluator_kwargs", {})
        if not isinstance(evaluator_kwargs, Mapping):
            raise ValueError("FactorCase.context['evaluator_kwargs'] must be a mapping.")
        resolved_spec = replace(run_spec, execution_backend=self.execution_backend)
        return self.evaluator(case.expression, resolved_spec, **dict(evaluator_kwargs))


class PandasFactorAdapter(FactorExecutionAdapter):
    """Concrete adapter for the frame/pandas execution path."""

    def __init__(
        self,
        *,
        evaluator: FactorExpressionEvaluator = evaluate_factor_expression,
        name: str = "pandas",
    ) -> None:
        super().__init__(name=name, execution_backend="pandas", evaluator=evaluator)


class NumpyFactorAdapter(FactorExecutionAdapter):
    """Concrete adapter for the matrix/numpy execution path."""

    def __init__(
        self,
        *,
        evaluator: FactorExpressionEvaluator = evaluate_factor_expression,
        name: str = "numpy",
    ) -> None:
        super().__init__(name=name, execution_backend="numpy", evaluator=evaluator)


__all__ = [
    "FactorExecutionAdapter",
    "MatrixRollingOperatorAdapter",
    "NumpyFactorAdapter",
    "PandasFactorAdapter",
    "PandasRollingOperatorAdapter",
    "RollingOperatorAdapter",
]


@dataclass(frozen=True)
class RollingOperatorAdapter:
    """Drive one rolling-moment implementation through the operator harness.

    The reference oracles in :mod:`factor_kernel.conformance.reference_oracles`
    are operator-level, but every production adapter here was factor-level, so
    nothing connected an oracle to the kernel it is supposed to arbitrate.
    This adapter closes that gap: it accepts the same ``OperatorCase`` shape the
    oracles accept -- unary ``args=(values, window)`` or pair
    ``args=(left, right, window)``, ``kwargs['min_periods']`` and an optional
    ``metadata['observation_mask']`` -- so a candidate and an oracle can be
    swapped without rewriting the fixture.
    """

    name: str
    _OPERATORS = frozenset({"TS_MEAN", "TS_SUM", "TS_VAR", "TS_STD", "TS_ZSCORE"})

    def _unpack(self, case: OperatorCase) -> tuple[np.ndarray, int, int, np.ndarray]:
        if case.operator not in self._OPERATORS:
            raise ValueError(
                f"{self.name} does not implement operator {case.operator!r}; "
                f"supported={sorted(self._OPERATORS)!r}."
            )
        if len(case.args) < 2:
            raise ValueError("rolling operator cases require args=(values, window).")
        values = np.asarray(case.args[0], dtype=np.float64)
        if values.ndim != 2:
            raise ValueError(f"values must be a 2-D matrix, got shape {values.shape}.")
        # Use the oracles' own argument validation rather than a local ``int()``.
        # ``int()`` silently accepts 2.5, True and "20"; the oracle rejects them.
        # A candidate that accepts a case its oracle refuses is not swappable
        # with it, which is the whole contract this adapter advertises.
        window = positive_integer_argument(case.args[1], label="window")
        min_periods = positive_integer_argument(
            case.kwargs.get("min_periods", window), label="min_periods"
        )
        if min_periods > window:
            raise ValueError("min_periods must not exceed window.")
        observation = observation_mask_from(case.metadata, values.shape)
        return values, window, min_periods, observation

    def _unpack_pair(
        self, case: OperatorCase
    ) -> tuple[np.ndarray, np.ndarray, int, int, np.ndarray]:
        if case.operator not in self._OPERATORS:
            raise ValueError(
                f"{self.name} does not implement operator {case.operator!r}; "
                f"supported={sorted(self._OPERATORS)!r}."
            )
        if len(case.args) < 3:
            raise ValueError("pair rolling cases require args=(left, right, window).")
        left = np.asarray(case.args[0], dtype=np.float64)
        right = np.asarray(case.args[1], dtype=np.float64)
        if left.ndim != 2:
            raise ValueError(f"values must be a 2-D matrix, got shape {left.shape}.")
        if right.shape != left.shape:
            raise ValueError(
                f"pair values must have the same shape, got {left.shape} and {right.shape}."
            )
        window = positive_integer_argument(case.args[2], label="window")
        min_periods = positive_integer_argument(
            case.kwargs.get("min_periods", window), label="min_periods"
        )
        if min_periods > window:
            raise ValueError("min_periods must not exceed window.")
        observation = observation_mask_from(case.metadata, left.shape)
        return left, right, window, min_periods, observation

    def evaluate_operator(self, case: OperatorCase) -> np.ndarray:  # pragma: no cover - overridden
        raise NotImplementedError


class MatrixRollingOperatorAdapter(RollingOperatorAdapter):
    """Candidate adapter for the production matrix rolling kernels."""

    _OPERATORS = RollingOperatorAdapter._OPERATORS | _MOMENT_ROLLING_OPERATORS

    def __init__(self, *, name: str = "matrix-rolling-kernel") -> None:
        super().__init__(name=name)

    def evaluate_operator(self, case: OperatorCase) -> np.ndarray:
        from factor_kernel.factors.expr.matrix_materializer import (
            matrix_rolling_kurt,
            matrix_rolling_kurt_biased,
            matrix_rolling_mean,
            matrix_rolling_skew,
            matrix_rolling_skew_biased,
            matrix_rolling_std,
            matrix_rolling_sum,
            matrix_rolling_var,
            matrix_rolling_zscore,
        )
        from factor_kernel.factors.panel import PanelDomain, PanelValue

        values, window, min_periods, observation = self._unpack(case)
        # Build the value contract the kernels actually declare.  Going through
        # FixedPanel + ObservedPanelValue used to be the only way to reach them,
        # but ObservedPanelValue is not a PanelValue -- it only satisfied the
        # kernels by exposing the same attribute names, so the annotation was
        # being met by duck typing rather than by type.  FixedPanel was never
        # needed here either: it models a raw field panel, while this fixture
        # carries one expression value.
        domain = PanelDomain(
            dates=pd.bdate_range("2024-01-02", periods=values.shape[1]),
            instruments=pd.Index([f"S{row}" for row in range(values.shape[0])]),
            observation_mask=observation,
        )
        source = PanelValue(domain, values)
        materializer = {
            "TS_MEAN": matrix_rolling_mean,
            "TS_SUM": matrix_rolling_sum,
            "TS_VAR": matrix_rolling_var,
            "TS_STD": matrix_rolling_std,
            "TS_ZSCORE": matrix_rolling_zscore,
            "TS_SKEW": matrix_rolling_skew,
            "TS_KURT": matrix_rolling_kurt,
            "TS_SKEW_BIASED": matrix_rolling_skew_biased,
            "TS_KURT_BIASED": matrix_rolling_kurt_biased,
        }[case.operator]
        return materializer(source, window, min_periods=min_periods).values


class PandasRollingOperatorAdapter(RollingOperatorAdapter):
    """pandas rolling reference, kept so a report can quantify its own error.

    SPEC-0005 requires an ill-conditioned fixture to be adjudicated by exact
    arithmetic *and* to still report the pandas error, so that a reader can see
    why the pandas gate fails rather than being told to trust a new oracle.
    """

    _OPERATORS = (
        RollingOperatorAdapter._OPERATORS
        | _PAIR_ROLLING_OPERATORS
        | frozenset(_PANDAS_MOMENT_METHODS)
    )

    def __init__(self, *, name: str = "pandas-rolling") -> None:
        super().__init__(name=name)

    def evaluate_operator(self, case: OperatorCase) -> np.ndarray:
        if case.operator in _PAIR_ROLLING_OPERATORS:
            left, right, window, min_periods, observation = self._unpack_pair(case)
            out = np.full(left.shape, np.nan, dtype=np.float64)
            for row in range(left.shape[0]):
                positions = np.flatnonzero(observation[row])
                if positions.size == 0:
                    continue
                left_history = pd.Series(left[row, positions], dtype="float64")
                right_history = pd.Series(right[row, positions], dtype="float64")
                rolling = left_history.rolling(window, min_periods=min_periods)
                if case.operator == "TS_CORR":
                    computed = rolling.corr(right_history)
                else:
                    computed = rolling.cov(right_history)
                out[row, positions] = computed.to_numpy()
            return out

        values, window, min_periods, observation = self._unpack(case)
        out = np.full(values.shape, np.nan, dtype=np.float64)
        for row in range(values.shape[0]):
            positions = np.flatnonzero(observation[row])
            if positions.size == 0:
                continue
            history = pd.Series(values[row, positions], dtype="float64")
            rolling = history.rolling(window, min_periods=min_periods)
            if case.operator == "TS_SUM":
                computed = rolling.sum()
            elif case.operator == "TS_MEAN":
                computed = rolling.mean()
            elif case.operator == "TS_VAR":
                computed = rolling.var()
            elif case.operator == "TS_STD":
                computed = rolling.std()
            elif case.operator in _PANDAS_MOMENT_METHODS:
                computed = getattr(rolling, _PANDAS_MOMENT_METHODS[case.operator])()
            else:
                computed = (history - rolling.mean()) / rolling.std()
            out[row, positions] = computed.to_numpy()
        return out
