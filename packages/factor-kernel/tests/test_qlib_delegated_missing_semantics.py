from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from qlib.data import ops as qlib_ops
from qlib.data._libs.rolling import rolling_resi, rolling_rsquare, rolling_slope

from factor_kernel.factors import (
    DEFAULT_OPERATOR_REGISTRY,
    FactorRunSpec,
    OperatorRegistry,
    RollingDropMissingSemantics,
)
from factor_kernel.factors.expr import evaluator as evaluator_module
from factor_kernel.factors.expr.capabilities import (
    QLIB_DELEGATED_MISSING_SEMANTICS_CAPABILITIES,
    qlib_delegated_missing_semantics_capability_for,
)
from factor_kernel.factors.expr.execution_plan import build_execution_plan
from factor_kernel.factors.expr.matrix_materializer import _rolling_regression_values
from factor_kernel.semantics import CANONICAL_DAILY_V1

# Verifies SPEC-0005; see specs/SPEC-0005-factor-evaluation-policy.md
pytestmark = pytest.mark.spec("SPEC-0005")

_WINDOW = 8
_GAP_INDEX = 21
_PROBE_INDEX = 26
_TEMPORAL_QLIB_OPERATORS = tuple(
    name
    for name, spec in DEFAULT_OPERATOR_REGISTRY.items()
    if spec.backend == "qlib"
    and DEFAULT_OPERATOR_REGISTRY.resolve_missing_semantics(name) is not None
)
_ROLLING_QLIB_IMPLEMENTATIONS = tuple(
    sorted(
        qlib_operator
        for capability in QLIB_DELEGATED_MISSING_SEMANTICS_CAPABILITIES
        for qlib_operator in capability.qlib_operators
        if qlib_operator != "EMA"
    )
)


class _StaticFeature(qlib_ops.Expression):
    def __init__(self, values: np.ndarray) -> None:
        self._values = pd.Series(values, dtype=np.float64)

    def load(self, *_args: object) -> pd.Series:
        return self._values.copy()

    def _load_internal(self, *_args: object) -> pd.Series:
        return self._values.copy()

    def get_longest_back_rolling(self) -> int:
        return 0

    def get_extended_window_size(self) -> tuple[int, int]:
        return 0, 0


def _run_spec() -> FactorRunSpec:
    return FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-02",
        end_time="2024-03-29",
        evaluation_policy=CANONICAL_DAILY_V1,
    )


def _expression(name: str) -> str:
    spec = DEFAULT_OPERATOR_REGISTRY.require(name)
    series_index = 0
    arguments: list[str] = []
    for kind in spec.argument_kinds:
        if kind == "series":
            arguments.append("$close" if series_index == 0 else "$open")
            series_index += 1
        elif kind == "window":
            arguments.append(str(_WINDOW))
        elif kind == "quantile":
            arguments.append("0.5")
        else:  # pragma: no cover - the registry inventory makes additions explicit
            raise AssertionError(f"No delegated probe argument for {name} kind {kind!r}.")
    return f"{name}({', '.join(arguments)})"


def _base_values() -> tuple[np.ndarray, np.ndarray]:
    positions = np.arange(30, dtype=np.float64)
    left = 10.0 + np.sin(positions * 0.41) + positions * 0.17
    right = 5.0 + np.cos(positions * 0.27) + positions * 0.09
    return left, right


@pytest.mark.parametrize(
    ("operation", "qlib_kernel"),
    [
        ("beta", rolling_slope),
        ("rsquare", rolling_rsquare),
        ("residual", rolling_resi),
    ],
)
@pytest.mark.parametrize("window", [2, 5, 10])
def test_matrix_regression_matches_qlib_kernel(
    operation: str,
    qlib_kernel: object,
    window: int,
) -> None:
    rng = np.random.default_rng(225)
    dense = rng.normal(size=48)
    gapped = dense.copy()
    gapped[[3, 11, 27, 39]] = np.nan
    leading = dense.copy()
    leading[:4] = np.nan
    near_constant = 10.0 + np.arange(48, dtype=np.float64) * 1e-6
    trend_with_gaps = 2.0 + np.arange(48, dtype=np.float64) * 0.25
    trend_with_gaps[[7, 18, 31]] = np.nan
    constant = np.full(48, 3.0)

    for values in (dense, gapped, leading, near_constant, trend_with_gaps, constant):
        expected = np.asarray(qlib_kernel(values, window), dtype=np.float64)
        if operation == "rsquare":
            rolling_std = pd.Series(values).rolling(window, min_periods=1).std()
            expected = pd.Series(expected).mask(np.isclose(rolling_std, 0.0, atol=2e-5)).to_numpy()
        expected[~np.isfinite(expected)] = np.nan
        actual = _rolling_regression_values(
            values[None, :],
            None,
            window,
            min_periods=2,
            operation=operation,
        )[0]

        np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11, equal_nan=True)


def _evaluate_qlib_rolling(
    qlib_operator: str,
    left: np.ndarray,
    right: np.ndarray,
) -> pd.Series:
    operator_type = getattr(qlib_ops, qlib_operator)
    left_feature = _StaticFeature(left)
    if qlib_operator in {"Corr", "Cov"}:
        operator = operator_type(left_feature, _StaticFeature(right), _WINDOW)
    elif qlib_operator == "Quantile":
        operator = operator_type(left_feature, _WINDOW, 0.5)
    else:
        operator = operator_type(left_feature, _WINDOW)
    return operator._load_internal("TEST", 0, len(left) - 1)


def test_temporal_qlib_routes_are_verified_or_materialized_locally() -> None:
    routes: dict[str, set[str]] = {}
    for name in _TEMPORAL_QLIB_OPERATORS:
        spec = DEFAULT_OPERATOR_REGISTRY.require(name)
        plan = build_execution_plan(_expression(name)).resolve(_run_spec())
        capability = qlib_delegated_missing_semantics_capability_for(spec.qlib_name or "")
        contract_matches = (
            capability is not None and capability.missing_semantics == plan.root.missing_semantics
        )
        expected_route = "qlib" if contract_matches else "frame"

        assert plan.root.self_route == "qlib"
        assert plan.root.runtime_route == expected_route
        routes.setdefault(expected_route, set()).add(name)

    assert routes == {"qlib": set(_TEMPORAL_QLIB_OPERATORS)}


@pytest.mark.parametrize("qlib_operator", _ROLLING_QLIB_IMPLEMENTATIONS)
def test_verified_qlib_rolling_implementations_follow_declared_missing_contract(
    qlib_operator: str,
) -> None:
    capability = qlib_delegated_missing_semantics_capability_for(qlib_operator)
    assert capability is not None
    semantics = capability.missing_semantics
    assert isinstance(semantics, RollingDropMissingSemantics)

    gap_series = (0, 1) if qlib_operator in {"Corr", "Cov"} else (0,)
    for series_index in gap_series:
        left, right = _base_values()
        target = left if series_index == 0 else right
        target[_GAP_INDEX] = np.nan
        result = _evaluate_qlib_rolling(qlib_operator, left, right)

        if semantics.output == "require_current":
            assert np.isnan(result.iloc[_GAP_INDEX])
        else:
            assert np.isfinite(result.iloc[_GAP_INDEX])
        assert np.isfinite(result.iloc[_GAP_INDEX + 1])

        # A valid-observation clock would pull this pre-window value back in after
        # dropping the gap. A factual-row clock must ignore both perturbation
        # directions, which keeps the probe discriminating for Min and Max.
        for perturbation in (-10.0, 10.0):
            changed_left = left.copy()
            changed_right = right.copy()
            changed_target = changed_left if series_index == 0 else changed_right
            changed_target[_PROBE_INDEX - _WINDOW] += perturbation
            changed_result = _evaluate_qlib_rolling(
                qlib_operator,
                changed_left,
                changed_right,
            )
            assert changed_result.iloc[_PROBE_INDEX] == pytest.approx(
                result.iloc[_PROBE_INDEX], rel=1e-8, abs=1e-8
            )


def test_delegated_capability_participates_in_execution_identity() -> None:
    root = build_execution_plan("TS_MEAN($close, 8)").resolve(_run_spec()).root
    assert root.delegated_missing_semantics is not None
    without_capability = replace(root, delegated_missing_semantics=None)

    assert evaluator_module._execution_node_signature(root) != (
        evaluator_module._execution_node_signature(without_capability)
    )
    assert evaluator_module._execution_missing_semantics_contract(root) != (
        evaluator_module._execution_missing_semantics_contract(without_capability)
    )


def test_custom_contract_mismatch_cannot_silently_delegate_to_qlib() -> None:
    replacement = RollingDropMissingSemantics(
        clock="factual_rows",
        output="require_current",
    )
    registry = OperatorRegistry(
        replace(spec, missing_semantics=replacement) if spec.name == "TS_MEAN" else spec
        for _, spec in DEFAULT_OPERATOR_REGISTRY.items()
    )

    plan = build_execution_plan("TS_MEAN($close, 8)", registry=registry).resolve(_run_spec())

    assert plan.root.self_route == "qlib"
    assert plan.root.runtime_route == "frame"
    assert plan.root.runtime_reason_code == "qlib_missing_semantics_capability_mismatch"
