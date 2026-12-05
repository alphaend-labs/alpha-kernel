from __future__ import annotations

from dataclasses import replace
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from factor_kernel.factors import (
    DEFAULT_OPERATOR_REGISTRY,
    FactorRunSpec,
    OperatorMissingSemantics,
    OperatorRegistry,
    RecursiveMissingSemantics,
    RollingDropMissingSemantics,
    RollingPropagateMissingSemantics,
    evaluate_factor_expression,
)
from factor_kernel.factors.expr.execution_plan import build_execution_plan
from factor_kernel.semantics import (
    CANONICAL_DAILY_V1,
    STRICT_WINDOW_DAILY_V1,
    FactorEvaluationPolicy,
)

# Verifies SPEC-0005; see specs/SPEC-0005-factor-evaluation-policy.md
pytestmark = pytest.mark.spec("SPEC-0005")

# Keep the probe window above every declared min_window (currently 4).
_WINDOW = 8
_PROBE_INDEX = 20
_BACKENDS = ("pandas", "numpy")
_DIRECT_TEMPORAL_PRIMITIVES = tuple(
    name for name, spec in DEFAULT_OPERATOR_REGISTRY.items() if spec.missing_semantics is not None
)
_MISSING_SEMANTICS_ALIASES = tuple(
    name
    for name, spec in DEFAULT_OPERATOR_REGISTRY.items()
    if spec.missing_semantics_source is not None
)
_MutationOutcome = Literal["execute", "reject"]
_EXPECTED_DEFAULT_CONTRACT_ROUTES = {
    "qlib": frozenset(
        {
            "EMA",
            "MEAN",
            "STD",
            "SUM",
            "TS_CORR",
            "TS_COVARIANCE",
            "TS_KURT",
            "TS_MAD",
            "TS_MAX",
            "TS_MEAN",
            "TS_MIN",
            "TS_QUANTILE",
            "TS_RANK",
            "TS_RESI",
            "TS_RSQUARE",
            "TS_SKEW",
            "TS_SLOPE",
            "TS_STD",
            "TS_SUM",
            "TS_VAR",
            "VAR",
            "WMA",
        }
    ),
    "frame": frozenset(
        {
            "DECAY_LINEAR",
            "REGRESI",
            "REGRESSION_BETA",
            "REGRESSION_BETA_SEQUENCE",
            "REGRESSION_RESIDUAL_SEQUENCE",
            "RMA",
            "SMA",
            "SMA_EWM_ADJUSTED",
            "TS_ARGMAX",
            "TS_ARGMIN",
            "TS_ARGMAX_FROM_START",
            "TS_ARGMIN_FROM_START",
            "TS_CORR_SEQUENCE",
            "TS_COVARIANCE_SEQUENCE",
            "TS_KURT_BIASED",
            "TS_MAD_MEDIAN",
            "TS_PRODUCT",
            "TS_SKEW_BIASED",
            "WMA_EXP_DECAY",
            "WMA_EXP_DECAY_0P9",
        }
    ),
    "rewrite": frozenset({"TS_MEDIAN", "TS_ZSCORE"}),
}


def _base_values(length: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(length, dtype=np.float64)
    close = 20.0 + 0.07 * x + np.sin(x * 0.71) + 0.013 * (x % 5) ** 2
    opened = 12.0 + 0.04 * x + np.cos(x * 0.43) + 0.017 * (x % 7) ** 2
    return close, opened


def _expression(name: str, *, decay: float = 0.5, force_local: bool = True) -> str:
    spec = DEFAULT_OPERATOR_REGISTRY.require(name)
    series_index = 0
    arguments: list[str] = []
    for kind in spec.argument_kinds:
        if kind == "series":
            field = "$close" if series_index == 0 else "$open"
            # This window-1 identity preserves the field's NaN mask under both
            # policies while forcing mixed expressions through local execution.
            arguments.append(f"WMA_EXP_DECAY({field}, 1, 0.5)" if force_local else field)
            series_index += 1
        elif kind == "window":
            arguments.append(str(_WINDOW))
        elif kind == "quantile":
            arguments.append("0.5")
        elif kind == "decay":
            arguments.append(str(decay))
        elif kind == "smoothing_numerator":
            arguments.append("2")
        elif kind == "sequence_length":
            arguments.append(str(_WINDOW))
        else:  # pragma: no cover - the registry audit below makes additions explicit
            raise AssertionError(f"No probe argument for {name} kind {kind!r}.")
    return f"{name}({', '.join(arguments)})"


def _evaluate(
    name: str,
    close: np.ndarray,
    opened: np.ndarray,
    *,
    backend: str,
    policy: FactorEvaluationPolicy,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
    decay: float = 0.5,
) -> np.ndarray:
    dates = pd.bdate_range("2024-01-02", periods=len(close))
    fields = {"$close": close, "$open": opened}

    def field_evaluator(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        values = fields.get(expression)
        if values is None:
            raise AssertionError(f"Probe unexpectedly delegated {expression!r}.")
        return pd.DataFrame(
            {
                "datetime": dates,
                "instrument": "AAA",
                "value": values,
            }
        )

    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time=str(dates[0].date()),
        end_time=str(dates[-1].date()),
        execution_backend=backend,
        evaluation_policy=policy,
    )
    actual = evaluate_factor_expression(
        _expression(name, decay=decay),
        run_spec,
        registry=registry,
        qlib_evaluator=field_evaluator,
    )
    return actual.set_index("datetime")["value"].reindex(dates).to_numpy(dtype=np.float64)


def _evaluate_with_each_series_gap(
    name: str,
    close: np.ndarray,
    opened: np.ndarray,
    *,
    gap_index: int,
    backend: str,
    policy: FactorEvaluationPolicy,
    registry: OperatorRegistry,
) -> tuple[np.ndarray, ...]:
    series_count = DEFAULT_OPERATOR_REGISTRY.require(name).argument_kinds.count("series")
    assert 1 <= series_count <= 2, f"{name} probe only supports one or two series inputs"
    outputs: list[np.ndarray] = []
    for series_index in range(series_count):
        gapped_close = close.copy()
        gapped_opened = opened.copy()
        target = gapped_close if series_index == 0 else gapped_opened
        target[gap_index] = np.nan
        outputs.append(
            _evaluate(
                name,
                gapped_close,
                gapped_opened,
                backend=backend,
                policy=policy,
                registry=registry,
            )
        )
    return tuple(outputs)


def _uniform_missing_observation(
    name: str,
    label: str,
    outputs: tuple[np.ndarray, ...],
) -> bool:
    observations = tuple(np.isnan(output[_PROBE_INDEX]) for output in outputs)
    if len(set(observations)) != 1:
        raise AssertionError(f"{name} {label} behavior differs by series input: {observations}")
    return observations[0]


def _observe_rolling_semantics(
    name: str,
    *,
    backend: str,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
) -> RollingDropMissingSemantics | RollingPropagateMissingSemantics:
    clean_close, opened = _base_values(40)
    clean = _evaluate(
        name,
        clean_close,
        opened,
        backend=backend,
        policy=CANONICAL_DAILY_V1,
        registry=registry,
    )
    assert np.isfinite(clean[_PROBE_INDEX]), f"{name} probe baseline is not observable"

    member_outputs = _evaluate_with_each_series_gap(
        name,
        clean_close,
        opened,
        gap_index=_PROBE_INDEX - 1,
        backend=backend,
        policy=CANONICAL_DAILY_V1,
        registry=registry,
    )
    if _uniform_missing_observation(name, "member-gap", member_outputs):
        return RollingPropagateMissingSemantics()

    current_outputs = _evaluate_with_each_series_gap(
        name,
        clean_close,
        opened,
        gap_index=_PROBE_INDEX,
        backend=backend,
        policy=CANONICAL_DAILY_V1,
        registry=registry,
    )
    output = (
        "require_current"
        if _uniform_missing_observation(name, "current-gap", current_outputs)
        else "emit_reduction"
    )

    # Under strict min-periods, a factual-row clock loses one valid member until
    # the gap leaves the fixed-width window. Comparing values across a compressed
    # sequence is not reliable for extrema, rank, correlation, or arg-extrema.
    strict_outputs = _evaluate_with_each_series_gap(
        name,
        clean_close,
        opened,
        gap_index=_PROBE_INDEX - 1,
        backend=backend,
        policy=STRICT_WINDOW_DAILY_V1,
        registry=registry,
    )
    clock = (
        "factual_rows"
        if _uniform_missing_observation(name, "strict member-gap", strict_outputs)
        else "valid_observations"
    )
    return RollingDropMissingSemantics(clock=clock, output=output)


def _recursive_gap_case(gap_length: int) -> tuple[np.ndarray, np.ndarray]:
    # Both cases carry the same observed sequence; only elapsed missing rows vary.
    close, opened = _base_values(18)
    close = np.concatenate([close, np.full(gap_length, np.nan), [43.0]])
    opened = np.concatenate([opened, np.full(gap_length, np.nan), [31.0]])
    return close, opened


def _observe_recursive_semantics(
    name: str,
    *,
    backend: str,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
) -> RecursiveMissingSemantics:
    close, opened = _base_values(32)
    current_gap = close.copy()
    current_gap[_PROBE_INDEX] = np.nan
    current_output = _evaluate(
        name,
        current_gap,
        opened,
        backend=backend,
        policy=CANONICAL_DAILY_V1,
        registry=registry,
    )
    output = "mask" if np.isnan(current_output[_PROBE_INDEX]) else "emit_state"

    short_close, short_open = _recursive_gap_case(1)
    long_close, long_open = _recursive_gap_case(4)
    short_output = _evaluate(
        name,
        short_close,
        short_open,
        backend=backend,
        policy=CANONICAL_DAILY_V1,
        registry=registry,
    )[-1]
    long_output = _evaluate(
        name,
        long_close,
        long_open,
        backend=backend,
        policy=CANONICAL_DAILY_V1,
        registry=registry,
    )[-1]
    assert np.isfinite(short_output) and np.isfinite(long_output), (
        f"{name} transition probe is not observable"
    )
    transition = (
        "hold" if np.isclose(short_output, long_output, rtol=1e-12, atol=1e-12) else "decay"
    )

    prefix_close, prefix_open = _base_values(18)
    eligibility_close = np.concatenate([prefix_close, np.full(_WINDOW + 2, np.nan), [41.0]])
    eligibility_open = np.concatenate([prefix_open, np.full(_WINDOW + 2, np.nan), [29.0]])
    eligibility_output = _evaluate(
        name,
        eligibility_close,
        eligibility_open,
        backend=backend,
        policy=STRICT_WINDOW_DAILY_V1,
        registry=registry,
    )[-1]
    eligibility = "cumulative_valid" if np.isfinite(eligibility_output) else "rolling_valid"
    return RecursiveMissingSemantics(
        transition=transition,
        output=output,
        eligibility=eligibility,
    )


def _observe_missing_semantics(
    name: str,
    *,
    backend: str,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
) -> OperatorMissingSemantics:
    spec = registry.require(name)
    if spec.window_semantics == "rolling":
        return _observe_rolling_semantics(name, backend=backend, registry=registry)
    if spec.window_semantics == "recursive":
        return _observe_recursive_semantics(name, backend=backend, registry=registry)
    raise AssertionError(f"{name} is not a temporal primitive")


def _assert_declared_semantics_match_behavior(
    name: str,
    *,
    backend: str,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
) -> None:
    observed = _observe_missing_semantics(name, backend=backend, registry=registry)
    declared = registry.require(name).missing_semantics
    assert observed == declared, f"{name}: observed {observed!r}, declared {declared!r}"


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("name", _DIRECT_TEMPORAL_PRIMITIVES)
def test_declared_missing_semantics_match_observed_behavior(
    name: str,
    backend: str,
) -> None:
    _assert_declared_semantics_match_behavior(name, backend=backend)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("policy", [CANONICAL_DAILY_V1, STRICT_WINDOW_DAILY_V1])
@pytest.mark.parametrize("alias", _MISSING_SEMANTICS_ALIASES)
def test_missing_semantics_alias_matches_its_source(
    alias: str,
    policy: FactorEvaluationPolicy,
    backend: str,
) -> None:
    alias_spec = DEFAULT_OPERATOR_REGISTRY.require(alias)
    assert alias_spec.missing_semantics_source is not None
    close, opened = _base_values(40)
    close[19:21] = np.nan
    decay = 0.9 if alias == "WMA_EXP_DECAY_0P9" else 0.5

    alias_output = _evaluate(
        alias,
        close,
        opened,
        backend=backend,
        policy=policy,
        decay=decay,
    )
    source_output = _evaluate(
        alias_spec.missing_semantics_source,
        close,
        opened,
        backend=backend,
        policy=policy,
        decay=decay,
    )

    np.testing.assert_array_equal(np.isnan(alias_output), np.isnan(source_output))
    np.testing.assert_allclose(
        alias_output,
        source_output,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_missing_semantics_default_route_inventory() -> None:
    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-02",
        end_time="2024-02-29",
    )
    actual: dict[str, set[str]] = {}
    for name, _ in DEFAULT_OPERATOR_REGISTRY.items():
        if DEFAULT_OPERATOR_REGISTRY.resolve_missing_semantics(name) is None:
            continue
        plan = build_execution_plan(_expression(name, force_local=False)).resolve(run_spec)
        actual.setdefault(plan.root.self_route, set()).add(name)

    assert {route: frozenset(names) for route, names in actual.items()} == (
        _EXPECTED_DEFAULT_CONTRACT_ROUTES
    )


def _single_axis_missing_semantics_mutations() -> tuple[
    tuple[str, str, OperatorMissingSemantics, _MutationOutcome], ...
]:
    mutations: list[tuple[str, str, OperatorMissingSemantics, _MutationOutcome]] = []
    for name in _DIRECT_TEMPORAL_PRIMITIVES:
        declaration = DEFAULT_OPERATOR_REGISTRY.require(name).missing_semantics
        if isinstance(declaration, RollingDropMissingSemantics):
            mutations.extend(
                [
                    (
                        name,
                        "clock",
                        replace(
                            declaration,
                            clock=(
                                "valid_observations"
                                if declaration.clock == "factual_rows"
                                else "factual_rows"
                            ),
                        ),
                        "reject",
                    ),
                    (
                        name,
                        "output",
                        replace(
                            declaration,
                            output=(
                                "require_current"
                                if declaration.output == "emit_reduction"
                                else "emit_reduction"
                            ),
                        ),
                        "execute" if declaration.output == "emit_reduction" else "reject",
                    ),
                    (name, "members", RollingPropagateMissingSemantics(), "reject"),
                ]
            )
        elif isinstance(declaration, RollingPropagateMissingSemantics):
            mutations.append(
                (
                    name,
                    "members",
                    RollingDropMissingSemantics(
                        clock="factual_rows",
                        output="emit_reduction",
                    ),
                    "reject",
                )
            )
        elif isinstance(declaration, RecursiveMissingSemantics):
            mutations.extend(
                [
                    (
                        name,
                        "transition",
                        replace(
                            declaration,
                            transition="decay" if declaration.transition == "hold" else "hold",
                        ),
                        "reject",
                    ),
                    (
                        name,
                        "output",
                        replace(
                            declaration,
                            output="emit_state" if declaration.output == "mask" else "mask",
                        ),
                        "reject",
                    ),
                    (
                        name,
                        "eligibility",
                        replace(
                            declaration,
                            eligibility=(
                                "cumulative_valid"
                                if declaration.eligibility == "rolling_valid"
                                else "rolling_valid"
                            ),
                        ),
                        "reject",
                    ),
                ]
            )
        else:  # pragma: no cover - direct declarations are audited at import
            raise AssertionError(f"No mutation strategy for {name}: {declaration!r}")
    return tuple(mutations)


_MISSING_SEMANTICS_MUTATIONS = _single_axis_missing_semantics_mutations()


def test_single_axis_mutation_outcome_inventory() -> None:
    assert len(_MISSING_SEMANTICS_MUTATIONS) == 117
    executed = [
        (axis, declaration)
        for _, axis, declaration, outcome in _MISSING_SEMANTICS_MUTATIONS
        if outcome == "execute"
    ]
    assert len(executed) == 30
    assert all(
        axis == "output"
        and isinstance(declaration, RollingDropMissingSemantics)
        and declaration.output == "require_current"
        for axis, declaration in executed
    )
    rejected_by_axis = {
        axis: sum(
            outcome == "reject" and mutation_axis == axis
            for _, mutation_axis, _, outcome in _MISSING_SEMANTICS_MUTATIONS
        )
        for axis in ("members", "clock", "output", "transition", "eligibility")
    }
    assert rejected_by_axis == {
        "members": 35,
        "clock": 35,
        "output": 9,
        "transition": 4,
        "eligibility": 4,
    }


@pytest.mark.parametrize(
    ("name", "axis", "wrong_declaration", "expected_outcome"),
    _MISSING_SEMANTICS_MUTATIONS,
)
def test_runtime_consumes_or_rejects_every_declared_semantic_axis(
    name: str,
    axis: str,
    wrong_declaration: OperatorMissingSemantics,
    expected_outcome: _MutationOutcome,
) -> None:
    mutated_registry = OperatorRegistry(
        replace(spec, missing_semantics=wrong_declaration) if spec.name == name else spec
        for _, spec in DEFAULT_OPERATOR_REGISTRY.items()
    )

    if expected_outcome == "execute":
        _assert_declared_semantics_match_behavior(
            name,
            backend="pandas",
            registry=mutated_registry,
        )
        return

    assert expected_outcome == "reject"
    with pytest.raises(RuntimeError, match=rf"^{name}:"):
        _assert_declared_semantics_match_behavior(
            name,
            backend="pandas",
            registry=mutated_registry,
        )


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("name", ["TS_MEAN", "MEAN"])
def test_runtime_applies_supported_require_current_contract(
    name: str,
    backend: str,
) -> None:
    replacement = RollingDropMissingSemantics(
        clock="factual_rows",
        output="require_current",
    )
    mutated_registry = OperatorRegistry(
        replace(spec, missing_semantics=replacement) if spec.name == "TS_MEAN" else spec
        for _, spec in DEFAULT_OPERATOR_REGISTRY.items()
    )
    close, opened = _base_values(40)
    close[_PROBE_INDEX] = np.nan

    default_output = _evaluate(
        name,
        close,
        opened,
        backend=backend,
        policy=CANONICAL_DAILY_V1,
    )
    mutated_output = _evaluate(
        name,
        close,
        opened,
        backend=backend,
        policy=CANONICAL_DAILY_V1,
        registry=mutated_registry,
    )

    assert np.isfinite(default_output[_PROBE_INDEX])
    assert np.isnan(mutated_output[_PROBE_INDEX])


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("name", ["TS_CORR", "TS_COVARIANCE"])
@pytest.mark.parametrize("missing_series", [0, 1])
def test_pair_rolling_require_current_masks_every_series_input(
    name: str,
    backend: str,
    missing_series: int,
) -> None:
    replacement = RollingDropMissingSemantics(
        clock="factual_rows",
        output="require_current",
    )
    mutated_registry = OperatorRegistry(
        replace(spec, missing_semantics=replacement) if spec.name == name else spec
        for _, spec in DEFAULT_OPERATOR_REGISTRY.items()
    )
    close, opened = _base_values(40)
    target = close if missing_series == 0 else opened
    target[_PROBE_INDEX] = np.nan

    default_output = _evaluate(
        name,
        close,
        opened,
        backend=backend,
        policy=CANONICAL_DAILY_V1,
    )
    mutated_output = _evaluate(
        name,
        close,
        opened,
        backend=backend,
        policy=CANONICAL_DAILY_V1,
        registry=mutated_registry,
    )

    assert np.isfinite(default_output[_PROBE_INDEX])
    assert np.isnan(mutated_output[_PROBE_INDEX])
