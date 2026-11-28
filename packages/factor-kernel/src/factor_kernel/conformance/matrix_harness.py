"""Pluggable correctness and timing harness for matrix factor implementations.

This module deliberately has no dependency on the expression planner,
materializer, or a concrete backend.  Callers supply two adapters with the
same input contract: a slow/reference implementation and a candidate.  This
keeps production execution code free of benchmark concerns while making the
same harness usable for numpy, torch, or an external oracle.
"""

from __future__ import annotations

import copy
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

_DEFAULT_ATOL = 1e-12
_DEFAULT_RTOL = 1e-10


@dataclass(frozen=True)
class HarnessConfig:
    """Numeric tolerance and timing parameters shared by one harness run."""

    atol: float = _DEFAULT_ATOL
    rtol: float = _DEFAULT_RTOL
    warmup_runs: int = 1
    timed_runs: int = 6

    def __post_init__(self) -> None:
        if self.atol < 0.0 or self.rtol < 0.0:
            raise ValueError("atol and rtol must be non-negative.")
        if self.warmup_runs < 0:
            raise ValueError("warmup_runs must be non-negative.")
        if self.timed_runs < 2 or self.timed_runs % 2:
            raise ValueError("timed_runs must be an even integer of at least two.")


@dataclass(frozen=True)
class OperatorCase:
    """One operator-level fixture supplied to two interchangeable adapters."""

    case_id: str
    operator: str
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FactorCase:
    """One full-expression differential fixture.

    ``context`` is intentionally opaque and shared across adapter calls.  It
    can carry a ``FactorRunSpec``, source-profile declaration, data handle, or
    backend configuration without coupling this package to any one of them.
    Factor adapters must treat it and any referenced handle as read-only.
    """

    factor_id: str
    expression: str
    context: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


class OperatorEvaluationAdapter(Protocol):
    """Adapter protocol for a reference or candidate operator implementation."""

    name: str

    def evaluate_operator(self, case: OperatorCase) -> np.ndarray: ...


class FactorEvaluationAdapter(Protocol):
    """Adapter protocol for a reference or candidate full-expression evaluator."""

    name: str

    def evaluate_factor(self, case: FactorCase) -> pd.DataFrame: ...


@dataclass(frozen=True)
class MatrixComparison:
    """Elementwise comparison, including missing-value agreement."""

    passed: bool
    reference_shape: tuple[int, ...]
    candidate_shape: tuple[int, ...]
    compared_values: int
    numeric_mismatch_count: int
    nan_mismatch_count: int
    nonfinite_mismatch_count: int
    max_abs_error: float | None
    mean_abs_error: float | None
    p99_abs_error: float | None
    max_tolerance_ratio: float | None
    p99_tolerance_ratio: float | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["reference_shape"] = list(self.reference_shape)
        payload["candidate_shape"] = list(self.candidate_shape)
        return payload


@dataclass(frozen=True)
class ValueFrameComparison:
    """Comparison of keyed factor values, independent of row ordering."""

    passed: bool
    reference_rows: int
    candidate_rows: int
    common_rows: int
    reference_only_keys: int
    candidate_only_keys: int
    values: MatrixComparison

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("values")
        payload.update({f"value_{key}": value for key, value in self.values.to_dict().items()})
        return payload


@dataclass(frozen=True)
class TimingStats:
    """Wall-clock timings for one adapter under interleaved sampling."""

    samples_ms: tuple[float, ...]
    p50_ms: float
    min_ms: float
    max_ms: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["samples_ms"] = list(self.samples_ms)
        return payload


@dataclass(frozen=True)
class SpeedComparison:
    """Paired timing record; values above one mean the candidate is faster."""

    reference: TimingStats
    candidate: TimingStats
    p50_speedup: float
    max_speedup: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_p50_ms": self.reference.p50_ms,
            "reference_max_ms": self.reference.max_ms,
            "candidate_p50_ms": self.candidate.p50_ms,
            "candidate_max_ms": self.candidate.max_ms,
            "p50_speedup": self.p50_speedup,
            "max_speedup": self.max_speedup,
        }


@dataclass(frozen=True)
class BackendTimingRecord:
    """Timing and rank for one backend in a multi-backend run."""

    backend: str
    timing: TimingStats | None
    status: str
    rank: int | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "status": self.status,
            "rank": self.rank,
            "error": self.error,
            "timing": self.timing.to_dict() if self.timing is not None else None,
        }


@dataclass(frozen=True)
class PairwiseSpeedComparison:
    """Timing comparison for an unordered backend pair.

    ``p50_speedup`` is ``left_p50 / right_p50``.  Values above one mean that
    the right backend is faster, matching the legacy reference/candidate
    speedup convention.
    """

    left_backend: str
    right_backend: str
    p50_speedup: float
    max_speedup: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OperatorHarnessRecord:
    case_id: str
    operator: str
    reference_adapter: str
    candidate_adapter: str
    status: str
    comparison_status: str
    timing_status: str
    comparison: MatrixComparison | None = None
    speed: SpeedComparison | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "case_id": self.case_id,
            "operator": self.operator,
            "reference_adapter": self.reference_adapter,
            "candidate_adapter": self.candidate_adapter,
            "status": self.status,
            "comparison_status": self.comparison_status,
            "timing_status": self.timing_status,
            "error": self.error,
        }
        if self.comparison is not None:
            payload.update(
                {f"comparison_{key}": value for key, value in self.comparison.to_dict().items()}
            )
        if self.speed is not None:
            payload.update(self.speed.to_dict())
        return payload


@dataclass(frozen=True)
class FactorHarnessRecord:
    factor_id: str
    expression: str
    reference_adapter: str
    candidate_adapter: str
    status: str
    comparison_status: str
    timing_status: str
    comparison: ValueFrameComparison | None = None
    speed: SpeedComparison | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "factor_id": self.factor_id,
            "expression": self.expression,
            "reference_adapter": self.reference_adapter,
            "candidate_adapter": self.candidate_adapter,
            "status": self.status,
            "comparison_status": self.comparison_status,
            "timing_status": self.timing_status,
            "error": self.error,
        }
        if self.comparison is not None:
            payload.update(
                {f"comparison_{key}": value for key, value in self.comparison.to_dict().items()}
            )
        if self.speed is not None:
            payload.update(self.speed.to_dict())
        return payload


@dataclass(frozen=True)
class MultiOperatorHarnessRecord:
    """Conformance and performance result for any number of operator backends."""

    case_id: str
    operator: str
    status: str
    backend_status: Mapping[str, str]
    timing: tuple[BackendTimingRecord, ...]
    speed: tuple[PairwiseSpeedComparison, ...]
    pairwise_comparisons: Mapping[str, MatrixComparison]
    oracle: str | None
    oracle_comparisons: Mapping[str, MatrixComparison]
    errors: Mapping[str, str]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "operator": self.operator,
            "status": self.status,
            "backend_status": dict(self.backend_status),
            "timing": [record.to_dict() for record in self.timing],
            "speed": [record.to_dict() for record in self.speed],
            "pairwise_comparisons": {
                key: value.to_dict() for key, value in self.pairwise_comparisons.items()
            },
            "oracle": self.oracle,
            "oracle_comparisons": {
                key: value.to_dict() for key, value in self.oracle_comparisons.items()
            },
            "errors": dict(self.errors),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class MultiFactorHarnessRecord:
    """Conformance and performance result for any number of factor backends."""

    factor_id: str
    expression: str
    status: str
    backend_status: Mapping[str, str]
    timing: tuple[BackendTimingRecord, ...]
    speed: tuple[PairwiseSpeedComparison, ...]
    pairwise_comparisons: Mapping[str, ValueFrameComparison]
    oracle: str | None
    oracle_comparisons: Mapping[str, ValueFrameComparison]
    errors: Mapping[str, str]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_id": self.factor_id,
            "expression": self.expression,
            "status": self.status,
            "backend_status": dict(self.backend_status),
            "timing": [record.to_dict() for record in self.timing],
            "speed": [record.to_dict() for record in self.speed],
            "pairwise_comparisons": {
                key: value.to_dict() for key, value in self.pairwise_comparisons.items()
            },
            "oracle": self.oracle,
            "oracle_comparisons": {
                key: value.to_dict() for key, value in self.oracle_comparisons.items()
            },
            "errors": dict(self.errors),
            "metadata": dict(self.metadata),
        }


def compare_matrices(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    atol: float = _DEFAULT_ATOL,
    rtol: float = _DEFAULT_RTOL,
) -> MatrixComparison:
    """Compare two matrices without silently accepting missing-value drift."""
    ref = np.asarray(reference, dtype=np.float64)
    got = np.asarray(candidate, dtype=np.float64)
    if ref.shape != got.shape:
        return MatrixComparison(
            passed=False,
            reference_shape=ref.shape,
            candidate_shape=got.shape,
            compared_values=0,
            numeric_mismatch_count=0,
            nan_mismatch_count=0,
            nonfinite_mismatch_count=0,
            max_abs_error=None,
            mean_abs_error=None,
            p99_abs_error=None,
            max_tolerance_ratio=None,
            p99_tolerance_ratio=None,
        )

    ref_nan, got_nan = np.isnan(ref), np.isnan(got)
    nan_mismatch = ref_nan ^ got_nan
    finite_pair = np.isfinite(ref) & np.isfinite(got)
    equal_inf = (np.isposinf(ref) & np.isposinf(got)) | (np.isneginf(ref) & np.isneginf(got))
    # Keep NaN drift separate from infinite-value drift in the report: a NaN
    # versus finite cell belongs only to ``nan_mismatch_count``.
    nonfinite_mismatch = ~(finite_pair | (ref_nan & got_nan) | equal_inf | nan_mismatch)
    errors = np.abs(ref[finite_pair] - got[finite_pair])
    numeric_mismatch = finite_pair & ~np.isclose(ref, got, atol=atol, rtol=rtol, equal_nan=False)
    allowed_error = atol + rtol * np.abs(got[finite_pair])
    tolerance_ratio = np.divide(
        errors,
        allowed_error,
        out=np.zeros_like(errors),
        where=allowed_error > 0.0,
    )
    tolerance_ratio[(allowed_error == 0.0) & (errors > 0.0)] = np.inf
    return MatrixComparison(
        passed=not (nan_mismatch.any() or nonfinite_mismatch.any() or numeric_mismatch.any()),
        reference_shape=ref.shape,
        candidate_shape=got.shape,
        compared_values=int(finite_pair.sum()),
        numeric_mismatch_count=int(numeric_mismatch.sum()),
        nan_mismatch_count=int(nan_mismatch.sum()),
        nonfinite_mismatch_count=int(nonfinite_mismatch.sum()),
        max_abs_error=float(errors.max()) if errors.size else None,
        mean_abs_error=float(errors.mean()) if errors.size else None,
        p99_abs_error=float(np.quantile(errors, 0.99)) if errors.size else None,
        max_tolerance_ratio=float(tolerance_ratio.max()) if tolerance_ratio.size else None,
        p99_tolerance_ratio=float(np.quantile(tolerance_ratio, 0.99))
        if tolerance_ratio.size
        else None,
    )


def compare_value_frames(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    key_columns: Sequence[str] = ("datetime", "instrument"),
    value_column: str = "value",
    atol: float = _DEFAULT_ATOL,
    rtol: float = _DEFAULT_RTOL,
) -> ValueFrameComparison:
    """Compare keyed factor panels, preserving both key and value differences."""
    keys = list(key_columns)
    required = [*keys, value_column]
    _validate_value_frame(reference, required, name="reference")
    _validate_value_frame(candidate, required, name="candidate")
    _validate_unique_keys(reference, keys, name="reference")
    _validate_unique_keys(candidate, keys, name="candidate")

    left = reference.loc[:, required].rename(columns={value_column: "__reference_value"})
    right = candidate.loc[:, required].rename(columns={value_column: "__candidate_value"})
    merged = left.merge(right, on=keys, how="outer", indicator=True, sort=False)
    common = merged["_merge"] == "both"
    values = compare_matrices(
        merged.loc[common, "__reference_value"].to_numpy(),
        merged.loc[common, "__candidate_value"].to_numpy(),
        atol=atol,
        rtol=rtol,
    )
    reference_only = int((merged["_merge"] == "left_only").sum())
    candidate_only = int((merged["_merge"] == "right_only").sum())
    return ValueFrameComparison(
        passed=values.passed and reference_only == 0 and candidate_only == 0,
        reference_rows=len(reference),
        candidate_rows=len(candidate),
        common_rows=int(common.sum()),
        reference_only_keys=reference_only,
        candidate_only_keys=candidate_only,
        values=values,
    )


def run_operator_harness(
    cases: Sequence[OperatorCase],
    *,
    reference: OperatorEvaluationAdapter,
    candidate: OperatorEvaluationAdapter,
    config: HarnessConfig | None = None,
) -> list[OperatorHarnessRecord]:
    """Run correctness and paired timing for arbitrary operator adapters."""
    resolved_config = config or HarnessConfig()
    records: list[OperatorHarnessRecord] = []
    for case in cases:
        try:
            reference_value = _invoke_adapter(
                reference.evaluate_operator, case, phase="comparison", side="reference"
            )
            candidate_value = _invoke_adapter(
                candidate.evaluate_operator, case, phase="comparison", side="candidate"
            )
            comparison = _compare_operator_values(reference_value, candidate_value, resolved_config)
        except _HarnessInvocationError as exc:
            records.append(
                OperatorHarnessRecord(
                    case_id=case.case_id,
                    operator=case.operator,
                    reference_adapter=reference.name,
                    candidate_adapter=candidate.name,
                    status="error",
                    comparison_status="error",
                    timing_status="skipped",
                    error=str(exc),
                )
            )
            continue

        try:
            speed = _benchmark_pair(
                reference.evaluate_operator,
                candidate.evaluate_operator,
                case,
                resolved_config,
            )
        except _HarnessInvocationError as exc:
            records.append(
                OperatorHarnessRecord(
                    case_id=case.case_id,
                    operator=case.operator,
                    reference_adapter=reference.name,
                    candidate_adapter=candidate.name,
                    status="error",
                    comparison_status="passed" if comparison.passed else "mismatch",
                    timing_status="error",
                    comparison=comparison,
                    error=str(exc),
                )
            )
            continue

        records.append(
            OperatorHarnessRecord(
                case_id=case.case_id,
                operator=case.operator,
                reference_adapter=reference.name,
                candidate_adapter=candidate.name,
                status="success" if comparison.passed else "mismatch",
                comparison_status="passed" if comparison.passed else "mismatch",
                timing_status="success",
                comparison=comparison,
                speed=speed,
            )
        )
    return records


def run_factor_harness(
    cases: Sequence[FactorCase],
    *,
    reference: FactorEvaluationAdapter,
    candidate: FactorEvaluationAdapter,
    config: HarnessConfig | None = None,
) -> list[FactorHarnessRecord]:
    """Run keyed full-expression differential checks and paired timings."""
    resolved_config = config or HarnessConfig()
    records: list[FactorHarnessRecord] = []
    for case in cases:
        try:
            reference_value = _invoke_adapter(
                reference.evaluate_factor, case, phase="comparison", side="reference"
            )
            candidate_value = _invoke_adapter(
                candidate.evaluate_factor, case, phase="comparison", side="candidate"
            )
            comparison = _compare_factor_values(reference_value, candidate_value, resolved_config)
        except _HarnessInvocationError as exc:
            records.append(
                FactorHarnessRecord(
                    factor_id=case.factor_id,
                    expression=case.expression,
                    reference_adapter=reference.name,
                    candidate_adapter=candidate.name,
                    status="error",
                    comparison_status="error",
                    timing_status="skipped",
                    error=str(exc),
                )
            )
            continue

        try:
            speed = _benchmark_pair(
                reference.evaluate_factor,
                candidate.evaluate_factor,
                case,
                resolved_config,
            )
        except _HarnessInvocationError as exc:
            records.append(
                FactorHarnessRecord(
                    factor_id=case.factor_id,
                    expression=case.expression,
                    reference_adapter=reference.name,
                    candidate_adapter=candidate.name,
                    status="error",
                    comparison_status="passed" if comparison.passed else "mismatch",
                    timing_status="error",
                    comparison=comparison,
                    error=str(exc),
                )
            )
            continue

        records.append(
            FactorHarnessRecord(
                factor_id=case.factor_id,
                expression=case.expression,
                reference_adapter=reference.name,
                candidate_adapter=candidate.name,
                status="success" if comparison.passed else "mismatch",
                comparison_status="passed" if comparison.passed else "mismatch",
                timing_status="success",
                comparison=comparison,
                speed=speed,
            )
        )
    return records


def run_multi_backend_operator_harness(
    cases: Sequence[OperatorCase],
    *,
    adapters: Mapping[str, OperatorEvaluationAdapter],
    oracle: str | None = None,
    allow_unadjudicated: bool = False,
    config: HarnessConfig | None = None,
) -> list[MultiOperatorHarnessRecord]:
    """Run one operator fixture against two or more named backends.

    Every backend is evaluated independently for conformance and timing.  The
    result contains all unordered pairwise precision comparisons and, when
    requested, a convenient backend-versus-oracle view. Variance-family cases
    require an oracle by default; diagnostic pairwise/timing runs must opt into
    an ``unadjudicated`` result explicitly. A failing backend is isolated to its
    case; other backends still run and remain reportable.
    """
    names = _validate_multi_backend_adapters(adapters, oracle=oracle)
    _validate_variance_adjudication(
        [case.case_id for case in cases if _operator_family(case.operator) == "variance_family"],
        oracle=oracle,
        allow_unadjudicated=allow_unadjudicated,
    )
    resolved_config = config or HarnessConfig()
    records: list[MultiOperatorHarnessRecord] = []
    for case in cases:
        values: dict[str, object] = {}
        backend_status: dict[str, str] = {}
        errors: dict[str, str] = {}
        for name in names:
            try:
                values[name] = _invoke_adapter(
                    adapters[name].evaluate_operator,
                    case,
                    phase="comparison",
                    side=name,
                )
                backend_status[name] = "success"
            except _HarnessInvocationError as exc:
                backend_status[name] = "error"
                errors[name] = str(exc)

        pairwise: dict[str, MatrixComparison] = {}
        for left, right in combinations(names, 2):
            if left not in values or right not in values:
                continue
            key = _pair_key(left, right)
            try:
                pairwise[key] = compare_matrices(
                    values[left],
                    values[right],
                    atol=resolved_config.atol,
                    rtol=resolved_config.rtol,
                )
            except Exception as exc:
                errors[key] = f"comparison/compare/{key}: {type(exc).__name__}: {exc}"

        timing = _benchmark_multi_backend(
            case,
            {name: adapters[name].evaluate_operator for name in names},
            resolved_config,
            errors,
        )
        speed = _pairwise_speed(timing)
        oracle_comparisons: dict[str, MatrixComparison] = {}
        if oracle is not None and oracle in values:
            for name in names:
                if name == oracle or name not in values:
                    continue
                try:
                    # Recompute in oracle-first order.  Pairwise records use
                    # mapping order, which may put the oracle on the right.
                    oracle_comparisons[name] = compare_matrices(
                        values[oracle],
                        values[name],
                        atol=resolved_config.atol,
                        rtol=resolved_config.rtol,
                    )
                except Exception as exc:
                    errors[_pair_key(oracle, name)] = (
                        f"comparison/oracle/{_pair_key(oracle, name)}: {type(exc).__name__}: {exc}"
                    )
        records.append(
            MultiOperatorHarnessRecord(
                case_id=case.case_id,
                operator=case.operator,
                status=_multi_status(
                    backend_status,
                    timing,
                    pairwise,
                    errors,
                    operator_family=_operator_family(case.operator),
                    oracle=oracle,
                    oracle_comparisons=oracle_comparisons,
                ),
                backend_status=backend_status,
                timing=timing,
                speed=speed,
                pairwise_comparisons=pairwise,
                oracle=oracle,
                oracle_comparisons=oracle_comparisons,
                errors=errors,
                metadata=case.metadata,
            )
        )
    return records


def run_multi_backend_factor_harness(
    cases: Sequence[FactorCase],
    *,
    adapters: Mapping[str, FactorEvaluationAdapter],
    oracle: str | None = None,
    allow_unadjudicated: bool = False,
    config: HarnessConfig | None = None,
) -> list[MultiFactorHarnessRecord]:
    """Run keyed factor conformance and timing against two or more backends.

    Expressions containing a variance-family operator require an oracle by
    default. Set ``allow_unadjudicated`` only for diagnostic pairwise/timing
    runs that deliberately do not make a correctness decision.
    """
    names = _validate_multi_backend_adapters(adapters, oracle=oracle)
    _validate_variance_adjudication(
        [
            case.factor_id
            for case in cases
            if _factor_operator_family(case.expression, case.metadata) == "variance_family"
        ],
        oracle=oracle,
        allow_unadjudicated=allow_unadjudicated,
    )
    resolved_config = config or HarnessConfig()
    records: list[MultiFactorHarnessRecord] = []
    for case in cases:
        values: dict[str, object] = {}
        backend_status: dict[str, str] = {}
        errors: dict[str, str] = {}
        for name in names:
            try:
                values[name] = _invoke_adapter(
                    adapters[name].evaluate_factor,
                    case,
                    phase="comparison",
                    side=name,
                )
                backend_status[name] = "success"
            except _HarnessInvocationError as exc:
                backend_status[name] = "error"
                errors[name] = str(exc)

        pairwise: dict[str, ValueFrameComparison] = {}
        for left, right in combinations(names, 2):
            if left not in values or right not in values:
                continue
            key = _pair_key(left, right)
            try:
                pairwise[key] = compare_value_frames(
                    values[left],
                    values[right],
                    atol=resolved_config.atol,
                    rtol=resolved_config.rtol,
                )
            except Exception as exc:
                errors[key] = f"comparison/compare/{key}: {type(exc).__name__}: {exc}"

        timing = _benchmark_multi_backend(
            case,
            {name: adapters[name].evaluate_factor for name in names},
            resolved_config,
            errors,
        )
        speed = _pairwise_speed(timing)
        oracle_comparisons: dict[str, ValueFrameComparison] = {}
        if oracle is not None and oracle in values:
            for name in names:
                if name == oracle or name not in values:
                    continue
                try:
                    # Recompute in oracle-first order.  Pairwise records use
                    # mapping order, which may put the oracle on the right.
                    oracle_comparisons[name] = compare_value_frames(
                        values[oracle],
                        values[name],
                        atol=resolved_config.atol,
                        rtol=resolved_config.rtol,
                    )
                except Exception as exc:
                    errors[_pair_key(oracle, name)] = (
                        f"comparison/oracle/{_pair_key(oracle, name)}: {type(exc).__name__}: {exc}"
                    )
        records.append(
            MultiFactorHarnessRecord(
                factor_id=case.factor_id,
                expression=case.expression,
                status=_multi_status(
                    backend_status,
                    timing,
                    pairwise,
                    errors,
                    operator_family=_factor_operator_family(case.expression, case.metadata),
                    oracle=oracle,
                    oracle_comparisons=oracle_comparisons,
                ),
                backend_status=backend_status,
                timing=timing,
                speed=speed,
                pairwise_comparisons=pairwise,
                oracle=oracle,
                oracle_comparisons=oracle_comparisons,
                errors=errors,
                metadata=case.metadata,
            )
        )
    return records


def write_harness_reports(
    output_dir: str | Path,
    *,
    operator_records: Sequence[OperatorHarnessRecord] = (),
    factor_records: Sequence[FactorHarnessRecord] = (),
    multi_operator_records: Sequence[MultiOperatorHarnessRecord] = (),
    multi_factor_records: Sequence[MultiFactorHarnessRecord] = (),
) -> dict[str, str]:
    """Persist CSV and JSON reports without making any production module depend on them."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    operator_path = root / "operator_conformance.csv"
    factor_path = root / "factor_differential.csv"
    backend_performance_path = root / "backend_performance.csv"
    backend_pairwise_speed_path = root / "backend_pairwise_speed.csv"
    backend_summary_path = root / "backend_summary.csv"
    backend_pairwise_speed_summary_path = root / "backend_pairwise_speed_summary.csv"
    backend_speed_correlation_path = root / "backend_speed_correlation.csv"
    backend_pairwise_precision_path = root / "backend_pairwise_precision.csv"
    backend_oracle_precision_path = root / "backend_oracle_precision.csv"
    summary_path = root / "summary.json"
    _records_frame(operator_records, record_type="operator").to_csv(operator_path, index=False)
    _records_frame(factor_records, record_type="factor").to_csv(factor_path, index=False)
    multi_performance_frame = _multi_backend_performance_frame(
        multi_operator_records, multi_factor_records
    )
    multi_speed_frame = _multi_backend_speed_frame(multi_operator_records, multi_factor_records)
    multi_performance_frame.to_csv(backend_performance_path, index=False)
    multi_speed_frame.to_csv(backend_pairwise_speed_path, index=False)
    _multi_backend_summary_frame(multi_performance_frame).to_csv(backend_summary_path, index=False)
    _multi_speed_summary_frame(multi_speed_frame).to_csv(
        backend_pairwise_speed_summary_path, index=False
    )
    _multi_speed_correlation_frame(multi_speed_frame).to_csv(
        backend_speed_correlation_path, index=False
    )
    _multi_backend_precision_frame(multi_operator_records, multi_factor_records).to_csv(
        backend_pairwise_precision_path, index=False
    )
    _multi_backend_oracle_frame(multi_operator_records, multi_factor_records).to_csv(
        backend_oracle_precision_path, index=False
    )
    summary = {
        "operator": _status_summary(operator_records),
        "factor": _status_summary(factor_records),
        "multi_operator": _status_summary(multi_operator_records),
        "multi_factor": _status_summary(multi_factor_records),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "operator_conformance": str(operator_path),
        "factor_differential": str(factor_path),
        "backend_performance": str(backend_performance_path),
        "backend_pairwise_speed": str(backend_pairwise_speed_path),
        "backend_summary": str(backend_summary_path),
        "backend_pairwise_speed_summary": str(backend_pairwise_speed_summary_path),
        "backend_speed_correlation": str(backend_speed_correlation_path),
        "backend_pairwise_precision": str(backend_pairwise_precision_path),
        "backend_oracle_precision": str(backend_oracle_precision_path),
        "summary": str(summary_path),
    }


def _validate_multi_backend_adapters(
    adapters: Mapping[str, Any],
    *,
    oracle: str | None,
) -> tuple[str, ...]:
    if len(adapters) < 2:
        raise ValueError("multi-backend harness requires at least two adapters.")
    names = tuple(adapters)
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("backend names must be non-empty strings.")
    if any("__vs__" in name for name in names):
        raise ValueError("backend names must not contain the reserved '__vs__' separator.")
    adapter_names = [getattr(adapter, "name", "") for adapter in adapters.values()]
    if any(not isinstance(name, str) or not name.strip() for name in adapter_names):
        raise ValueError("each backend adapter must expose a non-empty name.")
    if len(set(adapter_names)) != len(adapter_names):
        raise ValueError("backend adapter names must be unique.")
    if oracle is not None and oracle not in adapters:
        raise ValueError(f"oracle backend {oracle!r} is not present in adapters.")
    return names


def _pair_key(left: str, right: str) -> str:
    return f"{left}__vs__{right}"


def _benchmark_multi_backend(
    case: OperatorCase | FactorCase,
    calls: Mapping[str, Callable[[Any], object]],
    config: HarnessConfig,
    errors: dict[str, str],
) -> tuple[BackendTimingRecord, ...]:
    """Benchmark each backend in rotating order and rank successful timings."""
    names = tuple(calls)
    for run_index in range(config.warmup_runs):
        for name in _rotated_names(names, run_index):
            try:
                _invoke_adapter(calls[name], case, phase="warmup", side=name)
            except _HarnessInvocationError as exc:
                errors.setdefault(name, str(exc))

    samples: dict[str, list[float]] = {name: [] for name in names}
    timing_errors: dict[str, str] = {}
    for run_index in range(config.timed_runs):
        for name in _rotated_names(names, run_index):
            try:
                samples[name].append(
                    _time_adapter_call(calls[name], case, phase=f"timing[{run_index}]", side=name)
                )
            except _HarnessInvocationError as exc:
                timing_errors.setdefault(name, str(exc))

    timing_by_name: dict[str, BackendTimingRecord] = {}
    for name in names:
        if timing_errors.get(name):
            timing_by_name[name] = BackendTimingRecord(
                backend=name,
                timing=None,
                status="error",
                rank=None,
                error=timing_errors[name],
            )
        else:
            timing_by_name[name] = BackendTimingRecord(
                backend=name,
                timing=_timing_stats(samples[name]),
                status="success",
                rank=None,
            )
    ranked = sorted(
        (record for record in timing_by_name.values() if record.timing is not None),
        key=lambda record: record.timing.p50_ms,
    )
    for rank, record in enumerate(ranked, start=1):
        timing_by_name[record.backend] = BackendTimingRecord(
            backend=record.backend,
            timing=record.timing,
            status=record.status,
            rank=rank,
            error=record.error,
        )
    for name, error in timing_errors.items():
        errors.setdefault(f"timing/{name}", error)
    return tuple(timing_by_name[name] for name in names)


def _rotated_names(names: tuple[str, ...], run_index: int) -> tuple[str, ...]:
    offset = run_index % len(names)
    return names[offset:] + names[:offset]


def _pairwise_speed(
    timing: Sequence[BackendTimingRecord],
) -> tuple[PairwiseSpeedComparison, ...]:
    usable = {record.backend: record.timing for record in timing if record.timing is not None}
    return tuple(
        PairwiseSpeedComparison(
            left_backend=left,
            right_backend=right,
            p50_speedup=_safe_speedup(usable[left].p50_ms, usable[right].p50_ms),
            max_speedup=_safe_speedup(usable[left].max_ms, usable[right].max_ms),
        )
        for left, right in combinations(usable, 2)
    )


def _multi_status(
    backend_status: Mapping[str, str],
    timing: Sequence[BackendTimingRecord],
    pairwise: Mapping[str, MatrixComparison] | Mapping[str, ValueFrameComparison],
    errors: Mapping[str, str],
    *,
    operator_family: str,
    oracle: str | None,
    oracle_comparisons: Mapping[str, MatrixComparison] | Mapping[str, ValueFrameComparison],
) -> str:
    if errors or any(status == "error" for status in backend_status.values()):
        return "error"
    if any(record.status == "error" for record in timing):
        return "error"
    if operator_family == "variance_family":
        if oracle is None:
            return "unadjudicated"
        comparisons = oracle_comparisons
    else:
        comparisons = pairwise
    return (
        "success" if all(comparison.passed for comparison in comparisons.values()) else "mismatch"
    )


def _validate_variance_adjudication(
    case_ids: Sequence[str],
    *,
    oracle: str | None,
    allow_unadjudicated: bool,
) -> None:
    """Reject an accidental pandas-vs-candidate variance conformance gate."""
    if oracle is not None or allow_unadjudicated or not case_ids:
        return
    raise ValueError(
        "Variance-family cases require an explicit oracle; "
        f"cases={list(case_ids)!r}. For diagnostic pairwise/timing runs, "
        "pass allow_unadjudicated=True."
    )


def _multi_backend_performance_frame(
    operator_records: Sequence[MultiOperatorHarnessRecord],
    factor_records: Sequence[MultiFactorHarnessRecord],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for kind, records in (("operator", operator_records), ("factor", factor_records)):
        for record in records:
            identity = (
                {
                    "case_type": kind,
                    "case_id": record.case_id,
                    "operator": record.operator,
                    "operator_family": _operator_family(record.operator),
                }
                if kind == "operator"
                else {
                    "case_type": kind,
                    "case_id": record.factor_id,
                    "expression": record.expression,
                    "operator_family": _factor_operator_family(record.expression, record.metadata),
                }
            )
            for timing in record.timing:
                row = {
                    **identity,
                    "case_status": record.status,
                    **_scalar_metadata(record.metadata),
                    **timing.to_dict(),
                }
                nested = row.pop("timing")
                row["timing_status"] = row.pop("status")
                row["timing_rank"] = row.pop("rank")
                if nested is not None:
                    row.update({f"timing_{key}": value for key, value in nested.items()})
                rows.append(row)
    if rows:
        return pd.DataFrame(rows).sort_values(
            ["case_type", "case_id", "timing_rank"], na_position="last"
        )
    return pd.DataFrame(
        columns=[
            "case_type",
            "case_id",
            "operator_family",
            "backend",
            "case_status",
            "timing_status",
            "timing_rank",
        ]
    )


def _scalar_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Keep report metadata tabular while ignoring opaque runtime handles."""
    result: dict[str, Any] = {}
    for key, value in metadata.items():
        if isinstance(value, np.generic):
            value = value.item()
        if value is None or isinstance(value, (str, int, float, bool)):
            result[f"workload_{key}"] = value
    return result


# Spellings covered by the independent rolling-variance oracle contract. Keep
# aliases and normalization lowerings here so classification is stage-invariant.
_VARIANCE_ADJUDICATION_OPERATORS = frozenset(
    {
        "STD",
        "TS_CORR",
        "TS_CORR_SEQUENCE",
        "TS_COVARIANCE",
        "TS_COVARIANCE_SEQUENCE",
        "TS_STD",
        "TS_VAR",
        "TS_ZSCORE",
        "VAR",
    }
)
_EXPRESSION_CALL_PATTERN = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def _operator_family(operator: str) -> str:
    """Return a stable report family without changing operator semantics."""
    normalized = operator.upper()
    if normalized in _VARIANCE_ADJUDICATION_OPERATORS:
        return "variance_family"
    return operator


def _factor_operator_family(expression: str, metadata: Mapping[str, Any]) -> str:
    """Infer a factor family, keeping variance cases safe by default.

    Callers may provide a more specific non-variance family in metadata, but
    an expression containing a variance-family operator always remains in
    ``variance_family`` so a missing or stale tag cannot turn an unadjudicated
    comparison into a false correctness verdict.
    """
    operators = set(_EXPRESSION_CALL_PATTERN.findall(expression.upper()))
    if operators & _VARIANCE_ADJUDICATION_OPERATORS:
        return "variance_family"
    family = metadata.get("operator_family")
    return family if isinstance(family, str) and family else "expression"


def _multi_backend_summary_frame(performance: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "case_type",
        "operator_family",
        "backend",
        "case_count",
        "sample_count",
        "p50_median_ms",
        "p50_mean_ms",
        "p50_min_ms",
        "p50_max_ms",
        "rank_median",
        "rank_mean",
    ]
    if performance.empty:
        return pd.DataFrame(columns=columns)
    successful = performance[performance["timing_status"] == "success"]
    if successful.empty:
        return pd.DataFrame(columns=columns)
    summary = successful.groupby(["case_type", "operator_family", "backend"], as_index=False).agg(
        case_count=("case_id", "nunique"),
        sample_count=("case_id", "count"),
        p50_median_ms=("timing_p50_ms", "median"),
        p50_mean_ms=("timing_p50_ms", "mean"),
        p50_min_ms=("timing_p50_ms", "min"),
        p50_max_ms=("timing_p50_ms", "max"),
        rank_median=("timing_rank", "median"),
        rank_mean=("timing_rank", "mean"),
    )
    return summary.loc[:, columns]


def _multi_speed_summary_frame(speed: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "case_type",
        "operator_family",
        "left_backend",
        "right_backend",
        "case_count",
        "p50_speedup_median",
        "p50_speedup_mean",
        "p50_speedup_min",
        "p50_speedup_max",
    ]
    if speed.empty:
        return pd.DataFrame(columns=columns)
    summary = speed.groupby(
        ["case_type", "operator_family", "left_backend", "right_backend"],
        as_index=False,
    ).agg(
        case_count=("case_id", "count"),
        p50_speedup_median=("p50_speedup", "median"),
        p50_speedup_mean=("p50_speedup", "mean"),
        p50_speedup_min=("p50_speedup", "min"),
        p50_speedup_max=("p50_speedup", "max"),
    )
    return summary.loc[:, columns]


def _multi_speed_correlation_frame(speed: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "case_type",
        "operator_family",
        "left_backend",
        "right_backend",
        "workload_metric",
        "correlation_method",
        "correlation",
        "sample_count",
        "status",
    ]
    if speed.empty:
        return pd.DataFrame(columns=columns)
    metadata_columns = [
        column
        for column in speed.columns
        if column.startswith("workload_") and pd.api.types.is_numeric_dtype(speed[column])
    ]
    rows: list[dict[str, Any]] = []
    grouped = speed.groupby(
        ["case_type", "operator_family", "left_backend", "right_backend"],
        dropna=False,
    )
    for (case_type, family, left, right), group in grouped:
        for metric in metadata_columns:
            values = group[[metric, "p50_speedup"]].dropna()
            sample_count = len(values)
            status = "ok"
            if sample_count < 2:
                status = "insufficient_samples"
            elif values[metric].nunique() < 2 or values["p50_speedup"].nunique() < 2:
                status = "constant_input"
            for method in ("pearson", "spearman"):
                correlation = (
                    float(values[metric].corr(values["p50_speedup"], method=method))
                    if status == "ok"
                    else None
                )
                rows.append(
                    {
                        "case_type": case_type,
                        "operator_family": family,
                        "left_backend": left,
                        "right_backend": right,
                        "workload_metric": metric.removeprefix("workload_"),
                        "correlation_method": method,
                        "correlation": correlation,
                        "sample_count": sample_count,
                        "status": status,
                    }
                )
    return pd.DataFrame(rows, columns=columns)


def _multi_backend_speed_frame(
    operator_records: Sequence[MultiOperatorHarnessRecord],
    factor_records: Sequence[MultiFactorHarnessRecord],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for kind, records in (("operator", operator_records), ("factor", factor_records)):
        for record in records:
            case_id = record.case_id if kind == "operator" else record.factor_id
            for speed in record.speed:
                rows.append(
                    {
                        "case_type": kind,
                        "case_id": case_id,
                        "operator_family": (
                            _operator_family(record.operator)
                            if kind == "operator"
                            else _factor_operator_family(record.expression, record.metadata)
                        ),
                        **_scalar_metadata(record.metadata),
                        **speed.to_dict(),
                    }
                )
    base_columns = [
        "case_type",
        "case_id",
        "operator_family",
        "left_backend",
        "right_backend",
        "p50_speedup",
        "max_speedup",
    ]
    metadata_columns = sorted({key for row in rows for key in row if key.startswith("workload_")})
    return pd.DataFrame(rows, columns=base_columns[:3] + metadata_columns + base_columns[3:])


def _multi_backend_precision_frame(
    operator_records: Sequence[MultiOperatorHarnessRecord],
    factor_records: Sequence[MultiFactorHarnessRecord],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for kind, records in (("operator", operator_records), ("factor", factor_records)):
        for record in records:
            case_id = record.case_id if kind == "operator" else record.factor_id
            for pair, comparison in record.pairwise_comparisons.items():
                left, right = pair.split("__vs__", maxsplit=1)
                family = (
                    _operator_family(record.operator)
                    if kind == "operator"
                    else _factor_operator_family(record.expression, record.metadata)
                )
                adjudicated = not (family == "variance_family" and record.oracle is None)
                comparison_payload = comparison.to_dict()
                if not adjudicated:
                    comparison_payload["passed"] = None
                rows.append(
                    {
                        "case_type": kind,
                        "case_id": case_id,
                        "operator_family": family,
                        "left_backend": left,
                        "right_backend": right,
                        "adjudicated": adjudicated,
                        "decision": "pass"
                        if adjudicated and comparison.passed
                        else ("mismatch" if adjudicated else "unadjudicated"),
                        **comparison_payload,
                    }
                )
    columns = [
        "case_type",
        "case_id",
        "operator_family",
        "left_backend",
        "right_backend",
        "adjudicated",
        "decision",
        "passed",
        "reference_shape",
        "candidate_shape",
        "compared_values",
        "numeric_mismatch_count",
        "nan_mismatch_count",
        "nonfinite_mismatch_count",
        "max_abs_error",
        "mean_abs_error",
        "p99_abs_error",
        "max_tolerance_ratio",
        "p99_tolerance_ratio",
        "reference_rows",
        "candidate_rows",
        "common_rows",
        "reference_only_keys",
        "candidate_only_keys",
        "value_passed",
        "value_reference_shape",
        "value_candidate_shape",
        "value_compared_values",
        "value_numeric_mismatch_count",
        "value_nan_mismatch_count",
        "value_nonfinite_mismatch_count",
        "value_max_abs_error",
        "value_mean_abs_error",
        "value_p99_abs_error",
        "value_max_tolerance_ratio",
        "value_p99_tolerance_ratio",
    ]
    return pd.DataFrame(rows, columns=columns)


def _multi_backend_oracle_frame(
    operator_records: Sequence[MultiOperatorHarnessRecord],
    factor_records: Sequence[MultiFactorHarnessRecord],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for kind, records in (("operator", operator_records), ("factor", factor_records)):
        for record in records:
            case_id = record.case_id if kind == "operator" else record.factor_id
            for backend, comparison in record.oracle_comparisons.items():
                rows.append(
                    {
                        "case_type": kind,
                        "case_id": case_id,
                        "operator_family": (
                            _operator_family(record.operator)
                            if kind == "operator"
                            else _factor_operator_family(record.expression, record.metadata)
                        ),
                        "oracle": record.oracle,
                        "backend": backend,
                        **comparison.to_dict(),
                    }
                )
    columns = [
        "case_type",
        "case_id",
        "operator_family",
        "oracle",
        "backend",
        "passed",
        "reference_shape",
        "candidate_shape",
        "compared_values",
        "numeric_mismatch_count",
        "nan_mismatch_count",
        "nonfinite_mismatch_count",
        "max_abs_error",
        "mean_abs_error",
        "p99_abs_error",
        "max_tolerance_ratio",
        "p99_tolerance_ratio",
        "reference_rows",
        "candidate_rows",
        "common_rows",
        "reference_only_keys",
        "candidate_only_keys",
        "value_passed",
        "value_reference_shape",
        "value_candidate_shape",
        "value_compared_values",
        "value_numeric_mismatch_count",
        "value_nan_mismatch_count",
        "value_nonfinite_mismatch_count",
        "value_max_abs_error",
        "value_mean_abs_error",
        "value_p99_abs_error",
        "value_max_tolerance_ratio",
        "value_p99_tolerance_ratio",
    ]
    return pd.DataFrame(rows, columns=columns)


def _benchmark_pair(
    reference: Callable[[Any], object],
    candidate: Callable[[Any], object],
    case: OperatorCase | FactorCase,
    config: HarnessConfig,
) -> SpeedComparison:
    """Time fresh-input adapter calls in alternating order.

    A benchmark sample intentionally excludes cloning time: the clone protects
    the fixture from in-place kernels, while the timed interval measures the
    implementation itself.  Reference/candidate order alternates on every
    warm-up and measured round so one-direction clock or load drift does not
    systematically favour either side.  ``HarnessConfig`` requires an even
    number of measured rounds, so each side starts exactly half of them.
    """
    calls = (("reference", reference), ("candidate", candidate))
    for run_index in range(config.warmup_runs):
        for side, call in _ordered_calls(calls, run_index):
            _invoke_adapter(call, case, phase="warmup", side=side)

    samples: dict[str, list[float]] = {"reference": [], "candidate": []}
    for run_index in range(config.timed_runs):
        for side, call in _ordered_calls(calls, run_index):
            samples[side].append(
                _time_adapter_call(call, case, phase=f"timing[{run_index}]", side=side)
            )

    reference_timing = _timing_stats(samples["reference"])
    candidate_timing = _timing_stats(samples["candidate"])
    return SpeedComparison(
        reference=reference_timing,
        candidate=candidate_timing,
        p50_speedup=_safe_speedup(reference_timing.p50_ms, candidate_timing.p50_ms),
        max_speedup=_safe_speedup(reference_timing.max_ms, candidate_timing.max_ms),
    )


def _ordered_calls(
    calls: tuple[tuple[str, Callable[[Any], object]], tuple[str, Callable[[Any], object]]],
    run_index: int,
) -> tuple[tuple[str, Callable[[Any], object]], tuple[str, Callable[[Any], object]]]:
    return calls if run_index % 2 == 0 else (calls[1], calls[0])


def _invoke_adapter(
    call: Callable[[Any], object],
    case: OperatorCase | FactorCase,
    *,
    phase: str,
    side: str,
) -> object:
    fresh_case = _clone_case(case, phase=phase, side=side)
    try:
        return call(fresh_case)
    except Exception as exc:
        raise _HarnessInvocationError(phase=phase, side=side, cause=exc) from exc


def _time_adapter_call(
    call: Callable[[Any], object],
    case: OperatorCase | FactorCase,
    *,
    phase: str,
    side: str,
) -> float:
    fresh_case = _clone_case(case, phase=phase, side=side)
    try:
        started = time.perf_counter_ns()
        call(fresh_case)
    except Exception as exc:
        raise _HarnessInvocationError(phase=phase, side=side, cause=exc) from exc
    return (time.perf_counter_ns() - started) / 1_000_000.0


def _clone_case(
    case: OperatorCase | FactorCase,
    *,
    phase: str,
    side: str,
) -> OperatorCase | FactorCase:
    if isinstance(case, FactorCase):
        # Context intentionally carries shared data/configuration handles and
        # may therefore be large or non-copyable.  Its read-only contract is
        # documented on FactorCase rather than hidden behind an unsafe copy.
        return case
    try:
        return OperatorCase(
            case_id=case.case_id,
            operator=case.operator,
            args=copy.deepcopy(case.args),
            kwargs=copy.deepcopy(case.kwargs),
            metadata=case.metadata,
        )
    except Exception as exc:
        raise _HarnessInvocationError(phase=f"{phase}/clone_input", side=side, cause=exc) from exc


def _timing_stats(samples_ms: Sequence[float]) -> TimingStats:
    values = np.asarray(samples_ms, dtype=np.float64)
    return TimingStats(
        samples_ms=tuple(float(value) for value in values),
        p50_ms=float(np.quantile(values, 0.5)),
        min_ms=float(values.min()),
        max_ms=float(values.max()),
    )


class _HarnessInvocationError(RuntimeError):
    def __init__(self, *, phase: str, side: str, cause: Exception) -> None:
        super().__init__(f"{phase}/{side}: {type(cause).__name__}: {cause}")


def _validate_value_frame(frame: pd.DataFrame, required: list[str], *, name: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} factor frame misses required columns: {missing!r}.")


def _validate_unique_keys(frame: pd.DataFrame, keys: list[str], *, name: str) -> None:
    duplicated = frame.duplicated(keys, keep=False)
    if duplicated.any():
        raise ValueError(f"{name} factor frame has duplicate keys for {keys!r}.")


def _safe_speedup(reference_ms: float, candidate_ms: float) -> float:
    if reference_ms == 0.0:
        return 1.0 if candidate_ms == 0.0 else float("-inf")
    if candidate_ms == 0.0:
        return float("inf")
    return reference_ms / candidate_ms


def _compare_operator_values(
    reference_value: object,
    candidate_value: object,
    config: HarnessConfig,
) -> MatrixComparison:
    try:
        return compare_matrices(
            reference_value,
            candidate_value,
            atol=config.atol,
            rtol=config.rtol,
        )
    except Exception as exc:
        raise _HarnessInvocationError(
            phase="comparison/compare", side="harness", cause=exc
        ) from exc


def _compare_factor_values(
    reference_value: object,
    candidate_value: object,
    config: HarnessConfig,
) -> ValueFrameComparison:
    try:
        return compare_value_frames(
            reference_value,
            candidate_value,
            atol=config.atol,
            rtol=config.rtol,
        )
    except Exception as exc:
        raise _HarnessInvocationError(
            phase="comparison/compare", side="harness", cause=exc
        ) from exc


def _records_frame(
    records: Sequence[OperatorHarnessRecord] | Sequence[FactorHarnessRecord],
    *,
    record_type: str,
) -> pd.DataFrame:
    rows = [record.to_dict() for record in records]
    if rows:
        return pd.DataFrame(rows)
    identity_columns = (
        ["case_id", "operator"] if record_type == "operator" else ["factor_id", "expression"]
    )
    return pd.DataFrame(
        columns=[
            *identity_columns,
            "reference_adapter",
            "candidate_adapter",
            "status",
            "comparison_status",
            "timing_status",
            "error",
        ]
    )


def _status_summary(
    records: Sequence[OperatorHarnessRecord | FactorHarnessRecord],
) -> dict[str, int]:
    summary: dict[str, int] = {"total": len(records)}
    for record in records:
        summary[record.status] = summary.get(record.status, 0) + 1
    return summary
