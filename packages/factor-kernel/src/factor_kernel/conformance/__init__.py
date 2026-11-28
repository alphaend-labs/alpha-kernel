"""Standalone conformance and performance harnesses for factor implementations.

Production factor modules must not import this package.  It consumes adapters
that are supplied by tests, benchmark scripts, or a prospective execution
backend instead.
"""

from .adapters import FactorExecutionAdapter, NumpyFactorAdapter, PandasFactorAdapter
from .matrix_harness import (
    BackendTimingRecord,
    FactorCase,
    FactorEvaluationAdapter,
    HarnessConfig,
    MatrixComparison,
    MultiFactorHarnessRecord,
    MultiOperatorHarnessRecord,
    OperatorCase,
    OperatorEvaluationAdapter,
    PairwiseSpeedComparison,
    SpeedComparison,
    ValueFrameComparison,
    compare_matrices,
    compare_value_frames,
    run_factor_harness,
    run_multi_backend_factor_harness,
    run_multi_backend_operator_harness,
    run_operator_harness,
    write_harness_reports,
)
from .reference_oracles import RationalRollingReferenceAdapter, StableRollingReferenceAdapter

__all__ = [
    "FactorCase",
    "FactorExecutionAdapter",
    "FactorEvaluationAdapter",
    "HarnessConfig",
    "MatrixComparison",
    "BackendTimingRecord",
    "MultiFactorHarnessRecord",
    "MultiOperatorHarnessRecord",
    "NumpyFactorAdapter",
    "OperatorCase",
    "OperatorEvaluationAdapter",
    "PairwiseSpeedComparison",
    "PandasFactorAdapter",
    "RationalRollingReferenceAdapter",
    "SpeedComparison",
    "StableRollingReferenceAdapter",
    "ValueFrameComparison",
    "compare_matrices",
    "compare_value_frames",
    "run_factor_harness",
    "run_multi_backend_factor_harness",
    "run_multi_backend_operator_harness",
    "run_operator_harness",
    "write_harness_reports",
]
