"""The public, compatibility-promised surface of factor-kernel (internal #427).

Downstream code imports from here and nowhere else::

    import factor_kernel.api as fk

Every name below is covered by the compatibility promise: it is not renamed
or removed without a deprecation cycle, and its contract is written in the
SPEC its section names.  Everything else in the package — the
``factor_kernel.factors`` / ``data`` / ``portfolio`` subpackages, module
paths such as ``factors.specs`` or ``factors.expr``, any ``_private`` name —
is implementation and may change in any release.

The closed loop this surface supports, end to end:

1. **Capabilities** — ``get_kernel_capabilities()`` says which operators run
   on which backend and under what conditions, with content fingerprints
   (SPEC-0019).
2. **Validation** — ``build_execution_plan(expression).resolve(run_spec)``
   answers whether one concrete expression can run under one run contract.
3. **Batch evaluation** — ``evaluate_factor_batch`` with per-factor status
   (SPEC-0005); ``field_frame_evaluator`` serves raw fields from a DataFrame
   when no Qlib provider is at hand.
4. **Metrics and backtest** — RankIC, cross-sectional neutralization
   (SPEC-0007) and the versioned daily backtest request (SPEC-0009), whose
   ``manifest["signal_hash"]`` equals ``score_hash(scope_score_frame(...))``.

The export list is pinned by ``tests/test_public_api.py``: adding or removing
a name is a deliberate change to that test.
"""

from __future__ import annotations

from . import __version__
from .backtest_api import (
    PORTFOLIO_V1_BACKEND,
    QLIB_DAILY_BACKEND,
    DailyBacktestRequest,
    DailyBacktestResult,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
    normalize_score_artifact,
    run_daily_backtest,
    scope_score_frame,
    score_hash,
)
from .data.qlib import init_qlib
from .factors import (
    DEFAULT_OPERATOR_REGISTRY,
    NeutralizationSpec,
    build_prediction_frame_from_factor,
    exposure_panel_digest,
    neutralize_factor_matrix,
)
from .factors.expr.evaluator import QlibExpressionEvaluator, evaluate_factor_batch
from .factors.expr.execution_plan import ExecutionPlan, build_execution_plan
from .factors.expr.field_frame import field_frame_evaluator
from .factors.specs import (
    CANONICAL_DAILY_V1,
    FactorBatchEvaluationResult,
    FactorEvaluationPolicy,
    FactorEvaluationResult,
    FactorRunSpec,
    FactorSpec,
)
from .kernel_capabilities import (
    KERNEL_CAPABILITIES_SCHEMA,
    capabilities_fingerprint_of,
    get_kernel_capabilities,
    registry_fingerprint,
)
from .metrics import compute_daily_rankic, summarize_rankic

__all__ = [
    # package
    "__version__",
    # 1. capabilities (SPEC-0019)
    "DEFAULT_OPERATOR_REGISTRY",
    "KERNEL_CAPABILITIES_SCHEMA",
    "capabilities_fingerprint_of",
    "get_kernel_capabilities",
    "registry_fingerprint",
    # 2. validation
    "ExecutionPlan",
    "build_execution_plan",
    # 3. batch evaluation (SPEC-0005)
    "CANONICAL_DAILY_V1",
    "FactorBatchEvaluationResult",
    "FactorEvaluationPolicy",
    "FactorEvaluationResult",
    "FactorRunSpec",
    "FactorSpec",
    "QlibExpressionEvaluator",
    "evaluate_factor_batch",
    "field_frame_evaluator",
    "init_qlib",
    # 4. metrics, neutralization (SPEC-0007) and backtest (SPEC-0009)
    "NeutralizationSpec",
    "build_prediction_frame_from_factor",
    "compute_daily_rankic",
    "exposure_panel_digest",
    "neutralize_factor_matrix",
    "summarize_rankic",
    "DailyBacktestRequest",
    "DailyBacktestResult",
    "DailyExecutionSpec",
    "MarketDataSpec",
    "PORTFOLIO_V1_BACKEND",
    "QLIB_DAILY_BACKEND",
    "TopkDropoutStrategySpec",
    "normalize_score_artifact",
    "run_daily_backtest",
    "scope_score_frame",
    "score_hash",
]
