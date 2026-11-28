"""Factor evaluation layer: signals, performance rows/reports, layered backtest.

Depends on the factor ``library`` and the ``expr`` engine; consumed by the
``backtest`` layer.  ``reference_compare`` (AlphaLoop reconciliation) is a heavier
module imported directly from ``factor_kernel.factors.eval.reference_compare``.
"""

from .label_check import DEFAULT_QLIB_LABEL_EXPRESSION, run_label_alignment_check
from .layered import (
    evaluate_factor_performance,
    run_factor_layered_backtest,
    summarize_factor_performance,
)
from .performance import (
    build_factor_performance_frame,
    build_factor_performance_row,
    compute_metric_correlation_summary,
)
from .reports import write_factor_performance_report
from .signal import (
    build_prediction_frame_from_factor,
    build_score_frame_from_factor,
    qlib_cs_rank_norm,
)

__all__ = [
    "DEFAULT_QLIB_LABEL_EXPRESSION",
    "build_factor_performance_frame",
    "build_factor_performance_row",
    "build_prediction_frame_from_factor",
    "build_score_frame_from_factor",
    "compute_metric_correlation_summary",
    "evaluate_factor_performance",
    "run_factor_layered_backtest",
    "run_label_alignment_check",
    "qlib_cs_rank_norm",
    "summarize_factor_performance",
    "write_factor_performance_report",
]
