"""Versioned public interface for daily backtest execution."""

from .contracts import (
    API_VERSION,
    PORTFOLIO_V1_BACKEND,
    QLIB_DAILY_BACKEND,
    SUPPORTED_LIMIT_GATE_MODES,
    DailyBacktestRequest,
    DailyBacktestResult,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
    supported_limit_gate_modes,
)
from .post_open import (
    POST_OPEN_BACKEND,
    POST_OPEN_PROTOCOL,
    PostOpenBacktestRequest,
    PostOpenBacktestResult,
    run_post_open_backtest,
)
from .reconciliation import compute_signal_quality, summarize_backend_comparison
from .runner import (
    ReferencePanelLoader,
    normalize_score_artifact,
    run_backend_comparison,
    run_daily_backtest,
    scope_score_frame,
    score_hash,
)

__all__ = [
    "API_VERSION",
    "POST_OPEN_BACKEND",
    "POST_OPEN_PROTOCOL",
    "PostOpenBacktestRequest",
    "PostOpenBacktestResult",
    "run_post_open_backtest",
    "QLIB_DAILY_BACKEND",
    "PORTFOLIO_V1_BACKEND",
    "SUPPORTED_LIMIT_GATE_MODES",
    "DailyBacktestRequest",
    "DailyBacktestResult",
    "DailyExecutionSpec",
    "MarketDataSpec",
    "ReferencePanelLoader",
    "TopkDropoutStrategySpec",
    "normalize_score_artifact",
    "compute_signal_quality",
    "run_backend_comparison",
    "run_daily_backtest",
    "score_hash",
    "scope_score_frame",
    "summarize_backend_comparison",
    "supported_limit_gate_modes",
]
