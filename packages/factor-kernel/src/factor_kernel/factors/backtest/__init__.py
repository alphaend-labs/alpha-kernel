"""Factor portfolio-backtest layer (holdings-driven).

Top of the factor stack: depends on ``library``, ``eval`` and ``viz``.  Named
``backtest`` to avoid colliding with the ``factor_kernel.portfolio`` engine
package and the former flat ``factors/portfolio*.py`` modules.
"""

from .portfolio import (
    evaluate_factor_portfolio_performance,
    run_factor_portfolio_backtest,
    summarize_factor_portfolio_performance,
)
from .portfolio_analysis import compute_portfolio_period_metrics
from .portfolio_compare import (
    default_factor_preprocess_cfg,
    default_low_turnover_backtest_cfg,
    qlib_backtest_cfg_to_portfolio_v1,
    qlib_factor_preprocess_cfg,
    run_factor_portfolio_compare,
)

__all__ = [
    "compute_portfolio_period_metrics",
    "default_factor_preprocess_cfg",
    "default_low_turnover_backtest_cfg",
    "evaluate_factor_portfolio_performance",
    "qlib_backtest_cfg_to_portfolio_v1",
    "qlib_factor_preprocess_cfg",
    "run_factor_portfolio_backtest",
    "run_factor_portfolio_compare",
    "summarize_factor_portfolio_performance",
]
