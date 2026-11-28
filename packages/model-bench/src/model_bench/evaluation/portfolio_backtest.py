"""Backward-compatible entrypoint for the modular portfolio backtest."""

from factor_kernel.portfolio import (
    SUPPORTED_PORTFOLIO_BACKTEST_METRICS,
    PortfolioBacktestResult,
    run_portfolio_backtest,
)

__all__ = [
    "PortfolioBacktestResult",
    "SUPPORTED_PORTFOLIO_BACKTEST_METRICS",
    "run_portfolio_backtest",
]
