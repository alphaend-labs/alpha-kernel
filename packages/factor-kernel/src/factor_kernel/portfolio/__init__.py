"""Modular portfolio backtest implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .capacity import (
        CapacityConstraints,
        CapitalSensitivityPoint,
        PortfolioCapacitySummary,
        analyze_fills_capacity,
        estimate_portfolio_capacity,
        evaluate_capital_level,
        run_capital_sensitivity_analysis,
    )
    from .common import SUPPORTED_PORTFOLIO_BACKTEST_METRICS, PortfolioBacktestResult
    from .engine import run_portfolio_backtest
    from .execution_adapters import PandasExecutionResult, execute_pandas_daily_intents
    from .execution_coordinator import execute_daily_intents
    from .execution_schema import (
        EXECUTION_SCHEMA_VERSION,
        AccountResultBatch,
        AccountStateBatch,
        ExecutionPolicy,
        ExecutionResult,
        FillResultBatch,
        MarketStateBatch,
        OrderIntentBatch,
        PreflightResultBatch,
    )
    from .interface import (
        PortfolioBacktestInput,
        build_portfolio_backtest_input,
        resolve_portfolio_v1_backtest_defaults,
        run_portfolio_backtest_e2e,
        validate_portfolio_v1_adv_warmup,
        validate_portfolio_v1_eval_requirements,
    )
    from .metrics import (
        compute_qlib_compatible_metrics,
        compute_qlib_compatible_metrics_from_daily_report,
    )

__all__ = [
    "CapacityConstraints",
    "CapitalSensitivityPoint",
    "EXECUTION_SCHEMA_VERSION",
    "AccountResultBatch",
    "AccountStateBatch",
    "ExecutionPolicy",
    "ExecutionResult",
    "FillResultBatch",
    "MarketStateBatch",
    "OrderIntentBatch",
    "PandasExecutionResult",
    "PortfolioBacktestInput",
    "PortfolioBacktestResult",
    "PortfolioCapacitySummary",
    "PreflightResultBatch",
    "SUPPORTED_PORTFOLIO_BACKTEST_METRICS",
    "analyze_fills_capacity",
    "build_portfolio_backtest_input",
    "estimate_portfolio_capacity",
    "evaluate_capital_level",
    "execute_daily_intents",
    "execute_pandas_daily_intents",
    "resolve_portfolio_v1_backtest_defaults",
    "run_capital_sensitivity_analysis",
    "run_portfolio_backtest",
    "compute_qlib_compatible_metrics",
    "compute_qlib_compatible_metrics_from_daily_report",
    "run_portfolio_backtest_e2e",
    "validate_portfolio_v1_adv_warmup",
    "validate_portfolio_v1_eval_requirements",
]


def __getattr__(name: str) -> Any:
    if name in {
        "CapacityConstraints",
        "CapitalSensitivityPoint",
        "PortfolioCapacitySummary",
        "analyze_fills_capacity",
        "estimate_portfolio_capacity",
        "evaluate_capital_level",
        "run_capital_sensitivity_analysis",
    }:
        from . import capacity as _capacity

        return getattr(_capacity, name)
    if name in {"PortfolioBacktestResult", "SUPPORTED_PORTFOLIO_BACKTEST_METRICS"}:
        from . import common as _common

        return getattr(_common, name)
    if name in {
        "PortfolioBacktestInput",
        "build_portfolio_backtest_input",
        "resolve_portfolio_v1_backtest_defaults",
        "run_portfolio_backtest_e2e",
        "validate_portfolio_v1_adv_warmup",
        "validate_portfolio_v1_eval_requirements",
    }:
        from . import interface as _interface

        return getattr(_interface, name)
    if name == "run_portfolio_backtest":
        from . import engine as _engine

        return getattr(_engine, name)
    if name == "compute_qlib_compatible_metrics":
        from . import metrics as _metrics

        return getattr(_metrics, name)
    if name == "compute_qlib_compatible_metrics_from_daily_report":
        from . import metrics as _metrics

        return getattr(_metrics, name)
    if name in {
        "EXECUTION_SCHEMA_VERSION",
        "AccountResultBatch",
        "AccountStateBatch",
        "ExecutionPolicy",
        "ExecutionResult",
        "FillResultBatch",
        "MarketStateBatch",
        "OrderIntentBatch",
        "PreflightResultBatch",
    }:
        from . import execution_schema as _execution_schema

        return getattr(_execution_schema, name)
    if name == "execute_daily_intents":
        from . import execution_coordinator as _execution_coordinator

        return getattr(_execution_coordinator, name)
    if name in {"PandasExecutionResult", "execute_pandas_daily_intents"}:
        from . import execution_adapters as _execution_adapters

        return getattr(_execution_adapters, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
