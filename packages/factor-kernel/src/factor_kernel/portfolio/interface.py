"""Framework-local interfaces for portfolio_v1 end-to-end execution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .common import PortfolioBacktestResult
from .costs import cost_spec_from_config
from .engine import run_portfolio_backtest

SUPPORTED_CONSTRUCTION_METHODS = {"topk", "topk_drop", "stable", "qlib_topk_drop"}


@dataclass
class PortfolioBacktestInput:
    prediction_df: pd.DataFrame
    execution_panel_df: pd.DataFrame
    benchmark_panel_df: pd.DataFrame | None
    horizon: str
    strategy_mode: str
    construction_method: str
    top_k: int
    drop_n: int
    rebalance_every_n_days: int
    weighting: str
    buffer: int
    min_trade_threshold: float
    drop_st: bool
    risk_degree: float
    tie_break: str
    trade_delay: int
    entry_price: str
    non_tradable_action: str
    fill_model: str
    max_fill_ratio: float
    missing_return_policy: str
    execution_backend: str
    trade_unit: float | None
    limit_trade_mode: str
    commission_bps: float
    slippage_bps: float
    buy_cost_bps: float | None
    sell_cost_bps: float | None
    min_cost: float
    signal_stability_enabled: bool
    signal_stability_penalty_strength: float
    signal_diagnostics_enabled: bool
    initial_cash: float
    metric_names: list[str] | None
    impact_model: str = "disabled"
    impact_coefficient: float = 0.0
    impact_exponent: float = 0.5
    adv_window: int = 20
    impact_max_bps: float | None = None
    reference_frame: pd.DataFrame | None = None
    reference_mode: str = "legacy"
    reference_min_match_ratio: float = 1.0
    limit_gate_mode: str = "legacy_close"
    cost_mode: str = "legacy"


def _supported_limit_gate_modes() -> tuple[str, ...]:
    """The declared capability list for this backend, via a lazy import.

    ``portfolio/*`` must not import ``backtest_api`` at module scope; the kernel
    keeps that dependency one-way. The table lives in the API contract because
    both backends declare against it.
    """
    from factor_kernel.backtest_api.contracts import (
        PORTFOLIO_V1_BACKEND,
        supported_limit_gate_modes,
    )

    return supported_limit_gate_modes(PORTFOLIO_V1_BACKEND)


def resolve_portfolio_v1_backtest_defaults(backtest_cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve framework-level defaults for portfolio_v1 sub-config."""
    resolved = deepcopy(backtest_cfg)
    construction_cfg = resolved.setdefault("construction", {})
    construction_cfg.setdefault("method", "topk")
    if "top_k" in construction_cfg:
        construction_cfg.setdefault("drop_n", int(construction_cfg["top_k"]))
    construction_cfg.setdefault("rebalance_every_n_days", 1)
    construction_cfg.setdefault("weighting", "equal")
    construction_cfg.setdefault("buffer", 0)
    construction_cfg.setdefault("min_trade_threshold", 0.0)
    construction_cfg.setdefault("drop_st", False)
    construction_cfg.setdefault("risk_degree", 1.0)
    construction_cfg.setdefault("tie_break", "instrument_asc")
    signal_stability_cfg = construction_cfg.setdefault("signal_stability", {})
    signal_stability_cfg.setdefault("enabled", False)
    signal_stability_cfg.setdefault("penalty_strength", 0.0)
    signal_diagnostics_cfg = construction_cfg.setdefault("signal_diagnostics", {})
    signal_diagnostics_cfg.setdefault("enabled", True)

    execution_cfg = resolved.setdefault("execution", {})
    execution_cfg.setdefault("trade_delay", 1)
    execution_cfg.setdefault("entry_price", "close")
    execution_cfg.setdefault("non_tradable_action", "carry")
    execution_cfg.setdefault("fill_model", "full")
    execution_cfg.setdefault("max_fill_ratio", 1.0)
    execution_cfg.setdefault("missing_return_policy", "raise")
    execution_cfg.setdefault("execution_backend", "pandas")
    execution_cfg.setdefault("trade_unit", None)
    execution_cfg.setdefault("limit_trade_mode", "directional")
    execution_cfg.setdefault("impact_model", "disabled")
    execution_cfg.setdefault("impact_coefficient", 0.0)
    execution_cfg.setdefault("impact_exponent", 0.5)
    execution_cfg.setdefault("adv_window", 20)
    execution_cfg.setdefault("impact_max_bps", None)
    execution_cfg.setdefault("reference_mode", "legacy")
    execution_cfg.setdefault("reference_min_match_ratio", 1.0)
    execution_cfg.setdefault("limit_gate_mode", "legacy_close")
    # Resolve before reference loading, validation and typed-input construction.
    execution_cfg["limit_gate_mode"] = str(execution_cfg["limit_gate_mode"]).strip().lower()

    costs = cost_spec_from_config(resolved)
    if (
        costs.cost_mode != "legacy"
        and str(resolved.get("engine", "portfolio_v1")).strip().lower() != "portfolio_v1"
    ):
        raise ValueError("costs.cost_mode='separate_slippage' is supported only by portfolio_v1.")
    costs_cfg = resolved.setdefault("costs", {})
    costs_cfg["cost_mode"] = costs.cost_mode
    costs_cfg.setdefault("commission_bps", costs.commission_bps)
    # Preserve omission for legacy side rates so re-validation can distinguish
    # the historical fallback from an explicitly configured nonzero slippage.
    has_side_rate = costs.buy_cost_bps is not None or costs.sell_cost_bps is not None
    if costs.cost_mode != "legacy" or not has_side_rate:
        costs_cfg.setdefault("slippage_bps", costs.slippage_bps)
    costs_cfg.setdefault("min_cost", costs.min_cost)

    account_cfg = resolved.setdefault("account", {})
    account_cfg.setdefault("initial_cash", 1.0)
    return resolved


def validate_portfolio_v1_eval_requirements(
    backtest_cfg: dict[str, Any],
    *,
    load_feature_panel: bool,
) -> None:
    """Validate evaluation requirements specific to portfolio_v1 engine."""
    cost_spec_from_config(backtest_cfg)
    if not load_feature_panel:
        raise ValueError("portfolio_v1 backtest requires eval.load_feature_panel=true.")

    construction_cfg = backtest_cfg.get("construction", {})
    construction_method = str(construction_cfg.get("method", "topk")).strip().lower()
    if construction_method not in SUPPORTED_CONSTRUCTION_METHODS:
        raise ValueError(
            "portfolio_v1 construction.method must be one of: "
            "topk, topk_drop, stable, qlib_topk_drop."
        )
    if str(construction_cfg.get("weighting", "equal")).strip().lower() != "equal":
        raise ValueError("portfolio_v1 currently only supports construction.weighting='equal'.")

    if "top_k" not in construction_cfg:
        raise ValueError(
            "portfolio_v1 requires eval.backtest.construction.top_k to be set explicitly; "
            "eval.backtest.layered_top_k only controls layered diagnostics."
        )

    construction_top_k = int(construction_cfg["top_k"])
    if construction_top_k <= 0:
        raise ValueError("portfolio_v1 requires construction.top_k > 0.")

    construction_drop_n = int(construction_cfg.get("drop_n", construction_top_k))
    if construction_drop_n <= 0:
        raise ValueError("portfolio_v1 requires construction.drop_n > 0.")
    if construction_drop_n > construction_top_k:
        raise ValueError("portfolio_v1 requires construction.drop_n <= construction.top_k.")

    if int(construction_cfg.get("rebalance_every_n_days", 0)) <= 0:
        raise ValueError("portfolio_v1 requires construction.rebalance_every_n_days > 0.")
    if int(construction_cfg.get("buffer", 0)) < 0:
        raise ValueError("portfolio_v1 requires construction.buffer >= 0.")
    if float(construction_cfg.get("min_trade_threshold", 0.0)) < 0.0:
        raise ValueError("portfolio_v1 requires construction.min_trade_threshold >= 0.")
    risk_degree = float(construction_cfg.get("risk_degree", 1.0))
    if risk_degree < 0.0 or risk_degree > 1.0:
        raise ValueError("portfolio_v1 requires construction.risk_degree in [0, 1].")
    if str(construction_cfg.get("tie_break", "instrument_asc")).strip().lower() not in {
        "instrument_asc",
        "none",
    }:
        raise ValueError(
            "portfolio_v1 requires construction.tie_break to be 'instrument_asc' or 'none'."
        )
    signal_stability_cfg = construction_cfg.get("signal_stability", {})
    if float(signal_stability_cfg.get("penalty_strength", 0.0)) < 0.0:
        raise ValueError(
            "portfolio_v1 requires construction.signal_stability.penalty_strength >= 0."
        )

    execution_cfg = backtest_cfg.get("execution", {})
    if "accounting_profile" in execution_cfg:
        raise ValueError(
            "portfolio_v1 execution.accounting_profile has been removed. "
            "Remove the key for daily account bookkeeping or use the original release "
            "to replay a historical forward_return run."
        )
    if execution_cfg.get("reference_mode", "legacy") not in {"legacy", "optional", "required"}:
        raise ValueError(
            "portfolio_v1 execution.reference_mode must be legacy, optional or required."
        )
    reference_min_match_ratio = float(execution_cfg.get("reference_min_match_ratio", 1.0))
    if not 0.0 <= reference_min_match_ratio <= 1.0:
        raise ValueError("portfolio_v1 execution.reference_min_match_ratio must be within [0, 1].")
    limit_gate_mode = str(execution_cfg.get("limit_gate_mode", "legacy_close")).strip().lower()
    if limit_gate_mode not in {"legacy_close", "causal_open"}:
        raise ValueError(
            "portfolio_v1 execution.limit_gate_mode must be legacy_close or causal_open."
        )
    supported_gate_modes = _supported_limit_gate_modes()
    if limit_gate_mode not in supported_gate_modes:
        raise ValueError(
            "portfolio_v1 execution.limit_gate_mode="
            f"{limit_gate_mode!r} is not declared by the portfolio_v1 backend "
            f"(supported: {list(supported_gate_modes)!r})."
        )
    if limit_gate_mode == "causal_open":
        if reference_min_match_ratio != 1.0:
            raise ValueError(
                "portfolio_v1 causal_open limit gating requires "
                "execution.reference_min_match_ratio=1.0."
            )
        if str(execution_cfg.get("entry_price", "close")).strip().lower() != "open":
            raise ValueError("portfolio_v1 causal_open limit gating requires entry_price='open'.")
        if execution_cfg.get("reference_mode", "legacy") != "required":
            raise ValueError(
                "portfolio_v1 causal_open limit gating requires reference_mode='required'."
            )
    if str(execution_cfg.get("non_tradable_action", "carry")).strip().lower() not in {
        "carry",
        "rebalance_carry",
    }:
        raise ValueError(
            "portfolio_v1 execution.non_tradable_action must be one of: carry, rebalance_carry."
        )
    if str(execution_cfg.get("fill_model", "full")).strip().lower() not in {"full", "partial"}:
        raise ValueError("portfolio_v1 execution.fill_model must be one of: full, partial.")
    if str(execution_cfg.get("missing_return_policy", "raise")).strip().lower() not in {
        "raise",
        "zero",
    }:
        raise ValueError(
            "portfolio_v1 execution.missing_return_policy must be one of: raise, zero."
        )
    execution_backend = str(execution_cfg.get("execution_backend", "pandas")).strip().lower()
    if execution_backend not in {"pandas", "numpy"}:
        raise ValueError("portfolio_v1 execution.execution_backend must be one of: pandas, numpy.")
    max_fill_ratio = float(execution_cfg.get("max_fill_ratio", 1.0))
    if max_fill_ratio < 0.0 or max_fill_ratio > 1.0:
        raise ValueError("portfolio_v1 requires execution.max_fill_ratio in [0, 1].")
    trade_unit = execution_cfg.get("trade_unit")
    if trade_unit is not None and float(trade_unit) <= 0.0:
        raise ValueError("portfolio_v1 requires execution.trade_unit to be positive or null.")
    if str(execution_cfg.get("limit_trade_mode", "directional")).strip().lower() not in {
        "directional",
        "all_trades",
    }:
        raise ValueError(
            "portfolio_v1 execution.limit_trade_mode must be 'directional' or 'all_trades'."
        )
    impact_model = str(execution_cfg.get("impact_model", "disabled")).strip().lower()
    if impact_model not in {"disabled", "sqrt"}:
        raise ValueError("portfolio_v1 execution.impact_model must be 'disabled' or 'sqrt'.")
    impact_coeff = float(execution_cfg.get("impact_coefficient", 0.0))
    if impact_coeff < 0.0:
        raise ValueError("portfolio_v1 execution.impact_coefficient must be non-negative.")
    impact_exp = float(execution_cfg.get("impact_exponent", 0.5))
    if impact_exp <= 0.0:
        raise ValueError("portfolio_v1 execution.impact_exponent must be positive.")
    adv_window = int(execution_cfg.get("adv_window", 20))
    if adv_window < 1:
        raise ValueError("portfolio_v1 execution.adv_window must be at least 1.")
    impact_max_bps = execution_cfg.get("impact_max_bps")
    if impact_max_bps is not None and float(impact_max_bps) < 0.0:
        raise ValueError("portfolio_v1 execution.impact_max_bps must be non-negative or null.")

    costs_cfg = backtest_cfg.get("costs", {})
    for cost_key in [
        "commission_bps",
        "slippage_bps",
        "buy_cost_bps",
        "sell_cost_bps",
        "min_cost",
    ]:
        if cost_key in costs_cfg and costs_cfg[cost_key] is not None:
            if float(costs_cfg[cost_key]) < 0.0:
                raise ValueError(f"portfolio_v1 costs.{cost_key} must be non-negative.")


def validate_portfolio_v1_adv_warmup(
    *,
    prediction_df: pd.DataFrame | None = None,
    execution_panel_df: pd.DataFrame | None = None,
    adv_window: int | None = None,
    trade_delay: int = 1,
    impact_model: str = "disabled",
    backtest_input: PortfolioBacktestInput | None = None,
) -> None:
    """Validate that the execution panel contains sufficient historical data to warm up ADV.

    When impact_model != "disabled", checks that for each target instrument in prediction_df,
    there exist at least adv_window consecutive trading days prior to the first execution date
    with valid trading data.
    """
    if backtest_input is not None:
        prediction_df = backtest_input.prediction_df
        execution_panel_df = backtest_input.execution_panel_df
        adv_window = backtest_input.adv_window
        trade_delay = backtest_input.trade_delay
        impact_model = backtest_input.impact_model

    normalized_impact = str(impact_model).strip().lower()
    if normalized_impact == "disabled":
        return

    eff_window = int(adv_window) if adv_window is not None else 20
    if eff_window < 1:
        raise ValueError(f"adv_window must be at least 1, got {eff_window}.")

    if prediction_df is None or prediction_df.empty:
        return
    if execution_panel_df is None or execution_panel_df.empty:
        raise ValueError("ADV warmup validation failed: execution panel is empty.")

    pred_dates = pd.to_datetime(prediction_df["datetime"]).drop_duplicates().sort_values()
    if pred_dates.empty:
        return

    market_dates = pd.to_datetime(execution_panel_df["datetime"]).drop_duplicates().sort_values()
    date_to_idx = {d: i for i, d in enumerate(market_dates)}

    first_signal_date = pred_dates.iloc[0]
    if first_signal_date not in date_to_idx:
        raise ValueError(
            f"ADV warmup validation failed: first signal date {str(first_signal_date.date())} "
            f"not found in execution panel trading calendar."
        )

    first_signal_idx = date_to_idx[first_signal_date]
    first_exec_idx = first_signal_idx + int(trade_delay)
    if first_exec_idx >= len(market_dates):
        raise ValueError(
            f"ADV warmup validation failed: first execution index {first_exec_idx} "
            f"exceeds available execution calendar."
        )

    first_execution_date = market_dates.iloc[first_exec_idx]
    first_exec_date_str = str(first_execution_date.date())

    prior_market_dates = market_dates.iloc[:first_exec_idx]
    available_dates = [str(d.date()) for d in prior_market_dates]
    target_instruments = sorted(prediction_df["instrument"].dropna().astype(str).unique().tolist())

    if len(prior_market_dates) < eff_window:
        raise ValueError(
            f"ADV warmup validation failed: first execution date is {first_exec_date_str}, "
            f"requiring {eff_window} consecutive warmup trading days prior to it, "
            f"but only {len(prior_market_dates)} available (available dates: {available_dates}). "
            f"Target instruments: {target_instruments}."
        )

    warmup_dates = market_dates.iloc[first_exec_idx - eff_window : first_exec_idx]
    warmup_date_strs = [str(d.date()) for d in warmup_dates]

    warmup_panel = execution_panel_df[
        pd.to_datetime(execution_panel_df["datetime"]).isin(warmup_dates)
    ].copy()
    warmup_panel["_date_str"] = pd.to_datetime(warmup_panel["datetime"]).dt.strftime("%Y-%m-%d")
    warmup_panel["_inst_str"] = warmup_panel["instrument"].astype(str)

    has_amount = "amount" in warmup_panel.columns
    if has_amount:
        warmup_panel["_valid_amt"] = (
            pd.to_numeric(warmup_panel["amount"], errors="coerce").fillna(0.0) > 1e-12
        )
    else:
        warmup_panel["_valid_amt"] = True

    for inst in target_instruments:
        inst_rows = warmup_panel[(warmup_panel["_inst_str"] == inst) & warmup_panel["_valid_amt"]]
        present_dates = set(inst_rows["_date_str"])
        missing_dates = [d for d in warmup_date_strs if d not in present_dates]
        if missing_dates:
            avail_for_inst = [d for d in warmup_date_strs if d in present_dates]
            raise ValueError(
                f"ADV warmup validation failed: instrument '{inst}' missing valid trading data "
                f"on {len(missing_dates)} dates in the {eff_window}-day warmup window prior to "
                f"first execution date {first_exec_date_str}. "
                f"Required window: {warmup_date_strs}, available: {avail_for_inst}, missing: {missing_dates}."
            )


def build_portfolio_backtest_input(
    *,
    prediction_df: pd.DataFrame,
    execution_panel_df: pd.DataFrame,
    backtest_cfg: dict[str, Any],
    metric_names: list[str] | None,
    benchmark_panel_df: pd.DataFrame | None = None,
    check_adv_warmup: bool = False,
    reference_frame: pd.DataFrame | None = None,
) -> PortfolioBacktestInput:
    """Build typed backtest input from resolved evaluation config."""
    costs = cost_spec_from_config(backtest_cfg)
    construction_cfg = backtest_cfg.get("construction", {})
    execution_cfg = backtest_cfg.get("execution", {})
    if "accounting_profile" in execution_cfg:
        raise ValueError(
            "portfolio_v1 execution.accounting_profile has been removed. "
            "Remove the key for daily account bookkeeping or use the original release "
            "to replay a historical forward_return run."
        )
    costs_cfg = backtest_cfg.get("costs", {})
    account_cfg = backtest_cfg.get("account", {})
    construction_top_k = int(construction_cfg["top_k"])
    signal_stability_cfg = construction_cfg.get("signal_stability", {})
    signal_diagnostics_cfg = construction_cfg.get("signal_diagnostics", {})
    backtest_input = PortfolioBacktestInput(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel_df,
        reference_frame=reference_frame,
        reference_mode=str(execution_cfg.get("reference_mode", "legacy")),
        reference_min_match_ratio=float(execution_cfg.get("reference_min_match_ratio", 1.0)),
        limit_gate_mode=str(execution_cfg.get("limit_gate_mode", "legacy_close")),
        benchmark_panel_df=benchmark_panel_df,
        horizon=str(backtest_cfg.get("horizon", "1d")),
        strategy_mode=str(backtest_cfg.get("strategy_mode", "long_only")),
        construction_method=str(construction_cfg.get("method", "topk")),
        top_k=construction_top_k,
        drop_n=int(construction_cfg.get("drop_n", construction_top_k)),
        rebalance_every_n_days=int(construction_cfg.get("rebalance_every_n_days", 1)),
        weighting=str(construction_cfg.get("weighting", "equal")),
        buffer=int(construction_cfg.get("buffer", 0)),
        min_trade_threshold=float(construction_cfg.get("min_trade_threshold", 0.0)),
        drop_st=bool(construction_cfg.get("drop_st", False)),
        risk_degree=float(construction_cfg.get("risk_degree", 1.0)),
        tie_break=str(construction_cfg.get("tie_break", "instrument_asc")),
        trade_delay=int(execution_cfg.get("trade_delay", 1)),
        entry_price=str(execution_cfg.get("entry_price", "close")),
        non_tradable_action=str(execution_cfg.get("non_tradable_action", "carry")),
        fill_model=str(execution_cfg.get("fill_model", "full")),
        max_fill_ratio=float(execution_cfg.get("max_fill_ratio", 1.0)),
        missing_return_policy=str(execution_cfg.get("missing_return_policy", "raise")),
        execution_backend=str(execution_cfg.get("execution_backend", "pandas")),
        trade_unit=_optional_float(execution_cfg.get("trade_unit")),
        limit_trade_mode=str(execution_cfg.get("limit_trade_mode", "directional")),
        impact_model=str(execution_cfg.get("impact_model", "disabled")),
        impact_coefficient=float(execution_cfg.get("impact_coefficient", 0.0)),
        impact_exponent=float(execution_cfg.get("impact_exponent", 0.5)),
        adv_window=int(execution_cfg.get("adv_window", 20)),
        impact_max_bps=_optional_float(execution_cfg.get("impact_max_bps")),
        cost_mode=costs.cost_mode,
        commission_bps=float(costs.commission_bps),
        slippage_bps=float(costs.slippage_bps),
        buy_cost_bps=_optional_float(costs_cfg.get("buy_cost_bps")),
        sell_cost_bps=_optional_float(costs_cfg.get("sell_cost_bps")),
        min_cost=float(costs_cfg.get("min_cost", 0.0)),
        signal_stability_enabled=bool(signal_stability_cfg.get("enabled", False)),
        signal_stability_penalty_strength=float(signal_stability_cfg.get("penalty_strength", 0.0)),
        signal_diagnostics_enabled=bool(signal_diagnostics_cfg.get("enabled", True)),
        initial_cash=float(account_cfg.get("initial_cash", 1.0)),
        metric_names=metric_names,
    )
    if check_adv_warmup:
        validate_portfolio_v1_adv_warmup(backtest_input=backtest_input)
    return backtest_input


def _validate_e2e_deal_prices(backtest_input: PortfolioBacktestInput) -> None:
    """Reject non-positive execution prices for the evaluation date/instrument scope."""
    field = str(backtest_input.entry_price).strip().lower()
    panel = backtest_input.execution_panel_df
    if field not in panel.columns or panel.empty or backtest_input.prediction_df.empty:
        return
    prices = pd.to_numeric(panel[field], errors="coerce")
    if not prices.le(0).any():
        return
    predictions = backtest_input.prediction_df
    horizon = str(backtest_input.horizon).strip().lower()
    predictions = predictions.loc[predictions["horizon"].astype(str).str.lower() == horizon]
    if predictions.empty:
        return
    dates = pd.to_datetime(predictions["datetime"])
    panel_dates = pd.to_datetime(panel["datetime"])
    calendar = pd.DatetimeIndex(panel_dates.unique()).sort_values()
    last = calendar.searchsorted(dates.max(), side="right") - 1
    if last < 0:
        return
    end = calendar[min(last + max(backtest_input.trade_delay, 0), len(calendar) - 1)]
    scoped = panel_dates.between(dates.min(), end)
    instruments = predictions["instrument"].astype(str).str.strip().unique()
    scoped &= panel["instrument"].astype(str).str.strip().isin(instruments)
    invalid = panel.loc[scoped & prices.le(0)]
    if invalid.empty:
        return
    row = invalid.iloc[0]
    raise ValueError(
        f"Non-positive deal price on {pd.Timestamp(row['datetime']):%Y-%m-%d} "
        f"for {row['instrument']}: {field}={row[field]}"
    )


def run_portfolio_backtest_e2e(backtest_input: PortfolioBacktestInput) -> PortfolioBacktestResult:
    """Framework-endpoint for end-to-end portfolio_v1 run.

    This is where the backend capability contract is enforced for this entry
    point: callers may reach the engine without going through either
    ``backtest_api`` or ``validate_portfolio_v1_eval_requirements``, so the
    declared capability list has to be checked here too (internal #333).
    """
    _validate_e2e_deal_prices(backtest_input)
    limit_gate_mode = str(backtest_input.limit_gate_mode).strip().lower()
    supported_gate_modes = _supported_limit_gate_modes()
    if limit_gate_mode not in supported_gate_modes:
        raise ValueError(
            "portfolio_v1 execution.limit_gate_mode="
            f"{limit_gate_mode!r} is not declared by the "
            f"portfolio_v1 backend (supported: {list(supported_gate_modes)!r})."
        )
    return run_portfolio_backtest(
        prediction_df=backtest_input.prediction_df,
        execution_panel_df=backtest_input.execution_panel_df,
        benchmark_panel_df=backtest_input.benchmark_panel_df,
        horizon=backtest_input.horizon,
        strategy_mode=backtest_input.strategy_mode,
        construction_method=backtest_input.construction_method,
        top_k=backtest_input.top_k,
        drop_n=backtest_input.drop_n,
        rebalance_every_n_days=backtest_input.rebalance_every_n_days,
        weighting=backtest_input.weighting,
        buffer=backtest_input.buffer,
        min_trade_threshold=backtest_input.min_trade_threshold,
        drop_st=backtest_input.drop_st,
        risk_degree=backtest_input.risk_degree,
        tie_break=backtest_input.tie_break,
        trade_delay=backtest_input.trade_delay,
        entry_price=backtest_input.entry_price,
        non_tradable_action=backtest_input.non_tradable_action,
        fill_model=backtest_input.fill_model,
        max_fill_ratio=backtest_input.max_fill_ratio,
        missing_return_policy=backtest_input.missing_return_policy,
        execution_backend=backtest_input.execution_backend,
        trade_unit=backtest_input.trade_unit,
        limit_trade_mode=backtest_input.limit_trade_mode,
        commission_bps=backtest_input.commission_bps,
        slippage_bps=backtest_input.slippage_bps,
        cost_mode=backtest_input.cost_mode,
        buy_cost_bps=backtest_input.buy_cost_bps,
        sell_cost_bps=backtest_input.sell_cost_bps,
        min_cost=backtest_input.min_cost,
        impact_model=backtest_input.impact_model,
        impact_coefficient=backtest_input.impact_coefficient,
        impact_exponent=backtest_input.impact_exponent,
        adv_window=backtest_input.adv_window,
        impact_max_bps=backtest_input.impact_max_bps,
        signal_stability_enabled=backtest_input.signal_stability_enabled,
        signal_stability_penalty_strength=backtest_input.signal_stability_penalty_strength,
        signal_diagnostics_enabled=backtest_input.signal_diagnostics_enabled,
        initial_cash=backtest_input.initial_cash,
        metric_names=backtest_input.metric_names,
        reference_frame=backtest_input.reference_frame,
        reference_mode=backtest_input.reference_mode,
        reference_min_match_ratio=backtest_input.reference_min_match_ratio,
        limit_gate_mode=limit_gate_mode,
    )


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)
