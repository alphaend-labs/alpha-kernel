"""Portfolio backtest main loop."""

from __future__ import annotations

from datetime import datetime
from typing import cast

import numpy as np
import pandas as pd

from ..schemas import validate_backtest_frame, validate_feature_panel_for_eval
from .accounting import (
    apply_fills,
    build_portfolio_curve,
    mark_holdings_to_qlib_bar_close,
    snapshot_holdings,
)
from .accounting_numpy import mark_holdings_to_qlib_bar_close_numpy
from .common import PortfolioBacktestResult, concat_frames
from .construction import (
    build_equal_weight_targets,
    build_qlib_topk_dropout_orders,
    build_rebalance_orders,
    current_holdings_frame,
    score_signal_stability,
    select_rebalance_candidates,
    summarize_boundary_ties,
)
from .costs import CostSpec, default_slippage_bps, normalize_cost_mode
from .execution import FILL_FRAME_COLUMNS
from .execution_adapters import execute_pandas_daily_intents
from .execution_schema import ExecutionPolicy
from .market import compute_benchmark_return, prepare_benchmark_returns, prepare_execution_panel
from .metrics import (
    compute_portfolio_diagnostics,
    compute_portfolio_metrics,
    compute_qlib_compatible_metrics,
    normalize_metric_names,
)
from .signal import SUPPORTED_TIE_BREAKS, prepare_selection_signal


def run_portfolio_backtest(
    prediction_df: pd.DataFrame,
    execution_panel_df: pd.DataFrame,
    *,
    benchmark_panel_df: pd.DataFrame | None = None,
    horizon: str = "1d",
    strategy_mode: str = "long_only",
    construction_method: str = "topk",
    top_k: int = 50,
    drop_n: int | None = None,
    rebalance_every_n_days: int = 1,
    weighting: str = "equal",
    buffer: int = 0,
    min_trade_threshold: float = 0.0,
    drop_st: bool = False,
    risk_degree: float = 1.0,
    tie_break: str = "instrument_asc",
    trade_delay: int = 1,
    entry_price: str = "close",
    non_tradable_action: str = "carry",
    fill_model: str = "full",
    max_fill_ratio: float = 1.0,
    commission_bps: float = 3.0,
    slippage_bps: float | None = None,
    cost_mode: str = "legacy",
    buy_cost_bps: float | None = None,
    sell_cost_bps: float | None = None,
    min_cost: float = 0.0,
    impact_model: str = "disabled",
    impact_coefficient: float = 0.0,
    impact_exponent: float = 0.5,
    adv_window: int = 20,
    impact_max_bps: float | None = None,
    signal_stability_enabled: bool = False,
    signal_stability_penalty_strength: float = 0.0,
    signal_diagnostics_enabled: bool = True,
    missing_return_policy: str = "raise",
    execution_backend: str = "pandas",
    initial_cash: float = 1.0,
    trade_unit: float | None = None,
    limit_trade_mode: str = "directional",
    metric_names: list[str] | None = None,
    reference_frame: pd.DataFrame | None = None,
    reference_mode: str = "legacy",
    reference_min_match_ratio: float = 1.0,
    limit_gate_mode: str = "legacy_close",
) -> PortfolioBacktestResult:
    """Run a minimal holdings-based long-only backtest."""
    cost_mode = normalize_cost_mode(cost_mode)
    slippage_bps = default_slippage_bps(cost_mode) if slippage_bps is None else slippage_bps
    costs = CostSpec(cost_mode, commission_bps, slippage_bps, buy_cost_bps, sell_cost_bps, min_cost)
    validate_backtest_frame(prediction_df)
    validate_feature_panel_for_eval(execution_panel_df)
    requested_metrics = normalize_metric_names(metric_names)

    normalized_mode = str(strategy_mode).strip().lower()
    normalized_construction = str(construction_method).strip().lower()
    normalized_weighting = str(weighting).strip().lower()
    normalized_action = str(non_tradable_action).strip().lower()
    normalized_fill_model = str(fill_model).strip().lower()
    normalized_price = str(entry_price).strip().lower()
    normalized_horizon = str(horizon).strip().lower()
    normalized_missing_return_policy = str(missing_return_policy).strip().lower()
    normalized_execution_backend = str(execution_backend).strip().lower()
    normalized_limit_trade_mode = str(limit_trade_mode).strip().lower()
    normalized_limit_gate_mode = str(limit_gate_mode).strip().lower()
    if normalized_limit_gate_mode not in {"legacy_close", "causal_open"}:
        raise ValueError(
            "portfolio_v1 execution.limit_gate_mode must be legacy_close or causal_open."
        )
    normalized_reference_min_match_ratio = float(reference_min_match_ratio)
    if not 0.0 <= normalized_reference_min_match_ratio <= 1.0:
        raise ValueError("portfolio_v1 execution.reference_min_match_ratio must be within [0, 1].")
    if normalized_limit_gate_mode == "causal_open" and normalized_reference_min_match_ratio != 1.0:
        raise ValueError(
            "portfolio_v1 causal_open limit gating requires reference_min_match_ratio=1.0."
        )
    if normalized_limit_gate_mode == "causal_open" and normalized_price != "open":
        raise ValueError("portfolio_v1 causal_open limit gating requires entry_price='open'.")
    if (
        normalized_limit_gate_mode == "causal_open"
        and str(reference_mode).strip().lower() != "required"
    ):
        raise ValueError(
            "portfolio_v1 causal_open limit gating requires reference_mode='required'."
        )
    normalized_tie_break = str(tie_break).strip().lower()
    normalized_impact_model = str(impact_model).strip().lower()
    if normalized_impact_model not in {"disabled", "sqrt"}:
        raise ValueError("portfolio_v1 execution.impact_model must be 'disabled' or 'sqrt'.")
    if float(impact_coefficient) < 0.0:
        raise ValueError("portfolio_v1 execution.impact_coefficient must be non-negative.")
    if float(impact_exponent) <= 0.0:
        raise ValueError("portfolio_v1 execution.impact_exponent must be positive.")
    if int(adv_window) <= 0:
        raise ValueError("portfolio_v1 execution.adv_window must be positive.")
    if impact_max_bps is not None and float(impact_max_bps) < 0.0:
        raise ValueError("portfolio_v1 execution.impact_max_bps must be non-negative or None.")
    if normalized_horizon != "1d":
        raise ValueError("portfolio_v1 currently only supports horizon='1d'.")
    if normalized_mode != "long_only":
        raise ValueError("portfolio_v1 currently only supports strategy_mode='long_only'.")
    if normalized_construction not in {"topk", "topk_drop", "stable", "qlib_topk_drop"}:
        raise ValueError(
            "portfolio_v1 construction_method must be 'topk', 'topk_drop', 'stable', "
            "or 'qlib_topk_drop'."
        )
    if normalized_weighting != "equal":
        raise ValueError("portfolio_v1 currently only supports weighting='equal'.")
    if normalized_action not in {"carry", "rebalance_carry"}:
        raise ValueError("portfolio_v1 non_tradable_action must be one of: carry, rebalance_carry.")
    if normalized_fill_model not in {"full", "partial"}:
        raise ValueError("portfolio_v1 execution.fill_model must be one of: full, partial.")
    if normalized_price not in {"open", "close"}:
        raise ValueError("portfolio_v1 entry_price must be 'open' or 'close'.")
    if normalized_missing_return_policy not in {"raise", "zero"}:
        raise ValueError("portfolio_v1 missing_return_policy must be one of: raise, zero.")
    if normalized_execution_backend not in {"pandas", "numpy"}:
        raise ValueError("portfolio_v1 execution_backend must be one of: pandas, numpy.")
    if normalized_limit_trade_mode not in {"directional", "all_trades"}:
        raise ValueError("portfolio_v1 limit_trade_mode must be 'directional' or 'all_trades'.")
    if top_k <= 0:
        raise ValueError("portfolio_v1 top_k must be positive.")
    if rebalance_every_n_days <= 0:
        raise ValueError("portfolio_v1 rebalance_every_n_days must be positive.")
    if buffer < 0:
        raise ValueError("portfolio_v1 buffer must be non-negative.")
    if trade_delay < 0:
        raise ValueError("portfolio_v1 trade_delay must be non-negative.")
    if float(min_trade_threshold) < 0.0:
        raise ValueError("portfolio_v1 min_trade_threshold must be non-negative.")
    if float(risk_degree) < 0.0 or float(risk_degree) > 1.0:
        raise ValueError("portfolio_v1 construction.risk_degree must be within [0, 1].")
    if normalized_tie_break not in SUPPORTED_TIE_BREAKS:
        raise ValueError("portfolio_v1 tie_break must be one of: instrument_asc, none.")
    if float(max_fill_ratio) < 0.0 or float(max_fill_ratio) > 1.0:
        raise ValueError("portfolio_v1 execution.max_fill_ratio must be within [0, 1].")
    if buy_cost_bps is not None and float(buy_cost_bps) < 0.0:
        raise ValueError("portfolio_v1 buy_cost_bps must be non-negative.")
    if sell_cost_bps is not None and float(sell_cost_bps) < 0.0:
        raise ValueError("portfolio_v1 sell_cost_bps must be non-negative.")
    if float(min_cost) < 0.0:
        raise ValueError("portfolio_v1 min_cost must be non-negative.")
    if float(signal_stability_penalty_strength) < 0.0:
        raise ValueError("portfolio_v1 signal_stability.penalty_strength must be non-negative.")
    if float(initial_cash) <= 0.0:
        raise ValueError("portfolio_v1 account.initial_cash must be positive.")
    if trade_unit is not None and float(trade_unit) <= 0.0:
        raise ValueError("portfolio_v1 trade_unit must be positive or None.")

    resolved_drop_n = int(top_k) if drop_n is None else int(drop_n)
    if resolved_drop_n <= 0:
        raise ValueError("portfolio_v1 drop_n must be positive.")
    if resolved_drop_n > top_k:
        raise ValueError("portfolio_v1 drop_n must be less than or equal to top_k.")

    signal_df = prediction_df[
        prediction_df["horizon"].astype(str).str.lower() == normalized_horizon
    ].copy()
    if signal_df.empty:
        raise ValueError(f"No prediction rows found for backtest horizon={horizon!r}")
    signal_df["datetime"] = pd.to_datetime(signal_df["datetime"])

    market_df = prepare_execution_panel(
        execution_panel_df,
        adv_window=int(adv_window),
        reference_frame=reference_frame,
        reference_mode=reference_mode,
        reference_min_match_ratio=normalized_reference_min_match_ratio,
        limit_gate_mode=normalized_limit_gate_mode,
    )
    # pandas deep-copies ``attrs`` into every derived frame, and the day loop
    # derives thousands per trading day. The manifest is only read when the
    # result is assembled, so take it off the panel before the loop (internal #390).
    reference_manifest = dict(market_df.attrs.pop("reference_manifest"))
    market_df.attrs.clear()
    if not reference_manifest.get("enabled"):
        reference_manifest["capability_gaps"] = [
            "reference status was not supplied; legacy execution flags remain in effect"
        ]
    if reference_manifest.get("enabled"):
        reference_manifest["timing"]["requested_deal_price"] = normalized_price
        reference_manifest["capability_gaps"] = []
        if reference_manifest.get("fallback_rows", 0):
            reference_manifest["capability_gaps"].append(
                "reference status or limit prices are incomplete; legacy execution flags "
                "remain in effect for unresolved fields"
            )
        if normalized_price == "open" and normalized_limit_gate_mode == "legacy_close":
            reference_manifest["capability_gaps"].append(
                "daily close_raw/has_bar observations do not establish market-open availability; "
                "market-open causal execution remains unsupported (internal issue #333)"
            )
        elif normalized_limit_gate_mode == "causal_open" and not reference_manifest["timing"].get(
            "availability_verified", False
        ):
            reference_manifest["capability_gaps"].append(
                "causal_open uses open_raw gating, but source market-open availability is "
                "unverified (availability_verified=false)"
            )
    # Order construction is shared by both backends; this is a static marker,
    # not a per-day measurement of a NumPy implementation.
    backend_usage: dict[str, str | dict[str, int]] = {
        "order_execution": "shared_coordinator",
        "mark_to_market": {"pandas": 0, "numpy": 0, "pandas_fallback": 0},
    }
    benchmark_returns = (
        prepare_benchmark_returns(
            benchmark_panel_df,
            entry_price_col=normalized_price,
        )
        if benchmark_panel_df is not None
        else None
    )
    cost_manifest = costs.to_manifest(
        impact={
            "model": normalized_impact_model,
            "coefficient": float(impact_coefficient),
            "exponent": float(impact_exponent),
            "adv_window": int(adv_window),
            "max_bps": impact_max_bps,
        }
    )
    signal_by_date = {
        pd.Timestamp(cast(datetime, dt)): group.copy()
        for dt, group in signal_df.groupby("datetime", sort=False)
    }
    market_by_date = {
        pd.Timestamp(cast(datetime, dt)): group.copy()
        for dt, group in market_df.groupby("datetime", sort=False)
    }
    empty_market = market_df.iloc[0:0].copy()
    signal_dates = sorted(signal_by_date)
    calendar = list(pd.to_datetime(market_df["datetime"]).drop_duplicates().sort_values())
    if not calendar:
        raise ValueError("Execution panel does not contain any trading dates.")
    date_to_index = {pd.Timestamp(dt): idx for idx, dt in enumerate(calendar)}

    holdings_notional = pd.Series(dtype=np.float64)
    holdings_mark_price = pd.Series(dtype=np.float64)
    cash = float(initial_cash)
    nav = float(initial_cash)

    target_frames: list[pd.DataFrame] = []
    order_frames: list[pd.DataFrame] = []
    fill_frames: list[pd.DataFrame] = []
    holding_frames: list[pd.DataFrame] = []
    account_rows: list[dict[str, object]] = []
    rebalance_step = 0
    rebalance_anchor_date: pd.Timestamp | None = None
    boundary_tie_dates: list[pd.Timestamp] = []
    tie_score_col = "pred"
    previous_prediction_slice: pd.DataFrame | None = None

    # pd.Timestamp(...) is stub-typed to return ``Timestamp | NaTType``, so the dict
    # keys — and thus min/max(signal_dates) — carry NaTType; these keys are never NaT,
    # so cast back to pd.Timestamp for the >=/<= comparisons below.
    first_signal_date = cast(pd.Timestamp, min(signal_dates))
    last_signal_date = cast(pd.Timestamp, max(signal_dates))
    backtest_signal_dates: list[pd.Timestamp] = []
    for dt in calendar:
        signal_ts = cast(pd.Timestamp, pd.Timestamp(dt))
        if first_signal_date <= signal_ts <= last_signal_date and date_to_index[
            signal_ts
        ] + trade_delay < len(calendar):
            backtest_signal_dates.append(signal_ts)

    for signal_date in backtest_signal_dates:
        if not np.isfinite(nav) or nav <= 0.0:
            raise ValueError(
                "portfolio_v1 NAV became non-positive or non-finite before rebalance; "
                f"signal_date={signal_date.date()}, nav={nav}."
            )
        if signal_date not in date_to_index:
            continue
        execution_index = date_to_index[signal_date] + trade_delay
        execution_date = cast(pd.Timestamp, pd.Timestamp(calendar[execution_index]))
        return_end_date = execution_date
        prediction_slice = signal_by_date.get(signal_date)
        # Treat an empty slice as "no signal" so ``prediction_slice is not None`` is the
        # single source of truth downstream (and lets the type checker narrow it).
        if prediction_slice is not None and prediction_slice.empty:
            prediction_slice = None
        if prediction_slice is not None and rebalance_anchor_date is None:
            rebalance_anchor_date = execution_date
        if prediction_slice is not None:
            prediction_slice = prediction_slice.copy()
            if signal_stability_enabled or signal_diagnostics_enabled:
                scored_slice, rank_score_overlap_corr, rank_score_churn = score_signal_stability(
                    prediction_slice,
                    previous_prediction_slice,
                    penalty_strength=(
                        float(signal_stability_penalty_strength)
                        if signal_stability_enabled
                        else 0.0
                    ),
                )
                score_col = "adjusted_signal_score" if signal_stability_enabled else "pred"
            else:
                scored_slice = prediction_slice
                rank_score_overlap_corr = 0.0
                rank_score_churn = 0.0
                score_col = "pred"
        else:
            scored_slice = pd.DataFrame()
            rank_score_overlap_corr = 0.0
            rank_score_churn = 0.0
            score_col = "pred"

        execution_market = market_by_date.get(execution_date, empty_market).copy()
        if prediction_slice is not None and bool(drop_st):
            scored_slice = _drop_st_candidates(scored_slice, execution_market)
        if prediction_slice is not None:
            scored_slice = prepare_selection_signal(
                scored_slice,
                score_col=score_col,
                tie_break=normalized_tie_break,
            )
            # Ties are judged on the source score: ``selection_score`` is already
            # made distinct by ``tie_break``.
            tie_score_col = score_col
            score_col = "selection_score"
        if benchmark_returns is None:
            benchmark_return = compute_benchmark_return(
                execution_market,
            )
        else:
            if execution_date not in benchmark_returns:
                raise ValueError(
                    f"Benchmark panel missing return for execution_date={execution_date.date()}."
                )
            benchmark_return = benchmark_returns[execution_date]
        execution_holdings_notional = _revalue_holdings_at_execution_price(
            holdings_notional,
            execution_market,
            entry_price_col=normalized_price,
            previous_mark_price=holdings_mark_price,
        )
        current_holdings = current_holdings_frame(
            holdings_notional=execution_holdings_notional,
            nav=nav,
        )
        should_rebalance = (
            prediction_slice is not None and rebalance_step % int(rebalance_every_n_days) == 0
        )
        if should_rebalance:
            if normalized_construction == "qlib_topk_drop":
                tie_cuts: list[str] = []
                target_weights, orders = build_qlib_topk_dropout_orders(
                    prediction_slice=scored_slice,
                    current_holdings_df=current_holdings,
                    signal_date=signal_date,
                    execution_date=execution_date,
                    top_k=top_k,
                    drop_n=resolved_drop_n,
                    nav=nav,
                    score_col=score_col,
                    boundary_tie_cuts=tie_cuts,
                    tie_score_col=tie_score_col,
                )
                if tie_cuts:
                    boundary_tie_dates.append(execution_date)
            else:
                candidates = select_rebalance_candidates(
                    scored_slice,
                    current_holdings_df=current_holdings,
                    method=normalized_construction,
                    top_k=top_k,
                    buffer=int(buffer),
                    drop_n=resolved_drop_n,
                    score_col=score_col,
                )
                target_weights = build_equal_weight_targets(
                    candidates,
                    signal_date=signal_date,
                    execution_date=execution_date,
                    total_weight=1.0,
                )
                orders = build_rebalance_orders(
                    current_holdings_df=current_holdings,
                    target_weights_df=target_weights,
                    signal_date=signal_date,
                    execution_date=execution_date,
                    nav=nav,
                    min_trade_threshold=float(min_trade_threshold),
                )
            execution_result = execute_pandas_daily_intents(
                orders_df=orders,
                execution_market_df=execution_market,
                current_holdings_df=current_holdings,
                cash_before=cash,
                nav=nav,
                entry_price_col=normalized_price,
                policy=ExecutionPolicy(
                    budget_policy=(
                        "qlib_equal"
                        if normalized_construction == "qlib_topk_drop"
                        else "target_notional"
                    ),
                    risk_degree=(
                        float(risk_degree) if normalized_construction == "qlib_topk_drop" else 1.0
                    ),
                    fill_model=normalized_fill_model,
                    max_fill_ratio=float(max_fill_ratio),
                    commission_bps=float(commission_bps),
                    slippage_bps=float(slippage_bps),
                    cost_mode=cost_mode,
                    buy_cost_bps=buy_cost_bps,
                    sell_cost_bps=sell_cost_bps,
                    min_cost=float(min_cost),
                    trade_unit=trade_unit,
                    limit_trade_mode=normalized_limit_trade_mode,
                    non_tradable_action=normalized_action,
                    impact_model=normalized_impact_model,
                    impact_coefficient=float(impact_coefficient),
                    impact_exponent=float(impact_exponent),
                    adv_window=int(adv_window),
                    impact_max_bps=impact_max_bps,
                ),
            )
            orders = execution_result.orders
            fills = execution_result.fills
            if normalized_construction == "qlib_topk_drop":
                buy_targets = orders.loc[
                    orders["side"].astype(str).eq("buy"), ["instrument", "target_weight"]
                ].set_index("instrument")["target_weight"]
                target_weights = target_weights.copy()
                target_weights["target_weight"] = (
                    target_weights["instrument"]
                    .map(buy_targets)
                    .fillna(target_weights["target_weight"])
                )
            target_frames.append(target_weights)
            order_frames.append(orders)
            fill_frames.append(fills)
        else:
            fills = pd.DataFrame(columns=pd.Index(FILL_FRAME_COLUMNS))

        trade_summary = apply_fills(
            current_holdings_df=current_holdings,
            fills_df=fills,
            nav=nav,
            cash=cash,
        )

        post_trade_holdings = trade_summary["post_trade_holdings"]
        cash_no_cost = float(trade_summary["cash_no_cost"])
        cash_post_cost = float(trade_summary["cash_post_cost"])
        total_cost = float(trade_summary["total_cost"])
        turnover = float(trade_summary["turnover"])
        if cash_post_cost < -1.0e-6:
            raise ValueError(
                "portfolio_v1 cash became negative after fills; "
                f"signal_date={signal_date.date()}, execution_date={execution_date.date()}, "
                f"cash_end={cash_post_cost}."
            )
        if cash_post_cost < 0.0:
            cash_post_cost = 0.0

        mark_kernel = (
            mark_holdings_to_qlib_bar_close_numpy
            if normalized_execution_backend == "numpy"
            else mark_holdings_to_qlib_bar_close
        )
        try:
            period_holdings = mark_kernel(
                holdings_df=post_trade_holdings,
                fills_df=fills,
                execution_market_df=execution_market,
                entry_price_col=normalized_price,
                previous_mark_price=holdings_mark_price,
                missing_return_policy=normalized_missing_return_policy,
            )
        except NotImplementedError:
            mark_usage = backend_usage["mark_to_market"]
            assert isinstance(mark_usage, dict)
            mark_usage["pandas_fallback"] += 1
            period_holdings = mark_holdings_to_qlib_bar_close(
                holdings_df=post_trade_holdings,
                fills_df=fills,
                execution_market_df=execution_market,
                entry_price_col=normalized_price,
                previous_mark_price=holdings_mark_price,
                missing_return_policy=normalized_missing_return_policy,
            )
        else:
            mark_usage = backend_usage["mark_to_market"]
            assert isinstance(mark_usage, dict)
            mark_usage[normalized_execution_backend] += 1
        missing_return_count = (
            int(period_holdings["missing_return"].sum())
            if "missing_return" in period_holdings.columns
            else 0
        )

        gross_nav_end = float(cash_no_cost + period_holdings["end_notional"].sum())
        net_nav_end = float(cash_post_cost + period_holdings["end_notional"].sum())
        if not np.isfinite(gross_nav_end) or not np.isfinite(net_nav_end) or net_nav_end <= 0.0:
            negative_holdings = period_holdings.loc[
                period_holdings["end_notional"].astype(float) < -1.0e-8,
                ["instrument", "post_trade_notional", "end_notional", "realized_return"],
            ].head(5)
            negative_examples = negative_holdings.to_dict("records")
            raise ValueError(
                "portfolio_v1 NAV became non-positive or non-finite after mark-to-market; "
                f"signal_date={signal_date.date()}, execution_date={execution_date.date()}, "
                f"cash_no_cost={cash_no_cost}, cash_end={cash_post_cost}, "
                f"gross_exposure_end={float(period_holdings['end_notional'].sum())}, "
                f"gross_nav_end={gross_nav_end}, nav_end={net_nav_end}, "
                f"negative_holding_examples={negative_examples}."
            )
        gross_return = gross_nav_end / max(nav, 1.0e-12) - 1.0
        net_return = net_nav_end / max(nav, 1.0e-12) - 1.0

        holdings_notional = (
            period_holdings.loc[
                period_holdings["end_notional"].abs() > 1.0e-12, ["instrument", "end_notional"]
            ]
            .groupby("instrument", sort=False)["end_notional"]
            .sum()
            .rename("notional")
        )
        holdings_mark_price = (
            period_holdings.loc[
                period_holdings["end_notional"].abs() > 1.0e-12,
                ["instrument", "mark_price"],
            ]
            .dropna(subset=["mark_price"])
            .drop_duplicates("instrument", keep="last")
            .set_index("instrument")["mark_price"]
            .astype(float)
        )
        cash = cash_post_cost
        nav = net_nav_end

        holding_frames.append(
            snapshot_holdings(
                period_holdings=period_holdings,
                signal_date=signal_date,
                execution_date=execution_date,
                return_end_date=return_end_date,
                nav=nav,
            )
        )
        account_rows.append(
            {
                "datetime": signal_date,
                "signal_date": signal_date,
                "execution_date": execution_date,
                "return_end_date": return_end_date,
                "strategy_mode": normalized_mode,
                "nav_before": float(trade_summary["nav_before"]),
                "gross_nav_end": gross_nav_end,
                "nav_end": net_nav_end,
                "cash_end": cash_post_cost,
                "gross_exposure_end": float(period_holdings["end_notional"].sum()),
                "gross_return": gross_return,
                "top_return": net_return,
                "benchmark_return": benchmark_return,
                "top_excess_return": net_return - benchmark_return,
                "bottom_return": 0.0,
                "spread_return": 0.0,
                "top_turnover": turnover,
                "trading_cost": total_cost,
                "cost_drag": gross_return - net_return,
                "signal_rank_score_overlap_corr": rank_score_overlap_corr,
                "signal_rank_score_churn": rank_score_churn,
                "missing_return_count": missing_return_count,
            }
        )
        if prediction_slice is not None:
            rebalance_step += 1
            previous_prediction_slice = prediction_slice

    account_df = pd.DataFrame(account_rows)
    portfolio_curve = build_portfolio_curve(account_df)
    fills_df = concat_frames(fill_frames, columns=FILL_FRAME_COLUMNS)
    metrics = compute_portfolio_metrics(portfolio_curve, requested_metrics)
    diagnostics = compute_portfolio_diagnostics(portfolio_curve, fills_df)
    qlib_compatible_metrics = compute_qlib_compatible_metrics(portfolio_curve)
    mark_usage = backend_usage["mark_to_market"]
    if isinstance(mark_usage, dict):
        backend_usage["mark_to_market"] = {
            name: count for name, count in mark_usage.items() if count
        }

    return PortfolioBacktestResult(
        metrics=metrics,
        diagnostics=diagnostics,
        portfolio_curve=portfolio_curve,
        target_weights=concat_frames(
            target_frames,
            columns=[
                "signal_date",
                "execution_date",
                "instrument",
                "pred",
                "rank",
                "target_weight",
            ],
        ),
        orders=concat_frames(
            order_frames,
            columns=[
                "signal_date",
                "execution_date",
                "instrument",
                "prev_weight",
                "target_weight",
                "delta_weight",
                "prev_notional",
                "target_notional",
                "delta_notional",
                "side",
                "buy_priority",
                "execution_sequence",
            ],
        ),
        fills=fills_df,
        holdings=concat_frames(
            holding_frames,
            columns=[
                "datetime",
                "signal_date",
                "execution_date",
                "return_end_date",
                "instrument",
                "end_notional",
                "end_weight",
                "realized_return",
                "missing_return",
            ],
        ),
        account=concat_frames(
            [account_df],
            columns=[
                "datetime",
                "signal_date",
                "execution_date",
                "return_end_date",
                "strategy_mode",
                "nav_before",
                "gross_nav_end",
                "nav_end",
                "cash_end",
                "gross_exposure_end",
                "gross_return",
                "top_return",
                "benchmark_return",
                "top_excess_return",
                "bottom_return",
                "spread_return",
                "top_turnover",
                "trading_cost",
                "cost_drag",
                "signal_rank_score_overlap_corr",
                "signal_rank_score_churn",
                "missing_return_count",
            ],
        ),
        qlib_compatible_metrics=qlib_compatible_metrics,
        reference_manifest=dict(reference_manifest),
        cost_manifest=cost_manifest,
        backend_usage=backend_usage,
        rebalance_anchor_date=rebalance_anchor_date,
        selection_ties=(
            summarize_boundary_ties(boundary_tie_dates)
            if normalized_construction == "qlib_topk_drop"
            else None
        ),
    )


def _drop_st_candidates(
    prediction_slice: pd.DataFrame,
    execution_market_df: pd.DataFrame,
) -> pd.DataFrame:
    """Remove ST names from the candidate pool using execution-date status."""
    if (
        prediction_slice.empty
        or execution_market_df.empty
        or "is_st_flag" not in execution_market_df
    ):
        return prediction_slice
    st_instruments = set(
        execution_market_df.loc[
            execution_market_df["is_st_flag"].fillna(False).astype(bool),
            "instrument",
        ]
        .astype(str)
        .tolist()
    )
    if not st_instruments:
        return prediction_slice
    return prediction_slice[~prediction_slice["instrument"].astype(str).isin(st_instruments)].copy()


def _revalue_holdings_at_execution_price(
    holdings_notional: pd.Series,
    execution_market_df: pd.DataFrame,
    *,
    entry_price_col: str,
    previous_mark_price: pd.Series | None = None,
) -> pd.Series:
    """Value prior-close holdings at this bar's execution price before trading.

    Qlib stores shares, so a sell at today's open realizes ``shares * open``.
    portfolio_v1 stores end-of-bar notional, therefore it must first apply the
    open-to-previous-close move before constructing the sell order.  The market
    frame is aligned once by instrument index to avoid repeated merge work on
    every qlib_daily bar.
    """
    if holdings_notional.empty:
        return holdings_notional
    required = {"instrument", entry_price_col, "previous_close", "close"}
    if missing := required.difference(execution_market_df.columns):
        raise ValueError(f"Execution market frame missing required columns: {sorted(missing)}")

    instrument_index = holdings_notional.index.astype(str)
    market = execution_market_df.set_index("instrument").copy()
    market.index = market.index.astype(str)
    if market.index.has_duplicates:
        raise ValueError("Execution market frame contains duplicate instruments.")
    entry_price = pd.to_numeric(market[entry_price_col], errors="coerce").reindex(instrument_index)
    previous_close = pd.to_numeric(market["previous_close"], errors="coerce").reindex(
        instrument_index
    )
    close = pd.to_numeric(market["close"], errors="coerce").reindex(instrument_index)
    previous_mark = (
        pd.Series(np.nan, index=instrument_index, dtype=np.float64)
        if previous_mark_price is None
        else pd.to_numeric(previous_mark_price, errors="coerce")
        .rename_axis("instrument")
        .reindex(instrument_index)
    )

    valid_price = (
        entry_price.notna()
        & close.notna()
        & previous_close.notna()
        & previous_close.abs().gt(1.0e-12)
    )
    fallback_valid = (
        entry_price.notna()
        & close.notna()
        & previous_mark.notna()
        & previous_mark.abs().gt(1.0e-12)
    )
    previous_notional = pd.to_numeric(holdings_notional, errors="coerce").astype(float)
    previous_notional.index = instrument_index
    revalued = previous_notional.copy()
    revalued.loc[valid_price] = (
        previous_notional.loc[valid_price]
        * entry_price.loc[valid_price]
        / previous_close.loc[valid_price]
    )
    fallback_mask = fallback_valid & ~valid_price
    revalued.loc[fallback_mask] = (
        previous_notional.loc[fallback_mask]
        * entry_price.loc[fallback_mask]
        / previous_mark.loc[fallback_mask]
    )
    revalued.index = instrument_index
    return revalued.astype(np.float64)
