"""Qlib-backed implementation of the public daily backtest contract."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from factor_kernel.data.qlib import _flatten_columns, _normalize_index, init_qlib
from factor_kernel.portfolio import run_portfolio_backtest, validate_portfolio_v1_adv_warmup
from factor_kernel.portfolio.market import prepare_benchmark_returns
from factor_kernel.portfolio.metrics import (
    compute_no_adv_diagnostics,
    compute_qlib_compatible_metrics_from_daily_report,
)

from .contracts import (
    PORTFOLIO_V1_BACKEND,
    QLIB_DAILY_BACKEND,
    DailyBacktestRequest,
    DailyBacktestResult,
    qlib_daily_unsupported_reason,
    supported_limit_gate_modes,
)

InstrumentResolver = Callable[[DailyBacktestRequest], list[str]]
QlibBacktest = Callable[..., tuple[Mapping[str, tuple[pd.DataFrame, Any]], Any]]
ReferencePanelLoader = Callable[[DailyBacktestRequest, pd.DataFrame], pd.DataFrame]
ExecutionPanelLoader = Callable[
    [DailyBacktestRequest, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]
]


def normalize_score_artifact(
    signal: pd.Series | pd.DataFrame,
    *,
    score_column: str = "score",
) -> pd.DataFrame:
    """Normalize a score Series/DataFrame to the public long-form contract."""
    if isinstance(signal, pd.Series):
        out = signal.rename(score_column).reset_index()
    elif isinstance(signal, pd.DataFrame):
        if {"datetime", "instrument", score_column}.issubset(signal.columns):
            out = signal[["datetime", "instrument", score_column]].copy()
        elif isinstance(signal.index, pd.MultiIndex) and score_column in signal.columns:
            out = signal[[score_column]].reset_index()
        elif isinstance(signal.index, pd.MultiIndex) and signal.shape[1] == 1:
            out = signal.rename(columns={signal.columns[0]: score_column}).reset_index()
        else:
            raise ValueError(
                "score artifact must be a Series with MultiIndex or a DataFrame containing "
                "datetime, instrument and score."
            )
    else:
        raise TypeError("signal must be a pandas Series or DataFrame.")

    missing = {"datetime", "instrument", score_column}.difference(out.columns)
    if missing:
        raise ValueError(f"score artifact missing required columns: {sorted(missing)}")
    out = out[["datetime", "instrument", score_column]].rename(columns={score_column: "score"})
    out["datetime"] = pd.to_datetime(out["datetime"], errors="raise")
    out["instrument"] = out["instrument"].astype(str).str.strip()
    out["score"] = pd.to_numeric(out["score"], errors="raise").astype(float)
    if out["instrument"].eq("").any():
        raise ValueError("score artifact contains an empty instrument.")
    if out.duplicated(["datetime", "instrument"]).any():
        raise ValueError("score artifact contains duplicate (datetime, instrument) keys.")
    if np.isinf(out["score"]).any():
        raise ValueError("score artifact contains +/-inf scores.")
    return out.sort_values(["datetime", "instrument"], ignore_index=True)


def scope_score_frame(
    signal: pd.Series | pd.DataFrame,
    request: DailyBacktestRequest,
    *,
    score_column: str = "score",
) -> pd.DataFrame:
    """The slice of a score artifact that ``run_daily_backtest`` trades and identifies.

    The signal is normalized (``normalize_score_artifact``) and restricted to the request's
    ``[start_time, end_time]``, inclusive, exactly as the backtest does before it runs either
    backend. A score with no row in the window raises ``ValueError``.
    """
    return _scope_score_frame(
        normalize_score_artifact(signal, score_column=score_column),
        request,
    )


def score_hash(signal: pd.Series | pd.DataFrame, *, score_column: str = "score") -> str:
    """The definition of a backtest result's ``manifest["signal_hash"]``.

    ``run_daily_backtest(request, signal)`` reports
    ``score_hash(scope_score_frame(signal, request))``: the hash covers the traded window, not
    the whole artifact. A downstream identity check must use this function (and
    ``scope_score_frame`` for the window) rather than re-deriving the encoding, so it follows any
    change to the definition. The value is ``"sha256:<hex>"`` over the normalized long-form
    frame (``datetime``, ``instrument``, ``score``), sorted by key.
    """
    return _score_hash(normalize_score_artifact(signal, score_column=score_column))


def run_daily_backtest(
    request: DailyBacktestRequest,
    signal: pd.Series | pd.DataFrame,
    *,
    qlib_backtest: QlibBacktest | None = None,
    instrument_resolver: InstrumentResolver | None = None,
    qlib_initializer: Callable[[str, str], None] = init_qlib,
    execution_panel: pd.DataFrame | None = None,
    benchmark_panel: pd.DataFrame | None = None,
    reference_panel: pd.DataFrame | None = None,
    execution_panel_loader: ExecutionPanelLoader | None = None,
    reference_panel_loader: ReferencePanelLoader | None = None,
) -> DailyBacktestResult:
    """Run one backend with a normalized ScoreArtifact and shared request."""
    if not isinstance(request, DailyBacktestRequest):
        raise TypeError(
            "run_daily_backtest requires DailyBacktestRequest; use run_post_open_backtest for post-open execution."
        )
    if reference_panel is not None and reference_panel_loader is not None:
        raise ValueError("Pass reference_panel or reference_panel_loader, not both.")
    score_frame = normalize_score_artifact(signal)
    score_frame = _scope_score_frame(score_frame, request)
    signal_series = score_frame.set_index(["datetime", "instrument"])["score"]
    _validate_signal_window(signal_series, request)

    if request.backend == QLIB_DAILY_BACKEND:
        if reference_panel is not None or reference_panel_loader is not None:
            raise ValueError(
                "qlib_daily_v1 does not consume reference_panel or reference_panel_loader, "
                "including in legacy mode. "
                "Use backend='portfolio_v1' to apply explicit daily reference status."
            )
        return _run_qlib_daily(
            request,
            score_frame=score_frame,
            signal_series=signal_series,
            qlib_backtest=qlib_backtest,
            instrument_resolver=instrument_resolver,
            qlib_initializer=qlib_initializer,
        )
    if request.backend == PORTFOLIO_V1_BACKEND:
        return _run_portfolio_v1(
            request,
            score_frame=score_frame,
            execution_panel=execution_panel,
            benchmark_panel=benchmark_panel,
            reference_panel=reference_panel,
            reference_panel_loader=reference_panel_loader,
            execution_panel_loader=execution_panel_loader,
            instrument_resolver=instrument_resolver,
            qlib_initializer=qlib_initializer,
        )
    raise ValueError(f"Unsupported backend: {request.backend!r}")


def run_backend_comparison(
    request: DailyBacktestRequest,
    signal: pd.Series | pd.DataFrame,
    **kwargs: Any,
) -> tuple[DailyBacktestResult, DailyBacktestResult, pd.DataFrame]:
    """Run Qlib and portfolio_v1 with the same request/signal and align reports."""
    qlib_result = run_daily_backtest(replace(request, backend=QLIB_DAILY_BACKEND), signal, **kwargs)
    portfolio_result = run_daily_backtest(
        replace(request, backend=PORTFOLIO_V1_BACKEND), signal, **kwargs
    )
    comparison = qlib_result.daily_report.merge(
        portfolio_result.daily_report,
        on="datetime",
        how="outer",
        suffixes=("_qlib", "_portfolio"),
    ).sort_values("datetime", ignore_index=True)
    for field in ("return", "bench", "cost", "excess_return"):
        comparison[f"{field}_difference"] = (
            comparison[f"{field}_portfolio"] - comparison[f"{field}_qlib"]
        )
    return qlib_result, portfolio_result, comparison


def _validate_deal_prices(
    panel: pd.DataFrame,
    request: DailyBacktestRequest,
    field: str,
    instruments: list[str] | tuple[str, ...] | None,
) -> dict[str, Any]:
    """Check prices and report NaN deal prices with a valid close."""
    empty = {"count": 0, "first_date": None}
    field_name = field.lstrip("$")
    panel_field = field if field in panel else field_name
    if panel_field not in panel:
        return empty  # Explicit panels may omit a price column (all quotes missing).
    dates = pd.to_datetime(panel["datetime"])
    scoped = dates.between(pd.Timestamp(request.start_time), pd.Timestamp(request.end_time))
    if instruments is not None:
        scoped &= panel["instrument"].astype(str).str.strip().isin(instruments)
    deal = pd.to_numeric(panel[panel_field], errors="coerce")
    invalid = panel.loc[scoped & deal.le(0)]
    if not invalid.empty:
        row = invalid.iloc[0]
        raise ValueError(
            f"Non-positive deal price on {pd.Timestamp(row['datetime']):%Y-%m-%d} "
            f"for {row['instrument']}: {field if field.startswith('$') else field_name}={row[panel_field]}"
        )
    close_field = "$close" if "$close" in panel else "close"
    if close_field not in panel or field_name == "close":
        return empty
    close = pd.to_numeric(panel[close_field], errors="coerce")
    missing = panel.loc[scoped & deal.isna() & close.gt(0)]
    if missing.empty:
        return empty
    return {
        "count": int(len(missing)),
        "first_date": pd.Timestamp(missing["datetime"].iloc[0]).strftime("%Y-%m-%d"),
    }


def _validate_qlib_deal_prices(request: DailyBacktestRequest, codes: list[str]) -> dict[str, Any]:
    from qlib.data import D

    # Mirror Exchange: a single field applies to both sides, a pair selects buy/sell.
    price = request.execution.deal_price
    fields = (
        [price if price.startswith("$") else f"${price}"]
        if isinstance(price, str)
        else list(dict.fromkeys(price))
    )
    query_fields = list(fields)
    if fields == ["$open"] and "$close" not in query_fields:
        query_fields.append("$close")
    raw = D.features(
        codes, query_fields, start_time=request.start_time, end_time=request.end_time, freq="day"
    )
    panel = raw.reset_index()
    reports = {}
    for field in fields:
        reports[field.lstrip("$")] = _validate_deal_prices(
            panel, request, field, codes
        )
    return reports


def _run_qlib_daily(
    request: DailyBacktestRequest,
    *,
    score_frame: pd.DataFrame,
    signal_series: pd.Series,
    qlib_backtest: QlibBacktest | None,
    instrument_resolver: InstrumentResolver | None,
    qlib_initializer: Callable[[str, str], None],
) -> DailyBacktestResult:
    unsupported_reason = qlib_daily_unsupported_reason(request.strategy, request.execution)
    if unsupported_reason is not None:
        raise ValueError(unsupported_reason)
    qlib_initializer(request.market_data.provider_uri, request.market_data.region)
    codes = (instrument_resolver or _resolve_qlib_instruments)(request)
    if not codes:
        raise ValueError("Resolved universe is empty.")
    missing_deal_price = _validate_qlib_deal_prices(request, codes)
    runner = qlib_backtest or _load_qlib_backtest()
    portfolio_metrics, indicator = runner(
        pos_type="factor_kernel.backtest_api.qlib_position.DeterministicPosition",
        executor={
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {
                "time_per_step": "day",
                "generate_portfolio_metrics": True,
                "verbose": False,
                "indicator_config": {"show_indicator": False},
            },
        },
        strategy={
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy",
            "kwargs": {
                "signal": signal_series,
                "topk": request.strategy.topk,
                "n_drop": request.strategy.n_drop,
                "risk_degree": request.strategy.risk_degree,
                "forbid_all_trade_at_limit": (request.execution.limit_trade_mode == "all_trades"),
            },
        },
        start_time=request.start_time,
        end_time=request.end_time,
        account=request.execution.account,
        benchmark=request.benchmark,
        exchange_kwargs={
            "codes": codes,
            "limit_threshold": request.execution.limit_threshold,
            "deal_price": request.execution.deal_price,
            "open_cost": request.execution.buy_cost_rate,
            "close_cost": request.execution.sell_cost_rate,
            "min_cost": request.execution.min_cost,
            "trade_unit": request.execution.trade_unit,
        },
    )
    report, positions = _extract_daily_portfolio(portfolio_metrics)
    daily_report = _normalize_daily_report(report)
    return DailyBacktestResult(
        request=request,
        daily_report=daily_report,
        positions=_normalize_qlib_positions(positions),
        metrics=_compute_metrics(daily_report),
        manifest={
            "api_version": request.api_version,
            "backend": request.backend,
            "signal_rows": int(len(score_frame)),
            "signal_hash": _score_hash(score_frame),
            "resolved_instrument_count": len(codes),
            "signal_available_at": request.signal_available_at,
            "signal_lag_sessions": request.signal_lag_sessions,
            # Declared, not asserted after the fact: the modes this backend can
            # execute are the same tuple that rejected the request if needed.
            "supported_limit_gate_modes": list(supported_limit_gate_modes(request.backend)),
            "resolved_request": request.to_dict(),
            "costs": request.execution.resolved_costs().to_manifest(),
            # Qlib decides on every session, so there is no rebalance phase to anchor;
            # the request is reconcilable by construction (it passed the fail-closed check).
            "rebalance_anchor_date": None,
            "qlib_reconcilable": request.qlib_reconcilable,
            # Qlib's order of equal scores is unspecified, so boundary ties are
            # detected on the portfolio_v1 side (its manifest carries them).
            "selection_ties": None,
            "missing_deal_price": missing_deal_price,
            "no_adv_diagnostics": {
                "blocked_order_count": 0,
                "blocked_day_count": 0,
                "blocked_instrument_count": 0,
                "first_date": None,
                "last_date": None,
            },
        },
        raw_indicator=indicator,
    )


def _run_portfolio_v1(
    request: DailyBacktestRequest,
    *,
    score_frame: pd.DataFrame,
    execution_panel: pd.DataFrame | None,
    benchmark_panel: pd.DataFrame | None,
    reference_panel: pd.DataFrame | None,
    reference_panel_loader: ReferencePanelLoader | None,
    execution_panel_loader: ExecutionPanelLoader | None,
    instrument_resolver: InstrumentResolver | None,
    qlib_initializer: Callable[[str, str], None],
) -> DailyBacktestResult:
    request.execution.resolved_costs()
    if request.execution.deal_price not in {"open", "close"}:
        raise ValueError("portfolio_v1 currently supports deal_price='open' or 'close' only.")
    if request.execution.limit_gate_mode not in supported_limit_gate_modes(request.backend):
        raise ValueError(
            f"backend={request.backend!r} does not support "
            f"execution.limit_gate_mode={request.execution.limit_gate_mode!r} "
            f"(supported: {list(supported_limit_gate_modes(request.backend))!r})."
        )
    loaded_from_qlib = execution_panel is None or benchmark_panel is None
    if request.execution.limit_gate_mode == "causal_open" and loaded_from_qlib:
        raise ValueError(
            "portfolio_v1 causal_open requires an explicit execution_panel and benchmark_panel; "
            "the Qlib loader does not provide an auditable raw open/reference status panel."
        )
    if loaded_from_qlib:
        qlib_initializer(request.market_data.provider_uri, request.market_data.region)
        loader = execution_panel_loader or _load_qlib_execution_panels
        loaded_execution, loaded_benchmark = loader(request, score_frame)
        execution_panel = execution_panel if execution_panel is not None else loaded_execution
        benchmark_panel = benchmark_panel if benchmark_panel is not None else loaded_benchmark
    if execution_panel is None or benchmark_panel is None:
        raise ValueError("portfolio_v1 requires execution_panel and benchmark_panel.")

    missing_deal_price = _validate_deal_prices(
        execution_panel, request, request.execution.deal_price, request.market_data.instruments
    )
    if reference_panel_loader is not None:
        reference_panel = reference_panel_loader(request, execution_panel.copy())
        if not isinstance(reference_panel, pd.DataFrame):
            raise TypeError("reference_panel_loader must return a pandas DataFrame.")

    prediction_df = _prediction_frame_from_scores(score_frame, request)
    if request.execution.impact_model != "disabled":
        validate_portfolio_v1_adv_warmup(
            prediction_df=prediction_df,
            execution_panel_df=execution_panel,
            adv_window=request.execution.adv_window,
            trade_delay=request.signal_lag_sessions,
            impact_model=request.execution.impact_model,
        )
    raw_result = run_portfolio_backtest(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel,
        benchmark_panel_df=benchmark_panel,
        horizon="1d",
        strategy_mode="long_only",
        construction_method="qlib_topk_drop",
        top_k=request.strategy.topk,
        drop_n=request.strategy.n_drop,
        risk_degree=request.strategy.risk_degree,
        rebalance_every_n_days=request.strategy.rebalance_every_n_days,
        trade_delay=request.signal_lag_sessions,
        entry_price=request.execution.deal_price,
        non_tradable_action="carry",
        fill_model="full",
        max_fill_ratio=1.0,
        commission_bps=0.0,
        slippage_bps=request.execution.slippage_bps,
        cost_mode=request.execution.cost_mode,
        buy_cost_bps=request.execution.buy_cost_rate * 10_000.0,
        sell_cost_bps=request.execution.sell_cost_rate * 10_000.0,
        min_cost=request.execution.min_cost,
        impact_model=request.execution.impact_model,
        impact_coefficient=request.execution.impact_coefficient,
        impact_exponent=request.execution.impact_exponent,
        adv_window=request.execution.adv_window,
        impact_max_bps=request.execution.impact_max_bps,
        missing_return_policy="zero",
        execution_backend=request.execution.execution_backend,
        reference_frame=reference_panel,
        reference_mode=request.execution.reference_mode,
        reference_min_match_ratio=request.execution.reference_min_match_ratio,
        initial_cash=request.execution.account,
        trade_unit=request.execution.trade_unit,
        limit_trade_mode=request.execution.limit_trade_mode,
        limit_gate_mode=request.execution.limit_gate_mode,
        signal_diagnostics_enabled=request.signal_diagnostics_enabled,
    )
    daily_report = _normalize_portfolio_report(raw_result.portfolio_curve)
    daily_report = _prepend_idle_request_dates(
        daily_report,
        request=request,
        benchmark_panel=benchmark_panel,
    )
    reference = raw_result.reference_manifest
    if not reference.get("enabled", False):
        capability_gaps = [
            "reference status was not supplied; legacy execution flags remain in effect"
        ]
    elif "capability_gaps" in reference:
        capability_gaps = list(reference["capability_gaps"])
    elif reference.get("fallback_rows", 0):
        capability_gaps = [
            "reference status or limit prices are incomplete; legacy execution flags "
            "remain in effect for unresolved fields"
        ]
    else:
        capability_gaps = []
    return DailyBacktestResult(
        request=request,
        daily_report=daily_report,
        positions=raw_result.holdings,
        metrics=_compute_metrics(daily_report),
        manifest={
            "api_version": request.api_version,
            "backend": request.backend,
            "signal_rows": int(len(score_frame)),
            "signal_hash": _score_hash(score_frame),
            "signal_available_at": request.signal_available_at,
            "signal_lag_sessions": request.signal_lag_sessions,
            "execution_panel_source": "qlib" if loaded_from_qlib else "provided",
            "supported_limit_gate_modes": list(supported_limit_gate_modes(request.backend)),
            "reference": raw_result.reference_manifest,
            "capability_gaps": capability_gaps,
            "resolved_request": request.to_dict(),
            "costs": raw_result.cost_manifest,
            "rebalance_anchor_date": _iso_date_or_none(raw_result.rebalance_anchor_date),
            "qlib_reconcilable": (
                request.qlib_reconcilable and not reference.get("enabled", False)
            ),
            "selection_ties": _selection_ties_manifest(raw_result.selection_ties),
            "missing_deal_price": {request.execution.deal_price: missing_deal_price},
            "no_adv_diagnostics": compute_no_adv_diagnostics(raw_result.fills),
            "execution_backend_usage": dict(raw_result.backend_usage),
        },
        raw_indicator=raw_result,
    )


def _validate_signal_window(signal: pd.Series, request: DailyBacktestRequest) -> None:
    dates = signal.index.get_level_values("datetime")
    if dates.empty:
        raise ValueError("score artifact is empty.")
    if dates.min() > pd.Timestamp(request.end_time):
        raise ValueError("score artifact begins after the requested end_time.")


def _scope_score_frame(
    score_frame: pd.DataFrame,
    request: DailyBacktestRequest,
) -> pd.DataFrame:
    """Restrict both backends to signals inside the declared request window."""
    dates = score_frame["datetime"]
    scoped = score_frame.loc[
        dates.between(
            pd.Timestamp(request.start_time),
            pd.Timestamp(request.end_time),
            inclusive="both",
        )
    ].reset_index(drop=True)
    if scoped.empty:
        raise ValueError("score artifact does not overlap the requested date window.")
    return scoped


def _resolve_qlib_instruments(request: DailyBacktestRequest) -> list[str]:
    if request.market_data.instruments is not None:
        return list(request.market_data.instruments)
    from qlib.data import D

    instruments = D.instruments(request.market_data.market)
    return list(
        D.list_instruments(
            instruments,
            start_time=request.start_time,
            end_time=request.end_time,
            as_list=True,
        )
    )


def _load_qlib_execution_panels(
    request: DailyBacktestRequest,
    score_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Materialize the minimal portfolio_v1 panel from the same Qlib provider."""
    from qlib.data import D

    codes = (
        list(request.market_data.instruments)
        if request.market_data.instruments is not None
        else _resolve_qlib_instruments(request)
    )
    if not codes:
        raise ValueError("Resolved universe is empty.")
    try:
        calendar = D.calendar(end_time=request.start_time, freq=request.market_data.frequency)
    except TypeError:
        calendar = D.calendar(None, request.start_time, request.market_data.frequency)
    calendar_dates = pd.DatetimeIndex(pd.to_datetime(calendar))
    prior_dates = calendar_dates[calendar_dates < pd.Timestamp(request.start_time)]
    lookback = request.execution.adv_window if request.execution.impact_model != "disabled" else 1
    panel_start = (
        prior_dates[-min(lookback, len(prior_dates))]
        if len(prior_dates)
        else pd.Timestamp(request.start_time)
    )
    start = panel_start.strftime("%Y-%m-%d")
    execution_raw = D.features(
        codes,
        ["$open", "$close", "$volume", "$amount", "$change", "$factor"],
        start_time=start,
        end_time=request.end_time,
        freq="day",
    )
    benchmark_raw = D.features(
        [request.benchmark],
        ["$open", "$close"],
        start_time=start,
        end_time=request.end_time,
        freq="day",
    )
    execution = _normalize_qlib_panel(execution_raw).rename(
        columns={
            "$open": "open",
            "$close": "close",
            "$volume": "volume",
            "$amount": "amount",
            "$factor": "trade_factor",
        }
    )
    execution = _add_qlib_limit_flags(execution, request.execution.limit_threshold)
    benchmark = _normalize_qlib_panel(benchmark_raw).rename(
        columns={"$open": "open", "$close": "close"}
    )
    return execution, benchmark


def _add_qlib_limit_flags(panel: pd.DataFrame, limit_threshold: float) -> pd.DataFrame:
    """Map Qlib's daily change field to TopkDropout's all-trades limit gate."""
    out = panel.copy()
    if "$change" not in out.columns:
        raise ValueError("Qlib execution panel missing $change for limit-flag derivation.")
    change = pd.to_numeric(out["$change"], errors="coerce")
    threshold = float(limit_threshold)
    out["is_limit_up_flag"] = change.ge(threshold).fillna(False)
    out["is_limit_down_flag"] = change.le(-threshold).fillna(False)
    return out


def _normalize_qlib_panel(raw: pd.DataFrame) -> pd.DataFrame:
    out = _flatten_columns(_normalize_index(raw))
    required = {"datetime", "instrument"}
    if missing := required.difference(out.columns):
        raise ValueError(f"Qlib panel missing required columns: {sorted(missing)}")
    out["datetime"] = pd.to_datetime(out["datetime"], errors="raise")
    out["instrument"] = out["instrument"].astype(str).str.strip()
    if out.duplicated(["datetime", "instrument"]).any():
        raise ValueError("Qlib panel contains duplicate (datetime, instrument) keys.")
    return out.sort_values(["datetime", "instrument"], ignore_index=True)


def _iso_date_or_none(value: pd.Timestamp | None) -> str | None:
    return None if value is None else pd.Timestamp(value).date().isoformat()


def _selection_ties_manifest(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    return {
        "boundary_tie_days": int(value["boundary_tie_days"]),
        "first_boundary_tie_date": _iso_date_or_none(value["first_boundary_tie_date"]),
    }


def _prediction_frame_from_scores(
    score_frame: pd.DataFrame,
    request: DailyBacktestRequest,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": score_frame["datetime"],
            "instrument": score_frame["instrument"],
            "split": "execution",
            "horizon": "1d",
            "pred": score_frame["score"],
            "target": 0.0,
            "model_name": request.signal_kind,
            "run_id": request.run_id,
        }
    )


def _normalize_portfolio_report(portfolio_curve: pd.DataFrame) -> pd.DataFrame:
    if portfolio_curve.empty:
        return pd.DataFrame(
            columns=[
                "datetime",
                "return",
                "bench",
                "cost",
                "excess_return",
                "cumulative_excess_return",
            ]
        )
    required = {"execution_date", "gross_return", "benchmark_return", "cost_drag"}
    if missing := required.difference(portfolio_curve.columns):
        raise ValueError(f"portfolio_v1 curve missing required columns: {sorted(missing)}")
    out = portfolio_curve[
        ["execution_date", "gross_return", "benchmark_return", "cost_drag"]
    ].rename(
        columns={
            "execution_date": "datetime",
            "gross_return": "return",
            "benchmark_return": "bench",
            "cost_drag": "cost",
        }
    )
    return _normalize_daily_report(out)


def _prepend_idle_request_dates(
    daily_report: pd.DataFrame,
    *,
    request: DailyBacktestRequest,
    benchmark_panel: pd.DataFrame,
) -> pd.DataFrame:
    """Emit Qlib-compatible zero-position rows before the first T+1 execution."""
    benchmark = prepare_benchmark_returns(
        benchmark_panel,
        entry_price_col=request.execution.deal_price,
    )
    start = pd.Timestamp(request.start_time)
    end = pd.Timestamp(request.end_time)
    first_report_date = (
        pd.Timestamp(daily_report["datetime"].min()) if not daily_report.empty else None
    )
    leading_dates = [
        date
        for date in sorted(benchmark)
        if start <= date <= end and (first_report_date is None or date < first_report_date)
    ]
    if not leading_dates:
        return daily_report
    leading = pd.DataFrame(
        {
            "datetime": leading_dates,
            "return": 0.0,
            "bench": [benchmark[date] for date in leading_dates],
            "cost": 0.0,
        }
    )
    core = daily_report[["datetime", "return", "bench", "cost"]]
    return _normalize_daily_report(pd.concat([leading, core], ignore_index=True))


def _load_qlib_backtest() -> QlibBacktest:
    from qlib.backtest import backtest

    return backtest


def _extract_daily_portfolio(
    portfolio_metrics: Mapping[str, tuple[pd.DataFrame, Any]],
) -> tuple[pd.DataFrame, Any]:
    if "1day" not in portfolio_metrics:
        raise ValueError("Qlib backtest did not return a 1day portfolio report.")
    report, positions = portfolio_metrics["1day"]
    if not isinstance(report, pd.DataFrame):
        raise TypeError("Qlib 1day report must be a pandas DataFrame.")
    return report, positions


def _normalize_qlib_positions(positions: Any) -> pd.DataFrame | None:
    """Convert Qlib's per-date Position snapshots into a stable holdings table."""
    if isinstance(positions, pd.DataFrame):
        return positions.copy()
    if not isinstance(positions, Mapping):
        return None

    rows: list[dict[str, object]] = []
    for datetime, snapshot in positions.items():
        state = getattr(snapshot, "position", snapshot)
        if not isinstance(state, Mapping):
            continue
        for instrument, holding in state.items():
            if instrument in {"cash", "now_account_value"} or not isinstance(holding, Mapping):
                continue
            rows.append(
                {
                    "datetime": pd.Timestamp(datetime),
                    "instrument": str(instrument),
                    "amount": holding.get("amount"),
                    "price": holding.get("price"),
                    "weight": holding.get("weight"),
                    "count_day": holding.get("count_day"),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=["datetime", "instrument", "amount", "price", "weight", "count_day"]
        )
    return pd.DataFrame(rows).sort_values(["datetime", "instrument"], ignore_index=True)


def _normalize_daily_report(report: pd.DataFrame) -> pd.DataFrame:
    out = report.copy()
    if "datetime" not in out.columns:
        out = out.reset_index().rename(columns={out.index.name or "index": "datetime"})
    if "datetime" not in out.columns:
        raise ValueError("Qlib daily report has no datetime index or column.")
    out["datetime"] = pd.to_datetime(out["datetime"], errors="raise")
    for column in ("return", "bench", "cost"):
        if column not in out.columns:
            out[column] = 0.0
        out[column] = pd.to_numeric(out[column], errors="raise").fillna(0.0)
    out["excess_return"] = out["return"] - out["bench"] - out["cost"]
    out["cumulative_excess_return"] = (1.0 + out["excess_return"]).cumprod() - 1.0
    return out.sort_values("datetime", ignore_index=True)


def _compute_metrics(report: pd.DataFrame) -> dict[str, Any]:
    qlib_compatible_metrics = compute_qlib_compatible_metrics_from_daily_report(report)
    excess = report["excess_return"]
    if excess.empty:
        return {"qlib_compatible_metrics": qlib_compatible_metrics}
    net = report["return"] - report["cost"]
    benchmark = report["bench"]
    annualized_return = _annualized_return(net)
    annualized_benchmark_return = _annualized_return(benchmark)
    annualized = _annualized_return(excess)
    net_volatility = float(net.std(ddof=1) * np.sqrt(252.0)) if len(net) > 1 else 0.0
    volatility = float(excess.std(ddof=1) * np.sqrt(252.0)) if len(excess) > 1 else 0.0
    net_std = float(net.std(ddof=1)) if len(net) > 1 else 0.0
    excess_std = float(excess.std(ddof=1)) if len(excess) > 1 else 0.0
    sharpe = (
        float(net.mean() / net_std * np.sqrt(252.0))
        if np.isfinite(net_std) and net_std > 0.0
        else 0.0
    )
    information_ratio = (
        float(excess.mean() / excess_std * np.sqrt(252.0))
        if np.isfinite(excess_std) and excess_std > 0.0
        else 0.0
    )
    net_wealth = (1.0 + net).cumprod()
    net_max_drawdown = float((net_wealth / net_wealth.cummax() - 1.0).min())
    wealth = (1.0 + excess).cumprod()
    max_excess_drawdown = float((wealth / wealth.cummax() - 1.0).min())
    metrics: dict[str, Any] = {
        "annualized_return": annualized_return,
        "annualized_benchmark_return": annualized_benchmark_return,
        "annualized_excess_return": annualized,
        "annualized_volatility": net_volatility,
        "annualized_excess_volatility": volatility,
        "sharpe": sharpe,
        "information_ratio": information_ratio,
        "max_drawdown": net_max_drawdown,
        "max_excess_drawdown": max_excess_drawdown,
        "calmar_ratio": float(annualized_return / abs(net_max_drawdown))
        if net_max_drawdown < 0
        else 0.0,
        "win_rate": float(np.mean(net > 0.0)),
        "excess_win_rate": float(np.mean(excess > 0.0)),
        "total_cost": float(report["cost"].sum()),
        "annualized_cost": float(report["cost"].mean() * 252.0),
    }
    metrics["qlib_compatible_metrics"] = qlib_compatible_metrics
    return metrics


def _annualized_return(values: pd.Series) -> float:
    if values.empty:
        return 0.0
    compounded = float((1.0 + values).prod())
    return compounded ** (252.0 / len(values)) - 1.0 if compounded > 0.0 else -1.0


def _score_hash(score_frame: pd.DataFrame) -> str:
    payload = score_frame.to_csv(index=False, date_format="%Y-%m-%dT%H:%M:%S", float_format="%.17g")
    return f"sha256:{hashlib.sha256(payload.encode()).hexdigest()}"
