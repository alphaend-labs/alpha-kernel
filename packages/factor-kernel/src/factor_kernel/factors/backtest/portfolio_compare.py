"""Batch factor portfolio backtest runner with reports and figures."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from factor_kernel.data.qlib import _flatten_columns, _normalize_index, init_qlib

from ...config_tree import apply_root_defaults, environment_root_path, root_default_help
from ..eval import build_factor_performance_row, write_factor_performance_report
from ..library import default_factor_root
from ..specs import FactorSpec
from ..viz import save_factor_portfolio_figures
from .portfolio import run_factor_portfolio_backtest
from .portfolio_analysis import compute_portfolio_period_metrics


def default_low_turnover_backtest_cfg() -> dict[str, Any]:
    """Default low-turnover portfolio_v1 config for factor batch runs."""
    return {
        "horizon": "1d",
        "strategy_mode": "long_only",
        "construction": {
            "method": "stable",
            "top_k": 50,
            "drop_n": 10,
            "rebalance_every_n_days": 5,
            "weighting": "equal",
            "buffer": 50,
            "min_trade_threshold": 0.001,
            "signal_stability": {"enabled": False, "penalty_strength": 0.0},
            "signal_diagnostics": {"enabled": False},
        },
        "execution": {
            "trade_delay": 1,
            "entry_price": "close",
            "non_tradable_action": "carry",
            "fill_model": "full",
            "max_fill_ratio": 1.0,
        },
        "costs": {"commission_bps": 3.0, "slippage_bps": 2.0},
        "account": {"initial_cash": 1.0},
    }


def default_factor_preprocess_cfg() -> dict[str, Any]:
    return {
        "winsorize": True,
        "winsorize_lower": 0.01,
        "winsorize_upper": 0.99,
        "standardize": True,
        "method": "cross_section_zscore",
    }


def qlib_factor_preprocess_cfg() -> dict[str, Any]:
    """Qlib-like Fillna -> ProcessInf -> CSRankNorm profile for signal alignment."""
    return {
        "method": "qlib_cs_rank",
        "fillna": 0.0,
        "process_inf": "cross_section_mean",
    }


def qlib_backtest_cfg_to_portfolio_v1(qlib_cfg: dict[str, Any]) -> dict[str, Any]:
    """Map the qlib TopkDropout-style backtest config to portfolio_v1."""
    exchange_cfg = dict(qlib_cfg.get("exchange_kwargs", {}) or {})
    strategy_cfg = dict(qlib_cfg.get("strategy", {}) or {})
    benchmark = qlib_cfg.get("benchmark", "SH000300")
    top_k = int(strategy_cfg.get("topk", 50))
    drop_n = int(strategy_cfg.get("n_drop", top_k))
    deal_price = str(exchange_cfg.get("deal_price", "open")).strip().lower()
    open_cost_bps = float(exchange_cfg.get("open_cost", 0.0)) * 10000.0
    close_cost_bps = float(exchange_cfg.get("close_cost", 0.0)) * 10000.0

    unmapped: dict[str, Any] = {}
    for key in ["limit_threshold", "volume_threshold", "impact_cost"]:
        if key in exchange_cfg:
            unmapped[f"exchange_kwargs.{key}"] = exchange_cfg[key]

    return {
        "horizon": "1d",
        "strategy_mode": "long_only",
        "construction": {
            "method": "qlib_topk_drop",
            "top_k": top_k,
            "drop_n": drop_n,
            "rebalance_every_n_days": 1,
            "weighting": "equal",
            "buffer": 0,
            "min_trade_threshold": 0.0,
            "risk_degree": float(qlib_cfg.get("risk_degree", 0.95)),
            "signal_stability": {"enabled": False, "penalty_strength": 0.0},
            "signal_diagnostics": {"enabled": False},
        },
        "execution": {
            "trade_delay": 1,
            "entry_price": deal_price,
            "non_tradable_action": "carry",
            "fill_model": "full",
            "max_fill_ratio": 1.0,
            "missing_return_policy": "zero",
            "trade_unit": exchange_cfg.get("trade_unit", 100.0),
            "limit_trade_mode": (
                "all_trades"
                if strategy_cfg.get("forbid_all_trade_at_limit", True)
                else "directional"
            ),
        },
        "costs": {
            "commission_bps": 0.0,
            "slippage_bps": 0.0,
            "buy_cost_bps": open_cost_bps,
            "sell_cost_bps": close_cost_bps,
            "min_cost": float(exchange_cfg.get("min_cost", 0.0)),
        },
        "benchmark": {
            "provider_uri": str(
                qlib_cfg.get("provider_uri")
                or environment_root_path("qlib_data", "cn_data", what="qlib.provider_uri")
            ),
            "region": str(qlib_cfg.get("region", "cn")),
            "instrument": str(benchmark),
        },
        "account": {"initial_cash": float(qlib_cfg.get("account", 100000000.0))},
        "qlib_unmapped": unmapped,
    }


def run_factor_portfolio_compare(
    *,
    source_run: str | Path,
    execution_panel_path: str | Path,
    output_root: str | Path | None = None,
    run_name: str = "factor_portfolio_compare",
    start_date: str = "2020-01-01",
    end_date: str = "2025-12-30",
    execution_end_date: str = "2025-12-31",
    max_factors: int | None = None,
    backtest_cfg: dict[str, Any] | None = None,
    preprocess: dict[str, Any] | None = None,
    metric_names: list[str] | None = None,
    save_curves: bool = True,
    save_figures: bool = True,
) -> dict[str, Any]:
    """Run portfolio_v1 for successful factor panels from a factor evaluation run."""
    source_run = Path(source_run)
    output_root = (
        Path(output_root)
        if output_root is not None
        else default_factor_root() / "runs" / "portfolio_compare"
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / run_name / timestamp
    metrics_dir = run_dir / "metrics"
    portfolio_dir = run_dir / "portfolio"
    figure_dir = run_dir / "figures"
    manifest_dir = run_dir / "manifests"
    for path in [metrics_dir, portfolio_dir, figure_dir, manifest_dir]:
        path.mkdir(parents=True, exist_ok=True)

    source_perf = pd.read_csv(source_run / "metrics/factor_performance_by_factor.csv")
    rows = source_perf[source_perf["support_status"].eq("success")].copy()
    if max_factors is not None:
        rows = rows.head(int(max_factors)).copy()

    execution = _read_execution_panel(
        execution_panel_path,
        start_date=start_date,
        execution_end_date=execution_end_date,
    )
    resolved_backtest_cfg = backtest_cfg or default_low_turnover_backtest_cfg()
    benchmark_panel = _read_benchmark_panel(
        resolved_backtest_cfg,
        start_date=start_date,
        execution_end_date=execution_end_date,
    )
    resolved_preprocess = preprocess or default_factor_preprocess_cfg()
    resolved_metric_names = metric_names or [
        "benchmark_annualized_return",
        "top_annualized_return",
        "top_annualized_volatility",
        "top_sharpe",
        "top_max_drawdown",
        "top_annualized_excess_return",
        "top_tracking_error",
        "top_information_ratio",
        "top_win_rate",
        "top_turnover",
    ]

    records: list[dict[str, Any]] = []
    period_frames: list[pd.DataFrame] = []
    status_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows.itertuples(index=False), start=1):
        factor_id = str(row.factor_id)
        factor_name = str(row.factor_name)
        print(f"[{idx}/{len(rows)}] {factor_id} {factor_name}", flush=True)
        try:
            factor_df = pd.read_parquet(row.factor_panel_path)
            factor_df["datetime"] = pd.to_datetime(factor_df["datetime"])
            factor_df = factor_df[
                (factor_df["datetime"] >= pd.Timestamp(start_date))
                & (factor_df["datetime"] <= pd.Timestamp(end_date))
            ].copy()
            result = run_factor_portfolio_backtest(
                factor_df,
                execution,
                resolved_backtest_cfg,
                benchmark_panel_df=benchmark_panel,
                factor_sign=1.0,
                target_col="label_1d",
                split_col="split",
                preprocess=resolved_preprocess,
                model_name=factor_name,
                run_id=f"{timestamp}_{factor_id}",
                metric_names=resolved_metric_names,
            )
            spec = _spec_from_performance_row(row)
            record = build_factor_performance_row(
                spec,
                window_name=f"{start_date}_{end_date}",
                factor_sign=1.0,
                support_status="success",
                portfolio_result=result,
                extra=_layered_extra(row),
            ).to_dict()
            records.append(record)
            portfolio_curve = result.backtest_result.portfolio_curve
            if save_curves:
                portfolio_curve.to_parquet(
                    portfolio_dir / f"{factor_id}_portfolio_curve.parquet",
                    index=False,
                )
            period_frames.append(
                compute_portfolio_period_metrics(
                    portfolio_curve,
                    factor_id=factor_id,
                    factor_name=factor_name,
                )
            )
            status_rows.append(_status_row(factor_id, factor_name, "success", None))
        except Exception as exc:  # noqa: BLE001 - batch runner should continue.
            records.append(
                {
                    "factor_id": factor_id,
                    "factor_name": factor_name,
                    "window_name": f"{start_date}_{end_date}",
                    "factor_sign": 1.0,
                    "support_status": "portfolio_error",
                    "error": repr(exc),
                }
            )
            status_rows.append(_status_row(factor_id, factor_name, "portfolio_error", repr(exc)))
            print(f"ERROR {factor_id}: {exc!r}", flush=True)

    report_paths = write_factor_performance_report(
        records,
        metrics_dir,
        correlation_group_cols=["window_name", "factor_sign"],
    )
    period_metrics = (
        pd.concat(period_frames, axis=0, ignore_index=True) if period_frames else pd.DataFrame()
    )
    period_metrics_path = metrics_dir / "factor_portfolio_period_metrics.csv"
    period_metrics.to_csv(period_metrics_path, index=False)
    status_path = metrics_dir / "factor_portfolio_status.csv"
    pd.DataFrame(status_rows).to_csv(status_path, index=False)

    figure_paths: dict[str, str] = {}
    if save_figures:
        performance_df = pd.read_csv(report_paths["performance_path"])
        figure_paths = save_factor_portfolio_figures(
            performance_df=performance_df,
            period_metrics_df=period_metrics,
            curve_dir=portfolio_dir,
            output_dir=figure_dir,
        )

    manifest = {
        "run_dir": str(run_dir),
        "source_run": str(source_run),
        "execution_panel_path": str(Path(execution_panel_path).resolve()),
        "num_input_factors": int(len(rows)),
        "start_date": start_date,
        "end_date": end_date,
        "execution_end_date": execution_end_date,
        "backtest_cfg": resolved_backtest_cfg,
        "benchmark_panel_rows": int(len(benchmark_panel)) if benchmark_panel is not None else 0,
        "preprocess": resolved_preprocess,
        "report_paths": {
            **report_paths,
            "period_metrics_path": str(period_metrics_path),
            "status_path": str(status_path),
        },
        "figure_paths": figure_paths,
    }
    manifest_path = manifest_dir / "factor_portfolio_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**manifest, "manifest_path": str(manifest_path)}


def _read_execution_panel(
    execution_panel_path: str | Path,
    *,
    start_date: str,
    execution_end_date: str,
    target_cols: str | Iterable[str] = "label_1d",
) -> pd.DataFrame:
    requested_targets = (
        [target_cols] if isinstance(target_cols, str) else [str(value) for value in target_cols]
    )
    requested_targets = list(dict.fromkeys(requested_targets))
    if not requested_targets or any(not value.strip() for value in requested_targets):
        raise ValueError("target_cols must contain at least one non-empty column name.")
    cols = [
        "datetime",
        "instrument",
        "open",
        "close",
        "volume",
        "amount",
        *requested_targets,
        "split",
        "is_suspended_flag",
        "is_st_flag",
        "is_limit_up_flag",
        "is_limit_down_flag",
        "is_limit_up_down_flag",
    ]
    execution = pd.read_parquet(execution_panel_path, columns=list(dict.fromkeys(cols)))
    execution["datetime"] = pd.to_datetime(execution["datetime"])
    return execution[
        (execution["datetime"] >= pd.Timestamp(start_date))
        & (execution["datetime"] <= pd.Timestamp(execution_end_date))
    ].copy()


def _read_benchmark_panel(
    backtest_cfg: dict[str, Any],
    *,
    start_date: str,
    execution_end_date: str,
) -> pd.DataFrame | None:
    benchmark_cfg = backtest_cfg.get("benchmark")
    if not benchmark_cfg:
        return None
    if isinstance(benchmark_cfg, str):
        benchmark_cfg = {"instrument": benchmark_cfg}
    if not isinstance(benchmark_cfg, dict):
        raise ValueError("portfolio_v1 benchmark config must be a mapping or instrument string.")

    panel_path = benchmark_cfg.get("panel_path")
    if panel_path:
        panel = (
            pd.read_parquet(panel_path)
            if str(panel_path).endswith(".parquet")
            else pd.read_csv(panel_path)
        )
        if "instrument" in panel.columns and benchmark_cfg.get("instrument"):
            panel = panel[
                panel["instrument"].astype(str).str.upper()
                == str(benchmark_cfg["instrument"]).upper()
            ].copy()
    else:
        panel = _read_qlib_benchmark_panel(
            provider_uri=str(
                benchmark_cfg.get("provider_uri")
                or environment_root_path("qlib_data", "cn_data", what="benchmark.provider_uri")
            ),
            region=str(benchmark_cfg.get("region", "cn")),
            instrument=str(benchmark_cfg.get("instrument", "SH000300")),
            start_date=start_date,
            execution_end_date=execution_end_date,
        )

    panel["datetime"] = pd.to_datetime(panel["datetime"])
    return panel[
        (panel["datetime"] >= pd.Timestamp(start_date))
        & (panel["datetime"] <= pd.Timestamp(execution_end_date))
    ].copy()


def _read_qlib_benchmark_panel(
    *,
    provider_uri: str,
    region: str,
    instrument: str,
    start_date: str,
    execution_end_date: str,
) -> pd.DataFrame:
    init_qlib(provider_uri=provider_uri, region=region)
    from qlib.data import D

    raw = D.features(
        instruments=[instrument],
        fields=["$open", "$close"],
        start_time=start_date,
        end_time=execution_end_date,
        freq="day",
    )
    if raw is None or raw.empty:
        raise ValueError(f"Qlib returned empty benchmark panel for {instrument!r}.")
    frame = _flatten_columns(_normalize_index(raw))
    columns = {col.lower().lstrip("$"): col for col in frame.columns}
    required = ["datetime", "instrument", "open", "close"]
    missing = [col for col in required if col not in columns and col not in frame.columns]
    if missing:
        raise ValueError(f"Qlib benchmark panel missing required columns: {missing}")
    return frame.rename(
        columns={columns.get("open", "open"): "open", columns.get("close", "close"): "close"}
    )[["datetime", "instrument", "open", "close"]].copy()


def _spec_from_performance_row(row: Any) -> FactorSpec:
    return FactorSpec(
        factor_id=str(row.factor_id),
        factor_name=str(row.factor_name),
        expression=str(row.expression),
        source_row=int(row.source_row) if pd.notna(row.source_row) else None,
        source_file=str(row.source_file) if pd.notna(row.source_file) else None,
        metadata={
            "Rank IC": row.reference_rank_ic,
            "Rank ICIR": row.reference_rank_icir,
            "1day.excess_return_with_cost.information_ratio": row.reference_1d_with_cost_ir,
            "1day.excess_return_with_cost.annualized_return": (
                row.reference_1d_with_cost_annualized_return
            ),
        },
    )


def _layered_extra(row: Any) -> dict[str, Any]:
    keys = [
        "factor_panel_path",
        "layered_rankic_mean",
        "layered_rankic_ir",
        "layered_top_annualized_return",
        "layered_spread_annualized_return",
    ]
    return {key: getattr(row, key) for key in keys if hasattr(row, key)}


def _status_row(
    factor_id: str,
    factor_name: str,
    status: str,
    error: str | None,
) -> dict[str, Any]:
    return {
        "factor_id": factor_id,
        "factor_name": factor_name,
        "status": status,
        "error": error,
    }


_EXECUTION_PANEL = ("features", "alpha158_csi300_portfolio_v1.parquet")
_OUTPUT_ROOT = ("factors", "runs", "portfolio_compare")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run factor portfolio_v1 comparison.")
    parser.add_argument("--source-run", required=True)
    parser.add_argument(
        "--execution-panel-path",
        default=None,
        help=root_default_help(*_EXECUTION_PANEL),
    )
    parser.add_argument("--output-root", default=None, help=root_default_help(*_OUTPUT_ROOT))
    parser.add_argument("--run-name", default="factor_portfolio_compare")
    parser.add_argument("--start-date", default="2020-01-01")
    parser.add_argument("--end-date", default="2025-12-30")
    parser.add_argument("--execution-end-date", default="2025-12-31")
    parser.add_argument("--max-factors", type=int, default=None)
    parser.add_argument(
        "--preprocess-profile",
        choices=["default", "qlib_cs_rank"],
        default="default",
        help="Signal preprocessing profile. default keeps model-bench zscore; qlib_cs_rank matches qlib CSRankNorm.",
    )
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--no-curves", action="store_true")
    parser.add_argument("--drop-st", action="store_true")
    return apply_root_defaults(
        parser,
        parser.parse_args(),
        {"--execution-panel-path": _EXECUTION_PANEL, "--output-root": _OUTPUT_ROOT},
    )


def main() -> None:
    args = _parse_args()
    backtest_cfg = default_low_turnover_backtest_cfg()
    backtest_cfg.setdefault("construction", {})["drop_st"] = bool(args.drop_st)
    result = run_factor_portfolio_compare(
        source_run=args.source_run,
        execution_panel_path=args.execution_panel_path,
        output_root=args.output_root,
        run_name=args.run_name,
        start_date=args.start_date,
        end_date=args.end_date,
        execution_end_date=args.execution_end_date,
        max_factors=args.max_factors,
        backtest_cfg=backtest_cfg,
        preprocess=(
            qlib_factor_preprocess_cfg()
            if args.preprocess_profile == "qlib_cs_rank"
            else default_factor_preprocess_cfg()
        ),
        save_curves=not bool(args.no_curves),
        save_figures=not bool(args.no_figures),
    )
    print(json.dumps(result["report_paths"], ensure_ascii=False, indent=2))
    print(json.dumps(result["figure_paths"], ensure_ascii=False, indent=2))
    print(f"Manifest: {result['manifest_path']}")


if __name__ == "__main__":
    main()


__all__ = [
    "default_factor_preprocess_cfg",
    "default_low_turnover_backtest_cfg",
    "qlib_backtest_cfg_to_portfolio_v1",
    "qlib_factor_preprocess_cfg",
    "run_factor_portfolio_compare",
]
