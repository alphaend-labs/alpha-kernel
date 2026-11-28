#!/usr/bin/env python3
"""Run qlib-native TopkDropout backtests on saved factor panels.

This script is intentionally thin: it bypasses model-bench's portfolio
engine and feeds saved factor values directly into qlib's standard daily
TopkDropoutStrategy. The resulting metrics make it easier to separate factor
value/preprocessing issues from local portfolio-engine semantics.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import qlib
from qlib.contrib.evaluate import backtest_daily, risk_analysis
from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
from qlib.data import D

from factor_kernel.config_tree import apply_root_defaults, root_default_help
from factor_kernel.factors.expr.translator import translate_to_qlib_expression

_OUTPUT_ROOT = ("factors", "runs", "qlib_native_compare")
_PROVIDER_URI = ("qlib_data", "cn_data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-run",
        type=Path,
        required=True,
        help="A factor reference_compare run directory (<run_name>/<timestamp>).",
    )
    parser.add_argument(
        "--output-root", type=Path, default=None, help=root_default_help(*_OUTPUT_ROOT)
    )
    parser.add_argument("--run-name", default="qlib_native_factor_compare")
    parser.add_argument(
        "--provider-uri", type=Path, default=None, help=root_default_help(*_PROVIDER_URI)
    )
    parser.add_argument("--region", default="cn")
    parser.add_argument("--start-time", default="2022-01-01")
    parser.add_argument("--end-time", default="2025-12-26")
    parser.add_argument("--benchmark", default="SH000300")
    parser.add_argument("--market", default="csi300")
    parser.add_argument("--account", type=float, default=100000000.0)
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--n-drop", type=int, default=5)
    parser.add_argument("--risk-degree", type=float, default=0.95)
    parser.add_argument("--limit-threshold", type=float, default=0.095)
    parser.add_argument("--deal-price", default="open")
    parser.add_argument("--open-cost", type=float, default=0.0005)
    parser.add_argument("--close-cost", type=float, default=0.0015)
    parser.add_argument("--min-cost", type=float, default=5.0)
    parser.add_argument("--max-factors", type=int, default=None)
    parser.add_argument(
        "--factor-ids",
        nargs="*",
        default=None,
        help="Optional factor ids like factor_001 factor_031. Defaults to all successful factors.",
    )
    parser.add_argument(
        "--complete-market-fillna",
        type=float,
        default=None,
        help=(
            "If set, reindex each factor signal to qlib's dynamic market universe "
            "and fill missing factor values with this value, approximating qlib Fillna."
        ),
    )
    parser.add_argument(
        "--local-portfolio-metrics",
        type=Path,
        default=None,
        help="Optional model-bench portfolio metrics CSV for side-by-side comparison.",
    )
    parser.add_argument("--save-daily-reports", action="store_true")
    parser.add_argument(
        "--signal-source",
        choices=["panel", "qlib-expression"],
        default="panel",
        help=(
            "panel reads saved factor_panel_path values; qlib-expression evaluates the "
            "factor expression directly through qlib.data.D.features."
        ),
    )
    args = apply_root_defaults(
        parser,
        parser.parse_args(),
        {"--output-root": _OUTPUT_ROOT, "--provider-uri": _PROVIDER_URI},
    )
    args.output_root = Path(args.output_root)
    args.provider_uri = Path(args.provider_uri)
    return args


def load_factor_rows(
    source_run: Path, factor_ids: list[str] | None, max_factors: int | None
) -> pd.DataFrame:
    metrics_path = source_run / "metrics/factor_performance_by_factor.csv"
    rows = pd.read_csv(metrics_path)
    rows = rows[rows["support_status"].eq("success")].copy()
    if factor_ids:
        wanted = set(factor_ids)
        rows = rows[rows["factor_id"].isin(wanted)].copy()
        missing = sorted(wanted.difference(rows["factor_id"]))
        if missing:
            raise ValueError(f"Requested factor ids not found in successful rows: {missing}")
    if max_factors is not None:
        rows = rows.head(int(max_factors)).copy()
    if rows.empty:
        raise ValueError(f"No successful factors selected from {metrics_path}")
    return rows.reset_index(drop=True)


def load_signal(
    row: pd.Series,
    *,
    args: argparse.Namespace,
) -> pd.Series:
    if args.signal_source == "qlib-expression":
        return load_qlib_expression_signal(
            str(row["expression"]),
            market=args.market,
            start_time=args.start_time,
            end_time=args.end_time,
            factor_sign=float(row.get("factor_sign", 1.0)),
        )
    return load_panel_signal(
        Path(row["factor_panel_path"]),
        start_time=args.start_time,
        end_time=args.end_time,
        factor_sign=float(row.get("factor_sign", 1.0)),
        market=args.market,
        complete_market_fillna=args.complete_market_fillna,
    )


def load_panel_signal(
    factor_panel_path: Path,
    *,
    start_time: str,
    end_time: str,
    factor_sign: float,
    market: str | None,
    complete_market_fillna: float | None,
) -> pd.Series:
    factor_df = pd.read_parquet(factor_panel_path)
    required = {"datetime", "instrument", "factor_value"}
    missing_cols = required.difference(factor_df.columns)
    if missing_cols:
        raise ValueError(f"{factor_panel_path} is missing columns: {sorted(missing_cols)}")

    factor_df = factor_df.loc[:, ["datetime", "instrument", "factor_value"]].copy()
    factor_df["datetime"] = pd.to_datetime(factor_df["datetime"])
    factor_df["instrument"] = factor_df["instrument"].astype(str)
    mask = (factor_df["datetime"] <= pd.Timestamp(end_time)) & (
        factor_df["datetime"] >= pd.Timestamp(start_time) - pd.Timedelta(days=370)
    )
    factor_df = factor_df[mask].copy()
    factor_df["factor_value"] = (
        pd.to_numeric(factor_df["factor_value"], errors="coerce") * factor_sign
    )
    factor_df = factor_df.drop_duplicates(["datetime", "instrument"], keep="last")
    signal = factor_df.set_index(["datetime", "instrument"])["factor_value"].sort_index()

    if complete_market_fillna is None:
        return signal.dropna()
    if not market:
        raise ValueError("--complete-market-fillna requires --market")

    universe_start = (pd.Timestamp(start_time) - pd.Timedelta(days=370)).strftime("%Y-%m-%d")
    universe_index = load_market_index(market, start_time=universe_start, end_time=end_time)
    signal = signal.reindex(universe_index).fillna(float(complete_market_fillna))
    return signal.sort_index()


def load_qlib_expression_signal(
    expression: str,
    *,
    market: str,
    start_time: str,
    end_time: str,
    factor_sign: float,
) -> pd.Series:
    qlib_expression = translate_to_qlib_expression(expression)
    raw = D.features(
        D.instruments(market),
        [qlib_expression],
        start_time=start_time,
        end_time=end_time,
        freq="day",
    )
    if raw.empty:
        raise ValueError(f"qlib expression produced no rows: {qlib_expression}")
    signal = raw.iloc[:, 0].rename("factor_value")
    if signal.index.names != ["datetime", "instrument"]:
        signal = signal.reorder_levels(["datetime", "instrument"])
    signal = pd.to_numeric(signal, errors="coerce") * factor_sign
    return signal.sort_index().dropna()


def load_market_index(market: str, *, start_time: str, end_time: str) -> pd.MultiIndex:
    instruments = D.instruments(market)
    base = D.features(
        instruments,
        ["$close"],
        start_time=start_time,
        end_time=end_time,
        freq="day",
    )
    index_frame = base.reset_index()[["datetime", "instrument"]].drop_duplicates()
    index_frame["datetime"] = pd.to_datetime(index_frame["datetime"])
    index_frame["instrument"] = index_frame["instrument"].astype(str)
    return pd.MultiIndex.from_frame(index_frame.sort_values(["datetime", "instrument"]))


def run_one_factor(
    row: pd.Series,
    *,
    args: argparse.Namespace,
    daily_dir: Path,
) -> dict[str, Any]:
    factor_id = str(row["factor_id"])
    signal = load_signal(row, args=args)
    strategy = TopkDropoutStrategy(
        signal=signal,
        topk=args.topk,
        n_drop=args.n_drop,
        risk_degree=args.risk_degree,
    )
    report, _positions = backtest_daily(
        start_time=args.start_time,
        end_time=args.end_time,
        strategy=strategy,
        account=args.account,
        benchmark=args.benchmark,
        exchange_kwargs={
            "limit_threshold": args.limit_threshold,
            "deal_price": args.deal_price,
            "open_cost": args.open_cost,
            "close_cost": args.close_cost,
            "min_cost": args.min_cost,
        },
    )
    report = report.copy()
    report.index.name = "datetime"
    report["excess_return_with_cost"] = report["return"] - report["bench"]

    if args.save_daily_reports:
        report.reset_index().to_parquet(daily_dir / f"{factor_id}_qlib_report.parquet", index=False)

    excess_risk = risk_analysis(report["excess_return_with_cost"], freq="day")["risk"]
    abs_risk = risk_analysis(report["return"], freq="day")["risk"]
    return {
        "factor_id": factor_id,
        "factor_name": row.get("factor_name"),
        "support_status": "success",
        "signal_rows": int(signal.shape[0]),
        "qlib_days": int(report.shape[0]),
        "qlib_1d_with_cost_ir": float(excess_risk["information_ratio"]),
        "qlib_1d_with_cost_max_drawdown": float(excess_risk["max_drawdown"]),
        "qlib_1d_with_cost_annualized_return": float(excess_risk["annualized_return"]),
        "qlib_abs_ir": float(abs_risk["information_ratio"]),
        "qlib_abs_max_drawdown": float(abs_risk["max_drawdown"]),
        "qlib_abs_annualized_return": float(abs_risk["annualized_return"]),
        "qlib_benchmark_annualized_return": float(
            risk_analysis(report["bench"], freq="day")["risk"]["annualized_return"]
        ),
        "qlib_turnover_mean": float(report["turnover"].mean()),
        "qlib_cost_sum": float(report["cost"].sum()),
        "reference_1d_with_cost_ir": row.get("reference_1d_with_cost_ir"),
        "reference_1d_with_cost_max_drawdown": row.get("reference_1d_with_cost_max_drawdown"),
        "reference_1d_with_cost_annualized_return": row.get(
            "reference_1d_with_cost_annualized_return"
        ),
        "reference_rank_ic": row.get("reference_rank_ic"),
        "reference_rank_icir": row.get("reference_rank_icir"),
        "factor_panel_path": row.get("factor_panel_path"),
    }


def add_comparison_columns(metrics: pd.DataFrame, local_metrics_path: Path | None) -> pd.DataFrame:
    metrics = metrics.copy()
    if "reference_1d_with_cost_ir" in metrics:
        metrics["qlib_minus_reference_ir"] = (
            metrics["qlib_1d_with_cost_ir"] - metrics["reference_1d_with_cost_ir"]
        )
        metrics["qlib_minus_reference_annualized_return"] = (
            metrics["qlib_1d_with_cost_annualized_return"]
            - metrics["reference_1d_with_cost_annualized_return"]
        )
    if local_metrics_path is not None:
        local = pd.read_csv(local_metrics_path)
        keep = [
            "factor_id",
            "portfolio_top_information_ratio",
            "portfolio_top_annualized_excess_return",
            "portfolio_top_annualized_return",
            "portfolio_top_turnover",
        ]
        local = local[[col for col in keep if col in local.columns]].copy()
        metrics = metrics.merge(local, on="factor_id", how="left")
        if "portfolio_top_information_ratio" in metrics:
            metrics["qlib_minus_portfolio_ir"] = (
                metrics["qlib_1d_with_cost_ir"] - metrics["portfolio_top_information_ratio"]
            )
    return metrics


def write_summary(metrics: pd.DataFrame, metrics_dir: Path) -> Path:
    numeric = metrics.select_dtypes("number")
    rows: list[dict[str, Any]] = [{"metric": "num_factors", "value": int(len(metrics))}]
    pairs = [
        ("qlib_1d_with_cost_ir", "reference_1d_with_cost_ir"),
        ("qlib_1d_with_cost_annualized_return", "reference_1d_with_cost_annualized_return"),
        ("qlib_1d_with_cost_ir", "portfolio_top_information_ratio"),
        ("qlib_1d_with_cost_annualized_return", "portfolio_top_annualized_excess_return"),
    ]
    for left, right in pairs:
        if left in numeric and right in numeric:
            valid = numeric[[left, right]].dropna()
            rows.append({"metric": f"corr:{left}:{right}", "value": valid[left].corr(valid[right])})
            rows.append(
                {
                    "metric": f"mean_diff:{left}:{right}",
                    "value": (valid[left] - valid[right]).mean(),
                }
            )
            rows.append(
                {
                    "metric": f"median_diff:{left}:{right}",
                    "value": (valid[left] - valid[right]).median(),
                }
            )
    summary = pd.DataFrame(rows)
    path = metrics_dir / "qlib_native_alignment_summary.csv"
    summary.to_csv(path, index=False)
    return path


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_root / args.run_name / timestamp
    metrics_dir = run_dir / "metrics"
    daily_dir = run_dir / "daily_reports"
    manifest_dir = run_dir / "manifests"
    for path in [metrics_dir, daily_dir, manifest_dir]:
        path.mkdir(parents=True, exist_ok=True)

    qlib.init(provider_uri=str(args.provider_uri), region=args.region)
    rows = load_factor_rows(args.source_run, args.factor_ids, args.max_factors)

    records: list[dict[str, Any]] = []
    for idx, row in rows.iterrows():
        factor_id = str(row["factor_id"])
        print(
            f"[{idx + 1}/{len(rows)}] qlib backtest {factor_id} {row.get('factor_name')}",
            flush=True,
        )
        try:
            records.append(run_one_factor(row, args=args, daily_dir=daily_dir))
        except Exception as exc:  # noqa: BLE001 - batch comparison should keep going.
            print(f"ERROR {factor_id}: {exc!r}", flush=True)
            records.append(
                {
                    "factor_id": factor_id,
                    "factor_name": row.get("factor_name"),
                    "support_status": "qlib_error",
                    "error": repr(exc),
                    "reference_1d_with_cost_ir": row.get("reference_1d_with_cost_ir"),
                    "reference_1d_with_cost_annualized_return": row.get(
                        "reference_1d_with_cost_annualized_return"
                    ),
                    "factor_panel_path": row.get("factor_panel_path"),
                }
            )

    metrics = pd.DataFrame(records)
    metrics = add_comparison_columns(metrics, args.local_portfolio_metrics)
    metrics_path = metrics_dir / "qlib_native_factor_performance_by_factor.csv"
    metrics.to_csv(metrics_path, index=False)
    summary_path = write_summary(metrics, metrics_dir)

    manifest = {
        "run_dir": str(run_dir),
        "source_run": str(args.source_run),
        "provider_uri": str(args.provider_uri),
        "start_time": args.start_time,
        "end_time": args.end_time,
        "benchmark": args.benchmark,
        "market": args.market,
        "account": args.account,
        "topk": args.topk,
        "n_drop": args.n_drop,
        "risk_degree": args.risk_degree,
        "exchange_kwargs": {
            "limit_threshold": args.limit_threshold,
            "deal_price": args.deal_price,
            "open_cost": args.open_cost,
            "close_cost": args.close_cost,
            "min_cost": args.min_cost,
        },
        "complete_market_fillna": args.complete_market_fillna,
        "signal_source": args.signal_source,
        "save_daily_reports": args.save_daily_reports,
        "metrics_path": str(metrics_path),
        "summary_path": str(summary_path),
    }
    (manifest_dir / "qlib_native_factor_compare_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote metrics: {metrics_path}", flush=True)
    print(f"Wrote summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
