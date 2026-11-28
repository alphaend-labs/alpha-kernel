#!/usr/bin/env python3
"""Run one ScoreArtifact through Qlib and portfolio_v1 and save an audit bundle.

Example:
  PYTHONPATH=packages/factor-kernel/src python scripts/reconcile_daily_backtest_backends.py \
    --scores /path/to/scores.parquet --output-dir /path/to/audit \
    --provider-uri ~/.qlib/qlib_data/cn_data --market csi300 \
    --start-time 2022-01-01 --end-time 2025-12-26
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_kernel.backtest_api import (
    DailyBacktestRequest,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
    compute_signal_quality,
    normalize_score_artifact,
    run_backend_comparison,
    summarize_backend_comparison,
)
from factor_kernel.data.qlib import _flatten_columns, _normalize_index, init_qlib

DEFAULT_LABEL_EXPRESSION = "Ref($close, -2) / Ref($close, -1) - 1"


def _parse_trade_unit(value: str) -> float | None:
    normalized = value.strip().lower()
    if normalized in {"none", "null", "off"}:
        return None
    parsed = float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("trade unit must be positive or 'none'.")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True, help="Parquet ScoreArtifact input.")
    parser.add_argument("--score-column", default="score")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--provider-uri", required=True)
    parser.add_argument("--region", default="cn")
    parser.add_argument("--market", default="csi300")
    parser.add_argument("--start-time", required=True)
    parser.add_argument("--end-time", required=True)
    parser.add_argument("--benchmark", default="SH000300")
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--n-drop", type=int, default=5)
    parser.add_argument(
        "--risk-degree",
        type=float,
        default=0.95,
        help="TopkDropout risk degree (default: Qlib/AlphaLoop-compatible 0.95).",
    )
    parser.add_argument("--deal-price", choices=["open", "close"], default="open")
    parser.add_argument("--limit-threshold", type=float, default=0.095)
    parser.add_argument("--buy-cost-rate", type=float, default=0.0005)
    parser.add_argument("--sell-cost-rate", type=float, default=0.0015)
    parser.add_argument("--min-cost", type=float, default=5.0)
    parser.add_argument("--account", type=float, default=100_000_000.0)
    parser.add_argument(
        "--trade-unit",
        type=_parse_trade_unit,
        default=100.0,
        help="Qlib lot size in unadjusted shares; use 'none' to disable rounding.",
    )
    parser.add_argument("--label-expression", default=DEFAULT_LABEL_EXPRESSION)
    parser.add_argument("--tolerance", type=float, default=1.0e-8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_scores = pd.read_parquet(args.scores)
    scores = normalize_score_artifact(raw_scores, score_column=args.score_column)
    score_dates = scores["datetime"]
    scores = scores.loc[
        score_dates.between(
            pd.Timestamp(args.start_time),
            pd.Timestamp(args.end_time),
            inclusive="both",
        )
    ].reset_index(drop=True)
    if scores.empty:
        raise ValueError("ScoreArtifact does not overlap the requested reconciliation window.")
    request = DailyBacktestRequest(
        market_data=MarketDataSpec(
            provider_uri=str(args.provider_uri), market=args.market, region=args.region
        ),
        start_time=args.start_time,
        end_time=args.end_time,
        benchmark=args.benchmark,
        strategy=TopkDropoutStrategySpec(
            topk=args.topk, n_drop=args.n_drop, risk_degree=args.risk_degree
        ),
        execution=DailyExecutionSpec(
            deal_price=args.deal_price,
            limit_threshold=args.limit_threshold,
            buy_cost_rate=args.buy_cost_rate,
            sell_cost_rate=args.sell_cost_rate,
            min_cost=args.min_cost,
            account=args.account,
            trade_unit=args.trade_unit,
        ),
        run_id=args.output_dir.name,
        signal_kind="factor_value",
    )
    labels = load_qlib_labels(request, scores, args.label_expression)
    factor_metrics, daily_ic, rankic, coverage = compute_signal_quality(scores, labels)
    qlib_result, portfolio_result, comparison = run_backend_comparison(request, scores)
    summary = summarize_backend_comparison(
        qlib_result, portfolio_result, comparison, tolerance=args.tolerance
    )
    summary["signal_metrics"] = factor_metrics
    summary["signal_coverage"] = coverage.iloc[0].to_dict()
    summary["label_expression"] = args.label_expression
    write_bundle(
        args.output_dir,
        summary,
        scores,
        labels,
        daily_ic,
        rankic,
        qlib_result,
        portfolio_result,
        comparison,
    )
    print(json.dumps(_jsonable(summary), ensure_ascii=False, indent=2))


def load_qlib_labels(
    request: DailyBacktestRequest,
    scores: pd.DataFrame,
    expression: str,
) -> pd.DataFrame:
    init_qlib(request.market_data.provider_uri, request.market_data.region)
    from qlib.data import D

    instruments = sorted(scores["instrument"].unique().tolist())
    raw = D.features(
        instruments,
        [expression],
        start_time=scores["datetime"].min().strftime("%Y-%m-%d"),
        end_time=scores["datetime"].max().strftime("%Y-%m-%d"),
        freq="day",
    )
    labels = _flatten_columns(_normalize_index(raw))
    labels = labels.rename(columns={expression: "target"})
    return labels[["datetime", "instrument", "target"]]


def write_bundle(
    output_dir: Path,
    summary: dict[str, Any],
    scores: pd.DataFrame,
    labels: pd.DataFrame,
    daily_ic: pd.DataFrame,
    rankic: pd.DataFrame,
    qlib_result: Any,
    portfolio_result: Any,
    comparison: pd.DataFrame,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(_jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for name, frame in {
        "scores": scores,
        "labels": labels,
        "daily_ic": daily_ic,
        "rankic": rankic,
        "qlib_daily_report": qlib_result.daily_report,
        "portfolio_daily_report": portfolio_result.daily_report,
        "daily_comparison": comparison,
    }.items():
        frame.to_parquet(output_dir / f"{name}.parquet", index=False)
    raw_portfolio = portfolio_result.raw_indicator
    for name in ("account", "orders", "fills", "holdings", "target_weights"):
        frame = getattr(raw_portfolio, name, None)
        if isinstance(frame, pd.DataFrame):
            frame.to_parquet(output_dir / f"portfolio_{name}.parquet", index=False)
    if isinstance(qlib_result.positions, pd.DataFrame):
        qlib_result.positions.to_parquet(output_dir / "qlib_positions.parquet", index=False)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    return value


if __name__ == "__main__":
    main()
