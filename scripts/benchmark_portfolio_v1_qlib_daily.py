#!/usr/bin/env python3
"""Reproducible qlib_daily pandas/NumPy throughput comparison.

This benchmark keeps market-panel preparation outside the timed region and
measures the public ``run_portfolio_backtest`` endpoint on a deterministic
synthetic workload.  It is intentionally separate from the forward-return
gate so that an accounting-profile change cannot alter the existing baseline.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
from benchmark_portfolio_v1_numpy import build_synthetic_case

from factor_kernel.portfolio import run_portfolio_backtest


def run_one(
    *,
    signal: Any,
    market: Any,
    execution_backend: str,
    construction_method: str,
    top_k: int,
    drop_n: int | None,
    warmup_runs: int,
    timed_runs: int,
) -> dict[str, Any]:
    kwargs = {
        "prediction_df": signal,
        "execution_panel_df": market,
        "horizon": "1d",
        "construction_method": construction_method,
        "top_k": top_k,
        "drop_n": drop_n,
        "trade_delay": 1,
        "entry_price": "close",
        "signal_diagnostics_enabled": False,
        "execution_backend": execution_backend,
    }
    for _ in range(warmup_runs):
        run_portfolio_backtest(**kwargs)
    samples: list[float] = []
    measured_days = 0
    backend_usage: dict[str, Any] = {}
    for _ in range(timed_runs):
        started = time.perf_counter()
        result = run_portfolio_backtest(**kwargs)
        elapsed_ms = (time.perf_counter() - started) * 1_000.0
        measured_days = len(result.account)
        if measured_days <= 0:
            raise RuntimeError("Benchmark produced no account days.")
        samples.append(elapsed_ms / measured_days)
        backend_usage = result.backend_usage
    return {
        "execution_backend": execution_backend,
        "construction_method": construction_method,
        "top_k": top_k,
        "drop_n": drop_n,
        "measured_account_days": measured_days,
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
        "samples_ms_per_day": samples,
        "p50_ms_per_day": float(statistics.median(samples)),
        "backend_usage": backend_usage,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe-size", type=int, default=300)
    parser.add_argument("--calendar-days", type=int, default=240)
    parser.add_argument("--signal-days", type=int, default=238)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--timed-runs", type=int, default=5)
    parser.add_argument("--execution-backend", choices=["pandas", "numpy", "both"], default="both")
    parser.add_argument(
        "--construction-method", choices=["topk", "qlib_topk_drop"], default="qlib_topk_drop"
    )
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--drop-n", type=int, default=5)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.universe_size <= 0 or args.top_k <= 0 or args.top_k > args.universe_size:
        raise ValueError("universe-size and top-k must be positive, with top-k in the universe.")
    if args.construction_method == "qlib_topk_drop" and not 0 <= args.drop_n < args.top_k:
        raise ValueError("qlib_topk_drop requires 0 <= drop-n < top-k.")
    signal, market = build_synthetic_case(
        universe_size=args.universe_size,
        calendar_days=args.calendar_days,
        signal_days=args.signal_days,
    )
    backends = ["pandas", "numpy"] if args.execution_backend == "both" else [args.execution_backend]
    results = [
        run_one(
            signal=signal,
            market=market,
            execution_backend=backend,
            construction_method=args.construction_method,
            top_k=args.top_k,
            drop_n=args.drop_n,
            warmup_runs=args.warmup_runs,
            timed_runs=args.timed_runs,
        )
        for backend in backends
    ]
    payload: dict[str, Any] = {
        "workload": {
            "universe_size": args.universe_size,
            "calendar_days": args.calendar_days,
            "signal_days": args.signal_days,
            "construction_method": args.construction_method,
            "top_k": args.top_k,
            "drop_n": args.drop_n,
        },
        "results": results,
    }
    if len(results) == 2:
        pandas_ms = results[0]["p50_ms_per_day"]
        numpy_ms = results[1]["p50_ms_per_day"]
        payload["numpy_speedup_pct"] = (pandas_ms - numpy_ms) / pandas_ms * 100.0
    output = json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default)
    print(output)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(output + "\n", encoding="utf-8")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported JSON value: {type(value)!r}")


if __name__ == "__main__":
    main()
