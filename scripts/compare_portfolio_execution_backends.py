#!/usr/bin/env python3
"""Compare qlib_daily Pandas and NumPy mark-to-market execution paths."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from factor_kernel.portfolio import run_portfolio_backtest

sys.path.insert(0, str(Path(__file__).parent))
from benchmark_portfolio_v1_numpy import build_synthetic_case  # noqa: E402


def run_comparison(
    *,
    universe_size: int = 100,
    calendar_days: int = 60,
    signal_days: int = 58,
    repeats: int = 3,
) -> dict[str, object]:
    signal, market = build_synthetic_case(
        universe_size=universe_size,
        calendar_days=calendar_days,
        signal_days=signal_days,
    )
    kwargs = {
        "prediction_df": signal,
        "execution_panel_df": market,
        "horizon": "1d",
        "construction_method": "topk",
        "top_k": min(20, universe_size),
        "trade_delay": 1,
        "entry_price": "close",
        "signal_diagnostics_enabled": False,
    }

    results: dict[str, object] = {}
    timings: dict[str, float] = {}
    for backend in ("pandas", "numpy"):
        backend_kwargs = {**kwargs, "execution_backend": backend}
        for _ in range(1):
            run_portfolio_backtest(**backend_kwargs)
        samples = []
        result = None
        for _ in range(repeats):
            started = time.perf_counter()
            result = run_portfolio_backtest(**backend_kwargs)
            samples.append((time.perf_counter() - started) * 1000.0)
        assert result is not None
        timings[backend] = float(np.median(samples))
        results[backend] = result

    pandas_result = results["pandas"]
    numpy_result = results["numpy"]
    assert hasattr(pandas_result, "account")
    assert hasattr(numpy_result, "account")
    left = pandas_result.account.set_index("datetime")
    right = numpy_result.account.set_index("datetime")
    aligned = left.join(right, lsuffix="_pandas", rsuffix="_numpy", how="outer")
    numeric_columns = [
        "gross_nav_end",
        "nav_end",
        "cash_end",
        "gross_return",
        "top_return",
        "benchmark_return",
        "top_excess_return",
        "trading_cost",
        "cost_drag",
    ]
    max_abs_diff = {
        column: float(
            np.nanmax(
                np.abs(
                    aligned[f"{column}_pandas"].to_numpy(dtype=float)
                    - aligned[f"{column}_numpy"].to_numpy(dtype=float)
                )
            )
        )
        for column in numeric_columns
    }
    return {
        "universe_size": universe_size,
        "calendar_days": calendar_days,
        "signal_days": signal_days,
        "timings_ms": timings,
        "speedup_numpy_vs_pandas": timings["pandas"] / timings["numpy"],
        "max_abs_diff": max_abs_diff,
        "backend_usage": {
            "pandas": pandas_result.backend_usage,
            "numpy": numpy_result.backend_usage,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe-size", type=int, default=100)
    parser.add_argument("--calendar-days", type=int, default=60)
    parser.add_argument("--signal-days", type=int, default=58)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    payload = json.dumps(
        run_comparison(
            universe_size=args.universe_size,
            calendar_days=args.calendar_days,
            signal_days=args.signal_days,
            repeats=args.repeats,
        ),
        indent=2,
        sort_keys=True,
    )
    print(payload)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
