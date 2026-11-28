#!/usr/bin/env python3
"""Reproducible L2 throughput benchmark for portfolio_v1 account bookkeeping."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_kernel.portfolio import run_portfolio_backtest
from factor_kernel.portfolio.market import prepare_execution_panel


@dataclass(frozen=True)
class BenchmarkDecision:
    """Internal issue #223 scheduling decision derived from measured improvement."""

    improvement_pct: float
    outcome: str
    rationale: str


@dataclass(frozen=True)
class BenchmarkReport:
    """Machine-readable end-to-end timing report."""

    universe_size: int
    calendar_days: int
    signal_days: int
    measured_account_days: int
    warmup_runs: int
    timed_runs: int
    samples_ms_per_day: tuple[float, ...]
    p50_ms_per_day: float
    baseline_ms_per_day: float | None
    decision: BenchmarkDecision | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["samples_ms_per_day"] = list(self.samples_ms_per_day)
        return payload


def decide_l2(improvement_pct: float) -> BenchmarkDecision:
    """Apply the three-way scheduling gate recorded in internal issue #223."""
    improvement = float(improvement_pct)
    if not np.isfinite(improvement):
        raise ValueError("improvement_pct must be finite.")
    if improvement > 30.0:
        return BenchmarkDecision(
            improvement_pct=improvement,
            outcome="continue_l2",
            rationale="Measured improvement is above 30%; the L2 premise is established.",
        )
    if improvement >= 10.0:
        return BenchmarkDecision(
            improvement_pct=improvement,
            outcome="reestimate_l2",
            rationale="Measured improvement is between 10% and 30%; reestimate scope and ceiling.",
        )
    return BenchmarkDecision(
        improvement_pct=improvement,
        outcome="abandon_l2",
        rationale="Measured improvement is below 10%; panel slicing is not the bottleneck.",
    )


def build_synthetic_case(
    *,
    universe_size: int = 300,
    calendar_days: int = 240,
    signal_days: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a deterministic CSI300-shaped workload without external data."""
    if universe_size <= 0 or calendar_days < 3:
        raise ValueError("universe_size must be positive and calendar_days must be at least 3.")
    if signal_days <= 0 or signal_days > calendar_days - 2:
        raise ValueError("signal_days must be in [1, calendar_days - 2].")

    dates = pd.bdate_range("2023-01-02", periods=calendar_days)
    instruments = [f"S{index:04d}" for index in range(universe_size)]
    market_index = pd.MultiIndex.from_product(
        [dates, instruments], names=["datetime", "instrument"]
    )
    market = market_index.to_frame(index=False)
    prices = np.repeat(np.linspace(10.0, 12.0, calendar_days), universe_size)
    market["open"] = prices
    market["close"] = prices
    market["volume"] = 1_000.0
    market["amount"] = prices * 1_000.0
    # Preparation is deliberately outside the timed region: internal issue #223 measures
    # reuse of one execution panel across a backtest, not provider materialization.
    market = prepare_execution_panel(market)

    signal_indices = np.linspace(0, calendar_days - 3, signal_days, dtype=np.intp)
    signal_index = pd.MultiIndex.from_product(
        [dates[signal_indices], instruments], names=["datetime", "instrument"]
    )
    signal = signal_index.to_frame(index=False)
    signal["split"] = "test"
    signal["horizon"] = "1d"
    signal["pred"] = np.tile(np.arange(universe_size, dtype=np.float64), signal_days)
    signal["target"] = 0.0
    signal["model_name"] = "portfolio_v1_numpy_benchmark"
    signal["run_id"] = "synthetic"
    return signal, market


def run_benchmark(
    *,
    universe_size: int = 300,
    calendar_days: int = 240,
    signal_days: int = 5,
    warmup_runs: int = 1,
    timed_runs: int = 5,
    baseline_ms_per_day: float | None = None,
) -> BenchmarkReport:
    """Measure the public endpoint and return the issue scheduling decision."""
    if warmup_runs < 0 or timed_runs <= 0:
        raise ValueError("warmup_runs must be non-negative and timed_runs must be positive.")
    if baseline_ms_per_day is not None and baseline_ms_per_day <= 0.0:
        raise ValueError("baseline_ms_per_day must be positive when supplied.")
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
        "top_k": min(50, universe_size),
        "trade_delay": 1,
        "entry_price": "close",
        "execution_backend": "numpy",
        "signal_diagnostics_enabled": False,
    }
    for _ in range(warmup_runs):
        run_portfolio_backtest(**kwargs)

    samples: list[float] = []
    measured_days = 0
    for _ in range(timed_runs):
        started = time.perf_counter()
        result = run_portfolio_backtest(**kwargs)
        elapsed_ms = (time.perf_counter() - started) * 1_000.0
        measured_days = len(result.account)
        if measured_days <= 0:
            raise RuntimeError("Benchmark produced no account days.")
        samples.append(elapsed_ms / measured_days)
    p50 = float(statistics.median(samples))
    decision = (
        decide_l2((float(baseline_ms_per_day) - p50) / float(baseline_ms_per_day) * 100.0)
        if baseline_ms_per_day is not None
        else None
    )
    return BenchmarkReport(
        universe_size=universe_size,
        calendar_days=calendar_days,
        signal_days=signal_days,
        measured_account_days=measured_days,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
        samples_ms_per_day=tuple(samples),
        p50_ms_per_day=p50,
        baseline_ms_per_day=baseline_ms_per_day,
        decision=decision,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe-size", type=int, default=300)
    parser.add_argument("--calendar-days", type=int, default=240)
    parser.add_argument("--signal-days", type=int, default=238)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--timed-runs", type=int, default=5)
    parser.add_argument("--baseline-ms-per-day", type=float)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_benchmark(
        universe_size=args.universe_size,
        calendar_days=args.calendar_days,
        signal_days=args.signal_days,
        warmup_runs=args.warmup_runs,
        timed_runs=args.timed_runs,
        baseline_ms_per_day=args.baseline_ms_per_day,
    )
    payload = json.dumps(report.to_dict(), indent=2, sort_keys=True)
    print(payload)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
