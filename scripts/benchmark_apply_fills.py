#!/usr/bin/env python3
"""Measure the indexed apply_fills implementation against its merge baseline."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_kernel.portfolio.accounting import apply_fills


def build_case(universe_size: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    instruments = np.array([f"S{index:04d}" for index in range(universe_size)])
    current = pd.DataFrame(
        {
            "instrument": np.concatenate([instruments, instruments[: universe_size // 5]]),
            "current_notional": np.linspace(1.0, 2.0, universe_size + universe_size // 5),
        }
    )
    fills = pd.DataFrame(
        {
            "instrument": np.concatenate([instruments, instruments[: universe_size // 5]]),
            "fill_notional": np.concatenate(
                [
                    np.linspace(-0.5, 0.5, universe_size),
                    np.linspace(0.1, 0.2, universe_size // 5),
                ]
            ),
            "total_cost": np.full(universe_size + universe_size // 5, 0.001),
        }
    )
    return current, fills


def apply_fills_merge_reference(
    *,
    current_holdings_df: pd.DataFrame,
    fills_df: pd.DataFrame,
    nav: float,
    cash: float,
) -> dict[str, Any]:
    """The pre-PR merge implementation used as a local timing reference."""
    current = current_holdings_df[["instrument", "current_notional"]].copy()
    current = current.groupby("instrument", as_index=False, sort=False)["current_notional"].sum()
    fills = fills_df[["instrument", "fill_notional", "total_cost"]].copy()
    fills = fills.groupby("instrument", as_index=False, sort=False).agg(
        fill_notional=("fill_notional", "sum"),
        total_cost=("total_cost", "sum"),
    )
    merged = current.merge(fills, on="instrument", how="outer")
    merged["current_notional"] = pd.to_numeric(merged["current_notional"], errors="coerce").fillna(
        0.0
    )
    merged["fill_notional"] = pd.to_numeric(merged["fill_notional"], errors="coerce").fillna(0.0)
    merged["post_trade_notional"] = merged["current_notional"] + merged["fill_notional"]
    fill_notional = merged["fill_notional"].astype(float)
    total_buys = float(fill_notional[fill_notional > 0].sum())
    total_sells = float((-fill_notional[fill_notional < 0]).sum())
    total_cost = float(fills["total_cost"].sum())
    cash_no_cost = float(cash - total_buys + total_sells)
    cash_post_cost = float(cash_no_cost - total_cost)
    turnover = float(abs(fill_notional).sum() / max(float(nav), 1.0e-12))
    post_trade_holdings = merged.loc[
        merged["post_trade_notional"].abs() > 1.0e-12, ["instrument", "post_trade_notional"]
    ].copy()
    return {
        "post_trade_holdings": post_trade_holdings,
        "cash_no_cost": cash_no_cost,
        "cash_post_cost": cash_post_cost,
        "total_cost": total_cost,
        "turnover": turnover,
        "nav_before": float(nav),
    }


def measure(fn: Any, current: pd.DataFrame, fills: pd.DataFrame, repeats: int) -> float:
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn(current_holdings_df=current, fills_df=fills, nav=1000.0, cash=500.0)
        samples.append((time.perf_counter() - started) * 1000.0)
    return float(statistics.median(samples))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe-size", type=int, default=300)
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--timed-runs", type=int, default=30)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    current, fills = build_case(args.universe_size)
    for _ in range(args.warmup_runs):
        apply_fills_merge_reference(
            current_holdings_df=current, fills_df=fills, nav=1000.0, cash=500.0
        )
        apply_fills(current_holdings_df=current, fills_df=fills, nav=1000.0, cash=500.0)
    baseline_ms = measure(apply_fills_merge_reference, current, fills, args.timed_runs)
    optimized_ms = measure(apply_fills, current, fills, args.timed_runs)
    payload = {
        "universe_size": args.universe_size,
        "warmup_runs": args.warmup_runs,
        "timed_runs": args.timed_runs,
        "baseline_p50_ms": baseline_ms,
        "optimized_p50_ms": optimized_ms,
        "improvement_pct": (baseline_ms - optimized_ms) / baseline_ms * 100.0,
    }
    text = json.dumps(payload, indent=2) + "\n"
    print(text, end="")
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
