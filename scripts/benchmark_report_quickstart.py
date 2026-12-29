"""Measure the public quickstart from Qlib initialization through daily backtesting."""

import json
import runpy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import factor_kernel.api as fk
from model_bench.core.project import workspace_root


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: benchmark_report_quickstart.py PROVIDER OUTPUT")
    root = workspace_root()
    if root is None:
        raise RuntimeError("Run from the source checkout")
    pub_uri, out_json = sys.argv[1], Path(sys.argv[2])
    qs = SimpleNamespace(
        **runpy.run_path(str(root / "packages/factor-kernel/examples/quickstart.py"))
    )
    t0 = time.perf_counter()
    market_data = fk.MarketDataSpec(provider_uri=pub_uri, market="csi300")
    fk.init_qlib(market_data.provider_uri)
    run_spec = fk.FactorRunSpec(
        provider_uri=market_data.provider_uri,
        market="csi300",
        start_time="2023-01-01",
        end_time="2025-12-31",
    )
    wide, close = qs.compute_factors(run_spec)
    labels = qs.next_day_label(close)
    test_dates = wide["datetime"] > pd.Timestamp("2024-12-31")
    factor_summaries = {}
    for col in wide.columns.drop(["datetime", "instrument"]):
        panel = wide.loc[test_dates, ["datetime", "instrument", col]]
        factor_summaries[col] = qs.rankic(panel.rename(columns={col: "factor_value"}), labels)

    score, _ = qs.tabular_baseline(wide, labels, train_end="2024-12-31")
    baseline_rankic = qs.rankic(score, labels)
    request = fk.DailyBacktestRequest(
        market_data=market_data,
        start_time=str(score["datetime"].min().date()),
        end_time="2025-12-31",
        benchmark="SH000300",
        strategy=fk.TopkDropoutStrategySpec(topk=30, n_drop=3),
        execution=fk.DailyExecutionSpec(),
        backend=fk.QLIB_DAILY_BACKEND,
    )
    result = qs.backtest(score, request)
    elapsed = time.perf_counter() - t0

    payload = {
        "rankic_mean": baseline_rankic["rankic_mean"],
        "annualized_excess_return": result.metrics["annualized_excess_return"],
        "annualized_cost": result.metrics["annualized_cost"],
        "days": len(result.daily_report),
        "signal_hash": result.manifest["signal_hash"],
        "seconds": round(elapsed, 3),
    }
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
