"""Time three daily backtests on one public signal and compare aligned reports."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import factor_kernel.api as fk


def aligned_report(daily: pd.DataFrame, reference: pd.DataFrame | None) -> pd.DataFrame:
    report = daily.set_index("datetime").sort_index()[["return", "bench", "cost", "excess_return"]]
    if (
        report.empty
        or report.index.hasnans
        or not report.index.is_unique
        or (reference is not None and not report.index.equals(reference.index))
        or not np.isfinite(report.to_numpy()).all()
    ):
        raise ValueError("Invalid or unaligned daily rows")
    return report


def main(provider: str, output: Path) -> None:
    fk.init_qlib(provider)
    spec = fk.FactorRunSpec(
        provider_uri=provider, market="csi300", start_time="2022-01-01", end_time="2025-11-20"
    )
    batch = fk.evaluate_factor_batch(
        [fk.FactorSpec(factor_id="close", factor_name="close", expression="$close")], spec
    )
    close = batch.results[0].panel.sort_values(["instrument", "datetime"])
    close["score"] = -close.groupby("instrument")["factor_value"].pct_change(5, fill_method=None)
    signal = close.dropna(subset=["score"]).set_index(["datetime", "instrument"])["score"]
    dates = signal.index.get_level_values("datetime")
    results = {}
    reference = None
    for mode in ("qlib", "pandas", "numpy"):
        request = fk.DailyBacktestRequest(
            market_data=fk.MarketDataSpec(provider_uri=provider, market="csi300"),
            start_time=str(dates.min().date()),
            end_time=str(dates.max().date()),
            benchmark="SH000300",
            strategy=fk.TopkDropoutStrategySpec(topk=50, n_drop=5, risk_degree=0.95),
            execution=fk.DailyExecutionSpec()
            if mode == "qlib"
            else fk.DailyExecutionSpec(execution_backend=mode),
            backend=fk.QLIB_DAILY_BACKEND if mode == "qlib" else fk.PORTFOLIO_V1_BACKEND,
            signal_diagnostics_enabled=False,
        )
        start = perf_counter()
        run = fk.run_daily_backtest(request, signal)
        elapsed = perf_counter() - start
        report = aligned_report(run.daily_report, reference)
        if reference is None:
            reference = report
        results[mode] = dict(
            seconds=round(elapsed, 3),
            days=len(report),
            max_abs_vs_qlib=(report - reference).abs().max().to_dict(),
        )
        print(mode, results[mode], flush=True)
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: benchmark_report_backtests.py PROVIDER OUTPUT")
    main(sys.argv[1], Path(sys.argv[2]))
