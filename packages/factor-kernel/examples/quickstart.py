"""factor-kernel quickstart: public Qlib data -> factors -> a tabular baseline -> backtest.

Only ``factor_kernel.api`` is imported from the kernel (guarded by
``tests/test_kernel_quickstart.py``); everything else is numpy and pandas.

    wget https://github.com/chenditc/investment_data/releases/download/2026-11-22/qlib_bin.tar.gz
    echo "9a1e920e23151949cf08b93fa84341bf39f05d6dfa1fb6c085bd62a22482d878  qlib_bin.tar.gz" | sha256sum -c -
    mkdir -p ~/.qlib/qlib_data/cn_data
    tar -zxf qlib_bin.tar.gz -C ~/.qlib/qlib_data/cn_data --strip-components=1
    uv run python packages/factor-kernel/examples/quickstart.py --provider-uri ~/.qlib/qlib_data/cn_data

The data is the community-maintained Qlib CN mirror (chenditc/investment_data),
pinned to the 2026-11-22 release and its sha256 so the run is reproducible; the
mirror is rebuilt daily and keeps every dated release. ``releases/latest``
gives fresher data, but then the numbers move with it. The default window is
CSI300, 2023-01 to 2025-12.
The official Qlib CN dataset (``uv run python -m qlib.run.get_data qlib_data
...``) stops on 2020-09-25; with it pass e.g. ``--start 2018-01-01
--train-end 2019-06-30 --end 2020-06-30``.

Steps:

1. compute a small factor set with ``evaluate_factor_batch`` (per-factor status);
2. build the next-day label and grade every factor by RankIC;
3. fit a ridge regression on the cross-sectional ranks of the factors over the
   training dates, predict the test dates — the tabular baseline;
4. backtest the baseline with Qlib's own TopkDropout backtest through the
   versioned ``DailyBacktestRequest``.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

import factor_kernel.api as fk

FACTORS: dict[str, str] = {
    "mom20": "$close / DELAY($close, 20) - 1",
    "rev5": "-($close / DELAY($close, 5) - 1)",
    "vol20": "-TS_STD($close / DELAY($close, 1) - 1, 20)",
    "turnover_z": "-TS_ZSCORE($volume, 20)",
    "range5": "-TS_MEAN(($high - $low) / $close, 5)",
}
CLOSE_ID = "_close"


def compute_factors(
    run_spec: fk.FactorRunSpec,
    *,
    factors: Mapping[str, str] = FACTORS,
    qlib_evaluator: Callable[..., pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(wide factor frame, close frame)``; a failed factor is reported, not hidden."""
    specs = [
        fk.FactorSpec(factor_id=factor_id, factor_name=factor_id, expression=expression)
        for factor_id, expression in {**factors, CLOSE_ID: "$close"}.items()
    ]
    kwargs = {} if qlib_evaluator is None else {"qlib_evaluator": qlib_evaluator}
    batch = fk.evaluate_factor_batch(specs, run_spec, **kwargs)
    panels: dict[str, pd.DataFrame] = {}
    for result in batch.results:
        factor_id = result.spec.factor_id
        if result.status != "success":
            if factor_id == CLOSE_ID:
                raise RuntimeError(f"$close is required for the label: {result.error}")
            print(f"  skipped {factor_id}: {result.status} {result.error}")
            continue
        panels[factor_id] = result.panel.set_index(["datetime", "instrument"])["factor_value"]
    close = panels.pop(CLOSE_ID).rename("close").reset_index()
    if not panels:
        raise RuntimeError("no factor evaluated successfully")
    wide = pd.concat(panels, axis=1).reset_index()
    return wide, close


def next_day_label(close: pd.DataFrame) -> pd.DataFrame:
    """``label_1d = close(t+2) / close(t+1) - 1``.

    A value dated t is known at t's close, so the first return it can trade is
    close(t+1) -> close(t+2) (one-session signal lag, as in the backtest below).
    """
    frame = close.sort_values(["instrument", "datetime"]).copy()
    by_instrument = frame.groupby("instrument")["close"]
    frame["label_1d"] = by_instrument.shift(-2) / by_instrument.shift(-1) - 1.0
    # Match the price shifts even when an instrument is missing trading dates.
    frame["label_end"] = frame.groupby("instrument")["datetime"].shift(-2)
    return frame[["datetime", "instrument", "label_1d", "label_end"]]


def rankic(score: pd.DataFrame, labels: pd.DataFrame) -> dict[str, float]:
    """RankIC of one ``datetime, instrument, factor_value`` panel against ``label_1d``."""
    prediction, _ = fk.build_prediction_frame_from_factor(score, labels)
    return fk.summarize_rankic(fk.compute_daily_rankic(prediction))


def cross_sectional_rank(wide: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Per-date percentile rank centred on zero; a missing value becomes 0 (neutral)."""
    ranked = wide[["datetime", "instrument"]].copy()
    ranks = wide.groupby("datetime")[columns].rank(pct=True) - 0.5
    ranked[columns] = ranks.fillna(0.0)
    return ranked


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Closed-form ridge with an unpenalized intercept; returns ``[intercept, *coef]``."""
    design = np.column_stack([np.ones(len(x)), x])
    penalty = alpha * np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ y)


def tabular_baseline(
    wide: pd.DataFrame, labels: pd.DataFrame, *, train_end: str, alpha: float = 1.0
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Fit on labels known by ``train_end`` and score later signal dates."""
    columns = [column for column in wide.columns if column not in ("datetime", "instrument")]
    data = cross_sectional_rank(wide, columns).merge(labels, on=["datetime", "instrument"])
    cutoff = pd.Timestamp(train_end)
    train = data[(data["label_end"] <= cutoff) & data["label_1d"].notna()]
    test = data[data["datetime"] > cutoff]
    if train.empty or test.empty:
        raise ValueError("train_end must leave complete training labels and later test dates")
    # Rank the label too, so a few extreme returns do not dominate the fit.
    target = train.groupby("datetime")["label_1d"].rank(pct=True) - 0.5
    weights = fit_ridge(train[columns].to_numpy(), target.to_numpy(), alpha=alpha)
    score = test[["datetime", "instrument"]].copy()
    score["factor_value"] = weights[0] + test[columns].to_numpy() @ weights[1:]
    return score, dict(zip(["intercept", *columns], weights.tolist(), strict=True))


def backtest(
    score: pd.DataFrame, request: fk.DailyBacktestRequest, **panels: pd.DataFrame
) -> fk.DailyBacktestResult:
    signal = score.set_index(["datetime", "instrument"])["factor_value"]
    return fk.run_daily_backtest(request, signal, **panels)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider-uri", default="~/.qlib/qlib_data/cn_data")
    parser.add_argument("--market", default="csi300")
    parser.add_argument("--benchmark", default="SH000300")
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--train-end", default="2024-12-31")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--n-drop", type=int, default=3)
    args = parser.parse_args(argv)

    market_data = fk.MarketDataSpec(provider_uri=args.provider_uri, market=args.market)
    fk.init_qlib(market_data.provider_uri)
    run_spec = fk.FactorRunSpec(
        provider_uri=market_data.provider_uri,
        market=args.market,
        start_time=args.start,
        end_time=args.end,
    )

    print(f"1. factors on {args.market} {args.start}..{args.end}")
    wide, close = compute_factors(run_spec)
    labels = next_day_label(close)

    print("2. RankIC on the test dates")
    test_dates = wide["datetime"] > pd.Timestamp(args.train_end)
    for column in wide.columns.drop(["datetime", "instrument"]):
        panel = wide.loc[test_dates, ["datetime", "instrument", column]]
        summary = rankic(panel.rename(columns={column: "factor_value"}), labels)
        print(f"   {column:<12} rankic_mean={summary['rankic_mean']:+.4f}")

    print(f"3. ridge baseline, trained through {args.train_end}")
    score, weights = tabular_baseline(wide, labels, train_end=args.train_end)
    print("   weights " + ", ".join(f"{name}={value:+.4f}" for name, value in weights.items()))
    summary = rankic(score, labels)
    print(f"   baseline     rankic_mean={summary['rankic_mean']:+.4f}")

    print("4. backtest the baseline (Qlib TopkDropout, next-session open)")
    request = fk.DailyBacktestRequest(
        market_data=market_data,
        start_time=str(score["datetime"].min().date()),
        end_time=args.end,
        benchmark=args.benchmark,
        strategy=fk.TopkDropoutStrategySpec(topk=args.topk, n_drop=args.n_drop),
        execution=fk.DailyExecutionSpec(),
        backend=fk.QLIB_DAILY_BACKEND,
    )
    result = backtest(score, request)
    for key in ("annualized_return", "annualized_excess_return", "information_ratio"):
        value = result.metrics.get(key)
        if isinstance(value, float) and math.isfinite(value):
            print(f"   {key:<26} {value:+.4f}")
    print(f"   signal_hash {result.manifest['signal_hash']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
