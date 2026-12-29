"""``examples/quickstart.py`` stays runnable and facade-only.

The script itself needs a Qlib provider; here every step runs on synthetic
data instead: ``field_frame_evaluator`` stands in for Qlib, and the backtest
uses ``portfolio_v1`` with explicit panels.
"""

from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import factor_kernel.api as fk

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "quickstart.py"
_START, _TRAIN_END, _END = "2024-02-01", "2024-04-30", "2024-06-28"
_HISTORY_START = "2024-01-02"


def _load():
    spec = importlib.util.spec_from_file_location("kernel_quickstart", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


quickstart = _load()


def _market() -> pd.DataFrame:
    rng = np.random.default_rng(20261122)
    dates = pd.bdate_range(_HISTORY_START, _END)
    frames = []
    for index in range(40):
        close = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, len(dates))))
        spread = np.abs(rng.normal(0.0, 0.01, len(dates)))
        frames.append(
            pd.DataFrame(
                {
                    "datetime": dates,
                    "instrument": f"SH6{index:05d}",
                    "open": close * (1.0 + rng.normal(0.0, 0.004, len(dates))),
                    "close": close,
                    "high": close * (1.0 + spread),
                    "low": close * (1.0 - spread),
                    "volume": 1e6 * (1.0 + rng.random(len(dates))),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_quickstart_imports_only_the_facade() -> None:
    modules: set[str] = set()
    for node in ast.walk(ast.parse(SCRIPT.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module or "")
    kernel = {name for name in modules if name.split(".")[0] == "factor_kernel"}
    assert kernel == {"factor_kernel.api"}


def test_quickstart_steps_run_end_to_end() -> None:
    market = _market()
    run_spec = fk.FactorRunSpec(
        provider_uri="unused",
        market="synthetic",
        start_time=_START,
        end_time=_END,
        history_policy="instrument_observation_continuity",
        history_start_time=_HISTORY_START,
    )
    wide, close = quickstart.compute_factors(
        run_spec, qlib_evaluator=fk.field_frame_evaluator(market)
    )
    assert set(wide.columns) == {"datetime", "instrument", *quickstart.FACTORS}
    assert wide["datetime"].min() >= pd.Timestamp(_START)

    labels = quickstart.next_day_label(close)
    one = labels[labels["instrument"] == "SH600000"].reset_index(drop=True)
    closes = close[close["instrument"] == "SH600000"].sort_values("datetime")["close"].to_numpy()
    assert one.loc[0, "label_end"] == one.loc[2, "datetime"]
    assert one.loc[0, "label_1d"] == pytest.approx(closes[2] / closes[1] - 1.0)

    score, weights = quickstart.tabular_baseline(wide, labels, train_end=_TRAIN_END)
    assert score["datetime"].min() > pd.Timestamp(_TRAIN_END)
    assert list(weights) == ["intercept", *quickstart.FACTORS]
    assert math.isfinite(quickstart.rankic(score, labels)["rankic_mean"])

    request = fk.DailyBacktestRequest(
        market_data=fk.MarketDataSpec(provider_uri="unused", market="synthetic"),
        start_time=str(score["datetime"].min().date()),
        end_time=_END,
        benchmark="SH000300",
        strategy=fk.TopkDropoutStrategySpec(topk=5, n_drop=1),
        execution=fk.DailyExecutionSpec(account=1e6),
        backend=fk.PORTFOLIO_V1_BACKEND,
    )
    benchmark_panel = (
        market.groupby("datetime", as_index=False)[["open", "close"]]
        .mean()
        .assign(instrument="SH000300")
    )
    result = quickstart.backtest(
        score,
        request,
        execution_panel=market.assign(amount=market["close"] * market["volume"], trade_factor=1.0),
        benchmark_panel=benchmark_panel,
    )
    assert not result.daily_report.empty
    assert math.isfinite(result.metrics["annualized_excess_return"])


def test_ridge_recovers_known_weights() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5000, 3))
    y = 0.5 + x @ np.array([1.0, -2.0, 0.25]) + rng.normal(0.0, 0.01, 5000)
    weights = quickstart.fit_ridge(x, y, alpha=1e-6)
    assert weights == pytest.approx([0.5, 1.0, -2.0, 0.25], abs=1e-2)


def test_baseline_fit_never_sees_test_labels() -> None:
    dates = pd.bdate_range("2024-01-01", periods=6)
    keys = pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=["datetime", "instrument"])
    wide = keys.to_frame(index=False).assign(f=np.tile([1.0, 2.0, 3.0], len(dates)))
    labels = keys.to_frame(index=False).assign(label_1d=np.tile([0.1, 0.2, 0.3], len(dates)))
    labels["label_end"] = labels.groupby("instrument")["datetime"].shift(-2)
    reference, _ = quickstart.tabular_baseline(wide, labels, train_end=str(dates[2].date()))
    flipped = labels.copy()
    flipped.loc[flipped["datetime"] > dates[2], "label_1d"] *= -1.0
    changed, _ = quickstart.tabular_baseline(wide, flipped, train_end=str(dates[2].date()))
    pd.testing.assert_frame_equal(reference, changed)


@pytest.mark.parametrize("missing_rows", [False, True])
def test_baseline_fit_ignores_prices_after_train_end(missing_rows: bool) -> None:
    dates = pd.bdate_range("2024-01-01", periods=8)
    keys = pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=["datetime", "instrument"])
    wide = keys.to_frame(index=False).assign(f=np.tile([1.0, 2.0, 3.0], len(dates)))
    close = wide[["datetime", "instrument"]].assign(close=100.0)
    if missing_rows:
        # For A, even the second signal needs a close beyond the cutoff.
        close = close[~((close["instrument"] == "A") & close["datetime"].isin(dates[3:5]))]
    cutoff = dates[4]
    changed = close.copy()
    changed.loc[(changed["datetime"] > cutoff) & (changed["instrument"] == "A"), "close"] = 200.0

    def fit(prices: pd.DataFrame):
        return quickstart.tabular_baseline(
            wide, quickstart.next_day_label(prices), train_end=str(cutoff.date())
        )

    score, weights = fit(close)
    other_score, other_weights = fit(changed)
    assert weights == other_weights
    pd.testing.assert_frame_equal(score, other_score, check_exact=True)
    pd.testing.assert_frame_equal(
        score[["datetime", "instrument"]].reset_index(drop=True),
        wide.loc[wide["datetime"] > cutoff, ["datetime", "instrument"]].reset_index(drop=True),
    )
