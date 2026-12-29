"""Exercise the real Qlib executor on a tiny local daily provider."""

import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_kernel.backtest_api import (
    DailyBacktestRequest,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
    run_daily_backtest,
)
from factor_kernel.data.qlib import init_qlib


@pytest.mark.parametrize("codes", ["ABCDE", "EDCBA"])
def test_position_visits_only_holdings_in_instrument_order(codes: str) -> None:
    from factor_kernel.backtest_api.qlib_position import DeterministicPosition

    position = DeterministicPosition(
        cash=100, position_dict={code: {"amount": 1, "price": 1} for code in codes}
    )
    assert position.get_stock_list() == sorted(codes)


def _run(root: Path) -> None:
    from qlib.backtest.position import Position

    original = Position.get_stock_list
    dates = pd.bdate_range("2024-01-01", periods=16)
    codes = tuple(f"SH600{i:03d}" for i in range(10))
    (root / "calendars").mkdir(parents=True)
    (root / "calendars/day.txt").write_text("\n".join(dates.strftime("%Y-%m-%d")) + "\n")
    for i, code in enumerate((*codes, "SH000300")):
        folder = root / "features" / code.lower()
        folder.mkdir(parents=True)
        price = 10 + i + np.arange(len(dates)) * 0.03
        for name, values in {
            "open": price,
            "close": price + 0.01,
            "factor": 1.1 + i / 10,
            "volume": 1e7,
            "change": 0.003,
        }.items():
            # Qlib binary columns start with the first calendar offset.
            np.r_[0, np.broadcast_to(values, price.shape)].astype("<f4").tofile(
                folder / f"{name}.day.bin"
            )

    scores = pd.Series(
        [(i + 3 * day) % len(codes) for day in range(len(dates)) for i in range(len(codes))],
        index=pd.MultiIndex.from_product([dates, codes], names=["datetime", "instrument"]),
        name="score",
        dtype=float,
    )
    request = DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri=str(root), market="all", instruments=codes),
        start_time="2024-01-02",
        end_time="2024-01-18",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=5, n_drop=3),
        execution=DailyExecutionSpec(),
    )
    result = run_daily_backtest(request, scores, qlib_initializer=partial(init_qlib, kernels=1))
    assert Position.get_stock_list is original
    assert result.positions is not None and result.positions["instrument"].nunique() > 5
    assert result.daily_report["return"].nunique() > 1
    # Default CSV float formatting preserves round-trip precision.
    (root / "daily.csv").write_text(result.daily_report.to_csv(index=False))
    (root / "positions.csv").write_text(result.positions.to_csv(index=False))
    (root / "metrics.json").write_text(json.dumps(result.metrics, sort_keys=True))


@pytest.mark.spec("SPEC-0020")
def test_qlib_daily_hash_seed_independence(tmp_path: Path) -> None:
    for seed in ("0", "1"):
        subprocess.run(
            [sys.executable, __file__, str(tmp_path / seed)],
            env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": os.pathsep.join(sys.path)},
            check=True,
            timeout=90,
        )
    for name in ("daily.csv", "positions.csv", "metrics.json"):
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "1" / name).read_bytes()


if __name__ == "__main__":
    _run(Path(sys.argv[1]))
