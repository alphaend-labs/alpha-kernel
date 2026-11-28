"""Regression tests for layered evaluation plots."""

from pathlib import Path

import pandas as pd

from model_bench.evaluation.plots import save_layered_backtest_plot


def _portfolio_frame(dates: pd.DatetimeIndex, *, horizon: bool) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "datetime": dates,
            "cumulative_benchmark_return": [0.0, 0.01, 0.02],
            "cumulative_top_return": [0.0, 0.02, 0.04],
            "cumulative_top_excess_return": [0.0, 0.01, 0.02],
            "cumulative_spread_return": [0.0, 0.005, 0.01],
        }
    )
    if horizon:
        frame["horizon"] = "1d"
    return frame


def _layer_frame(dates: pd.DatetimeIndex, *, horizon: bool) -> pd.DataFrame:
    rows = []
    for layer in (1, 2):
        for index, date in enumerate(dates):
            row = {
                "datetime": date,
                "layer": layer,
                "return": 0.001 * layer,
                "cumulative_return": 0.001 * layer * index,
            }
            if horizon:
                row["horizon"] = "1d"
            rows.append(row)
    return pd.DataFrame(rows)


def test_layered_plot_accepts_single_column_groupby_key(tmp_path: Path) -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    output = tmp_path / "layered.png"

    result = save_layered_backtest_plot(
        {"test": _layer_frame(dates, horizon=False)},
        {"test": _portfolio_frame(dates, horizon=False)},
        output,
    )

    assert result == str(output)
    assert output.exists()


def test_layered_plot_accepts_two_column_groupby_key(tmp_path: Path) -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    output = tmp_path / "layered_with_horizon.png"

    result = save_layered_backtest_plot(
        {"test": _layer_frame(dates, horizon=True)},
        {"test": _portfolio_frame(dates, horizon=True)},
        output,
    )

    assert result == str(output)
    assert output.exists()
