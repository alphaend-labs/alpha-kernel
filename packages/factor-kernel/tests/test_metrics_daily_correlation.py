from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.metrics import (
    compute_daily_correlation,
    compute_daily_ic,
    compute_daily_rankic,
    compute_ic_metrics,
)


def test_compute_daily_rankic_delegates_tie_and_missing_semantics() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"])
    prediction = pd.DataFrame(
        {
            "datetime": dates,
            "horizon": "1d",
            "pred": [1.0, 1.0, 3.0, np.nan, 2.0],
            "target": [1.0, 2.0, 3.0, 1.0, 2.0],
        }
    )
    expected = compute_daily_correlation(
        prediction["pred"],
        prediction["target"],
        dates=prediction["datetime"],
        method="spearman",
        min_observations=2,
    ).dropna()

    actual = compute_daily_rankic(prediction)

    assert actual["datetime"].tolist() == expected.index.tolist()
    assert actual["rankic"].tolist() == pytest.approx(expected.tolist())
    assert actual["cumulative_rankic"].iloc[-1] == pytest.approx(expected.sum())


def test_compute_daily_correlation_validates_public_contract() -> None:
    values = pd.Series([1.0, 2.0])
    dates = pd.Series(pd.to_datetime(["2024-01-02", "2024-01-02"]))

    with pytest.raises(ValueError, match="Pearson or Spearman"):
        compute_daily_correlation(values, values, dates=dates, method="kendall")
    with pytest.raises(ValueError, match="at least 2"):
        compute_daily_correlation(values, values, dates=dates, min_observations=1)


def test_compute_ic_metrics_matches_daily_pearson_and_unannualized_ir() -> None:
    prediction = pd.DataFrame(
        {
            "datetime": pd.to_datetime(
                [
                    "2024-01-02",
                    "2024-01-02",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-03",
                    "2024-01-03",
                ]
            ),
            "horizon": ["1d"] * 6,
            "pred": [1.0, 2.0, 3.0, 1.0, 2.0, 4.0],
            "target": [1.0, 2.0, 3.0, 4.0, 2.0, 1.0],
        }
    )
    expected = compute_daily_correlation(
        prediction["pred"],
        prediction["target"],
        dates=prediction["datetime"],
        method="pearson",
        min_observations=2,
    ).dropna()

    metrics, actual = compute_ic_metrics(prediction)

    assert actual["datetime"].tolist() == expected.index.tolist()
    assert actual["ic"].tolist() == pytest.approx(expected.tolist())
    assert actual["cumulative_ic"].iloc[-1] == pytest.approx(expected.sum())
    assert metrics["ic_mean"] == pytest.approx(expected.mean())
    assert metrics["ic_std"] == pytest.approx(np.std(expected.to_numpy(), ddof=0))
    assert metrics["ic_ir"] == pytest.approx(metrics["ic_mean"] / metrics["ic_std"])
    assert metrics["ic_mean/1d"] == pytest.approx(metrics["ic_mean"])
    assert metrics["cumulative_ic_final/1d"] == pytest.approx(expected.sum())


def test_compute_daily_ic_drops_constant_cross_sections() -> None:
    prediction = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02"] * 3 + ["2024-01-03"] * 3),
            "horizon": ["1d"] * 6,
            "pred": [1.0, 1.0, 1.0, 1.0, 2.0, 3.0],
            "target": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
        }
    )

    actual = compute_daily_ic(prediction)

    assert actual["datetime"].tolist() == [pd.Timestamp("2024-01-03")]
    assert actual["ic"].tolist() == pytest.approx([1.0])
