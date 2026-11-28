from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from factor_kernel.factors.expr.pandas_panel_materializer import (
    pandas_ewm_mean,
    pandas_rolling_unary,
)
from factor_kernel.factors.panel import panel_value_from_long


def _sparse_history() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"datetime": "2024-01-02", "instrument": "AAA", "value": 1.0},
            {"datetime": "2024-01-03", "instrument": "AAA", "value": np.nan},
            {"datetime": "2024-01-04", "instrument": "AAA", "value": 4.0},
            {"datetime": "2024-01-05", "instrument": "AAA", "value": 2.0},
            {"datetime": "2024-01-08", "instrument": "AAA", "value": 7.0},
            {"datetime": "2024-01-02", "instrument": "BBB", "value": 5.0},
            # The absent BBB key is not an observed NaN and must not consume a window row.
            {"datetime": "2024-01-04", "instrument": "BBB", "value": 3.0},
            {"datetime": "2024-01-05", "instrument": "BBB", "value": 3.0},
            {"datetime": "2024-01-08", "instrument": "BBB", "value": 9.0},
        ]
    )


def _reference(
    frame: pd.DataFrame,
    *,
    window: int,
    min_periods: int,
    operation: str,
) -> pd.DataFrame:
    expected = frame.copy()
    expected["datetime"] = pd.to_datetime(expected["datetime"])
    expected = expected.sort_values(["instrument", "datetime"], kind="stable")
    grouped = expected.groupby("instrument", sort=False)["value"]
    if operation == "EMA":
        values = grouped.transform(
            lambda series: series.ewm(span=window, min_periods=min_periods).mean()
        )
    elif operation == "MedianMad":

        def median_mad(window_values: np.ndarray) -> float:
            median = np.nanmedian(window_values)
            return float(np.nanmedian(np.abs(window_values - median)))

        values = grouped.transform(
            lambda series: series.rolling(window, min_periods=min_periods).apply(
                median_mad,
                raw=True,
            )
        )
    else:
        method = {
            "Mean": "mean",
            "Std": "std",
            "Var": "var",
            "Sum": "sum",
            "Max": "max",
            "Min": "min",
            "Rank": "rank",
            "Median": "median",
            "Skew": "skew",
            "Kurt": "kurt",
        }[operation]

        def apply(series: pd.Series) -> pd.Series:
            rolling = series.rolling(window, min_periods=min_periods)
            if operation == "Rank":
                return rolling.rank(pct=True)
            return getattr(rolling, method)()

        values = grouped.transform(apply)
    return (
        expected.assign(value=values)
        .sort_values(["datetime", "instrument"], kind="stable")
        .reset_index(drop=True)[["instrument", "datetime", "value"]]
    )


@pytest.mark.parametrize(
    "operation",
    [
        "Mean",
        "Std",
        "Var",
        "Sum",
        "Max",
        "Min",
        "Rank",
        "Median",
        "MedianMad",
        "Skew",
        "Kurt",
    ],
)
def test_pandas_panel_rolling_matches_grouped_long_frame(operation: str) -> None:
    frame = _sparse_history()
    actual = pandas_rolling_unary(
        panel_value_from_long(frame),
        4,
        min_periods=1,
        operation=operation,
    ).to_long(value_name="value")
    expected = _reference(frame, window=4, min_periods=1, operation=operation)

    pdt.assert_frame_equal(actual[["instrument", "datetime"]], expected[["instrument", "datetime"]])
    np.testing.assert_allclose(
        actual["value"].to_numpy(),
        expected["value"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


@pytest.mark.parametrize("min_periods", [1, 3])
def test_pandas_panel_ema_matches_grouped_long_frame(min_periods: int) -> None:
    frame = _sparse_history()
    source = panel_value_from_long(frame)
    actual_panel = pandas_ewm_mean(source, 4, min_periods=min_periods)
    actual = actual_panel.to_long(value_name="value")
    expected = _reference(frame, window=4, min_periods=min_periods, operation="EMA")

    assert actual_panel.domain is source.domain
    pdt.assert_frame_equal(actual[["instrument", "datetime"]], expected[["instrument", "datetime"]])
    np.testing.assert_allclose(
        actual["value"].to_numpy(),
        expected["value"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_pandas_panel_rolling_rejects_unknown_operation() -> None:
    with pytest.raises(ValueError, match="Unsupported pandas rolling operation"):
        pandas_rolling_unary(
            panel_value_from_long(_sparse_history()),
            2,
            min_periods=1,
            operation="Unknown",
        )
