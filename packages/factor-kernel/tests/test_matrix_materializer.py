from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

import factor_kernel.factors.expr.matrix_materializer as matrix_materializer
from factor_kernel.factors.expr.matrix_materializer import (
    matrix_cross_sectional_kurtosis,
    matrix_cross_sectional_mean,
    matrix_cross_sectional_median,
    matrix_cross_sectional_quantile,
    matrix_cross_sectional_rank,
    matrix_cross_sectional_scale,
    matrix_cross_sectional_skew,
    matrix_cross_sectional_std,
    matrix_delay,
    matrix_ewm_adjusted,
    matrix_linear_decay,
    matrix_pair_regression,
    matrix_rolling_argmax,
    matrix_rolling_argmin,
    matrix_rolling_max,
    matrix_rolling_mean,
    matrix_rolling_min,
    matrix_rolling_product,
    matrix_rolling_std,
    matrix_rolling_sum,
    matrix_rolling_var,
    matrix_rolling_zscore,
    matrix_sequence_regression,
    matrix_sequence_rolling,
    matrix_smoothed_moving_average,
    matrix_wilder_rma,
    pack_observed_history,
    panel_value_from_packed_history,
    rolling_arg_position_values,
    rolling_median_mad_values,
)
from factor_kernel.factors.panel import (
    PanelDomain,
    PanelValue,
    panel_value_from_long,
    panel_values_from_long,
)


def _sparse_value_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"datetime": "2024-01-02", "instrument": "AAA", "value": 1.0},
            {"datetime": "2024-01-03", "instrument": "AAA", "value": np.nan},
            {"datetime": "2024-01-05", "instrument": "AAA", "value": 4.0},
            {"datetime": "2024-01-02", "instrument": "BBB", "value": 10.0},
            # BBB has no 2024-01-03 key.  It is not a missing observation.
            {"datetime": "2024-01-05", "instrument": "BBB", "value": 30.0},
        ]
    )


def _pandas_reference(frame: pd.DataFrame, operator: str) -> pd.DataFrame:
    source = frame.copy()
    source["datetime"] = pd.to_datetime(source["datetime"])
    source = source.sort_values(["instrument", "datetime"], kind="stable")
    grouped = source.groupby("instrument", sort=False)["value"]
    if operator == "mean":
        source["value"] = grouped.transform(lambda series: series.rolling(2, min_periods=1).mean())
    elif operator == "sum":
        source["value"] = grouped.transform(lambda series: series.rolling(2, min_periods=1).sum())
    elif operator == "product":
        source["value"] = grouped.transform(
            lambda series: series.rolling(2, min_periods=1).apply(
                lambda values: np.prod(values[np.isfinite(values)]),
                raw=True,
            )
        )
    elif operator == "delay":
        source["value"] = grouped.transform(lambda series: series.shift(1))
    else:  # pragma: no cover - test fixture guard
        raise AssertionError(operator)
    return source.sort_values(["datetime", "instrument"], kind="stable").reset_index(drop=True)


def test_observed_history_matrix_kernels_match_keyed_pandas_reference() -> None:
    frame = _sparse_value_frame()
    source = panel_value_from_long(frame)

    outputs = {
        "mean": matrix_rolling_mean(source, 2, min_periods=1),
        "sum": matrix_rolling_sum(source, 2, min_periods=1),
        "product": matrix_rolling_product(source, 2, min_periods=1),
        "delay": matrix_delay(source, 1),
    }
    for name, output in outputs.items():
        expected = _pandas_reference(frame, name)
        pdt.assert_frame_equal(
            output.to_long(value_name="value").loc[:, expected.columns], expected, check_dtype=False
        )


def test_rolling_product_matches_pandas_across_workspace_chunks() -> None:
    rng = np.random.default_rng(20260827)
    values = 0.8 + rng.random((5, 23)) * 0.4
    values[rng.random(values.shape) < 0.18] = np.nan
    values[1, 4] = np.inf
    values[3, 11] = -np.inf
    sanitized = np.where(np.isfinite(values), values, np.nan)
    source = PanelValue(
        PanelDomain(
            dates=pd.bdate_range("2024-01-02", periods=values.shape[1]),
            instruments=pd.Index([f"S{index}" for index in range(values.shape[0])]),
            observation_mask=np.ones(values.shape, dtype=bool),
        ),
        values,
    )
    frame = pd.DataFrame(sanitized.T)

    for window in (1, 2, 3, 6, 17, 23, 29):
        for min_periods in sorted({1, min(3, window), window}):
            expected = (
                frame.rolling(window, min_periods=min_periods)
                .apply(lambda items: np.prod(items[np.isfinite(items)]), raw=True)
                .to_numpy()
                .T
            )
            small_chunks = matrix_rolling_product(
                source,
                window,
                min_periods=min_periods,
                workspace_bytes=64,
            ).values
            large_chunks = matrix_rolling_product(
                source,
                window,
                min_periods=min_periods,
                workspace_bytes=1 << 30,
            ).values

            np.testing.assert_allclose(small_chunks, expected, rtol=1e-14, equal_nan=True)
            np.testing.assert_array_equal(small_chunks, large_chunks)

    with pytest.raises(ValueError, match="workspace_bytes must be positive"):
        matrix_rolling_product(source, 2, min_periods=1, workspace_bytes=0)


def test_matrix_delay_zero_is_identity_without_creating_absent_keys() -> None:
    source = panel_value_from_long(_sparse_value_frame())
    result = matrix_delay(source, 0)
    pdt.assert_frame_equal(
        result.to_long(value_name="value"), source.to_long(value_name="value"), check_dtype=False
    )


def test_matrix_cross_sectional_rank_matches_keyed_pandas_for_ties_nan_and_absent_keys() -> None:
    frame = pd.DataFrame(
        [
            {"datetime": "2024-01-02", "instrument": "AAA", "value": 1.0},
            {"datetime": "2024-01-02", "instrument": "BBB", "value": 1.0},
            {"datetime": "2024-01-02", "instrument": "CCC", "value": np.nan},
            {"datetime": "2024-01-03", "instrument": "AAA", "value": 3.0},
            # BBB has no 2024-01-03 key, so it must not appear in the result.
            {"datetime": "2024-01-03", "instrument": "CCC", "value": np.inf},
        ]
    )
    expected = frame.copy()
    expected["datetime"] = pd.to_datetime(expected["datetime"])
    expected["value"] = expected.groupby("datetime", sort=False)["value"].rank(
        pct=True, method="average"
    )
    expected = expected.sort_values(["datetime", "instrument"], kind="stable").reset_index(
        drop=True
    )
    expected = expected[["instrument", "datetime", "value"]]

    actual = matrix_cross_sectional_rank(panel_value_from_long(frame)).to_long(value_name="value")

    pdt.assert_frame_equal(actual, expected, check_dtype=False)


@pytest.mark.parametrize(
    ("operator", "ddof"),
    [("mean", None), ("median", None), ("quantile", None), ("std", 0), ("std", 1)],
)
def test_matrix_cross_sectional_aggregates_match_keyed_pandas_and_preserve_factual_keys(
    operator: str,
    ddof: int | None,
) -> None:
    frame = pd.DataFrame(
        [
            {"datetime": "2024-01-02", "instrument": "AAA", "value": 1.0},
            {"datetime": "2024-01-02", "instrument": "BBB", "value": 3.0},
            {"datetime": "2024-01-02", "instrument": "CCC", "value": np.nan},
            {"datetime": "2024-01-03", "instrument": "AAA", "value": 5.0},
            # BBB has no factual key on this date; CCC is observed but NaN.
            {"datetime": "2024-01-03", "instrument": "CCC", "value": np.nan},
        ]
    )
    expected = frame.copy()
    expected["datetime"] = pd.to_datetime(expected["datetime"])
    grouped = expected.groupby("datetime", sort=False)["value"]
    if operator == "mean":
        expected["value"] = grouped.transform("mean")
        actual_panel = matrix_cross_sectional_mean(panel_value_from_long(frame))
    elif operator == "median":
        expected["value"] = grouped.transform("median")
        actual_panel = matrix_cross_sectional_median(panel_value_from_long(frame))
    elif operator == "quantile":
        expected["value"] = grouped.transform(
            lambda values: values.quantile(0.25, interpolation="linear")
        )
        actual_panel = matrix_cross_sectional_quantile(panel_value_from_long(frame), 0.25)
    else:
        assert ddof is not None
        expected["value"] = grouped.transform(lambda values: values.std(ddof=ddof))
        actual_panel = matrix_cross_sectional_std(panel_value_from_long(frame), ddof=ddof)
    expected = expected.sort_values(["datetime", "instrument"], kind="stable").reset_index(
        drop=True
    )
    expected = expected[["instrument", "datetime", "value"]]

    actual = actual_panel.to_long(value_name="value")

    pdt.assert_frame_equal(actual, expected, check_dtype=False)


def test_matrix_cross_sectional_scale_matches_absolute_sum_contract() -> None:
    frame = pd.DataFrame(
        [
            {"datetime": "2024-01-02", "instrument": "AAA", "value": -1.0},
            {"datetime": "2024-01-02", "instrument": "BBB", "value": 3.0},
            {"datetime": "2024-01-02", "instrument": "CCC", "value": np.nan},
            {"datetime": "2024-01-03", "instrument": "AAA", "value": 0.0},
            {"datetime": "2024-01-03", "instrument": "BBB", "value": 0.0},
        ]
    )

    actual = matrix_cross_sectional_scale(panel_value_from_long(frame), target_sum=2.0).to_long(
        value_name="value"
    )

    np.testing.assert_allclose(actual["value"].iloc[:2], [-0.5, 1.5])
    assert actual["value"].iloc[2:].isna().all()


@pytest.mark.parametrize("bias", [False, True])
def test_matrix_cross_sectional_kurtosis_matches_scipy_and_preserves_keys(bias: bool) -> None:
    from scipy.stats import kurtosis

    frame = pd.DataFrame(
        [
            {"datetime": "2024-01-02", "instrument": instrument, "value": value}
            for instrument, value in zip(
                ["AAA", "BBB", "CCC", "DDD", "EEE"],
                [1.0, 2.0, 4.0, 8.0, np.nan],
                strict=True,
            )
        ]
        + [
            {"datetime": "2024-01-03", "instrument": "AAA", "value": 1.0},
            {"datetime": "2024-01-03", "instrument": "BBB", "value": 2.0},
            {"datetime": "2024-01-03", "instrument": "CCC", "value": 3.0},
        ]
    )
    actual = matrix_cross_sectional_kurtosis(panel_value_from_long(frame), bias=bias).to_long(
        value_name="value"
    )
    expected = kurtosis([1.0, 2.0, 4.0, 8.0], fisher=True, bias=bias)

    np.testing.assert_allclose(actual["value"].iloc[:5], expected, rtol=1e-14, atol=1e-14)
    assert actual["value"].iloc[5:].isna().all()


@pytest.mark.parametrize("operation", ["corr", "cov"])
def test_matrix_sequence_rolling_matches_float64_source_formula(operation: str) -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.date_range("2024-01-01", periods=6),
            "instrument": ["AAA"] * 6,
            "value": np.asarray([2.0, 5.0, 11.0, 17.0, 29.0, 41.0], dtype=np.float64),
        }
    )
    actual = matrix_sequence_rolling(
        panel_value_from_long(frame),
        4,
        min_periods=2,
        operation=operation,
    ).to_long(value_name="value")["value"]

    expected = [np.nan]
    for stop in range(2, len(frame) + 1):
        window = frame["value"].iloc[max(0, stop - 4) : stop].to_numpy(dtype=np.float64)
        sequence = np.arange(1.0, len(window) + 1.0, dtype=np.float64)
        if operation == "corr":
            x_centered = window - window.mean()
            y_centered = sequence - sequence.mean()
            expected.append(
                np.sum(x_centered * y_centered)
                / np.sqrt(np.sum(x_centered**2) * np.sum(y_centered**2))
            )
        else:
            expected.append(np.cov(window, sequence)[0, 1])

    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14, equal_nan=True)


def test_matrix_sequence_rolling_keeps_canonical_flat_window_semantics() -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.date_range("2024-01-01", periods=4),
            "instrument": ["AAA"] * 4,
            "value": [7.0] * 4,
        }
    )
    source = panel_value_from_long(frame)

    corr = matrix_sequence_rolling(source, 3, min_periods=2, operation="corr").to_long(
        value_name="value"
    )["value"]
    cov = matrix_sequence_rolling(source, 3, min_periods=2, operation="cov").to_long(
        value_name="value"
    )["value"]

    np.testing.assert_array_equal(corr.to_numpy(), [np.nan] * 4)
    np.testing.assert_array_equal(cov.to_numpy(), [np.nan, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("bias", [False, True])
def test_matrix_cross_sectional_skew_matches_scipy_and_preserves_factual_keys(
    bias: bool,
) -> None:
    from scipy.stats import skew as scipy_skew

    frame = pd.DataFrame(
        [
            {"datetime": "2024-01-02", "instrument": "AAA", "value": 1.0},
            {"datetime": "2024-01-02", "instrument": "BBB", "value": 2.0},
            {"datetime": "2024-01-02", "instrument": "CCC", "value": 5.0},
            {"datetime": "2024-01-02", "instrument": "DDD", "value": np.nan},
            {"datetime": "2024-01-03", "instrument": "AAA", "value": 3.0},
            {"datetime": "2024-01-03", "instrument": "CCC", "value": 7.0},
        ]
    )
    expected = frame.copy()
    expected["datetime"] = pd.to_datetime(expected["datetime"])
    expected["value"] = expected.groupby("datetime", sort=False)["value"].transform(
        lambda values: (
            scipy_skew(values.dropna(), bias=bias, nan_policy="omit")
            if values.notna().sum() >= 3
            else np.nan
        )
    )
    expected = expected.sort_values(["datetime", "instrument"], kind="stable").reset_index(
        drop=True
    )[["instrument", "datetime", "value"]]

    actual = matrix_cross_sectional_skew(panel_value_from_long(frame), bias=bias).to_long(
        value_name="value"
    )

    pdt.assert_frame_equal(actual, expected, check_dtype=False, atol=1e-14, rtol=1e-14)


def test_matrix_rolling_statistics_match_pandas_for_dense_and_sparse_observed_history() -> None:
    frame = pd.DataFrame(
        [
            {"datetime": "2024-01-02", "instrument": "AAA", "value": 2.0},
            {"datetime": "2024-01-03", "instrument": "AAA", "value": 2.0},
            {"datetime": "2024-01-04", "instrument": "AAA", "value": np.nan},
            {"datetime": "2024-01-05", "instrument": "AAA", "value": 5.0},
            {"datetime": "2024-01-08", "instrument": "AAA", "value": 6.0},
            {"datetime": "2024-01-02", "instrument": "BBB", "value": -1.0},
            # BBB has no 2024-01-03 key; its rolling window skips that date.
            {"datetime": "2024-01-04", "instrument": "BBB", "value": 4.0},
            {"datetime": "2024-01-05", "instrument": "BBB", "value": 4.0},
            {"datetime": "2024-01-08", "instrument": "BBB", "value": np.nan},
            {"datetime": "2024-01-02", "instrument": "CCC", "value": 7.0},
            {"datetime": "2024-01-03", "instrument": "CCC", "value": 7.0},
            {"datetime": "2024-01-04", "instrument": "CCC", "value": 7.0},
        ]
    )
    source = panel_value_from_long(frame)
    outputs = {
        "std": matrix_rolling_std(source, 3, min_periods=1),
        "var": matrix_rolling_var(source, 3, min_periods=1),
        "max": matrix_rolling_max(source, 3, min_periods=1),
        "min": matrix_rolling_min(source, 3, min_periods=1),
    }

    expected = frame.copy()
    expected["datetime"] = pd.to_datetime(expected["datetime"])
    expected = expected.sort_values(["instrument", "datetime"], kind="stable")
    grouped = expected.groupby("instrument", sort=False)["value"]
    references = {
        "std": grouped.transform(lambda series: series.rolling(3, min_periods=1).std()),
        "var": grouped.transform(lambda series: series.rolling(3, min_periods=1).var()),
        "max": grouped.transform(lambda series: series.rolling(3, min_periods=1).max()),
        "min": grouped.transform(lambda series: series.rolling(3, min_periods=1).min()),
    }
    for name, output in outputs.items():
        actual = output.to_long(value_name="value")
        reference = (
            expected.assign(value=references[name])
            .sort_values(["datetime", "instrument"], kind="stable")
            .reset_index(drop=True)
        )
        reference = reference[["instrument", "datetime", "value"]]
        pdt.assert_frame_equal(
            actual[["instrument", "datetime"]], reference[["instrument", "datetime"]]
        )
        np.testing.assert_allclose(
            actual["value"].to_numpy(),
            reference["value"].to_numpy(),
            rtol=1e-10,
            atol=1e-12,
            equal_nan=True,
        )


def test_matrix_rolling_arg_positions_use_observed_rows_oldest_ties_and_run_policy() -> None:
    frame = pd.DataFrame(
        [
            {"datetime": "2024-01-01", "instrument": "AAA", "value": 3.0},
            {"datetime": "2024-01-03", "instrument": "AAA", "value": 5.0},
            {"datetime": "2024-01-05", "instrument": "AAA", "value": 5.0},
            {"datetime": "2024-01-07", "instrument": "AAA", "value": 2.0},
            {"datetime": "2024-01-01", "instrument": "BBB", "value": 4.0},
            {"datetime": "2024-01-05", "instrument": "BBB", "value": np.nan},
            {"datetime": "2024-01-07", "instrument": "BBB", "value": 1.0},
        ]
    )
    source = panel_value_from_long(frame)

    argmax = matrix_rolling_argmax(source, 3, min_periods=1).to_long(value_name="value")
    argmin = matrix_rolling_argmin(source, 3, min_periods=1).to_long(value_name="value")
    strict = matrix_rolling_argmax(source, 3, min_periods=3).to_long(value_name="value")

    assert argmax["value"].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0]
    assert argmin["value"].tolist() == [0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0]
    np.testing.assert_allclose(
        strict["value"].to_numpy(),
        [np.nan, np.nan, np.nan, 1.0, np.nan, 2.0, np.nan],
        equal_nan=True,
    )


@pytest.mark.parametrize("maximum", [True, False])
def test_rolling_arg_positions_match_slow_oracle_across_blocks(maximum: bool) -> None:
    rng = np.random.default_rng(20260820)
    values = np.round(rng.standard_normal((5, 37)), decimals=1)
    values[0] = np.resize([5.0, 1.0, 5.0, np.nan, 5.0, -1.0], values.shape[1])
    values[rng.random(values.shape) < 0.16] = np.nan
    values[1, 5] = np.inf
    values[2, 9] = -np.inf

    for window in (1, 2, 3, 7, 16, 37, 64):
        for min_periods in sorted({1, min(3, window), window}):
            expected = np.full(values.shape, np.nan, dtype=np.float64)
            for row in range(values.shape[0]):
                for end in range(values.shape[1]):
                    start = max(0, end - window + 1)
                    current = values[row, start : end + 1]
                    valid_positions = np.flatnonzero(np.isfinite(current))
                    if valid_positions.size < min_periods:
                        continue
                    valid_values = current[valid_positions]
                    offset = np.argmax(valid_values) if maximum else np.argmin(valid_values)
                    expected[row, end] = end - (start + valid_positions[offset])

            actual = rolling_arg_position_values(
                values,
                window,
                min_periods=min_periods,
                maximum=maximum,
            )

            np.testing.assert_array_equal(actual, expected)


def test_rolling_arg_positions_require_a_matrix() -> None:
    with pytest.raises(ValueError, match="two-dimensional"):
        rolling_arg_position_values(
            np.array([1.0, 2.0]),
            2,
            min_periods=1,
            maximum=True,
        )


def test_rolling_median_mad_matches_pandas_across_chunks_and_missing_values() -> None:
    rng = np.random.default_rng(20260823)
    values = np.round(rng.normal(size=(5, 23)), decimals=3)
    values[rng.random(values.shape) < 0.18] = np.nan
    values[1, 4] = np.inf
    values[3, 11] = -np.inf
    sanitized = np.where(np.isfinite(values), values, np.nan)
    frame = pd.DataFrame(sanitized.T)

    def median_mad(window_values: np.ndarray) -> float:
        median = np.nanmedian(window_values)
        return float(np.nanmedian(np.abs(window_values - median)))

    for window in (1, 2, 3, 6, 17, 23, 29):
        for min_periods in sorted({1, min(3, window), window}):
            expected = (
                frame.rolling(window, min_periods=min_periods)
                .apply(median_mad, raw=True)
                .to_numpy()
                .T
            )
            small_chunks = rolling_median_mad_values(
                values,
                window,
                min_periods=min_periods,
                workspace_bytes=64,
            )
            large_chunks = rolling_median_mad_values(
                values,
                window,
                min_periods=min_periods,
                workspace_bytes=1 << 30,
            )

            np.testing.assert_array_equal(small_chunks, expected)
            np.testing.assert_array_equal(large_chunks, expected)


def test_rolling_median_mad_drops_missing_members_but_honours_min_periods() -> None:
    values = np.array([[1.0, 2.0, 3.0, np.nan, 8.0, 9.0, 10.0]])

    canonical = rolling_median_mad_values(values, 3, min_periods=1)
    strict = rolling_median_mad_values(values, 3, min_periods=3)

    np.testing.assert_allclose(canonical, [[0.0, 0.5, 1.0, 0.5, 2.5, 0.5, 1.0]])
    np.testing.assert_allclose(
        strict,
        [[np.nan, np.nan, 1.0, np.nan, np.nan, np.nan, 1.0]],
        equal_nan=True,
    )


def test_rolling_median_mad_repairs_sparse_missing_windows_on_fast_path() -> None:
    values = np.arange(40, dtype=np.float64)[None, :]
    values[0, 20] = np.nan
    frame = pd.DataFrame(values.T)

    def median_mad(window_values: np.ndarray) -> float:
        median = np.nanmedian(window_values)
        return float(np.nanmedian(np.abs(window_values - median)))

    expected = frame.rolling(5, min_periods=1).apply(median_mad, raw=True).to_numpy().T
    actual = rolling_median_mad_values(values, 5, min_periods=1)

    np.testing.assert_array_equal(actual, expected)


def test_rolling_median_mad_validates_matrix_and_workspace() -> None:
    with pytest.raises(ValueError, match="two-dimensional"):
        rolling_median_mad_values(np.array([1.0, 2.0]), 2, min_periods=1)
    with pytest.raises(ValueError, match="workspace_bytes must be positive"):
        rolling_median_mad_values(
            np.ones((2, 3)),
            2,
            min_periods=1,
            workspace_bytes=0,
        )


def test_packed_observed_history_roundtrips_sparse_factual_rows() -> None:
    source = panel_value_from_long(_sparse_value_frame())

    packed = pack_observed_history(source)

    assert packed.shape == (2, 3)
    np.testing.assert_allclose(
        packed,
        np.array([[1.0, np.nan, 4.0], [10.0, 30.0, np.nan]]),
        equal_nan=True,
    )
    restored = panel_value_from_packed_history(source.domain, packed)
    assert restored.domain is source.domain
    np.testing.assert_allclose(restored.values, source.values, equal_nan=True)


def test_packed_history_scatter_handles_ragged_and_empty_rows() -> None:
    dates = pd.bdate_range("2024-01-02", periods=6)
    domain = PanelDomain(
        dates=dates,
        instruments=pd.Index(["A", "B", "C", "D"]),
        observation_mask=np.array(
            [
                [True, False, True, False, False, True],
                [False, False, False, False, False, False],
                [False, True, False, False, False, False],
                [True, True, False, True, True, False],
            ]
        ),
    )
    packed = np.array(
        [
            [1.0, np.nan, 3.0, 999.0],
            [999.0, 999.0, 999.0, 999.0],
            [4.0, 999.0, 999.0, 999.0],
            [5.0, 6.0, 7.0, 8.0],
        ]
    )

    restored = panel_value_from_packed_history(domain, packed)

    np.testing.assert_allclose(
        restored.values,
        np.array(
            [
                [1.0, np.nan, np.nan, np.nan, np.nan, 3.0],
                [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                [np.nan, 4.0, np.nan, np.nan, np.nan, np.nan],
                [5.0, 6.0, np.nan, 7.0, 8.0, np.nan],
            ]
        ),
        equal_nan=True,
    )


def test_sparse_rolling_compresses_observed_rows_into_one_dense_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = panel_value_from_long(_sparse_value_frame())
    calls: list[tuple[int, int]] = []
    original = matrix_materializer._rolling_dense

    def wrapped(values: np.ndarray, *args: object, **kwargs: object) -> np.ndarray:
        calls.append(values.shape)
        return original(values, *args, **kwargs)

    monkeypatch.setattr(matrix_materializer, "_rolling_dense", wrapped)

    matrix_rolling_std(source, 2, min_periods=1)

    assert calls == [(2, 3)]


def test_matrix_rolling_moments_match_exact_reference_at_index_scale() -> None:
    """A large mean must not cause sum-of-squares cancellation in variance."""
    rng = np.random.default_rng(20260817)
    dates = pd.bdate_range("2024-01-02", periods=41)
    cents = 350_000 + rng.integers(-3_000, 3_001, size=(4, len(dates)))
    frame = pd.DataFrame(
        [
            {"datetime": date, "instrument": f"S{row}", "value": value / 100.0}
            for row, values in enumerate(cents)
            for date, value in zip(dates, values, strict=True)
        ]
    )
    source = panel_value_from_long(frame)
    actual_var = matrix_rolling_var(source, 20, min_periods=1).values
    actual_std = matrix_rolling_std(source, 20, min_periods=1).values
    expected_var = np.full(cents.shape, np.nan, dtype=np.float64)
    for row, values in enumerate(cents):
        for end in range(values.size):
            window = [Fraction(int(value), 100) for value in values[max(0, end - 19) : end + 1]]
            if len(window) == 1:
                continue
            mean = sum(window, start=Fraction()) / len(window)
            expected_var[row, end] = float(
                sum((value - mean) ** 2 for value in window) / (len(window) - 1)
            )

    np.testing.assert_allclose(actual_var, expected_var, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(
        actual_std, np.sqrt(expected_var), rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_matrix_rolling_moments_keep_precision_after_a_long_high_value_history() -> None:
    """Bounded prefixes must not lose window residuals as history grows."""
    length = 100_003
    values = 1e12 + ((np.arange(length) % 23) - 11).astype(np.float64)
    frame = pd.DataFrame(
        {
            "datetime": pd.date_range("2000-01-03", periods=length, freq="min"),
            "instrument": "AAA",
            "value": values,
        }
    )
    source = panel_value_from_long(frame)
    window = 20
    expected_sum = pd.Series(values).rolling(window, min_periods=1).sum().to_numpy()
    expected_mean = pd.Series(values).rolling(window, min_periods=1).mean().to_numpy()

    np.testing.assert_allclose(
        matrix_rolling_sum(source, window, min_periods=1).values[0],
        expected_sum,
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        matrix_rolling_mean(source, window, min_periods=1).values[0],
        expected_mean,
        rtol=0.0,
        atol=0.0,
    )


def test_matrix_rolling_moments_match_pandas_after_exponential_dynamic_range() -> None:
    """A transformed long history must not poison early or late windows."""
    length = 100_003
    exponents = np.linspace(-35.0, 65.0, length) + 0.4 * np.sin(np.arange(length) / 17.0)
    values = np.exp(exponents)
    frame = pd.DataFrame(
        {
            "datetime": pd.date_range("2000-01-03", periods=length, freq="min"),
            "instrument": "AAA",
            "value": values,
        }
    )
    source = panel_value_from_long(frame)
    window = 20
    expected_sum = pd.Series(values).rolling(window, min_periods=1).sum().to_numpy()
    expected_mean = pd.Series(values).rolling(window, min_periods=1).mean().to_numpy()
    expected_std = pd.Series(values).rolling(window, min_periods=1).std().to_numpy()

    np.testing.assert_allclose(
        matrix_rolling_sum(source, window, min_periods=1).values[0],
        expected_sum,
        rtol=1e-10,
        atol=0.0,
    )
    np.testing.assert_allclose(
        matrix_rolling_mean(source, window, min_periods=1).values[0],
        expected_mean,
        rtol=1e-9,
        atol=0.0,
    )
    np.testing.assert_allclose(
        matrix_rolling_std(source, window, min_periods=1).values[0],
        expected_std,
        rtol=1e-9,
        atol=0.0,
        equal_nan=True,
    )


def test_matrix_rolling_zscore_matches_pandas_for_sparse_observed_history() -> None:
    frame = _sparse_value_frame()
    source = panel_value_from_long(frame)
    actual = matrix_rolling_zscore(source, 2, min_periods=1).to_long(value_name="value")
    expected = frame.copy()
    expected["datetime"] = pd.to_datetime(expected["datetime"])
    expected = expected.sort_values(["instrument", "datetime"], kind="stable")
    grouped = expected.groupby("instrument", sort=False)["value"]
    mean = grouped.transform(lambda series: series.rolling(2, min_periods=1).mean())
    std = grouped.transform(lambda series: series.rolling(2, min_periods=1).std())
    expected = expected.assign(value=(expected["value"] - mean) / std)
    expected = expected.sort_values(["datetime", "instrument"], kind="stable").reset_index(
        drop=True
    )

    pdt.assert_frame_equal(actual[["instrument", "datetime"]], expected[["instrument", "datetime"]])
    np.testing.assert_allclose(
        actual["value"].to_numpy(),
        expected["value"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_panel_value_is_read_only_and_uses_factor_value_schema() -> None:
    source = panel_value_from_long(_sparse_value_frame())

    assert source.values.shape == source.domain.shape
    assert not source.values.flags.writeable
    with np.testing.assert_raises_regex(ValueError, "read-only"):
        source.values[0, 0] = -999.0

    out = source.to_long()
    assert out.columns.tolist() == ["instrument", "datetime", "factor_value"]
    assert out.loc[0, "factor_value"] == 1.0


def test_matrix_rolling_rejects_invalid_window_contract() -> None:
    source = panel_value_from_long(_sparse_value_frame())
    with np.testing.assert_raises_regex(ValueError, "window must be positive"):
        matrix_rolling_sum(source, 0, min_periods=1)
    with np.testing.assert_raises_regex(ValueError, "min_periods"):
        matrix_rolling_mean(source, 2, min_periods=3)


def test_matrix_cross_sectional_zscore_matches_pandas_for_sparse_degenerate_groups() -> None:
    from factor_kernel.factors.expr.matrix_materializer import matrix_cross_sectional_zscore

    frame = pd.DataFrame(
        [
            {"datetime": "2024-01-02", "instrument": "AAA", "value": 3500.0},
            {"datetime": "2024-01-02", "instrument": "BBB", "value": 3530.0},
            {"datetime": "2024-01-02", "instrument": "CCC", "value": 3470.0},
            {"datetime": "2024-01-02", "instrument": "DDD", "value": np.nan},
            {"datetime": "2024-01-03", "instrument": "AAA", "value": 2.0},
            {"datetime": "2024-01-03", "instrument": "BBB", "value": 2.0},
            {"datetime": "2024-01-03", "instrument": "CCC", "value": 2.0},
            {"datetime": "2024-01-04", "instrument": "AAA", "value": 1.0},
            # BBB has no 2024-01-04 key; it is not a missing value.
            {"datetime": "2024-01-04", "instrument": "CCC", "value": 3.0},
        ]
    )
    source = panel_value_from_long(frame)
    expected = frame.copy()
    expected["datetime"] = pd.to_datetime(expected["datetime"])
    grouped = expected.groupby("datetime", sort=False)["value"]

    for ddof in (0, 1):
        mean = grouped.transform("mean")
        std = grouped.transform("std", ddof=ddof)
        reference = expected.assign(value=(expected["value"] - mean) / std.where(std > 0))
        reference = reference.sort_values(["datetime", "instrument"], kind="stable").reset_index(
            drop=True
        )
        reference = reference[["instrument", "datetime", "value"]]
        actual = matrix_cross_sectional_zscore(source, ddof=ddof).to_long(value_name="value")
        pdt.assert_frame_equal(actual, reference, check_exact=False, rtol=1e-12, atol=1e-12)


def test_matrix_cross_sectional_zscore_rejects_unsupported_ddof() -> None:
    from factor_kernel.factors.expr.matrix_materializer import matrix_cross_sectional_zscore

    with np.testing.assert_raises_regex(ValueError, "ddof must be 0 or 1"):
        matrix_cross_sectional_zscore(panel_value_from_long(_sparse_value_frame()), ddof=2)


def _single_instrument_frame(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": pd.date_range("2024-01-01", periods=len(values), freq="D"),
            "instrument": ["AAA"] * len(values),
            "value": np.asarray(values, dtype=np.float64),
        }
    )


def _scalar_sma_oracle(
    values: list[float],
    window: int,
    numerator: int,
    *,
    min_periods: int,
) -> list[float]:
    """Independent scalar implementation of the canonical SMA recursion.

    Mirrors the documented Tongdaxin/GTJA contract rather than the matrix
    kernel: seed with the first observed value, never advance the state on a
    missing observation, and gate output on the run-wide rolling min-periods
    count.
    """
    out: list[float] = []
    state = float("nan")
    seeded = False
    valid_history: list[bool] = []
    for value in values:
        finite = bool(np.isfinite(value))
        valid_history.append(finite)
        if finite:
            if not seeded:
                state = float(value)
                seeded = True
            else:
                state = (state * float(window - numerator) + numerator * value) / float(window)
        recent = valid_history[-window:]
        eligible = finite and seeded and sum(recent) >= min_periods
        out.append(state if eligible else float("nan"))
    return out


@pytest.mark.parametrize(
    ("window", "numerator"),
    [(6, 2), (5, 1), (4, 4), (12, 5)],
)
def test_matrix_smoothed_moving_average_matches_scalar_recursion_oracle(
    window: int,
    numerator: int,
) -> None:
    rng = np.random.default_rng(11)
    values = list(np.round(100.0 + rng.normal(size=40).cumsum(), 4))

    actual = matrix_smoothed_moving_average(
        panel_value_from_long(_single_instrument_frame(values)),
        window,
        numerator,
        min_periods=1,
    ).to_long(value_name="value")["value"]

    expected = _scalar_sma_oracle(values, window, numerator, min_periods=1)
    np.testing.assert_allclose(actual.to_numpy(dtype=np.float64), expected, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("window", "numerator"),
    [(6, 2), (3, 1), (20, 1), (4, 4)],
)
def test_canonical_sma_matches_pandas_unadjusted_ewm(window: int, numerator: int) -> None:
    """Canonical SMA is exactly ``ewm(alpha=m/n, adjust=False)``.

    This is the Tongdaxin/GTJA convention that MyTT reproduces; pinning it to a
    pandas one-liner keeps the contract falsifiable instead of prose-only.
    """
    rng = np.random.default_rng(23)
    values = list(np.round(80.0 + rng.normal(size=45).cumsum(), 4))

    actual = matrix_smoothed_moving_average(
        panel_value_from_long(_single_instrument_frame(values)),
        window,
        numerator,
        min_periods=1,
    ).to_long(value_name="value")["value"]

    expected = pd.Series(values).ewm(alpha=numerator / window, adjust=False, ignore_na=True).mean()
    np.testing.assert_allclose(
        actual.to_numpy(dtype=np.float64),
        expected.to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize("window", [2, 5, 14])
def test_sma_and_wilder_rma_share_a_recursion_but_not_a_seed(window: int) -> None:
    """``SMA(x, n, 1)`` is deliberately not ``RMA(x, n)``.

    Both use ``alpha = 1/n``, but SMA follows the Tongdaxin/GTJA seed (first
    observed value, output from the first row) while RMA follows Wilder's (first
    full-window arithmetic mean, nothing before that).  They are different named
    conventions -- do not "fix" one to match the other.

    ``n == 2`` is the one degenerate case where the seeds coincide: Wilder's
    ``mean(x0, x1)`` is exactly one SMA step from ``Y_0 = x0``.  The warm-up
    length still differs, which is what this test pins for every ``n``.
    """
    rng = np.random.default_rng(5)
    frame = _single_instrument_frame(list(np.round(50.0 + rng.normal(size=30).cumsum(), 4)))
    panel = panel_value_from_long(frame)

    sma = matrix_smoothed_moving_average(panel, window, 1, min_periods=1).values
    rma = matrix_wilder_rma(panel, window, min_periods=1).values

    # SMA emits from the first observation; RMA waits for a full window.
    assert int(np.isfinite(sma).sum()) - int(np.isfinite(rma).sum()) == window - 1

    both = np.isfinite(sma) & np.isfinite(rma)
    if window > 2:
        assert not np.allclose(sma[both], rma[both]), "the two seeds must stay distinguishable"
    else:
        np.testing.assert_allclose(sma[both], rma[both], rtol=0.0, atol=1e-12)


def test_matrix_smoothed_moving_average_does_not_advance_state_on_missing() -> None:
    values = [1.0, 2.0, 3.0, np.nan, 5.0]
    actual = (
        matrix_smoothed_moving_average(
            panel_value_from_long(_single_instrument_frame(values)),
            3,
            1,
            min_periods=1,
        )
        .to_long(value_name="value")["value"]
        .to_numpy(dtype=np.float64)
    )

    # Seeded at index 0 with 1.0, then alpha = 1/3.  The NaN row emits NaN and
    # leaves the state untouched, so index 4 recurses from the index-2 state
    # rather than from a NaN-poisoned one.
    expected_2 = (1.0 * 2 + 2.0) / 3.0
    expected_2 = (expected_2 * 2 + 3.0) / 3.0
    assert actual[0] == pytest.approx(1.0)
    assert actual[1] == pytest.approx((1.0 * 2 + 2.0) / 3.0)
    assert actual[2] == pytest.approx(expected_2)
    assert np.isnan(actual[3])
    assert actual[4] == pytest.approx((expected_2 * 2 + 5.0) / 3.0)


@pytest.mark.parametrize(
    ("window", "numerator"),
    [(6, 2), (7, 1), (20, 3)],
)
def test_matrix_ewm_adjusted_matches_pandas_adjusted_ewm(window: int, numerator: int) -> None:
    """The compatibility variant must reproduce pandas/DolphinDB adjusted EWM."""
    rng = np.random.default_rng(7)
    values = list(np.round(20.0 + rng.normal(size=35).cumsum(), 4))

    actual = matrix_ewm_adjusted(
        panel_value_from_long(_single_instrument_frame(values)),
        window,
        numerator,
        min_periods=1,
    ).to_long(value_name="value")["value"]

    expected = pd.Series(values).ewm(alpha=numerator / window, adjust=True).mean()
    np.testing.assert_allclose(
        actual.to_numpy(dtype=np.float64),
        expected.to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=1e-12,
    )


def test_adjusted_variant_differs_from_canonical_in_the_warm_up() -> None:
    """Guard the reason the variant exists: the two are not interchangeable."""
    rng = np.random.default_rng(0)
    values = list(np.round(100.0 + rng.normal(size=40).cumsum(), 4))
    panel = panel_value_from_long(_single_instrument_frame(values))

    canonical = matrix_smoothed_moving_average(panel, 6, 2, min_periods=1).values
    adjusted = matrix_ewm_adjusted(panel, 6, 2, min_periods=1).values

    both_finite = np.isfinite(canonical) & np.isfinite(adjusted)
    head = np.abs(canonical - adjusted)[both_finite][:5]
    tail = np.abs(canonical - adjusted)[both_finite][-5:]
    assert head.max() > 1e-3, "warm-up divergence is the documented reason for the variant"
    assert tail.max() < 1e-3, "the two conventions converge once the recursion matures"


def test_matrix_smoothed_moving_average_is_per_instrument() -> None:
    frame = pd.DataFrame(
        {
            "datetime": list(pd.date_range("2024-01-01", periods=4)) * 2,
            "instrument": ["AAA"] * 4 + ["BBB"] * 4,
            "value": [1.0, 2.0, 3.0, 4.0, 100.0, 200.0, 300.0, 400.0],
        }
    )
    out = matrix_smoothed_moving_average(panel_value_from_long(frame), 2, 1, min_periods=1).to_long(
        value_name="value"
    )

    aaa = out[out["instrument"] == "AAA"]["value"].to_numpy(dtype=np.float64)
    bbb = out[out["instrument"] == "BBB"]["value"].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(bbb[np.isfinite(bbb)], aaa[np.isfinite(aaa)] * 100.0, atol=1e-12)


def test_matrix_ewm_adjusted_matches_pandas_at_missing_rows() -> None:
    """The source-compatibility variant reproduces pandas' complete NaN mask."""
    values = [1.0, 2.0, np.nan, 4.0, np.nan, np.nan, 7.0, 8.0]
    actual = (
        matrix_ewm_adjusted(
            panel_value_from_long(_single_instrument_frame(values)),
            3,
            1,
            min_periods=1,
        )
        .to_long(value_name="value")["value"]
        .to_numpy(dtype=np.float64)
    )

    reference = pd.Series(values).ewm(alpha=1 / 3, adjust=True).mean().to_numpy(dtype=np.float64)
    observed = np.isfinite(values)

    np.testing.assert_allclose(actual, reference, rtol=0.0, atol=1e-12)
    assert np.isfinite(actual[~observed]).all()


def test_the_two_sma_kernels_pin_different_ignore_na_conventions() -> None:
    """Canonical follows run-wide missing policy; the variant follows the source.

    The source (`function_lib`, DolphinDB) computes on series that have no
    missing bars at all, so it never states how weights should decay across a
    gap -- pandas' ``ignore_na=False`` default there is incidental.  Canonical
    therefore follows the house rule that a missing observation does not advance
    the recursion (same as :func:`matrix_wilder_rma`), while the compatibility
    variant reproduces the source's pandas defaults bit-for-bit.

    Without this test the asymmetry reads as an oversight.
    """
    values = [1.0, 2.0, np.nan, np.nan, 4.0, 5.0, np.nan, 7.0, 8.0, 9.0]
    panel = panel_value_from_long(_single_instrument_frame(values))
    observed = np.isfinite(values)
    series = pd.Series(values)
    alpha = 1 / 3

    canonical = (
        matrix_smoothed_moving_average(panel, 3, 1, min_periods=1)
        .to_long(value_name="value")["value"]
        .to_numpy(dtype=np.float64)
    )
    adjusted = (
        matrix_ewm_adjusted(panel, 3, 1, min_periods=1)
        .to_long(value_name="value")["value"]
        .to_numpy(dtype=np.float64)
    )

    np.testing.assert_allclose(
        canonical[observed],
        series.ewm(alpha=alpha, adjust=False, ignore_na=True).mean().to_numpy()[observed],
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        adjusted[observed],
        series.ewm(alpha=alpha, adjust=True, ignore_na=False).mean().to_numpy()[observed],
        rtol=0.0,
        atol=1e-12,
    )
    # And the conventions they do *not* follow must stay distinguishable.
    assert not np.allclose(
        canonical[observed],
        series.ewm(alpha=alpha, adjust=False, ignore_na=False).mean().to_numpy()[observed],
    )
    assert not np.allclose(
        adjusted[observed],
        series.ewm(alpha=alpha, adjust=True, ignore_na=True).mean().to_numpy()[observed],
    )


@pytest.mark.parametrize("min_periods", [1, 2, 3])
def test_both_sma_kernels_honour_min_periods(min_periods: int) -> None:
    """Both variants apply the configured warm-up gate on a gap-free series."""
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    panel = panel_value_from_long(_single_instrument_frame(values))

    canonical = (
        matrix_smoothed_moving_average(panel, 3, 1, min_periods=min_periods)
        .to_long(value_name="value")["value"]
        .to_numpy(dtype=np.float64)
    )
    adjusted = (
        matrix_ewm_adjusted(panel, 3, 1, min_periods=min_periods)
        .to_long(value_name="value")["value"]
        .to_numpy(dtype=np.float64)
    )

    # A window of 3 over a gap-free series reaches `k` valid observations at
    # index k-1, so exactly `min_periods - 1` leading rows are withheld.
    withheld = min_periods - 1
    assert np.isnan(canonical[:withheld]).all()
    assert np.isnan(adjusted[:withheld]).all()
    assert np.isfinite(canonical[withheld:]).all()
    assert np.isfinite(adjusted[withheld:]).all()


def test_adjusted_ewm_min_periods_eligibility_is_cumulative_across_long_gaps() -> None:
    """A qualified pandas EWM remains eligible even after a window-sized gap."""
    values = [1.0, 2.0, 3.0, np.nan, np.nan, np.nan, np.nan, 8.0]
    actual = (
        matrix_ewm_adjusted(
            panel_value_from_long(_single_instrument_frame(values)),
            3,
            1,
            min_periods=3,
        )
        .to_long(value_name="value")["value"]
        .to_numpy(dtype=np.float64)
    )
    reference = (
        pd.Series(values)
        .ewm(alpha=1 / 3, adjust=True, ignore_na=False, min_periods=3)
        .mean()
        .to_numpy(dtype=np.float64)
    )

    np.testing.assert_allclose(actual, reference, rtol=0.0, atol=1e-12, equal_nan=True)
    assert np.isfinite(actual[3:]).all()


def test_adjusted_variant_retains_state_across_rows_withheld_by_min_periods() -> None:
    """Gating output must not change the recursion itself."""
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    panel = panel_value_from_long(_single_instrument_frame(values))

    lenient = (
        matrix_ewm_adjusted(panel, 3, 1, min_periods=1)
        .to_long(value_name="value")["value"]
        .to_numpy(dtype=np.float64)
    )
    strict = (
        matrix_ewm_adjusted(panel, 3, 1, min_periods=3)
        .to_long(value_name="value")["value"]
        .to_numpy(dtype=np.float64)
    )

    assert np.isnan(strict[:2]).all()
    np.testing.assert_allclose(strict[2:], lenient[2:], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("window", [2, 5, 17])
def test_matrix_linear_decay_matches_alphaloop_on_finite_values(window: int) -> None:
    rng = np.random.default_rng(37)
    values = np.round(50.0 + rng.normal(size=80).cumsum(), 6)
    panel = panel_value_from_long(_single_instrument_frame(values.tolist()))

    actual = (
        matrix_linear_decay(panel, window, min_periods=1)
        .to_long(value_name="value")["value"]
        .to_numpy(dtype=np.float64)
    )
    source_weights = np.arange(1, window + 1, dtype=np.float64)
    source_weights /= source_weights.sum()
    expected = (
        pd.Series(values)
        .rolling(window, min_periods=1)
        .apply(lambda frame: np.sum(frame * source_weights[: len(frame)]), raw=True)
        .to_numpy(dtype=np.float64)
    )

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_matrix_linear_decay_pins_partial_window_denominator() -> None:
    panel = panel_value_from_long(_single_instrument_frame([1.0, 2.0, 3.0, 4.0, 5.0]))

    actual = matrix_linear_decay(panel, 5, min_periods=1).values[0]

    np.testing.assert_allclose(
        actual,
        [1.0 / 15.0, 5.0 / 15.0, 14.0 / 15.0, 30.0 / 15.0, 55.0 / 15.0],
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize("min_periods", [1, 3, 5])
def test_matrix_linear_decay_applies_run_wide_missing_policy(min_periods: int) -> None:
    values = np.array([1.0, np.nan, 3.0, 4.0, np.nan, 6.0, 7.0], dtype=np.float64)
    window = 5
    full_weight = float(window * (window + 1)) / 2.0
    expected: list[float] = []
    for end in range(len(values)):
        start = max(0, end - window + 1)
        frame = values[start : end + 1]
        weights = np.arange(1, len(frame) + 1, dtype=np.float64)
        valid = np.isfinite(frame)
        if np.count_nonzero(valid) < min_periods:
            expected.append(float("nan"))
            continue
        denominator = full_weight - np.sum(weights[~valid])
        expected.append(float(np.sum(frame[valid] * weights[valid]) / denominator))

    actual = (
        matrix_linear_decay(
            panel_value_from_long(_single_instrument_frame(values.tolist())),
            window,
            min_periods=min_periods,
        )
        .to_long(value_name="value")["value"]
        .to_numpy(dtype=np.float64)
    )

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12, equal_nan=True)


def test_matrix_linear_decay_recurrence_stays_stable_on_long_history() -> None:
    window = 19
    values = 1.0e8 + np.sin(np.arange(5000, dtype=np.float64) / 13.0)
    panel = panel_value_from_long(_single_instrument_frame(values.tolist()))

    actual = matrix_linear_decay(panel, window, min_periods=window).values[0]
    weights = np.arange(1, window + 1, dtype=np.float64)
    weights /= weights.sum()
    expected = (
        pd.Series(values)
        .rolling(window, min_periods=window)
        .apply(lambda frame: np.sum(frame * weights), raw=True)
        .to_numpy(dtype=np.float64)
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-15, atol=1e-7, equal_nan=True)


@pytest.mark.parametrize("operation", ["beta", "residual"])
def test_matrix_pair_regression_matches_rolling_lstsq(operation: str) -> None:
    independent = np.asarray([1.0, 2.0, 4.0, np.nan, 8.0, 16.0])
    dependent = np.asarray([5.0, 7.0, 11.0, 99.0, 19.0, 35.0])
    frame = _single_instrument_frame(dependent.tolist()).rename(columns={"value": "dependent"})
    frame["independent"] = independent
    panels = panel_values_from_long(frame, value_columns=["dependent", "independent"])
    actual = matrix_pair_regression(
        panels["dependent"],
        panels["independent"],
        3,
        min_periods=2,
        operation=operation,
    ).values[0]

    expected = np.full(len(frame), np.nan)
    for end in range(len(frame)):
        start = max(0, end - 2)
        y = dependent[start : end + 1]
        x = independent[start : end + 1]
        valid = np.isfinite(y) & np.isfinite(x)
        if np.count_nonzero(valid) < 2 or np.ptp(x[valid]) == 0:
            continue
        slope, intercept = np.linalg.lstsq(
            np.column_stack([x[valid], np.ones(np.count_nonzero(valid))]),
            y[valid],
            rcond=None,
        )[0]
        if operation == "beta":
            expected[end] = slope
        elif np.isfinite(y[-1]) and np.isfinite(x[-1]):
            expected[end] = y[-1] - (slope * x[-1] + intercept)

    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13, equal_nan=True)


@pytest.mark.parametrize("operation", ["beta", "rsquare", "residual"])
def test_matrix_sequence_regression_uses_within_window_ordinals(operation: str) -> None:
    values = 3.0 + 2.0 * np.arange(1.0, 8.0)
    actual = matrix_sequence_regression(
        panel_value_from_long(_single_instrument_frame(values.tolist())),
        4,
        min_periods=2,
        operation=operation,
    ).values[0]

    expected = np.full(values.shape, np.nan)
    expected[1:] = {"beta": 2.0, "rsquare": 1.0, "residual": 0.0}[operation]
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13, equal_nan=True)


def test_matrix_sequence_rsquare_masks_qlib_near_constant_windows() -> None:
    values = np.asarray([1.0, 1.0 + 1e-5, 1.0 + 2e-5, 1.0 + 1e-4])
    actual = matrix_sequence_regression(
        panel_value_from_long(_single_instrument_frame(values.tolist())),
        3,
        min_periods=2,
        operation="rsquare",
    ).values[0]

    assert np.isnan(actual[1])
    assert np.isnan(actual[2])
    assert np.isfinite(actual[3])
