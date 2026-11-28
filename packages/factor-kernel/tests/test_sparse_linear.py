from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.factors.sparse_linear import (
    build_purged_walk_forward_splits,
    fit_lasso_preprocessor,
    fit_lasso_with_walk_forward,
)


def _panel_dates(periods: int = 80, instruments: int = 12) -> np.ndarray:
    calendar = pd.bdate_range("2020-01-01", periods=periods)
    return np.repeat(calendar.to_numpy(), instruments)


def test_walk_forward_split_keeps_whole_dates_and_purges_trading_dates() -> None:
    dates = _panel_dates(periods=40, instruments=3)
    calendar = pd.DatetimeIndex(pd.unique(dates)).sort_values()

    splits = build_purged_walk_forward_splits(
        dates,
        validation_start=calendar[24],
        validation_end=calendar[-1],
        n_splits=2,
        purge_dates=2,
        min_train_dates=10,
    )

    assert len(splits) == 2
    for split in splits:
        train_dates = pd.DatetimeIndex(pd.unique(dates[split.train_indices]))
        validation_dates = pd.DatetimeIndex(pd.unique(dates[split.validation_indices]))
        assert train_dates[-1] < validation_dates[0]
        assert tuple(calendar[calendar < validation_dates[0]][-2:]) == split.purged_dates
        assert not set(train_dates).intersection(validation_dates)
        for date in validation_dates:
            assert np.count_nonzero(dates[split.validation_indices] == date) == 3


def test_lasso_preprocessor_filters_sparse_and_constant_columns() -> None:
    values = np.array(
        [
            [1.0, 1.0, np.nan],
            [2.0, 1.0, np.nan],
            [3.0, 1.0, 4.0],
            [4.0, 1.0, np.nan],
        ]
    )

    preprocessor = fit_lasso_preprocessor(values, min_coverage=0.5, min_std=1.0e-6)

    np.testing.assert_array_equal(preprocessor.active_indices, [0])
    transformed = preprocessor.transform([[5.0, 1.0, np.nan]])
    assert transformed.shape == (1, 1)
    assert transformed[0, 0] > 0.0


def test_lasso_rejects_native_missing_policy() -> None:
    values = np.array([[1.0, np.nan], [2.0, 3.0]])

    with pytest.raises(ValueError, match="only supports 'neutral'"):
        fit_lasso_preprocessor(values, missing_policy="native")


def test_lasso_recovers_sparse_signal_and_does_not_use_future_targets() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(7)
    dates = _panel_dates()
    calendar = pd.DatetimeIndex(pd.unique(dates)).sort_values()
    values = rng.normal(size=(len(dates), 5))
    target = 1.8 * values[:, 0] - 1.2 * values[:, 1] + rng.normal(0.0, 0.08, len(dates))
    prediction_start = calendar[72]
    common = {
        "validation_start": calendar[52],
        "validation_end": calendar[71],
        "prediction_start": prediction_start,
        "n_splits": 2,
        "purge_dates": 2,
        "min_train_dates": 30,
        "n_alphas": 12,
        "alpha_min_ratio": 1.0e-3,
        "min_factor_coverage": 0.5,
        "min_rankic_observations": 5,
        "max_iter": 20_000,
        "tol": 1.0e-8,
    }

    first = fit_lasso_with_walk_forward(
        values,
        target,
        dates,
        tuple(f"f{index}" for index in range(values.shape[1])),
        **common,
    )
    changed = target.copy()
    changed[dates >= prediction_start.to_datetime64()] += 10_000.0
    second = fit_lasso_with_walk_forward(
        values,
        changed,
        dates,
        tuple(f"f{index}" for index in range(values.shape[1])),
        **common,
    )

    assert first.model.coefficients[0] > 0.0
    assert first.model.coefficients[1] < 0.0
    assert first.model.train_end == calendar[69]
    assert first.model.latest_usable_label_date < prediction_start
    np.testing.assert_allclose(first.model.coefficients, second.model.coefficients, atol=1.0e-12)
    assert first.model.alpha_ratio == second.model.alpha_ratio
    assert set(first.cv_results["fold"]) == {0, 1}
    assert len(first.cv_results) == 24


def test_prediction_uses_saved_training_statistics() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(11)
    dates = _panel_dates()
    calendar = pd.DatetimeIndex(pd.unique(dates)).sort_values()
    values = rng.normal(size=(len(dates), 3))
    target = values[:, 0] + rng.normal(0.0, 0.05, len(dates))
    result = fit_lasso_with_walk_forward(
        values,
        target,
        dates,
        ("a", "b", "c"),
        validation_start=calendar[50],
        validation_end=calendar[69],
        prediction_start=calendar[70],
        n_splits=2,
        purge_dates=2,
        min_train_dates=30,
        n_alphas=8,
        min_rankic_observations=5,
    )

    row = values[[0]]
    transformed = result.model.preprocessor.transform(row)
    expected = (
        transformed @ result.model.coefficients[result.model.preprocessor.active_indices]
        + result.model.intercept
    )
    np.testing.assert_allclose(result.model.predict(row), expected)
