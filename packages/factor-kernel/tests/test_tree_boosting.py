from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.factors.tree_boosting import (
    _select_one_standard_error_candidate,
    fit_tree_preprocessor,
    fit_xgboost_with_walk_forward,
)


def _synthetic_panel(
    *, periods: int = 76, instruments: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    rng = np.random.default_rng(23)
    calendar = pd.bdate_range("2020-01-01", periods=periods)
    dates = np.repeat(calendar.to_numpy(), instruments)
    values = rng.normal(size=(len(dates), 5)).astype(np.float32)
    target = np.where(
        (values[:, 0] > 0.0) & (values[:, 1] > 0.0),
        2.0,
        np.where(values[:, 0] < -0.5, -1.5, 0.0),
    )
    target += rng.normal(0.0, 0.08, len(target))
    return values, target, dates, calendar


def _fit(values: np.ndarray, target: np.ndarray, dates: np.ndarray, calendar: pd.DatetimeIndex):
    return fit_xgboost_with_walk_forward(
        values,
        target,
        dates,
        tuple(f"f{index}" for index in range(values.shape[1])),
        validation_start=calendar[48],
        validation_end=calendar[67],
        prediction_start=calendar[68],
        parameter_candidates=[
            {
                "candidate_id": "shallow",
                "max_depth": 2,
                "eta": 0.1,
                "min_child_weight": 5,
                "subsample": 0.9,
                "colsample_bytree": 0.8,
                "reg_lambda": 5.0,
                "reg_alpha": 0.0,
            },
            {
                "candidate_id": "deeper",
                "max_depth": 3,
                "eta": 0.1,
                "min_child_weight": 3,
                "subsample": 0.9,
                "colsample_bytree": 1.0,
                "reg_lambda": 2.0,
                "reg_alpha": 0.0,
            },
        ],
        n_splits=2,
        purge_dates=2,
        min_train_dates=30,
        min_factor_coverage=0.2,
        min_rankic_observations=5,
        num_boost_round=80,
        early_stopping_rounds=10,
        device="cpu",
        nthread=1,
        seed=7,
    )


def test_tree_preprocessor_supports_neutral_and_native_missing() -> None:
    values = np.array([[1.0, np.nan, np.nan], [2.0, 3.0, np.nan], [3.0, np.nan, np.nan]])

    neutral = fit_tree_preprocessor(values, missing_policy="neutral", min_coverage=0.3)
    native = fit_tree_preprocessor(values, missing_policy="native", min_coverage=0.3)

    np.testing.assert_array_equal(neutral.active_indices, [0, 1])
    assert neutral.transform(values)[0, 1] == 0.0
    assert np.isnan(native.transform(values)[0, 1])


def test_xgboost_learns_nonlinear_signal_and_ignores_future_targets() -> None:
    pytest.importorskip("xgboost")
    values, target, dates, calendar = _synthetic_panel()
    first = _fit(values, target, dates, calendar)
    changed = target.copy()
    changed[dates >= calendar[68].to_datetime64()] += 10_000.0
    second = _fit(values, changed, dates, calendar)

    assert first.model.train_end == calendar[65]
    assert first.model.latest_usable_label_date < calendar[68]
    assert first.model.candidate_id == second.model.candidate_id
    assert first.model.num_boost_round == second.model.num_boost_round
    np.testing.assert_allclose(
        first.model.predict(values[-40:]),
        second.model.predict(values[-40:]),
        atol=1.0e-7,
    )
    assert len(first.cv_results) == 4
    assert set(first.cv_results["candidate_id"]) == {"shallow", "deeper"}
    assert first.model.used_feature_count >= 1
    assert first.model.predict(values[-20:]).shape == (20,)


def test_importance_includes_unused_and_ineligible_factors() -> None:
    pytest.importorskip("xgboost")
    values, target, dates, calendar = _synthetic_panel()
    values[:, 4] = np.nan
    result = _fit(values, target, dates, calendar)

    importance = result.model.importance_frame()

    assert list(importance["factor_id"]) == ["f0", "f1", "f2", "f3", "f4"]
    assert not bool(importance.loc[importance["factor_id"] == "f4", "eligible"].iloc[0])
    assert importance.loc[~importance["used"], "total_gain"].eq(0.0).all()
    assert set(result.fold_importance["fold"]) == {0, 1}


def test_one_standard_error_selection_uses_complexity_not_config_order() -> None:
    cv_results = pd.DataFrame(
        [
            {
                "candidate_id": "deep_first",
                "candidate_order": 0,
                "mean_rankic": 0.101,
                "rankic_standard_error": 0.01,
                "tree_leaf_capacity": 16.0,
                "tree_depth": 4.0,
                "median_num_boost_round": 20.0,
            },
            {
                "candidate_id": "shallow_last",
                "candidate_order": 1,
                "mean_rankic": 0.100,
                "rankic_standard_error": 0.01,
                "tree_leaf_capacity": 4.0,
                "tree_depth": 2.0,
                "median_num_boost_round": 80.0,
            },
        ]
    )

    assert _select_one_standard_error_candidate(cv_results) == "shallow_last"


def test_xgboost_rejects_protected_candidate_parameters() -> None:
    pytest.importorskip("xgboost")
    values, target, dates, calendar = _synthetic_panel()
    with pytest.raises(ValueError, match="protected parameters"):
        fit_xgboost_with_walk_forward(
            values,
            target,
            dates,
            ("a", "b", "c", "d", "e"),
            validation_start=calendar[48],
            validation_end=calendar[67],
            prediction_start=calendar[68],
            parameter_candidates=[{"candidate_id": "bad", "booster": "gblinear"}],
            n_splits=2,
            min_train_dates=20,
            num_boost_round=2,
            early_stopping_rounds=1,
        )
