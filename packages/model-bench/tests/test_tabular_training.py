"""Tests for estimator-based tabular training."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model_bench.core.context import build_run_context
from model_bench.core.stages import run_stage
from model_bench.training.config import resolve_train_defaults, validate_train_config
from model_bench.training.tabular_pipeline import (
    QLIB_CS_RANK_SCALE,
    TabularFeatureTransformer,
    _fit_estimator,
    build_tabular_estimator,
    prepare_training_target,
)


def test_tabular_defaults_do_not_inject_pytorch_training_contract() -> None:
    resolved = resolve_train_defaults(
        {
            "train": {
                "enabled": True,
                "backend": "tabular",
                "model": {"name": "ridge"},
            }
        }
    )

    train_cfg = resolved["train"]
    assert train_cfg["model"]["family"] == "tabular"
    assert train_cfg["primary_metric"] == "ic"
    assert train_cfg["tabular"]["input_mode"] == "last_step"
    assert train_cfg["tabular"]["target_transform"] == "raw_return"
    assert train_cfg["tabular"]["target_horizons"] is None
    assert "loss" not in train_cfg
    assert "optimizer" not in train_cfg
    assert "scheduler" not in train_cfg
    assert "max_epochs" not in train_cfg


def test_tabular_validation_rejects_pytorch_family() -> None:
    resolved = resolve_train_defaults(
        {
            "train": {
                "enabled": True,
                "backend": "tabular",
                "model": {"name": "ridge", "family": "window_seq"},
            },
            "outputs": {"dataset_path": "/tmp/dataset.npz"},
        }
    )

    with pytest.raises(ValueError, match="family='tabular'"):
        validate_train_config(resolved)


def test_tabular_validation_requires_ranking_task_type_for_ranker() -> None:
    resolved = resolve_train_defaults(
        {
            "train": {
                "enabled": True,
                "backend": "tabular",
                "model": {
                    "name": "lightgbm_ranker",
                    "family": "tabular",
                    "task_type": "regression",
                },
                "tabular": {"target_transform": "relevance_bucket"},
            },
            "outputs": {"dataset_path": "/tmp/dataset.npz"},
        }
    )

    with pytest.raises(ValueError, match="task_type='ranking'"):
        validate_train_config(resolved)


def test_feature_transformer_uses_train_only_medians() -> None:
    train = np.array(
        [
            [[1.0, np.nan], [2.0, 5.0]],
            [[2.0, 7.0], [4.0, np.nan]],
        ]
    )
    valid = np.array([[[9.0, 9.0], [np.nan, 100.0]]])
    transformer = TabularFeatureTransformer("last_step", "median")

    transformed_train = transformer.fit_transform(train)
    transformed_valid = transformer.transform(valid)

    np.testing.assert_allclose(transformer.fill_values, [3.0, 5.0])
    np.testing.assert_allclose(transformed_train, [[2.0, 5.0], [4.0, 5.0]])
    np.testing.assert_allclose(transformed_valid, [[3.0, 100.0]])


def test_feature_transformer_can_flatten_the_full_window() -> None:
    values = np.arange(12, dtype=np.float64).reshape(2, 2, 3)
    transformer = TabularFeatureTransformer("flatten", "raise")

    np.testing.assert_array_equal(
        transformer.fit_transform(values),
        values.reshape(2, 6),
    )


def test_cross_section_rank_target_is_date_local_and_date_weighted() -> None:
    prepared = prepare_training_target(
        target=np.array([1.0, 3.0, 2.0, 10.0, 20.0]),
        datetimes=np.array(["2020-01-01"] * 3 + ["2020-01-02"] * 2),
        target_transform="cross_section_rank",
        rank_bins=10,
        date_equal_weight=True,
        ranking=False,
    )

    np.testing.assert_array_equal(prepared.row_indices, np.arange(5))
    np.testing.assert_allclose(prepared.values, [0.0, 1.0, 0.5, 0.0, 1.0])
    np.testing.assert_allclose(
        prepared.sample_weight,
        [5.0 / 6.0] * 3 + [5.0 / 4.0] * 2,
    )
    assert prepared.group_sizes is None


def test_relevance_bucket_target_sorts_rows_into_datetime_queries() -> None:
    prepared = prepare_training_target(
        target=np.array([3.0, 1.0, 1.0, 2.0]),
        datetimes=np.array(["2020-01-02", "2020-01-01", "2020-01-02", "2020-01-01"]),
        target_transform="relevance_bucket",
        rank_bins=10,
        date_equal_weight=False,
        ranking=True,
    )

    np.testing.assert_array_equal(prepared.row_indices, [1, 3, 0, 2])
    np.testing.assert_array_equal(prepared.values, [0, 9, 9, 0])
    assert prepared.values.dtype == np.int32
    assert prepared.group_sizes == [2, 2]
    assert prepared.sample_weight is None


def test_xgboost_estimator_factory_uses_runtime_controls() -> None:
    pytest.importorskip("xgboost")

    estimator = build_tabular_estimator(
        "xgboost",
        params={"n_estimators": 2, "max_depth": 1},
        seed=7,
        n_jobs=3,
    )

    assert estimator.n_estimators == 2
    assert estimator.random_state == 7
    assert estimator.n_jobs == 3


def test_lightgbm_ranker_factory_uses_lambdarank() -> None:
    pytest.importorskip("lightgbm")

    estimator = build_tabular_estimator(
        "lightgbm_ranker",
        params={"n_estimators": 2},
        seed=7,
        n_jobs=3,
    )

    assert estimator.objective == "lambdarank"
    assert estimator.n_estimators == 2
    assert estimator.random_state == 7
    assert estimator.n_jobs == 3


def test_lightgbm_ranker_fits_prepared_datetime_groups() -> None:
    pytest.importorskip("lightgbm")
    features = np.array(
        [[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]],
        dtype=np.float64,
    )
    prepared = prepare_training_target(
        target=np.array([0.1, 0.2, -0.1, 0.3]),
        datetimes=np.array(["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02"]),
        target_transform="relevance_bucket",
        rank_bins=2,
        date_equal_weight=False,
        ranking=True,
    )
    estimator = build_tabular_estimator(
        "lightgbm_ranker",
        params={
            "n_estimators": 2,
            "num_leaves": 3,
            "min_child_samples": 1,
            "verbosity": -1,
        },
        seed=7,
        n_jobs=1,
    )

    _fit_estimator(estimator, features, prepared)

    assert estimator.fitted_
    assert estimator.n_features_in_ == 2


def test_estimator_factory_rejects_unknown_model_before_fit() -> None:
    with pytest.raises(ValueError, match="Unsupported tabular model"):
        build_tabular_estimator("xgboosst", params={}, seed=7, n_jobs=1)


def test_tabular_pipeline_writes_standard_predictions_and_model_bundle(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(7)
    sample_count = 36
    values = rng.normal(size=(sample_count, 3, 4)).astype(np.float32)
    targets = np.column_stack(
        [
            0.7 * values[:, -1, 0] - 0.2 * values[:, -1, 1],
            -0.5 * values[:, -1, 2] + 0.1,
        ]
    ).astype(np.float32)
    splits = np.array(["train"] * 20 + ["valid"] * 8 + ["test"] * 8)
    dataset_path = tmp_path / "dataset.npz"
    np.savez(
        dataset_path,
        X=values,
        y=targets,
        split=splits,
        instrument=np.array([f"stock_{idx % 4}" for idx in range(sample_count)]),
        datetime=np.array(pd.date_range("2020-01-01", periods=sample_count).astype(str)),
        feature_cols=np.array(["f0", "f1", "f2", "f3"]),
        label_cols=np.array(["label_1d", "label_5d"]),
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text("{}\n", encoding="utf-8")
    config = {
        "experiment": {"name": "tabular_test"},
        "runtime": {
            "config_path": str(config_path),
            "config_digest": "a" * 40,
            "log_level": "INFO",
            "seed": 7,
            "stage": "train",
        },
        "artifacts": {"root_dir": str(tmp_path / "artifacts"), "run_name": "test"},
        "outputs": {"dataset_path": str(dataset_path)},
        "train": {
            "enabled": True,
            "backend": "tabular",
            "model": {
                "name": "ridge",
                "family": "tabular",
                "task_type": "regression",
                "params": {"alpha": 0.1},
            },
            "metric": {"names": ["mse", "mae"]},
            "primary_metric": "mse",
            "tabular": {
                "input_mode": "last_step",
                "missing_policy": "median",
                "target_horizons": ["1d"],
                "n_jobs": 1,
            },
        },
    }
    ctx = build_run_context(config)

    summary = run_stage("train", ctx)

    assert summary["backend"] == "tabular"
    assert summary["model_name"] == "ridge"
    assert "loss" not in summary
    assert "best_epoch" not in summary
    assert Path(summary["model_artifact_path"]).is_file()
    assert Path(summary["model_contract_path"]).is_file()
    with Path(summary["model_artifact_path"]).open("rb") as stream:
        bundle = pickle.load(stream)
    assert bundle["schema_version"] == "tabular_model_bundle_v2"
    assert bundle["label_cols"] == ["label_1d"]
    assert len(bundle["estimators"]) == 1

    valid = pd.read_parquet(summary["val_prediction_path"])
    test = pd.read_parquet(summary["test_prediction_path"])
    assert set(valid["horizon"]) == {"1d"}
    assert set(test["horizon"]) == {"1d"}
    assert len(valid) == 8
    assert len(test) == 8


def test_lightgbm_alphaloop_factory_is_explicit_and_low_level() -> None:
    pytest.importorskip("lightgbm")

    estimator = build_tabular_estimator(
        "LightGBM_alphaloop",
        params={
            "num_boost_round": 3,
            "early_stopping_round": 1,
            "num_threads": 1,
            "num_leaves": 3,
            "min_child_samples": 1,
        },
        seed=7,
        n_jobs=3,
    )

    assert estimator.objective == "mse"
    assert estimator.n_estimators == 3
    assert estimator.early_stopping_rounds == 1
    assert estimator.params["num_threads"] == 1

    features = np.array(
        [[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]],
        dtype=np.float64,
    )
    estimator.fit(
        features,
        np.array([0.0, 0.5, 0.0, 0.5]),
        eval_set=[(features, np.array([0.0, 0.5, 0.0, 0.5]))],
    )
    assert estimator.fitted_
    assert estimator.booster_ is not None


def test_alphaloop_feature_rank_is_centered_per_date() -> None:
    transformer = TabularFeatureTransformer(
        "last_step",
        "native",
        cross_section_rank=True,
    )
    values = np.array(
        [[[1.0], [2.0]], [[2.0], [1.0]], [[3.0], [4.0]], [[4.0], [3.0]]],
        dtype=np.float64,
    )
    dates = np.array(["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02"])
    np.testing.assert_allclose(
        transformer.fit_transform(values, datetimes=dates).ravel(),
        [QLIB_CS_RANK_SCALE / 2.0, 0.0, QLIB_CS_RANK_SCALE / 2.0, 0.0],
    )


def test_alphaloop_feature_rank_matches_qlib_inf_processing() -> None:
    transformer = TabularFeatureTransformer("last_step", "native", cross_section_rank=True)
    values = np.array(
        [[[1.0, 2.0]], [[np.inf, 5.0]], [[np.nan, 7.0]]],
        dtype=np.float64,
    )
    dates = np.array(["2020-01-01"] * 3)

    transformed = transformer.fit_transform(values, datetimes=dates)
    expected = np.array(
        [
            [1.0, 1.0 / 3.0],
            [2.0 / 3.0, 2.0 / 3.0],
            [1.0 / 3.0, 1.0],
        ]
    )
    expected = (expected - 0.5) * QLIB_CS_RANK_SCALE
    np.testing.assert_allclose(transformed, expected)


def test_feature_preprocess_steps_are_independently_selectable() -> None:
    transformer = TabularFeatureTransformer(
        "last_step",
        "native",
        feature_preprocess={
            "fillna": {"enabled": True, "value": 0.0},
            "process_inf": {"enabled": True, "method": "constant", "fallback_value": 0.0},
            "cross_section_rank": {"enabled": False},
        },
    )
    values = np.array([[[np.nan]], [[np.inf]], [[2.0]]], dtype=np.float64)
    transformed = transformer.fit_transform(
        values,
        datetimes=np.array(["2020-01-01"] * 3),
    )
    np.testing.assert_allclose(transformed.ravel(), [0.0, 0.0, 2.0])


def test_centered_target_rank_can_match_alphaloop_runner_scale() -> None:
    prepared = prepare_training_target(
        target=np.array([1.0, 3.0, 2.0]),
        datetimes=np.array(["2020-01-01"] * 3),
        target_transform="centered_cross_section_rank",
        target_rank_scale=1.0,
        rank_bins=10,
        date_equal_weight=False,
        ranking=False,
    )

    np.testing.assert_allclose(
        prepared.values,
        np.array([1.0 / 3.0, 1.0, 2.0 / 3.0]) - 0.5,
    )


def test_alphaloop_target_rank_uses_qlib_scale() -> None:
    prepared = prepare_training_target(
        target=np.array([1.0, 3.0, 2.0]),
        datetimes=np.array(["2020-01-01"] * 3),
        target_transform="alphaloop_cs_rank",
        rank_bins=10,
        date_equal_weight=False,
        ranking=False,
    )

    np.testing.assert_allclose(
        prepared.values,
        np.array([1.0 / 3.0, 1.0, 2.0 / 3.0]) * QLIB_CS_RANK_SCALE - 0.5 * QLIB_CS_RANK_SCALE,
    )


def _tabular_train_config(model_name: str, **tabular: object) -> dict:
    return {
        "train": {
            "enabled": True,
            "backend": "tabular",
            "model": {"name": model_name},
            "tabular": dict(tabular),
        },
        "outputs": {"dataset_path": "/tmp/dataset.npz"},
    }


def test_alphaloop_requires_explicit_target_transform() -> None:
    """A missing target_transform must fail, not silently land on the Qlib 3.46 scale."""
    resolved = resolve_train_defaults(
        _tabular_train_config("lightgbm_alphaloop", feature_preprocess={})
    )

    assert "target_transform" not in resolved["train"]["tabular"]
    with pytest.raises(ValueError, match="explicit train.tabular.target_transform"):
        validate_train_config(resolved)


@pytest.mark.parametrize(
    "transform",
    ["centered_cross_section_rank", "alphaloop_cs_rank", " Centered_Cross_Section_Rank "],
)
def test_rank_target_transform_requires_explicit_scale(transform: str) -> None:
    """Spelling variants must not pick up the inert 1.0 default before validation lowercases."""
    resolved = resolve_train_defaults(
        _tabular_train_config(
            "lightgbm_alphaloop", feature_preprocess={}, target_transform=transform
        )
    )

    assert "target_rank_scale" not in resolved["train"]["tabular"]
    with pytest.raises(ValueError, match="explicit train.tabular.target_rank_scale"):
        validate_train_config(resolved)

    explicit = resolve_train_defaults(
        _tabular_train_config(
            "lightgbm_alphaloop",
            feature_preprocess={},
            target_transform=transform,
            target_rank_scale=1.0,
        )
    )
    validate_train_config(explicit)


def test_non_rank_target_transform_keeps_inert_scale_default() -> None:
    """raw_return configs keep target_rank_scale=1.0 so their config_digest is unchanged."""
    resolved = resolve_train_defaults(_tabular_train_config("lightgbm"))

    assert resolved["train"]["tabular"]["target_transform"] == "raw_return"
    assert resolved["train"]["tabular"]["target_rank_scale"] == 1.0
    validate_train_config(resolved)


def test_feature_cross_section_rank_requires_explicit_scale() -> None:
    def _validate(rank_cfg: object) -> None:
        validate_train_config(
            resolve_train_defaults(
                _tabular_train_config(
                    "lightgbm_alphaloop",
                    feature_preprocess={"cross_section_rank": rank_cfg},
                    target_transform="centered_cross_section_rank",
                    target_rank_scale=1.0,
                )
            )
        )

    with pytest.raises(ValueError, match="cross_section_rank requires an explicit scale"):
        _validate({"enabled": True})
    with pytest.raises(ValueError, match="cross_section_rank requires an explicit scale"):
        _validate(True)
    _validate({"enabled": True, "scale": 1.0})
    _validate({"enabled": False})


def test_alphaloop_validation_requires_explicit_feature_preprocess() -> None:
    resolved = resolve_train_defaults(
        _tabular_train_config(
            "lightgbm_alphaloop",
            target_transform="centered_cross_section_rank",
            target_rank_scale=1.0,
        )
    )

    with pytest.raises(ValueError, match="feature_preprocess"):
        validate_train_config(resolved)


def test_alphaloop_target_rank_honors_explicit_scale() -> None:
    prepared = prepare_training_target(
        target=np.array([1.0, 3.0, 2.0]),
        datetimes=np.array(["2020-01-01"] * 3),
        target_transform="alphaloop_cs_rank",
        target_rank_scale=1.0,
        rank_bins=10,
        date_equal_weight=False,
        ranking=False,
    )

    np.testing.assert_allclose(
        prepared.values,
        np.array([1.0 / 3.0, 1.0, 2.0 / 3.0]) - 0.5,
    )
