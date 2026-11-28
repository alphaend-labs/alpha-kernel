from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from factor_kernel.factors.factor_matrix import FactorMatrix
from model_bench.data.alpha150_transformer import (
    assign_purged_time_splits,
    build_alpha150_transformer_dataset,
    fit_neural_factor_preprocessor,
    save_uncompressed_window_dataset,
)
from model_bench.training.io import load_dataset_npz


def _matrix() -> tuple[FactorMatrix, pd.DatetimeIndex]:
    calendar = pd.bdate_range("2020-01-01", periods=16)
    instruments = ["A", "B", "C"]
    keys = pd.DataFrame(
        [(date, instrument) for date in calendar for instrument in instruments],
        columns=["datetime", "instrument"],
    )
    rng = np.random.default_rng(7)
    values = rng.normal(size=(len(keys), 3)).astype(np.float32)
    target = (values[:, 0] - 0.2 * values[:, 1]).astype(np.float64)
    return (
        FactorMatrix(
            keys=keys,
            values=values,
            target=target,
            factor_ids=("1", "2", "3"),
            factor_names=("one", "two", "three"),
            coverage=np.ones(3),
            target_col="label_1d",
            target_transform="qlib_cs_rank",
        ),
        calendar,
    )


def test_assign_purged_time_splits_removes_boundary_labels() -> None:
    calendar = pd.bdate_range("2020-01-01", periods=12)
    result = assign_purged_time_splits(
        pd.Series(calendar),
        train_start=calendar[0],
        train_end=calendar[4],
        valid_start=calendar[5],
        valid_end=calendar[8],
        test_start=calendar[9],
        test_end=calendar[11],
        purge_dates=2,
    )

    assert result.loc[:2, "split"].tolist() == ["train", "train", "train"]
    assert result.loc[3:4, "split"].tolist() == ["unused", "unused"]
    assert result.loc[5:6, "split"].tolist() == ["valid", "valid"]
    assert result.loc[7:8, "split"].tolist() == ["unused", "unused"]
    assert result.loc[9:, "split"].tolist() == ["test", "test", "test"]
    assert result["purged"].sum() == 4


def test_neural_preprocessor_eligibility_uses_training_rows_only() -> None:
    values = np.array(
        [
            [1.0, np.nan, np.nan],
            [2.0, 1.0, np.nan],
            [3.0, np.nan, 100.0],
            [4.0, 2.0, 200.0],
        ],
        dtype=np.float32,
    )
    fitted = fit_neural_factor_preprocessor(
        values,
        ("1", "2", "3"),
        train_mask=np.array([True, True, False, False]),
        min_coverage=0.5,
    )

    assert fitted.active_factor_ids == ("1", "2")
    np.testing.assert_allclose(fitted.coverage, [1.0, 0.5, 0.0])
    transformed = fitted.transform(values)
    assert transformed.shape == (4, 2)
    assert transformed[0, 1] == 0.0


def test_build_transformer_dataset_aligns_windows_and_preserves_factor_order() -> None:
    matrix, calendar = _matrix()
    result = build_alpha150_transformer_dataset(
        matrix,
        lookback=3,
        train_start=calendar[0],
        train_end=calendar[5],
        valid_start=calendar[6],
        valid_end=calendar[10],
        test_start=calendar[11],
        test_end=calendar[-1],
        purge_dates=2,
        min_factor_coverage=0.5,
        min_available_components=1,
    )

    dataset = result.dataset
    assert dataset["X"].shape[1:] == (3, 3)
    assert dataset["y"].shape[1:] == (1,)
    assert dataset["feature_cols"].tolist() == ["alpha150_1", "alpha150_2", "alpha150_3"]
    assert dataset["label_cols"].tolist() == ["label_1d"]
    assert set(dataset["split"].tolist()) == {"train", "valid", "test"}
    assert result.contract["active_factor_ids"] == ["1", "2", "3"]
    for instrument in np.unique(dataset["instrument"]):
        dates = pd.DatetimeIndex(dataset["datetime"][dataset["instrument"] == instrument])
        assert dates.is_monotonic_increasing


def test_uncompressed_dataset_is_lazy_memmappable(tmp_path: Path) -> None:
    matrix, calendar = _matrix()
    result = build_alpha150_transformer_dataset(
        matrix,
        lookback=2,
        train_start=calendar[0],
        train_end=calendar[5],
        valid_start=calendar[6],
        valid_end=calendar[10],
        test_start=calendar[11],
        test_end=calendar[-1],
        purge_dates=1,
        min_factor_coverage=0.5,
        min_available_components=1,
    )
    path = tmp_path / "dataset.npz"
    save_uncompressed_window_dataset(result.dataset, path)

    loaded = load_dataset_npz(str(path), lazy=True)
    assert isinstance(loaded["X"], np.memmap)
    assert isinstance(loaded["y"], np.memmap)
    np.testing.assert_allclose(loaded["X"], result.dataset["X"])
