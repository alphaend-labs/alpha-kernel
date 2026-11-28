"""SPEC-0002 / SPEC-0003: artifact contracts between stages."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.schemas import validate_prediction_frame as kernel_validate
from model_bench.data.schemas import validate_feature_panel, validate_window_dataset
from model_bench.training.schemas import (
    validate_prediction_frame as training_validate,
)
from model_bench.training.schemas import (
    validate_training_dataset,
)


def make_prediction_frame(**overrides: object) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-02"]),
            "instrument": ["SH600000", "SZ000001"],
            "split": ["test", "test"],
            "horizon": ["1d", "1d"],
            "pred": [0.01, -0.02],
            "target": [0.015, -0.01],
            "model_name": ["patchtst", "patchtst"],
            "run_id": ["run-1", "run-1"],
        }
    )
    for column, value in overrides.items():
        frame[column] = value
    return frame


def make_feature_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "instrument": ["SH600000", "SH600000"],
            "f_close": [1.0, 1.1],
            "label_1d": [0.01, 0.02],
            "split": ["train", "train"],
        }
    )


def make_window_dataset() -> dict[str, object]:
    return {
        "X": np.zeros((4, 3, 2), dtype=np.float32),
        "y": np.zeros((4, 1), dtype=np.float32),
        "instrument": np.array(["a", "b", "c", "d"]),
        "datetime": np.array(["2024-01-02"] * 4),
        "split": np.array(["train"] * 4),
    }


def test_training_dataset_rejects_non_finite_features_without_full_copy() -> None:
    dataset = make_window_dataset()
    dataset.update(
        {
            "X": np.zeros((4097, 3, 2), dtype=np.float32),
            "y": np.zeros((4097, 1), dtype=np.float32),
            "instrument": np.array(["a"] * 4097),
            "datetime": np.array(["2024-01-02"] * 4097),
            "split": np.array(["train"] * 4097),
            "feature_cols": np.array(["f1", "f2"], dtype=object),
            "label_cols": np.array(["label_1d"], dtype=object),
        }
    )
    dataset["X"][4096, 0, 0] = np.nan

    with pytest.raises(ValueError, match="non-finite feature"):
        validate_training_dataset(dataset)
    validate_training_dataset(dataset, allow_non_finite_features=True)


# --------------------------------------------------------------------------
# SPEC-0002 feature panel / window dataset
# --------------------------------------------------------------------------


@pytest.mark.spec("SPEC-0002")
def test_feature_panel_accepts_a_well_formed_panel() -> None:
    validate_feature_panel(make_feature_panel(), ["f_close"], ["label_1d"])


@pytest.mark.spec("SPEC-0002")
def test_feature_panel_rejects_empty_frame() -> None:
    with pytest.raises(ValueError, match="empty"):
        validate_feature_panel(pd.DataFrame(), ["f_close"])


@pytest.mark.spec("SPEC-0002")
@pytest.mark.parametrize("dropped", ["datetime", "instrument"])
def test_feature_panel_rejects_missing_index_column(dropped: str) -> None:
    panel = make_feature_panel().drop(columns=[dropped])

    with pytest.raises(ValueError, match="index columns"):
        validate_feature_panel(panel, ["f_close"])


@pytest.mark.spec("SPEC-0002")
def test_feature_panel_rejects_undeclared_feature_column() -> None:
    with pytest.raises(ValueError, match="feature columns"):
        validate_feature_panel(make_feature_panel(), ["f_close", "f_missing"])


@pytest.mark.spec("SPEC-0002")
def test_feature_panel_rejects_missing_label_column() -> None:
    with pytest.raises(ValueError, match="label columns"):
        validate_feature_panel(make_feature_panel(), ["f_close"], ["label_1d", "label_5d"])


@pytest.mark.spec("SPEC-0002")
def test_window_dataset_accepts_aligned_arrays() -> None:
    validate_window_dataset(make_window_dataset())


@pytest.mark.spec("SPEC-0002")
def test_window_dataset_rejects_wrong_x_rank() -> None:
    dataset = make_window_dataset()
    dataset["X"] = np.zeros((4, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="X must be 3D"):
        validate_window_dataset(dataset)


@pytest.mark.spec("SPEC-0002")
def test_window_dataset_rejects_sample_misalignment() -> None:
    dataset = make_window_dataset()
    dataset["instrument"] = np.array(["a", "b"])

    with pytest.raises(ValueError, match="Sample size mismatch"):
        validate_window_dataset(dataset)


# --------------------------------------------------------------------------
# SPEC-0003 prediction frame
# --------------------------------------------------------------------------


@pytest.mark.spec("SPEC-0003")
def test_prediction_frame_accepts_a_well_formed_frame() -> None:
    training_validate(make_prediction_frame())


@pytest.mark.spec("SPEC-0003")
def test_prediction_frame_rejects_nan_predictions() -> None:
    with pytest.raises(ValueError, match="NaN"):
        training_validate(make_prediction_frame(pred=[np.nan, 0.1]))


@pytest.mark.spec("SPEC-0003")
def test_prediction_frame_rejects_non_numeric_target() -> None:
    with pytest.raises(ValueError, match="numeric"):
        training_validate(make_prediction_frame(target=["a", "b"]))


@pytest.mark.spec("SPEC-0003")
@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "empty",
        "missing_run_id",
        "missing_horizon",
        "nan_pred",
        "nan_target",
        "non_numeric_pred",
        "non_numeric_target",
    ],
)
def test_both_prediction_frame_export_points_agree(case: str) -> None:
    """The two export points must stay one implementation.

    They used to be independent hand-written copies; `training/schemas.py` now
    re-exports the kernel's. Keeping this test costs nothing now that both names
    resolve to the same object, and it fails immediately if anyone forks a
    second copy -- which is exactly how the drift happened the first time.
    """
    if case == "valid":
        frame = make_prediction_frame()
    elif case == "empty":
        frame = make_prediction_frame().iloc[0:0]
    elif case == "missing_run_id":
        frame = make_prediction_frame().drop(columns=["run_id"])
    elif case == "missing_horizon":
        frame = make_prediction_frame().drop(columns=["horizon"])
    elif case == "nan_pred":
        frame = make_prediction_frame(pred=[np.nan, 0.1])
    elif case == "nan_target":
        frame = make_prediction_frame(target=[np.nan, 0.1])
    elif case == "non_numeric_pred":
        frame = make_prediction_frame(pred=["a", "b"])
    else:
        frame = make_prediction_frame(target=["a", "b"])

    def verdict(validator: object) -> str:
        try:
            validator(frame)  # type: ignore[operator]
        except ValueError as error:
            return f"rejected: {error}"
        return "accepted"

    assert verdict(training_validate) == verdict(kernel_validate)


@pytest.mark.spec("SPEC-0003")
def test_training_schemas_re_exports_the_kernel_implementation() -> None:
    assert training_validate is kernel_validate
