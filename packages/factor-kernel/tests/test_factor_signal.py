from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.factors import build_prediction_frame_from_factor


def _factor_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "instrument": ["AAA", "BBB", "AAA", "BBB"],
            "factor_id": ["factor_001"] * 4,
            "factor_name": ["DemoFactor"] * 4,
            "factor_value": [1.0, 3.0, 2.0, 4.0],
        }
    )


def _execution_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "instrument": ["AAA", "BBB", "AAA", "BBB"],
            "label_1d": [0.01, -0.02, 0.03, -0.04],
            "split": ["train", "train", "test", "test"],
        }
    )


def test_build_prediction_frame_from_factor_preserves_schema_and_metadata() -> None:
    prediction, stats = build_prediction_frame_from_factor(_factor_frame(), _execution_panel())

    assert prediction.columns.tolist() == [
        "datetime",
        "instrument",
        "split",
        "horizon",
        "pred",
        "target",
        "model_name",
        "run_id",
        "factor_id",
        "factor_name",
        "factor_value",
        "raw_factor_value",
    ]
    assert prediction["model_name"].unique().tolist() == ["DemoFactor"]
    assert prediction["pred"].tolist() == [1.0, 3.0, 2.0, 4.0]
    assert prediction["target"].tolist() == [0.01, -0.02, 0.03, -0.04]
    assert stats["output_rows"] == 4
    assert stats["dropped_rows"] == 0


def test_build_prediction_frame_from_factor_applies_sign_and_rank_preprocess() -> None:
    prediction, _ = build_prediction_frame_from_factor(
        _factor_frame(),
        _execution_panel(),
        factor_sign=-1.0,
        preprocess={"standardize": True, "method": "cross_section_rank"},
    )

    assert prediction["pred"].tolist() == [-0.5, -1.0, -0.5, -1.0]


def test_build_prediction_frame_from_factor_applies_cross_section_zscore() -> None:
    prediction, _ = build_prediction_frame_from_factor(
        _factor_frame(),
        _execution_panel(),
        preprocess={"standardize": True, "method": "cross_section_zscore"},
    )

    assert prediction["pred"].tolist() == [-1.0, 1.0, -1.0, 1.0]


def test_build_prediction_frame_from_factor_applies_qlib_cs_rank_norm() -> None:
    factor = pd.DataFrame(
        {
            "datetime": ["2024-01-01"] * 4,
            "instrument": ["AAA", "BBB", "CCC", "DDD"],
            "factor_value": [1.0, np.nan, np.inf, 4.0],
        }
    )
    execution = pd.DataFrame(
        {
            "datetime": ["2024-01-01"] * 4,
            "instrument": ["AAA", "BBB", "CCC", "DDD"],
            "label_1d": [0.01, 0.02, 0.03, 0.04],
        }
    )

    prediction, stats = build_prediction_frame_from_factor(
        factor,
        execution,
        preprocess={"method": "qlib_cs_rank", "fillna": 0.0},
    )

    # qlib order is Fillna(0) -> ProcessInf(cs finite mean=5/3) -> CSRankNorm.
    assert prediction["instrument"].tolist() == ["AAA", "BBB", "CCC", "DDD"]
    assert prediction["pred"].tolist() == pytest.approx([0.0, -0.865, 0.865, 1.73])
    assert stats["dropped_rows"] == 0


def test_build_prediction_frame_from_factor_uses_default_split_when_missing() -> None:
    execution = _execution_panel().drop(columns=["split"])

    prediction, _ = build_prediction_frame_from_factor(_factor_frame(), execution)

    assert prediction["split"].unique().tolist() == ["test"]


def test_build_prediction_frame_from_factor_drops_missing_pred_and_target() -> None:
    factor = _factor_frame()
    factor.loc[0, "factor_value"] = None
    execution = _execution_panel()
    execution.loc[1, "label_1d"] = None

    prediction, stats = build_prediction_frame_from_factor(factor, execution)

    assert len(prediction) == 2
    assert stats["dropped_rows"] == 2


def test_build_prediction_frame_from_factor_rejects_duplicate_keys() -> None:
    factor = pd.concat([_factor_frame(), _factor_frame().iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate"):
        build_prediction_frame_from_factor(factor, _execution_panel())
