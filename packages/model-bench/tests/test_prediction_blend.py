from __future__ import annotations

import pandas as pd
import pytest

from model_bench.evaluation.prediction_blend import blend_prediction_frames


def _prediction_frame(preds: list[float], targets: list[float] | None = None) -> pd.DataFrame:
    targets = targets or [0.01, 0.02, -0.01]
    return pd.DataFrame(
        {
            "datetime": ["2026-06-01"] * 3,
            "instrument": ["000001", "000002", "000003"],
            "split": ["test"] * 3,
            "horizon": ["h0"] * 3,
            "pred": preds,
            "target": targets,
            "model_name": ["component"] * 3,
            "run_id": ["run"] * 3,
        }
    )


def test_rank_blend_preserves_high_prediction_direction() -> None:
    first = _prediction_frame([0.1, 0.2, 0.3])
    second = _prediction_frame([10.0, 20.0, 30.0])

    blended = blend_prediction_frames([first, second], mode="rank")

    assert blended.sort_values("pred")["instrument"].tolist() == ["000001", "000002", "000003"]
    assert blended["pred"].tolist() == [0.0, 0.5, 1.0]


def test_rank_blend_uses_normalized_weights() -> None:
    first = _prediction_frame([0.1, 0.2, 0.3])
    second = _prediction_frame([30.0, 20.0, 10.0])

    blended = blend_prediction_frames([first, second], mode="rank", weights=[3.0, 1.0])

    assert blended["pred"].tolist() == [0.25, 0.5, 0.75]


def test_strict_blend_rejects_missing_component_keys() -> None:
    first = _prediction_frame([0.1, 0.2, 0.3])
    second = _prediction_frame([0.1, 0.2, 0.3]).iloc[:2].copy()

    with pytest.raises(ValueError, match="Strict merge key mismatch"):
        blend_prediction_frames([first, second], mode="rank", join="strict")


def test_strict_blend_rejects_mismatched_targets() -> None:
    first = _prediction_frame([0.1, 0.2, 0.3])
    second = _prediction_frame([0.1, 0.2, 0.3], targets=[0.01, 0.02, 0.03])

    with pytest.raises(ValueError, match="mismatched target"):
        blend_prediction_frames([first, second], mode="rank")
