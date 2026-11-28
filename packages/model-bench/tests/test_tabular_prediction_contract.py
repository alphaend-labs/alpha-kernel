import numpy as np
import pytest

from model_bench.training.tabular_pipeline import (
    _compute_metrics,
    _prediction_frame,
    _select_label_columns,
)


@pytest.mark.parametrize("field", ["predictions", "targets"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_output_rejected_without_universe_shrink(field, value):
    args = dict(
        predictions=np.ones((3, 1)),
        targets=np.ones((3, 1)),
        datetimes=np.array(["2020-01-01"] * 3),
        label_cols=["label_1d"],
    )
    args[field][1, 0] = value
    with pytest.raises(ValueError, match="Non-finite"):
        _prediction_frame(
            **args,
            instruments=np.array(["A", "B", "C"]),
            split="test",
            model_name="ridge",
            run_id="test",
        )
    with pytest.raises(ValueError, match="Non-finite"):
        _compute_metrics(**args, metrics=[])


def test_selected_custom_label_preserves_global_horizon():
    indices, labels = _select_label_columns(["y_ret_1", "y_ret_5", "y_ret_10"], requested=["h1"])
    frame = _prediction_frame(
        predictions=np.ones((2, 1)),
        targets=np.ones((2, 1)),
        datetimes=np.array(["2020-01-01"] * 2),
        instruments=np.array(["A", "B"]),
        split="test",
        model_name="ridge",
        run_id="test",
        label_cols=labels,
        label_indices=indices,
    )
    assert frame.horizon.tolist() == ["h1", "h1"]
    assert len(frame) == 2
