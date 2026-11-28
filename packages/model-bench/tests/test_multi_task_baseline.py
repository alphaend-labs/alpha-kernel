"""Tests for MultiTaskTransformerModel dynamic head construction and forward pass."""

from __future__ import annotations

import pytest
import torch

from model_bench.models.multi_task_baseline.wrapper import (
    MultiTaskTransformerModel,
    build_model,
)

# ---------------------------------------------------------------------------
# Head construction: task_order derived from label_cols
# ---------------------------------------------------------------------------


def test_task_order_default_fallback() -> None:
    """When label_cols is None, task_order falls back to hardcoded defaults."""
    model = MultiTaskTransformerModel(seq_len=10, input_dim=5, label_cols=None)
    assert model.task_order == ["1d", "5d", "10d"]


def test_task_order_from_label_cols() -> None:
    """task_order is derived from label_cols via label_col_to_horizon."""
    model = MultiTaskTransformerModel(
        seq_len=10, input_dim=5, label_cols=["label_1d", "label_5d", "label_10d"]
    )
    assert model.task_order == ["1d", "5d", "10d"]


def test_task_order_custom_horizons() -> None:
    """Custom horizons (e.g. label_20d) are supported."""
    model = MultiTaskTransformerModel(seq_len=10, input_dim=5, label_cols=["label_1d", "label_20d"])
    assert model.task_order == ["1d", "20d"]


def test_task_order_empty_list_fallback() -> None:
    """Empty label_cols list triggers the default fallback."""
    model = MultiTaskTransformerModel(seq_len=10, input_dim=5, label_cols=[])
    assert model.task_order == ["1d", "5d", "10d"]


def test_task_order_single_task() -> None:
    """Single label_col produces a single-head model."""
    model = MultiTaskTransformerModel(seq_len=10, input_dim=5, label_cols=["label_5d"])
    assert model.task_order == ["5d"]
    assert list(model.heads.keys()) == ["5d"]


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------


def test_forward_output_is_dict() -> None:
    """Forward returns a dict keyed by horizon strings."""
    model = MultiTaskTransformerModel(
        seq_len=10, input_dim=5, label_cols=["label_1d", "label_5d", "label_10d"]
    )
    x = torch.randn(4, 10, 5)
    out = model(x)
    assert isinstance(out, dict)
    assert set(out.keys()) == {"1d", "5d", "10d"}


def test_forward_each_head_outputs_single_scalar() -> None:
    """Each head outputs [B, 1]."""
    model = MultiTaskTransformerModel(
        seq_len=10, input_dim=5, label_cols=["label_1d", "label_5d", "label_10d"]
    )
    x = torch.randn(4, 10, 5)
    out = model(x)
    for key, val in out.items():
        assert val.shape == (4, 1), f"head {key!r} has wrong shape {val.shape}"


def test_forward_custom_horizons() -> None:
    """Forward works correctly with dynamically built heads."""
    model = MultiTaskTransformerModel(seq_len=10, input_dim=5, label_cols=["label_1d", "label_20d"])
    x = torch.randn(2, 10, 5)
    out = model(x)
    assert set(out.keys()) == {"1d", "20d"}
    assert out["1d"].shape == (2, 1)
    assert out["20d"].shape == (2, 1)


def test_forward_single_task() -> None:
    """Single-task model forward pass."""
    model = MultiTaskTransformerModel(seq_len=10, input_dim=5, label_cols=["label_5d"])
    x = torch.randn(8, 10, 5)
    out = model(x)
    assert list(out.keys()) == ["5d"]
    assert out["5d"].shape == (8, 1)


# ---------------------------------------------------------------------------
# Shape validation
# ---------------------------------------------------------------------------


def test_forward_rejects_wrong_ndim() -> None:
    """Model raises if input is not 3D."""
    model = MultiTaskTransformerModel(seq_len=10, input_dim=5, label_cols=["label_1d"])
    with pytest.raises(ValueError, match="expects \\[B, T, F\\]"):
        model(torch.randn(4, 5))  # type: ignore[arg-type]


def test_forward_rejects_wrong_seq_len() -> None:
    """Model raises if T != seq_len."""
    model = MultiTaskTransformerModel(seq_len=10, input_dim=5, label_cols=["label_1d"])
    with pytest.raises(ValueError, match="expects seq_len=10"):
        model(torch.randn(4, 7, 5))


def test_forward_rejects_wrong_input_dim() -> None:
    """Model raises if F != input_dim."""
    model = MultiTaskTransformerModel(seq_len=10, input_dim=5, label_cols=["label_1d"])
    with pytest.raises(ValueError, match="expects input_dim=5"):
        model(torch.randn(4, 10, 3))


# ---------------------------------------------------------------------------
# build_model entrypoint
# ---------------------------------------------------------------------------


def test_build_model_injects_label_cols() -> None:
    """build_model passes label_cols from model_config to the model."""
    model_config = {
        "seq_len": 10,
        "input_dim": 5,
        "label_cols": ["label_1d", "label_5d", "label_10d"],
        "params": {},
    }
    model = build_model(model_config)
    assert isinstance(model, MultiTaskTransformerModel)
    assert model.task_order == ["1d", "5d", "10d"]


def test_build_model_label_cols_optional() -> None:
    """build_model works without label_cols (falls back)."""
    model_config = {
        "seq_len": 10,
        "input_dim": 5,
        "params": {},
    }
    model = build_model(model_config)
    assert model.task_order == ["1d", "5d", "10d"]


# ---------------------------------------------------------------------------
# Integration: model + adapter stacking
# ---------------------------------------------------------------------------


def test_model_output_stacks_correctly_with_adapter() -> None:
    """End-to-end: forward dict → adapter stacks into [B, K]."""
    from model_bench.training.adapters import MultiTaskAdapter

    model = MultiTaskTransformerModel(
        seq_len=10, input_dim=5, label_cols=["label_1d", "label_5d", "label_10d"]
    )
    adapter = MultiTaskAdapter(label_cols=["label_1d", "label_5d", "label_10d"])
    adapter.validate_model(model)

    x = torch.randn(4, 10, 5)
    batch = {"X": x, "y": torch.randn(4, 3), "datetime": ["2020-01-02"] * 4}
    output = adapter.forward(model, batch)
    pred = output["pred"]
    assert pred.shape == (4, 3)
