"""Tests for LOB classification training components."""

from __future__ import annotations

import pytest
import torch

from model_bench.models.factor_sequence_baseline.wrapper import FactorSeqCNNLSTM
from model_bench.models.factor_sequence_baseline.wrapper import (
    build_model as build_factor_seq_model,
)
from model_bench.training.adapters import build_adapter
from model_bench.training.losses import build_loss
from model_bench.training.metrics import build_metrics


def test_classification_seq_adapter_and_cross_entropy_loss() -> None:
    model = torch.nn.Sequential(torch.nn.Flatten(start_dim=1), torch.nn.Linear(40, 3))
    adapter = build_adapter("classification_seq", label_cols=["lob_label_h10"])
    loss_fn = build_loss({"name": "cross_entropy"})
    batch = {
        "X": torch.randn(4, 1, 40),
        "y": torch.tensor([[0], [1], [2], [1]]),
        "instrument": ["a", "b", "c", "d"],
        "datetime": ["t0", "t1", "t2", "t3"],
        "split": ["train"] * 4,
    }

    outputs = adapter.forward(model, batch)
    loss = loss_fn(outputs, batch)

    assert outputs["logits"].shape == (4, 3)
    assert outputs["pred"].shape == (4, 1)
    assert loss.ndim == 0


def test_classification_metrics() -> None:
    accuracy, macro_f1 = build_metrics(["accuracy", "macro_f1"])
    preds = torch.tensor([[0], [1], [1], [2]]).numpy()
    targets = torch.tensor([[0], [1], [2], [2]]).numpy()

    assert accuracy.compute(preds, targets) == 0.75
    assert 0.0 <= macro_f1.compute(preds, targets) <= 1.0


def test_factor_seq_cnn_lstm_forward_shape_and_guards() -> None:
    model = FactorSeqCNNLSTM(seq_len=8, input_dim=16, output_dim=2)
    out = model(torch.randn(3, 8, 16))

    assert out.shape == (3, 2)

    with pytest.raises(ValueError, match=r"expects \[B, T, F\]"):
        model(torch.randn(3, 16))
    with pytest.raises(ValueError, match="expects seq_len=8"):
        model(torch.randn(3, 7, 16))
    with pytest.raises(ValueError, match="expects input_dim=16"):
        model(torch.randn(3, 8, 15))


def test_factor_seq_cnn_lstm_build_model() -> None:
    model = build_factor_seq_model({"seq_len": 8, "input_dim": 16, "output_dim": 2})

    assert isinstance(model, FactorSeqCNNLSTM)
