from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from model_bench.data.schemas import validate_cross_section_dataset, validate_window_dataset
from model_bench.data.window import build_cross_section_windows
from model_bench.models.cross_section_transformer.wrapper import (
    CrossSectionTransformerModel,
    build_model,
)
from model_bench.training.adapters import CrossSectionAdapter
from model_bench.training.datasets import build_dataloaders, build_torch_datasets
from model_bench.training.schemas import summarize_dataset_meta, validate_batch_dict


def _panel() -> pd.DataFrame:
    rows = []
    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    for date_idx, date in enumerate(dates):
        split = ["train", "train", "valid", "test"][date_idx]
        for stock_idx, instrument in enumerate(["AAA", "BBB", "CCC"]):
            label = float(date_idx + stock_idx)
            if date_idx == 2 and instrument == "CCC":
                label = np.nan
            rows.append(
                {
                    "datetime": date,
                    "instrument": instrument,
                    "f1": float(date_idx),
                    "f2": float(stock_idx),
                    "label_1d": label,
                    "split": split,
                }
            )
    return pd.DataFrame(rows)


def test_build_cross_section_windows_shapes_and_mask() -> None:
    dataset = build_cross_section_windows(
        _panel(),
        feature_cols=["f1", "f2"],
        label_cols=["label_1d"],
        lookback=2,
    )

    assert dataset["X"].shape == (3, 3, 2, 2)
    assert dataset["y"].shape == (3, 3, 1)
    assert dataset["valid_mask"].shape == (3, 3)
    assert dataset["valid_mask"].tolist() == [
        [True, True, True],
        [True, True, False],
        [True, True, True],
    ]
    assert dataset["instrument"].tolist() == ["AAA", "BBB", "CCC"]
    assert dataset["split"].tolist() == ["train", "valid", "test"]
    validate_cross_section_dataset(dataset)
    validate_window_dataset(dataset)


def test_cross_section_dataset_meta_and_loader() -> None:
    dataset = build_cross_section_windows(
        _panel(),
        feature_cols=["f1", "f2"],
        label_cols=["label_1d"],
        lookback=2,
    )
    meta = summarize_dataset_meta(dataset)
    assert meta["dataset_layout"] == "cross_section"
    assert meta["seq_len"] == 2
    assert meta["input_dim"] == 2
    assert meta["output_dim"] == 1
    assert meta["num_stocks"] == 3

    datasets = build_torch_datasets(dataset)
    loaders = build_dataloaders(
        datasets,
        {
            "batch_size": 2,
            "num_workers": 0,
            "pin_memory": False,
            "shuffle_train": False,
            "batch_mode": "sample",
        },
    )
    batch = next(iter(loaders["train"]))
    validate_batch_dict(batch)
    assert batch["X"].shape == (1, 3, 2, 2)
    assert batch["y"].shape == (1, 3, 1)
    assert batch["valid_mask"].shape == (1, 3)


def test_cross_section_adapter_flattens_valid_slots_and_prediction_frame() -> None:
    adapter = CrossSectionAdapter()
    model = CrossSectionTransformerModel(
        seq_len=2,
        input_dim=2,
        output_dim=1,
        num_stocks=3,
        d_model=8,
        n_heads=2,
        temporal_layers=1,
        stock_layers=1,
        d_ff=16,
    )
    raw_batch = {
        "X": torch.randn(2, 3, 2, 2),
        "y": torch.randn(2, 3, 1),
        "valid_mask": torch.tensor([[True, True, False], [True, False, True]]),
        "instrument": [["AAA", "BBB", "CCC"], ["AAA", "BBB", "CCC"]],
        "datetime": ["2025-01-02", "2025-01-03"],
        "split": ["train", "train"],
    }

    validate_batch_dict(raw_batch)
    batch = adapter.prepare_batch(raw_batch, device=torch.device("cpu"))
    outputs = adapter.forward(model, batch)

    assert batch["y"].shape == (4, 1)
    assert outputs["pred"].shape == (4, 1)
    assert batch["instrument"] == ["AAA", "BBB", "AAA", "CCC"]
    frame = adapter.to_prediction_frame(
        outputs=outputs,
        batch=batch,
        split="train",
        model_name="cross_section_transformer",
        run_id="run0",
        label_cols=["label_1d"],
    )
    assert len(frame) == 4
    assert set(frame["instrument"]) == {"AAA", "BBB", "CCC"}


def test_cross_section_transformer_build_model_and_shape_errors() -> None:
    model = build_model(
        {
            "seq_len": 2,
            "input_dim": 2,
            "output_dim": 1,
            "num_stocks": 3,
            "params": {
                "d_model": 8,
                "n_heads": 2,
                "temporal_layers": 1,
                "stock_layers": 1,
                "d_ff": 16,
            },
        }
    )
    assert isinstance(model, CrossSectionTransformerModel)
    out = model(torch.randn(2, 3, 2, 2), valid_mask=torch.ones(2, 3, dtype=torch.bool))
    assert out.shape == (2, 3, 1)

    with pytest.raises(ValueError, match="expects \\[B, S, T, F\\]"):
        model(torch.randn(2, 2, 2))
