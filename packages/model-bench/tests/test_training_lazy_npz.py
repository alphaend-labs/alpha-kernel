from __future__ import annotations

import numpy as np

from model_bench.training.datasets import build_torch_datasets
from model_bench.training.io import load_dataset_npz


def test_load_dataset_npz_lazy_memmaps_numeric_members(tmp_path):
    dataset_path = tmp_path / "dataset.npz"
    np.savez(
        dataset_path,
        X=np.arange(24, dtype=np.float32).reshape(4, 3, 2),
        y=np.arange(8, dtype=np.float32).reshape(4, 2),
        instrument=np.array(["000001.SZ"] * 4, dtype=object),
        datetime=np.array(
            [
                "2025-05-06T09:30:00",
                "2025-05-06T09:31:00",
                "2025-05-07T09:30:00",
                "2025-05-08T09:30:00",
            ],
            dtype="datetime64[ns]",
        ),
        split=np.array(["train", "train", "valid", "test"], dtype=object),
        feature_cols=np.array(["open", "close"], dtype=object),
        label_cols=np.array(["label_5m", "label_15m"], dtype=object),
    )

    dataset = load_dataset_npz(str(dataset_path), lazy=True)

    assert isinstance(dataset["X"], np.memmap)
    assert isinstance(dataset["y"], np.memmap)
    assert isinstance(dataset["datetime"], np.memmap)
    assert not isinstance(dataset["split"], np.memmap)
    np.testing.assert_array_equal(dataset["X"][1], np.arange(6, 12).reshape(3, 2))

    torch_datasets = build_torch_datasets(dataset)
    train_dataset = torch_datasets["train"]

    assert train_dataset._sample_datetimes is None
    sample = train_dataset[0]
    assert sample["X"].shape == (3, 2)
    assert sample["y"].shape == (2,)
    assert sample["instrument"] == "000001.SZ"
    assert train_dataset._sample_datetimes is None
