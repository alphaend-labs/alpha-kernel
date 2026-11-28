"""PyTorch dataset builders for training artifacts."""

from __future__ import annotations

import random
from collections import OrderedDict
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from model_bench.data.schemas import infer_dataset_layout


class NpzWindowDataset(Dataset):
    """Dataset wrapper over the window artifact produced by model_bench.data.window."""

    def __init__(self, dataset: dict[str, Any], split: str) -> None:
        self.split = str(split)
        split_values = dataset["split"]
        self.indices = np.where(split_values == self.split)[0]
        self.X = dataset["X"]
        self.y = dataset["y"]
        self.instrument = dataset["instrument"]
        self.datetime = dataset["datetime"]
        self.split_values = split_values
        self.feature_cols = [str(col) for col in dataset.get("feature_cols", [])]
        self.label_cols = [str(col) for col in dataset.get("label_cols", [])]
        self._sample_datetimes: list[str] | None = None

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample_idx = int(self.indices[index])
        return {
            "X": torch.tensor(self.X[sample_idx], dtype=torch.float32),
            "y": torch.tensor(self.y[sample_idx], dtype=torch.float32),
            "instrument": str(self.instrument[sample_idx]),
            "datetime": _stringify_datetime(self.datetime[sample_idx]),
            "split": str(self.split_values[sample_idx]),
        }

    @property
    def sample_datetimes(self) -> list[str]:
        """Materialize split datetimes only for datetime-grouped batching."""
        cached = self._sample_datetimes
        if cached is None:
            cached = [
                _stringify_datetime(self.datetime[int(sample_idx)]) for sample_idx in self.indices
            ]
            self._sample_datetimes = cached
        return cached


class NpzCrossSectionDataset(Dataset):
    """Dataset wrapper over masked cross-section artifacts."""

    def __init__(self, dataset: dict[str, Any], split: str) -> None:
        self.split = str(split)
        split_values = dataset["split"]
        self.indices = np.where(split_values == self.split)[0]
        self.X = dataset["X"]
        self.y = dataset["y"]
        self.valid_mask = dataset["valid_mask"]
        self.instrument = [str(item) for item in dataset["instrument"].tolist()]
        self.datetime = dataset["datetime"]
        self.split_values = split_values
        self.feature_cols = [str(col) for col in dataset.get("feature_cols", [])]
        self.label_cols = [str(col) for col in dataset.get("label_cols", [])]
        self._sample_datetimes: list[str] | None = None

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample_idx = int(self.indices[index])
        return {
            "X": torch.tensor(self.X[sample_idx], dtype=torch.float32),
            "y": torch.tensor(self.y[sample_idx], dtype=torch.float32),
            "valid_mask": torch.tensor(self.valid_mask[sample_idx], dtype=torch.bool),
            "instrument": list(self.instrument),
            "datetime": _stringify_datetime(self.datetime[sample_idx]),
            "split": str(self.split_values[sample_idx]),
        }

    @property
    def sample_datetimes(self) -> list[str]:
        """Materialize split datetimes only when explicitly needed."""
        cached = self._sample_datetimes
        if cached is None:
            cached = [
                _stringify_datetime(self.datetime[int(sample_idx)]) for sample_idx in self.indices
            ]
            self._sample_datetimes = cached
        return cached


class DatetimeGroupedBatchSampler(Sampler[list[int]]):
    """Yield one cross-sectional datetime group per batch."""

    def __init__(self, dataset: NpzWindowDataset, shuffle: bool) -> None:
        self.shuffle = bool(shuffle)
        group_map: OrderedDict[str, list[int]] = OrderedDict()
        for local_idx, dt_value in enumerate(dataset.sample_datetimes):
            group_map.setdefault(str(dt_value), []).append(local_idx)
        self.batches = list(group_map.values())

    def __iter__(self):
        order = list(range(len(self.batches)))
        if self.shuffle:
            random.shuffle(order)
        for batch_idx in order:
            yield self.batches[batch_idx]

    def __len__(self) -> int:
        return len(self.batches)


def build_torch_datasets(dataset: dict[str, Any]) -> dict[str, Dataset]:
    """Build train/valid/test PyTorch datasets from the artifact dict."""
    layout = infer_dataset_layout(dataset)
    split_values = sorted(str(value) for value in np.unique(dataset["split"]))
    datasets: dict[str, Dataset] = {}
    for split in split_values:
        if split == "unused":
            continue
        if layout == "cross_section":
            datasets[split] = NpzCrossSectionDataset(dataset, split=split)
        else:
            datasets[split] = NpzWindowDataset(dataset, split=split)
    return datasets


def build_dataloaders(
    datasets: dict[str, Dataset],
    train_config: dict[str, Any],
) -> dict[str, DataLoader]:
    """Build DataLoaders for each available split."""
    batch_size = int(train_config["batch_size"])
    num_workers = int(train_config.get("num_workers", 0))
    pin_memory = bool(train_config.get("pin_memory", True))
    shuffle_train = bool(train_config.get("shuffle_train", True))
    batch_mode = str(train_config.get("batch_mode", "sample")).strip().lower()
    worker_kwargs = _build_worker_kwargs(train_config, num_workers=num_workers)

    loaders: dict[str, DataLoader] = {}
    for split, dataset in datasets.items():
        shuffle = split == "train" and shuffle_train
        if isinstance(dataset, NpzCrossSectionDataset):
            loaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                pin_memory=pin_memory,
                drop_last=False,
                collate_fn=_collate_cross_section_batch,
                **worker_kwargs,
            )
            continue
        if batch_mode == "by_datetime":
            if not isinstance(dataset, NpzWindowDataset):
                raise TypeError("Datetime-grouped batching requires NpzWindowDataset.")
            batch_sampler = DatetimeGroupedBatchSampler(dataset, shuffle=shuffle)
            loaders[split] = DataLoader(
                dataset,
                batch_sampler=batch_sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
                **worker_kwargs,
            )
        else:
            loaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                pin_memory=pin_memory,
                drop_last=False,
                **worker_kwargs,
            )
    return loaders


def _collate_cross_section_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("Cannot collate an empty cross-section batch.")
    return {
        "X": torch.stack([sample["X"] for sample in samples], dim=0),
        "y": torch.stack([sample["y"] for sample in samples], dim=0),
        "valid_mask": torch.stack([sample["valid_mask"] for sample in samples], dim=0),
        "instrument": [sample["instrument"] for sample in samples],
        "datetime": [str(sample["datetime"]) for sample in samples],
        "split": [str(sample["split"]) for sample in samples],
    }


def _build_worker_kwargs(train_config: dict[str, Any], *, num_workers: int) -> dict[str, Any]:
    if num_workers <= 0:
        return {}
    return {
        "prefetch_factor": int(train_config.get("prefetch_factor", 2)),
        "persistent_workers": bool(train_config.get("persistent_workers", False)),
    }


def _stringify_datetime(value: Any) -> str:
    if isinstance(value, np.datetime64):
        return np.datetime_as_string(value, unit="ns")
    return str(value)
