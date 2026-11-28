"""Dataset and feature-panel helpers for Kronos workflows."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from model_bench.core import resolve_config

from .kronos_common import (
    DEFAULT_LABEL_COLS,
    RAW_FEATURE_COLS,
    TIME_FEATURE_COLS,
    InstrumentPanel,
    WindowDescriptor,
    resolve_label_index_map,
)


class FeaturePanelWindowDataset(Dataset):
    """Multi-instrument sliding-window dataset for Kronos finetuning."""

    def __init__(
        self,
        feature_panel_df: pd.DataFrame,
        *,
        split_name: str,
        lookback_window: int,
        predict_window: int,
        feature_cols: list[str] | None = None,
        clip: float = 5.0,
        max_windows: int | None = None,
        seed: int = 42,
    ) -> None:
        self.split_name = str(split_name)
        self.lookback_window = int(lookback_window)
        self.predict_window = int(predict_window)
        self.window_size = self.lookback_window + self.predict_window + 1
        self.feature_cols = list(feature_cols or RAW_FEATURE_COLS)
        self.clip = float(clip)
        self.seed = int(seed)

        if self.lookback_window <= 0 or self.predict_window <= 0:
            raise ValueError("lookback_window and predict_window must both be positive.")

        self._panels: dict[str, pd.DataFrame] = {}
        self._samples: list[tuple[str, int]] = []

        work_df = feature_panel_df.copy()
        work_df["datetime"] = pd.to_datetime(work_df["datetime"])
        work_df = work_df.sort_values(["instrument", "datetime"]).reset_index(drop=True)

        for instrument, group in work_df.groupby("instrument", sort=False):
            split_group = (
                group[group["split"].astype(str) == self.split_name]
                .sort_values("datetime")
                .reset_index(drop=True)
            )
            if len(split_group) < self.window_size:
                continue
            split_group = split_group[["datetime", *self.feature_cols]].copy()
            split_group["minute"] = split_group["datetime"].dt.minute
            split_group["hour"] = split_group["datetime"].dt.hour
            split_group["weekday"] = split_group["datetime"].dt.weekday
            split_group["day"] = split_group["datetime"].dt.day
            split_group["month"] = split_group["datetime"].dt.month
            key = str(instrument)
            self._panels[key] = split_group

            sample_count = len(split_group) - self.window_size + 1
            self._samples.extend((key, idx) for idx in range(sample_count))

        if max_windows is not None and len(self._samples) > int(max_windows):
            rng = random.Random(self.seed)
            self._samples = rng.sample(self._samples, int(max_windows))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        instrument, start_idx = self._samples[index]
        panel = self._panels[instrument]
        window = panel.iloc[start_idx : start_idx + self.window_size]

        values = window[self.feature_cols].to_numpy(dtype=np.float32, copy=True)
        stamp = window[TIME_FEATURE_COLS].to_numpy(dtype=np.float32, copy=True)

        mean = values.mean(axis=0)
        std = values.std(axis=0)
        normalized = (values - mean) / (std + 1.0e-5)
        normalized = np.clip(normalized, -self.clip, self.clip)
        return torch.from_numpy(normalized), torch.from_numpy(stamp)


def load_feature_panel(path: str | Path) -> pd.DataFrame:
    """Load and validate a raw OHLCVA feature panel for Kronos."""
    feature_panel_path = Path(path)
    if not feature_panel_path.exists():
        raise FileNotFoundError(f"Feature panel does not exist: {feature_panel_path}")
    df = pd.read_parquet(feature_panel_path)
    required = ["datetime", "instrument", "split", *RAW_FEATURE_COLS, *DEFAULT_LABEL_COLS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Feature panel is missing required Kronos columns: {missing}")
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df.sort_values(["instrument", "datetime"]).reset_index(drop=True)


def resolve_feature_panel_path_from_config(config_path: str | Path) -> str:
    """Resolve the configured feature panel path from a model-bench config."""
    resolved = resolve_config(config_path)
    outputs_cfg = resolved.get("outputs", {})
    feature_panel_path = outputs_cfg.get("feature_panel_path")
    if not feature_panel_path:
        raise ValueError(f"outputs.feature_panel_path is not configured in {config_path}")
    return str(feature_panel_path)


def build_instrument_panels(feature_panel_df: pd.DataFrame) -> dict[str, InstrumentPanel]:
    """Build per-instrument cached panels used by zero-shot inference."""
    series_map: dict[str, InstrumentPanel] = {}
    for instrument, group in feature_panel_df.groupby("instrument", sort=False):
        ordered = group.sort_values("datetime").reset_index(drop=True)
        series_map[str(instrument)] = InstrumentPanel(
            frame=ordered,
            datetimes=cast(np.ndarray, pd.to_datetime(ordered["datetime"]).to_numpy()),
            split_values=ordered["split"].astype(str).to_numpy(),
            label_values=ordered[DEFAULT_LABEL_COLS].to_numpy(dtype=np.float32, copy=False),
            raw_feature_valid=ordered[RAW_FEATURE_COLS]
            .notna()
            .all(axis=1)
            .to_numpy(
                dtype=bool,
                copy=False,
            ),
        )
    return series_map


def build_candidate_buckets(
    *,
    series_map: dict[str, InstrumentPanel],
    split_names: list[str],
    lookback_window: int,
    pred_len: int,
    required_horizons: list[int],
    max_dates_per_split: int | None = None,
    max_instruments_per_date: int | None = None,
) -> dict[str, dict[pd.Timestamp, list[WindowDescriptor]]]:
    """Bucket valid inference windows by split and target date."""
    split_set = {str(name) for name in split_names}
    label_index_map = resolve_label_index_map(required_horizons)
    required_indices = [label_index_map[int(horizon)] for horizon in required_horizons]
    buckets: dict[str, dict[pd.Timestamp, list[WindowDescriptor]]] = {
        split: defaultdict(list) for split in split_names
    }

    for instrument, panel in series_map.items():
        split_values = panel.split_values
        label_values = panel.label_values
        raw_feature_valid = panel.raw_feature_valid
        for target_idx in range(int(lookback_window) - 1, len(panel.frame) - int(pred_len)):
            split_name = str(split_values[target_idx])
            if split_name not in split_set:
                continue

            future_splits = split_values[target_idx + 1 : target_idx + 1 + int(pred_len)]
            if len(future_splits) != int(pred_len):
                continue
            if np.any(future_splits != split_name):
                continue

            target_labels = label_values[target_idx]
            if np.isnan(target_labels[required_indices]).any():
                continue

            context_valid = raw_feature_valid[
                target_idx - int(lookback_window) + 1 : target_idx + 1
            ]
            if len(context_valid) != int(lookback_window) or not bool(np.all(context_valid)):
                continue

            target_date = pd.Timestamp(panel.datetimes[target_idx])
            assert isinstance(target_date, pd.Timestamp)  # narrows pandas-stub Timestamp|NaTType
            descriptors = buckets[split_name][target_date]
            if max_instruments_per_date is not None and len(descriptors) >= int(
                max_instruments_per_date
            ):
                continue
            descriptors.append(
                WindowDescriptor(instrument=str(instrument), target_index=target_idx)
            )

    if max_dates_per_split is not None:
        trimmed: dict[str, dict[pd.Timestamp, list[WindowDescriptor]]] = {}
        for split_name, date_map in buckets.items():
            selected_dates = sorted(date_map.keys())[: int(max_dates_per_split)]
            trimmed[split_name] = {date: date_map[date] for date in selected_dates}
        return trimmed
    return buckets


__all__ = [
    "FeaturePanelWindowDataset",
    "build_candidate_buckets",
    "build_instrument_panels",
    "load_feature_panel",
    "resolve_feature_panel_path_from_config",
]
