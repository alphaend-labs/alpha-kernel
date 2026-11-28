"""Leakage-safe Alpha150 datasets for neural factor combinations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_kernel.factors.factor_matrix import FactorMatrix
from model_bench.core.artifact_spec import WINDOW_DATASET_SPEC, stamp_npz_payload

from .schemas import validate_window_dataset
from .window import build_single_asset_windows


@dataclass(frozen=True)
class NeuralFactorPreprocessor:
    """Training-only feature eligibility and neutral missing-value policy."""

    factor_ids: tuple[str, ...]
    active_indices: np.ndarray
    coverage: np.ndarray
    min_coverage: float
    missing_policy: str = "neutral"

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Select eligible factors and replace missing observations with neutral zero."""
        matrix = _validate_values(values)
        if matrix.shape[1] != len(self.factor_ids):
            raise ValueError("Feature count differs from the fitted neural preprocessor.")
        selected = matrix[:, self.active_indices].astype(np.float32, copy=True)
        selected[~np.isfinite(selected)] = 0.0
        return selected

    @property
    def active_factor_ids(self) -> tuple[str, ...]:
        return tuple(self.factor_ids[index] for index in self.active_indices)

    def to_payload(self) -> dict[str, Any]:
        return {
            "factor_ids": list(self.factor_ids),
            "active_factor_ids": list(self.active_factor_ids),
            "active_indices": self.active_indices.tolist(),
            "training_coverage": self.coverage.tolist(),
            "min_coverage": self.min_coverage,
            "missing_policy": self.missing_policy,
        }


@dataclass(frozen=True)
class Alpha150TransformerDataset:
    """Window dataset and the fitted preprocessing/split contracts."""

    dataset: dict[str, Any]
    preprocessor: NeuralFactorPreprocessor
    split_frame: pd.DataFrame
    available_component_count: np.ndarray
    contract: dict[str, Any]


def build_alpha150_transformer_dataset(
    matrix: FactorMatrix,
    *,
    lookback: int,
    train_start: str | pd.Timestamp,
    train_end: str | pd.Timestamp,
    valid_start: str | pd.Timestamp,
    valid_end: str | pd.Timestamp,
    test_start: str | pd.Timestamp,
    test_end: str | pd.Timestamp,
    purge_dates: int,
    min_factor_coverage: float,
    min_available_components: int,
    missing_policy: str = "neutral",
) -> Alpha150TransformerDataset:
    """Build an iTransformer-ready dataset without fitting on validation/test rows."""
    if int(lookback) <= 0:
        raise ValueError("lookback must be positive.")
    if int(purge_dates) < 0:
        raise ValueError("purge_dates cannot be negative.")
    if not 0.0 <= float(min_factor_coverage) <= 1.0:
        raise ValueError("min_factor_coverage must be within [0, 1].")
    factor_count = len(matrix.factor_ids)
    if not 1 <= int(min_available_components) <= factor_count:
        raise ValueError("min_available_components must be within the factor count.")
    normalized_missing = str(missing_policy).strip().lower()
    if normalized_missing != "neutral":
        raise ValueError("iTransformer currently requires missing_policy='neutral'.")

    keys = matrix.keys[["datetime", "instrument"]].copy()
    keys["datetime"] = pd.to_datetime(keys["datetime"])
    split_frame = assign_purged_time_splits(
        keys["datetime"],
        train_start=train_start,
        train_end=train_end,
        valid_start=valid_start,
        valid_end=valid_end,
        test_start=test_start,
        test_end=test_end,
        purge_dates=purge_dates,
    )
    train_mask = split_frame["split"].eq("train").to_numpy()
    preprocessor = fit_neural_factor_preprocessor(
        matrix.values,
        matrix.factor_ids,
        train_mask=train_mask,
        min_coverage=min_factor_coverage,
        missing_policy=normalized_missing,
    )
    transformed = preprocessor.transform(matrix.values)
    available_count = np.isfinite(matrix.values).sum(axis=1).astype(np.int32)

    feature_cols = [f"alpha150_{factor_id}" for factor_id in preprocessor.active_factor_ids]
    feature_frame = pd.DataFrame(transformed, columns=feature_cols)
    panel = pd.concat([keys.reset_index(drop=True), feature_frame], axis=1)
    panel[matrix.target_col] = np.asarray(matrix.target, dtype=np.float32)
    panel["split"] = split_frame["split"].to_numpy()
    usable_target = np.isfinite(panel[matrix.target_col].to_numpy()) & (
        available_count >= int(min_available_components)
    )
    panel.loc[~usable_target, matrix.target_col] = np.nan

    dataset = build_single_asset_windows(
        panel,
        feature_cols=feature_cols,
        label_cols=[matrix.target_col],
        lookback=int(lookback),
        drop_nan_window=True,
    )
    contract = {
        "schema_version": "alpha150_itransformer_dataset_v1",
        "factor_ids": list(matrix.factor_ids),
        "active_factor_ids": list(preprocessor.active_factor_ids),
        "target_col": matrix.target_col,
        "target_transform": matrix.target_transform,
        "normalization": "qlib_cs_rank",
        "missing_policy": normalized_missing,
        "lookback": int(lookback),
        "purge_dates": int(purge_dates),
        "min_factor_coverage": float(min_factor_coverage),
        "min_available_components": int(min_available_components),
        "split": {
            "train_start": _date_string(train_start),
            "train_end": _date_string(train_end),
            "valid_start": _date_string(valid_start),
            "valid_end": _date_string(valid_end),
            "test_start": _date_string(test_start),
            "test_end": _date_string(test_end),
        },
        "preprocessor": preprocessor.to_payload(),
    }
    dataset["alpha150_contract"] = np.array(
        json.dumps(contract, ensure_ascii=False, sort_keys=True)
    )
    dataset = stamp_npz_payload(dataset, WINDOW_DATASET_SPEC)
    validate_window_dataset(dataset)
    return Alpha150TransformerDataset(
        dataset=dataset,
        preprocessor=preprocessor,
        split_frame=split_frame,
        available_component_count=available_count,
        contract=contract,
    )


def fit_neural_factor_preprocessor(
    values: np.ndarray,
    factor_ids: tuple[str, ...] | list[str],
    *,
    train_mask: np.ndarray,
    min_coverage: float,
    missing_policy: str = "neutral",
) -> NeuralFactorPreprocessor:
    """Fit feature eligibility exclusively from training rows."""
    matrix = _validate_values(values)
    ids = tuple(str(value) for value in factor_ids)
    mask = np.asarray(train_mask, dtype=bool)
    if len(ids) != matrix.shape[1] or len(set(ids)) != len(ids):
        raise ValueError("factor_ids must be unique and match the feature count.")
    if mask.shape != (matrix.shape[0],) or not mask.any():
        raise ValueError("train_mask must select at least one matrix row.")
    if str(missing_policy).strip().lower() != "neutral":
        raise ValueError("Neural factor preprocessing currently supports only neutral missing.")
    coverage = np.isfinite(matrix[mask]).mean(axis=0).astype(np.float64)
    active_indices = np.flatnonzero(coverage >= float(min_coverage)).astype(np.int64)
    if not len(active_indices):
        raise ValueError("No factors meet min_factor_coverage on training rows.")
    return NeuralFactorPreprocessor(
        factor_ids=ids,
        active_indices=active_indices,
        coverage=coverage,
        min_coverage=float(min_coverage),
    )


def assign_purged_time_splits(
    dates: pd.Series | np.ndarray,
    *,
    train_start: str | pd.Timestamp,
    train_end: str | pd.Timestamp,
    valid_start: str | pd.Timestamp,
    valid_end: str | pd.Timestamp,
    test_start: str | pd.Timestamp,
    test_end: str | pd.Timestamp,
    purge_dates: int,
) -> pd.DataFrame:
    """Assign end-date splits and purge labels unavailable at train/valid boundaries."""
    normalized_dates = pd.Series(pd.to_datetime(dates), copy=False).reset_index(drop=True)
    periods = {
        "train": (pd.Timestamp(train_start), pd.Timestamp(train_end)),
        "valid": (pd.Timestamp(valid_start), pd.Timestamp(valid_end)),
        "test": (pd.Timestamp(test_start), pd.Timestamp(test_end)),
    }
    previous_end: pd.Timestamp | None = None
    for name, (start, end) in periods.items():
        if start > end:
            raise ValueError(f"{name}_start must not be after {name}_end.")
        if previous_end is not None and start <= previous_end:
            raise ValueError("train, valid, and test periods must be strictly ordered.")
        previous_end = end

    split = np.full(len(normalized_dates), "unused", dtype=object)
    purged = np.zeros(len(normalized_dates), dtype=bool)
    for name, (start, end) in periods.items():
        period_mask = normalized_dates.between(start, end).to_numpy()
        split[period_mask] = name
        if name == "test" or int(purge_dates) == 0:
            continue
        calendar = pd.DatetimeIndex(pd.unique(normalized_dates[period_mask])).sort_values()
        if len(calendar) <= int(purge_dates):
            raise ValueError(f"{name} period has no dates left after purging.")
        purge_calendar = calendar[-int(purge_dates) :]
        purge_mask = period_mask & normalized_dates.isin(purge_calendar).to_numpy()
        split[purge_mask] = "unused"
        purged[purge_mask] = True
    return pd.DataFrame({"datetime": normalized_dates, "split": split, "purged": purged})


def save_uncompressed_window_dataset(dataset: dict[str, Any], path: str | Path) -> None:
    """Atomically save an uncompressed NPZ so large numeric members can be memory-mapped."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp.npz")
    try:
        np.savez(temporary_path, **dataset)
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _validate_values(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values)
    if matrix.ndim != 2:
        raise ValueError("Factor values must be a two-dimensional matrix.")
    return matrix


def _date_string(value: str | pd.Timestamp) -> str:
    return pd.Timestamp(value).date().isoformat()


__all__ = [
    "Alpha150TransformerDataset",
    "NeuralFactorPreprocessor",
    "assign_purged_time_splits",
    "build_alpha150_transformer_dataset",
    "fit_neural_factor_preprocessor",
    "save_uncompressed_window_dataset",
]
