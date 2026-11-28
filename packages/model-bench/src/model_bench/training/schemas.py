"""Training artifact and prediction schema validation."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import torch

from factor_kernel.schemas import (
    REQUIRED_PREDICTION_COLS,  # noqa: F401  (re-export: SPEC-0003 single source)
    validate_prediction_frame,  # noqa: F401  (re-export: SPEC-0003 single source)
)
from model_bench.data.schemas import infer_dataset_layout, validate_window_dataset

NON_FINITE_CHECK_CHUNK_SIZE = 4096


def validate_training_dataset(
    dataset: dict[str, Any],
    *,
    allow_non_finite_features: bool = False,
) -> None:
    """Validate the training dataset artifact produced by the data stage.

    PyTorch callers reject non-finite feature values by default. Tabular callers
    may opt in when their configured missing-value policy handles them explicitly.
    """
    validate_window_dataset(dataset)
    if not allow_non_finite_features:
        features = dataset["X"]
        for start in range(0, features.shape[0], NON_FINITE_CHECK_CHUNK_SIZE):
            chunk = features[start : start + NON_FINITE_CHECK_CHUNK_SIZE]
            if not np.isfinite(chunk).all():
                raise ValueError(
                    "Training dataset contains non-finite feature values; either rebuild it "
                    "with drop_nan_features=true or use an explicit tabular missing-value policy."
                )

    for key in ["feature_cols", "label_cols"]:
        if key not in dataset:
            raise ValueError(f"Training dataset missing key: {key}")
        if len(dataset[key]) == 0:
            raise ValueError(f"Training dataset key '{key}' is empty.")


def validate_batch_dict(batch: dict[str, Any]) -> None:
    """Validate a collated training batch."""
    required = ["X", "y", "instrument", "datetime", "split"]
    missing = [key for key in required if key not in batch]
    if missing:
        raise ValueError(f"Training batch missing keys: {missing}")

    x = batch["X"]
    y = batch["y"]
    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        raise ValueError("Batch X and y must be torch.Tensor instances.")
    if x.ndim == 4:
        _validate_cross_section_batch(batch, x=x, y=y)
        return

    if x.ndim != 3:
        raise ValueError(f"Batch X must be 3D [B, T, C] or 4D [B, S, T, C], got ndim={x.ndim}.")
    if y.ndim != 2:
        raise ValueError(f"Batch y must be 2D [B, K], got ndim={y.ndim}.")
    if x.shape[0] != y.shape[0]:
        raise ValueError("Batch X and y must share the same batch dimension.")

    for key in ["instrument", "datetime", "split"]:
        if len(batch[key]) != x.shape[0]:
            raise ValueError(
                f"Batch metadata length mismatch for '{key}': "
                f"expected {x.shape[0]}, got {len(batch[key])}."
            )


def label_col_to_horizon(label_col: str, fallback_idx: int) -> str:
    """Convert label column names like label_5d or label_5m to a horizon string."""
    match = re.fullmatch(r"label_(\d+)([dm])", str(label_col))
    if match:
        return f"{match.group(1)}{match.group(2)}"
    return f"h{fallback_idx}"


def summarize_dataset_meta(dataset: dict[str, Any]) -> dict[str, Any]:
    """Extract dataset metadata for model construction."""
    x = dataset["X"]
    y = dataset["y"]
    feature_cols = [str(col) for col in dataset.get("feature_cols", [])]
    label_cols = [str(col) for col in dataset.get("label_cols", [])]
    layout = infer_dataset_layout(dataset)
    task_type = _metadata_text(dataset.get("task_type", "regression"), default="regression")
    if layout == "cross_section":
        meta = {
            "dataset_layout": layout,
            "num_samples": int(x.shape[0]),
            "num_dates": int(x.shape[0]),
            "num_stocks": int(x.shape[1]),
            "cross_section_size": int(x.shape[1]),
            "seq_len": int(x.shape[2]),
            "input_dim": int(x.shape[3]),
            "output_dim": int(y.shape[2]),
            "feature_cols": feature_cols,
            "label_cols": label_cols,
            "task_type": task_type,
        }
    else:
        meta = {
            "dataset_layout": layout,
            "num_samples": int(x.shape[0]),
            "seq_len": int(x.shape[1]),
            "input_dim": int(x.shape[2]),
            "output_dim": int(y.shape[1]),
            "feature_cols": feature_cols,
            "label_cols": label_cols,
            "task_type": task_type,
        }
    if task_type == "classification":
        meta["num_classes"] = _infer_num_classes(dataset, y, output_dim=meta["output_dim"])
    return meta


def _metadata_text(value: Any, *, default: str) -> str:
    """Read scalar metadata stored either as a Python value or a NumPy scalar array."""
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            value = value.item()
        elif value.size == 1:
            value = value.reshape(-1)[0]
    text = str(value).strip().lower()
    return text or default


def _infer_num_classes(
    dataset: dict[str, Any],
    labels: np.ndarray,
    *,
    output_dim: int,
) -> int:
    """Infer the classifier head width from class metadata or integer labels."""
    if int(output_dim) != 1:
        raise ValueError(
            f"Classification datasets must have exactly one label column; got {output_dim}."
        )

    class_names = dataset.get("class_names")
    if class_names is not None:
        names = np.asarray(class_names)
        if names.ndim != 1 or names.size == 0:
            raise ValueError("Classification dataset class_names must be a non-empty 1D array.")
        num_classes = int(names.size)
    else:
        num_classes = 0

    values = np.asarray(labels).reshape(-1)
    try:
        finite = values[np.isfinite(values)]
    except TypeError as exc:
        raise ValueError("Classification labels must be numeric integer values.") from exc
    if finite.size and (not np.equal(finite, np.floor(finite)).all() or finite.min() < 0):
        raise ValueError("Classification labels must contain non-negative integer values.")
    if finite.size and num_classes == 0:
        num_classes = int(finite.max()) + 1
    if num_classes <= 0:
        raise ValueError(
            "Classification dataset must provide non-empty class_names or at least one label."
        )
    if finite.size and int(finite.max()) >= num_classes:
        raise ValueError(
            "Classification labels contain a class outside class_names: "
            f"max label {int(finite.max())}, num_classes {num_classes}."
        )
    return num_classes


def _validate_cross_section_batch(
    batch: dict[str, Any],
    x: torch.Tensor,
    y: torch.Tensor,
) -> None:
    if y.ndim != 3:
        raise ValueError(f"Cross-section batch y must be 3D [B, S, K], got ndim={y.ndim}.")
    if x.shape[:2] != y.shape[:2]:
        raise ValueError("Cross-section batch X and y must share the same [B, S] dimensions.")
    valid_mask = batch.get("valid_mask")
    if not isinstance(valid_mask, torch.Tensor):
        raise ValueError("Cross-section batch requires valid_mask as a torch.Tensor.")
    if valid_mask.ndim != 2:
        raise ValueError(
            f"Cross-section batch valid_mask must be 2D [B, S], got ndim={valid_mask.ndim}."
        )
    if tuple(valid_mask.shape) != tuple(x.shape[:2]):
        raise ValueError("Cross-section valid_mask must share X's [B, S] dimensions.")
    if valid_mask.dtype != torch.bool:
        raise ValueError("Cross-section valid_mask must have boolean dtype.")

    batch_size, stock_size = x.shape[:2]
    for key in ["datetime", "split"]:
        if len(batch[key]) != batch_size:
            raise ValueError(
                f"Cross-section metadata length mismatch for '{key}': "
                f"expected {batch_size}, got {len(batch[key])}."
            )

    instruments = batch["instrument"]
    if len(instruments) != batch_size:
        raise ValueError(
            "Cross-section instrument metadata must be nested by batch item with length B."
        )
    for item in instruments:
        if len(item) != stock_size:
            raise ValueError(
                f"Cross-section instrument metadata inner length mismatch: "
                f"expected {stock_size}, got {len(item)}."
            )
