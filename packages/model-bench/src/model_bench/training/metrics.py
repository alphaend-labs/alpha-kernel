"""Validation metrics for training."""

from __future__ import annotations

from typing import Any

import numpy as np

from .correlation import columnwise_group_ic_numpy


class BaseMetric:
    """Base validation metric."""

    name = "base"

    def compute(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> float:
        raise NotImplementedError


class MSEMetric(BaseMetric):
    name = "mse"

    def compute(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> float:
        return float(np.mean((preds - targets) ** 2))


class MAEMetric(BaseMetric):
    name = "mae"

    def compute(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> float:
        return float(np.mean(np.abs(preds - targets)))


class RMSEMetric(BaseMetric):
    name = "rmse"

    def compute(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> float:
        return float(np.sqrt(np.mean((preds - targets) ** 2)))


class ICMetric(BaseMetric):
    name = "ic"

    def __init__(self, eps: float = 1.0e-8, min_group_size: int = 2) -> None:
        self.eps = float(eps)
        self.min_group_size = int(min_group_size)

    def compute(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> float:
        if metadata is None or "datetime" not in metadata:
            raise ValueError("IC metric requires metadata['datetime'].")
        try:
            columnwise = columnwise_group_ic_numpy(
                preds=preds,
                targets=targets,
                group_keys=metadata["datetime"],
                eps=self.eps,
                min_group_size=self.min_group_size,
            )
        except ValueError:
            return float("nan")
        valid = np.isfinite(columnwise)
        if not np.any(valid):
            return float("nan")
        return float(columnwise[valid].mean())


class AccuracyMetric(BaseMetric):
    name = "accuracy"

    def compute(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> float:
        del metadata
        pred_cls = np.asarray(preds).reshape(-1).astype(int)
        target_cls = np.asarray(targets).reshape(-1).astype(int)
        if target_cls.size == 0:
            return float("nan")
        return float(np.mean(pred_cls == target_cls))


class MacroF1Metric(BaseMetric):
    name = "macro_f1"

    def compute(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> float:
        del metadata
        pred_cls = np.asarray(preds).reshape(-1).astype(int)
        target_cls = np.asarray(targets).reshape(-1).astype(int)
        classes = np.union1d(pred_cls, target_cls)
        if classes.size == 0:
            return float("nan")
        f1_values: list[float] = []
        for cls in classes:
            tp = float(np.sum((pred_cls == cls) & (target_cls == cls)))
            fp = float(np.sum((pred_cls == cls) & (target_cls != cls)))
            fn = float(np.sum((pred_cls != cls) & (target_cls == cls)))
            denom = 2.0 * tp + fp + fn
            f1_values.append(0.0 if denom <= 0 else 2.0 * tp / denom)
        return float(np.mean(f1_values))


def build_metrics(metric_names: list[str]) -> list[BaseMetric]:
    """Build metric objects from a list of names."""
    metrics: list[BaseMetric] = []
    for raw_name in metric_names:
        name = str(raw_name).strip().lower()
        if name == "mse":
            metrics.append(MSEMetric())
        elif name == "mae":
            metrics.append(MAEMetric())
        elif name == "rmse":
            metrics.append(RMSEMetric())
        elif name == "ic":
            metrics.append(ICMetric())
        elif name == "accuracy":
            metrics.append(AccuracyMetric())
        elif name in {"macro_f1", "f1"}:
            metrics.append(MacroF1Metric())
        else:
            raise ValueError(f"Unsupported metric: {name}")
    return metrics


def compute_metric_dict(
    preds: np.ndarray,
    targets: np.ndarray,
    metrics: list[BaseMetric],
    label_cols: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Compute overall and per-target metrics."""
    results: dict[str, float] = {}
    for metric in metrics:
        results[metric.name] = metric.compute(preds, targets, metadata=metadata)

    if label_cols and preds.ndim == 2 and targets.ndim == 2 and preds.shape[1] == len(label_cols):
        for col_idx, label_col in enumerate(label_cols):
            for metric in metrics:
                key = f"{metric.name}/{label_col}"
                results[key] = metric.compute(
                    preds[:, col_idx],
                    targets[:, col_idx],
                    metadata=metadata,
                )
    return results
