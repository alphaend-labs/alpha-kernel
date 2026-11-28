"""Training curve plotting helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def save_training_curves(
    train_history: list[dict[str, Any]],
    val_history: list[dict[str, Any]],
    figures_dir: str | Path,
) -> dict[str, str]:
    """Save standard training curves and return their paths."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved: dict[str, str] = {}
    if train_history and val_history:
        loss_path = out_dir / "loss_curve.png"
        _plot_loss_curve(train_history, val_history, loss_path)
        saved["loss_curve_path"] = str(loss_path)

        metric_keys = _collect_overall_metric_keys(val_history)
        if metric_keys:
            metric_path = out_dir / "validation_metrics.png"
            _plot_validation_metrics(val_history, metric_keys, metric_path)
            saved["validation_metrics_curve_path"] = str(metric_path)
    return saved


def _plot_loss_curve(
    train_history: list[dict[str, Any]],
    val_history: list[dict[str, Any]],
    path: Path,
) -> None:
    epochs = [int(item["epoch"]) for item in train_history]
    train_loss = [float(item["loss"]) for item in train_history]
    val_loss = [float(item["loss"]) for item in val_history]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, label="train_loss", linewidth=2)
    plt.plot(epochs, val_loss, label="valid_loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_validation_metrics(
    val_history: list[dict[str, Any]],
    metric_keys: list[str],
    path: Path,
) -> None:
    epochs = [int(item["epoch"]) for item in val_history]

    plt.figure(figsize=(9, 5))
    for key in metric_keys:
        values = [float(item[key]) for item in val_history]
        plt.plot(epochs, values, label=key, linewidth=2)

    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.title("Validation Metrics")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _collect_overall_metric_keys(val_history: list[dict[str, Any]]) -> list[str]:
    if not val_history:
        return []
    preferred_order = ["ic", "mse", "mae", "rmse"]
    available = [
        key for key in val_history[0].keys() if key not in {"epoch", "loss"} and "/" not in key
    ]
    return [key for key in preferred_order if key in available]
