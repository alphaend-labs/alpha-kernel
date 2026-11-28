"""Fixed-epoch refitting after leakage-safe validation model selection."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch

from model_bench.core.context import RunContext

from .adapters import build_adapter
from .config import resolve_train_defaults, validate_train_config
from .datasets import build_dataloaders, build_torch_datasets
from .io import load_dataset_npz, save_prediction_frame
from .losses import build_loss
from .metrics import build_metrics
from .model_loader import build_model_from_config
from .optim import build_optimizer, build_scheduler
from .schemas import summarize_dataset_meta, validate_prediction_frame, validate_training_dataset
from .trainer import TorchTrainer, resolve_torch_device


class FixedEpochTrainer(TorchTrainer):
    """TorchTrainer variant used only for validation-selected fixed-epoch refits."""

    def fit_fixed_epochs(
        self,
        train_loader,
        *,
        epochs: int,
        checkpoint_path,
    ) -> dict[str, Any]:
        total_epochs = int(epochs)
        if total_epochs <= 0:
            raise ValueError("refit epochs must be positive.")
        history: list[dict[str, Any]] = []
        for epoch in range(1, total_epochs + 1):
            train_stats = self._run_train_epoch(
                train_loader,
                epoch=epoch,
                max_epochs=total_epochs,
            )
            history.append({"epoch": epoch, **train_stats})
            if self.scheduler is not None:
                self.scheduler.step()
        final_loss = float(history[-1]["loss"])
        self._save_checkpoint(
            path=checkpoint_path,
            epoch=total_epochs,
            metric_value=final_loss,
            is_best=True,
        )
        return {
            "epochs": total_epochs,
            "final_train_loss": final_loss,
            "train_history": history,
            "checkpoint_path": str(checkpoint_path),
        }


def run_fixed_epoch_refit(
    ctx: RunContext,
    *,
    epochs: int,
    merge_splits: tuple[str, ...] = ("train", "valid"),
) -> dict[str, Any]:
    """Retrain a fresh model on pre-test splits and emit frozen test predictions."""
    total_epochs = int(epochs)
    if total_epochs <= 0:
        raise ValueError("refit epochs must be positive.")
    resolved = resolve_train_defaults(ctx.config)
    if not bool(resolved.get("train", {}).get("enabled", False)):
        raise ValueError("Fixed-epoch refit requires train.enabled=true.")
    validate_train_config(resolved)
    train_cfg = resolved["train"]
    if str(train_cfg.get("backend", "")).strip().lower() != "pytorch":
        raise ValueError("Fixed-epoch refit currently supports only the PyTorch backend.")

    dataset = load_dataset_npz(
        str(resolved["outputs"]["dataset_path"]),
        lazy=bool(train_cfg.get("lazy_load_dataset", False)),
    )
    validate_training_dataset(dataset)
    split_values = np.asarray(dataset["split"]).astype(object, copy=True)
    merge_mask = np.isin(split_values.astype(str), [str(value) for value in merge_splits])
    split_values[merge_mask] = "train"
    dataset["split"] = split_values
    dataset_meta = summarize_dataset_meta(dataset)
    datasets = build_torch_datasets(dataset)
    loaders = build_dataloaders(datasets, train_cfg)
    if "train" not in loaders or "test" not in loaders:
        raise ValueError("Fixed-epoch refit requires merged train data and a test split.")

    seed = int(resolved.get("runtime", {}).get("seed", 42))
    _seed_refit(seed)
    model, resolved_model_cfg = build_model_from_config(
        train_cfg["model"],
        dataset_meta=dataset_meta,
    )
    label_cols = dataset_meta["label_cols"]
    adapter = build_adapter(resolved_model_cfg["family"], label_cols=label_cols)
    adapter.validate_model(model)
    loss_fn = build_loss(train_cfg["loss"])
    metrics = build_metrics(train_cfg["metric"]["names"])
    optimizer = build_optimizer(model, train_cfg)
    scheduler = build_scheduler(optimizer, train_cfg)
    device = resolve_torch_device(resolved["runtime"])
    trainer = FixedEpochTrainer(
        model=model,
        adapter=adapter,
        loss_fn=loss_fn,
        metrics=metrics,
        optimizer=optimizer,
        scheduler=scheduler,
        train_config=train_cfg,
        ctx=ctx,
        device=device,
        label_cols=label_cols,
        model_name=str(resolved_model_cfg["name"]),
    )
    checkpoint_path = ctx.paths.checkpoints_dir / "final_refit.pt"
    fit_summary = trainer.fit_fixed_epochs(
        loaders["train"],
        epochs=total_epochs,
        checkpoint_path=checkpoint_path,
    )
    test_predictions = trainer.predict(loaders["test"], split="test")
    validate_prediction_frame(test_predictions)
    prediction_path = ctx.paths.predictions_dir / "test_predictions.parquet"
    save_prediction_frame(test_predictions, str(prediction_path))
    return {
        **fit_summary,
        "model_name": str(resolved_model_cfg["name"]),
        "resolved_model_config": resolved_model_cfg,
        "device": str(device),
        "seed": seed,
        "merged_splits": list(merge_splits),
        "train_rows": int(len(datasets["train"])),
        "test_rows": int(len(datasets["test"])),
        "test_prediction_path": str(prediction_path),
    }


def _seed_refit(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


__all__ = ["FixedEpochTrainer", "run_fixed_epoch_refit"]
