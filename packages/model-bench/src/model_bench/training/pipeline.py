"""Training pipeline implementation."""

from __future__ import annotations

from typing import Any

from model_bench.core.artifact_spec import write_stage_summary
from model_bench.core.context import RunContext

from .adapters import build_adapter
from .config import resolve_train_defaults, validate_train_config
from .datasets import build_dataloaders, build_torch_datasets
from .io import load_dataset_npz, save_metrics, save_prediction_frame
from .losses import build_loss
from .metrics import build_metrics
from .model_loader import build_model_from_config
from .optim import build_optimizer, build_scheduler
from .plots import save_training_curves
from .schemas import summarize_dataset_meta, validate_prediction_frame, validate_training_dataset
from .trainer import TorchTrainer, resolve_torch_device


def run_train_pipeline(ctx: RunContext) -> dict[str, Any]:
    """Run the training stage on the dataset artifact produced by model_bench.data."""
    resolved_config = resolve_train_defaults(ctx.config)
    validate_train_config(resolved_config)
    train_cfg = resolved_config["train"]
    backend = str(train_cfg.get("backend", "pytorch")).strip().lower()

    if backend == "kronos":
        from .kronos_pipeline import run_kronos_train_pipeline

        return run_kronos_train_pipeline(ctx, resolved_config)
    if backend == "tabular":
        from .tabular_pipeline import run_tabular_train_pipeline

        return run_tabular_train_pipeline(ctx, resolved_config)

    lazy_load_dataset = bool(train_cfg.get("lazy_load_dataset", False))
    if lazy_load_dataset:
        ctx.logger.info(
            "Loading dataset lazily from NPZ: %s", resolved_config["outputs"]["dataset_path"]
        )
    dataset = load_dataset_npz(
        resolved_config["outputs"]["dataset_path"],
        lazy=lazy_load_dataset,
    )
    validate_training_dataset(dataset)
    dataset_meta = summarize_dataset_meta(dataset)

    datasets = build_torch_datasets(dataset)
    loaders = build_dataloaders(datasets, train_cfg)
    if "train" not in loaders:
        raise ValueError("Dataset artifact does not contain a train split.")
    if "valid" not in loaders:
        raise ValueError("Dataset artifact does not contain a valid split.")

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
    device = resolve_torch_device(resolved_config["runtime"])
    trainer = TorchTrainer(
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

    fit_summary = trainer.fit(
        train_loader=loaders["train"],
        valid_loader=loaders["valid"],
    )
    trainer.load_best_checkpoint()

    val_predictions = trainer.predict(loaders["valid"], split="valid")
    validate_prediction_frame(val_predictions)
    save_prediction_frame(
        val_predictions,
        str(ctx.paths.predictions_dir / "val_predictions.parquet"),
    )

    test_predictions = None
    if "test" in loaders:
        test_predictions = trainer.predict(loaders["test"], split="test")
        validate_prediction_frame(test_predictions)
        save_prediction_frame(
            test_predictions,
            str(ctx.paths.predictions_dir / "test_predictions.parquet"),
        )

    best_val_metrics = fit_summary.get("best_val_metrics", {})
    figure_paths = save_training_curves(
        train_history=fit_summary.get("train_history", []),
        val_history=fit_summary.get("val_history", []),
        figures_dir=ctx.paths.figures_dir,
    )
    save_metrics(fit_summary, str(ctx.paths.metrics_dir / "train_metrics.json"))
    save_metrics(best_val_metrics, str(ctx.paths.metrics_dir / "val_metrics.json"))

    summary = {
        "stage": "train",
        "status": "completed",
        "model_name": resolved_model_cfg["name"],
        "model_family": resolved_model_cfg["family"],
        "resolved_model_config": resolved_model_cfg,
        "device": str(device),
        "dataset_meta": dataset_meta,
        "best_epoch": fit_summary["best_epoch"],
        "best_metric": fit_summary["best_metric"],
        "primary_metric": fit_summary["primary_metric"],
        "best_val_metrics": best_val_metrics,
        "figure_paths": figure_paths,
        "best_checkpoint_path": fit_summary["best_checkpoint_path"],
        "last_checkpoint_path": fit_summary["last_checkpoint_path"],
        "epoch_checkpoint_paths": fit_summary.get("epoch_checkpoint_paths", []),
        "val_prediction_path": str(ctx.paths.predictions_dir / "val_predictions.parquet"),
        "test_prediction_path": (
            str(ctx.paths.predictions_dir / "test_predictions.parquet")
            if test_predictions is not None
            else None
        ),
    }
    write_stage_summary(ctx.paths.manifests_dir, "train_stage_summary.json", summary)
    ctx.logger.info("Training stage completed for model %s.", resolved_model_cfg["name"])
    return summary
