"""Lightweight contract check for the training stage."""

from __future__ import annotations

import argparse
import json
from typing import Any, cast

from model_bench.core import build_run_context, resolve_config
from model_bench.core.project import default_config

from .adapters import build_adapter
from .config import resolve_train_defaults, validate_train_config
from .datasets import build_dataloaders, build_torch_datasets
from .io import load_dataset_npz, save_metrics
from .losses import build_loss
from .metrics import build_metrics, compute_metric_dict
from .model_loader import build_model_from_config
from .optim import build_optimizer, build_scheduler
from .schemas import (
    summarize_dataset_meta,
    validate_batch_dict,
    validate_prediction_frame,
    validate_training_dataset,
)
from .trainer import resolve_torch_device


def run_train_contract_check(
    config_path: str,
    overrides: list[str] | None = None,
) -> dict[str, Any]:
    """Validate the main training contracts without running a full fit loop."""
    config = resolve_config(config_path=config_path, overrides=overrides, stage="train")
    config = resolve_train_defaults(config)
    config.setdefault("train", {})["enabled"] = True

    ctx = build_run_context(config)
    validate_train_config(config)

    dataset = load_dataset_npz(config["outputs"]["dataset_path"])
    validate_training_dataset(dataset)
    dataset_meta = summarize_dataset_meta(dataset)

    datasets = build_torch_datasets(dataset)
    loaders = build_dataloaders(datasets, config["train"])
    if "train" not in loaders:
        raise ValueError("Dataset artifact does not contain a train split.")
    if "valid" not in loaders:
        raise ValueError("Dataset artifact does not contain a valid split.")

    model, resolved_model_cfg = build_model_from_config(
        config["train"]["model"],
        dataset_meta=dataset_meta,
    )
    adapter = build_adapter(resolved_model_cfg["family"], label_cols=dataset_meta["label_cols"])
    adapter.validate_model(model)

    device = resolve_torch_device(config["runtime"])
    model = model.to(device)
    loss_fn = build_loss(config["train"]["loss"])
    metrics = build_metrics(config["train"]["metric"]["names"])
    optimizer = build_optimizer(model, config["train"])
    scheduler = build_scheduler(optimizer, config["train"])

    train_batch = _next_batch(loaders["train"], split="train")
    train_prepared = adapter.prepare_batch(train_batch, device=device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    train_outputs = adapter.forward(model, train_prepared)
    train_loss = loss_fn(train_outputs, train_prepared)
    train_loss.backward()
    optimizer.step()
    if scheduler is not None:
        scheduler.step()

    valid_batch = _next_batch(loaders["valid"], split="valid")
    valid_prepared = adapter.prepare_batch(valid_batch, device=device)
    model.eval()
    valid_outputs = adapter.forward(model, valid_prepared)
    valid_loss = loss_fn(valid_outputs, valid_prepared)
    valid_preds = adapter.extract_predictions(valid_outputs).detach().cpu().numpy()
    valid_targets = adapter.extract_targets(valid_prepared).detach().cpu().numpy()
    valid_metric_dict = compute_metric_dict(
        preds=valid_preds,
        targets=valid_targets,
        metrics=metrics,
        label_cols=dataset_meta["label_cols"],
        metadata={"datetime": list(valid_prepared["datetime"])},
    )

    valid_frame = adapter.to_prediction_frame(
        outputs=valid_outputs,
        batch=valid_prepared,
        split="valid",
        model_name=str(resolved_model_cfg["name"]),
        run_id=ctx.run_id,
        label_cols=dataset_meta["label_cols"],
    )
    validate_prediction_frame(valid_frame)

    summary = {
        "stage": "train_check",
        "status": "completed",
        "run_id": ctx.run_id,
        "device": str(device),
        "dataset_meta": dataset_meta,
        "split_sizes": {split: len(cast(Any, ds)) for split, ds in datasets.items()},
        "model_name": resolved_model_cfg["name"],
        "model_family": resolved_model_cfg["family"],
        "module_path": resolved_model_cfg["module_path"],
        "train_batch_shape": list(train_prepared["X"].shape),
        "valid_batch_shape": list(valid_prepared["X"].shape),
        "train_step_loss": float(train_loss.item()),
        "valid_step_loss": float(valid_loss.item()),
        "valid_step_metrics": valid_metric_dict,
        "valid_prediction_rows": int(len(valid_frame)),
        "manifest_path": str(ctx.paths.manifests_dir / "train_check_summary.json"),
    }
    save_metrics(summary, str(summary["manifest_path"]))
    ctx.logger.info(
        "Training contract check completed for model %s on %s.",
        resolved_model_cfg["name"],
        device,
    )
    return summary


def _next_batch(loader, split: str) -> dict[str, Any]:
    """Fetch and validate the first batch from a dataloader."""
    try:
        batch = next(iter(loader))
    except StopIteration as exc:
        raise ValueError(f"{split!r} dataloader is empty.") from exc
    validate_batch_dict(batch)
    return batch


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a lightweight training contract check.")
    parser.add_argument(
        "--config",
        type=str,
        default=default_config("experiment/daily_alpha158_patchtst_1d.yaml"),
        help="Path to a runtime YAML config.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override config values using dot notation, e.g. train.model.name=mlp_baseline.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    summary = run_train_contract_check(
        config_path=args.config,
        overrides=args.overrides,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
