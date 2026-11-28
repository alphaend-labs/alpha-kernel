from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model_bench.core.artifact_spec import WINDOW_DATASET_SPEC, stamp_npz_payload
from model_bench.core.config import compute_config_digest
from model_bench.core.context import build_run_context
from model_bench.data.alpha150_transformer import save_uncompressed_window_dataset
from model_bench.training.checkpoint_audit import run_checkpoint_trajectory_audit
from model_bench.training.config import resolve_train_defaults
from model_bench.training.io import load_checkpoint, save_checkpoint
from model_bench.training.pipeline import run_train_pipeline


def _train_tiny_run_with_retained_epochs(tmp_path: Path, *, interval: int = 1):
    rng = np.random.default_rng(23)
    dates = pd.bdate_range("2020-01-01", periods=30)
    instruments = [f"S{i}" for i in range(12)]
    metadata = [(date, symbol) for date in dates for symbol in instruments]
    x = rng.normal(size=(len(metadata), 3, 4)).astype(np.float32)
    y = x[:, -1, 0] - 0.3 * x[:, -1, 1] + 0.3 * rng.normal(size=len(metadata))
    y = y.reshape(-1, 1).astype(np.float32)
    split = np.repeat(
        ["train"] * 16 + ["valid"] * 7 + ["test"] * 7,
        len(instruments),
    )
    dataset = stamp_npz_payload(
        {
            "X": x,
            "y": y,
            "instrument": np.array([item[1] for item in metadata], dtype=object),
            "datetime": np.array([item[0] for item in metadata], dtype="datetime64[ns]"),
            "split": split.astype(object),
            "feature_cols": np.array(["f1", "f2", "f3", "f4"], dtype=object),
            "label_cols": np.array(["label_1d"], dtype=object),
            "dataset_layout": np.array("single_asset", dtype=object),
        },
        WINDOW_DATASET_SPEC,
    )
    dataset_path = tmp_path / "dataset.npz"
    save_uncompressed_window_dataset(dataset, dataset_path)

    config = resolve_train_defaults(
        {
            "experiment": {"name": "audit_smoke", "tags": []},
            "runtime": {
                "seed": 5,
                "log_level": "INFO",
                "device": "cpu",
                "stage": "train",
                "config_path": str(tmp_path / "config.yaml"),
            },
            "artifacts": {
                "root_dir": str(tmp_path / "runs"),
                "run_name": "audit",
                "save_resolved_config": True,
            },
            "outputs": {"dataset_path": str(dataset_path)},
            "train": {
                "enabled": True,
                "backend": "pytorch",
                "model": {
                    "name": "smoke_mlp",
                    "module_path": "model_bench.models.mlp_baseline",
                    "family": "window_seq",
                    "build_fn": "build_model",
                    "output_dim": 1,
                },
                "loss": {"name": "mse"},
                "metric": {"names": ["mse", "ic"]},
                "batch_mode": "by_datetime",
                "batch_size": 16,
                "num_workers": 0,
                "pin_memory": False,
                "max_epochs": 3,
                "patience": 50,
                "lr": 1.0e-2,
                "weight_decay": 0.0,
                "amp": False,
                "checkpointing": {"retain_epochs": True, "interval": interval},
            },
            "eval": {"enabled": False},
        }
    )
    config["runtime"]["config_digest"] = compute_config_digest(config)
    ctx = build_run_context(config)
    summary = run_train_pipeline(ctx)
    return ctx, summary


def test_checkpoint_audit_replays_epochs_and_writes_trajectory(tmp_path: Path) -> None:
    ctx, train_summary = _train_tiny_run_with_retained_epochs(tmp_path)
    assert [Path(path).name for path in train_summary["epoch_checkpoint_paths"]] == [
        f"epoch_{epoch:04d}.pt" for epoch in range(1, 4)
    ]

    audit = run_checkpoint_trajectory_audit(ctx.paths.run_dir, device="cpu")

    assert audit["diagnostic_only"] is True
    assert audit["epochs"] == [1, 2, 3]
    assert audit["source_config_digest"] == ctx.config_digest
    assert audit["splits"] == ["valid", "test"]
    assert audit["include_backtest"] is False

    epoch_metrics = pd.read_parquet(audit["artifacts"]["epoch_metrics"])
    replay_rows = epoch_metrics[epoch_metrics["metric_group"] != "optimization_history"]
    assert set(replay_rows["split"]) == {"valid", "test"}
    assert {"predictive", "context", "optimization_history"} <= set(epoch_metrics["metric_group"])

    history = json.loads((ctx.paths.metrics_dir / "train_metrics.json").read_text())
    for record in history["val_history"]:
        epoch = int(record["epoch"])
        rows = epoch_metrics[
            (epoch_metrics["epoch"] == epoch) & (epoch_metrics["split"] == "valid")
        ]
        audit_loss = rows[(rows["metric"] == "loss") & (rows["horizon"] == "all")]["value"].item()
        audit_ic = rows[(rows["metric"] == "ic_mean") & (rows["horizon"] == "1d")]["value"].item()
        assert audit_loss == pytest.approx(record["loss"], rel=1e-5)
        assert audit_ic == pytest.approx(record["ic"], rel=1e-5)

    correlations = pd.read_parquet(audit["artifacts"]["correlations"])
    observed_relationships = correlations[correlations["n_epochs"] > 0]
    assert not observed_relationships.empty
    assert (observed_relationships["n_epochs"] == 3).all()


def test_checkpoint_audit_rejects_non_diagnostic_or_foreign_checkpoints(
    tmp_path: Path,
) -> None:
    ctx, _ = _train_tiny_run_with_retained_epochs(tmp_path)
    epochs_dir = ctx.paths.checkpoints_dir / "epochs"

    best = load_checkpoint(str(ctx.paths.checkpoints_dir / "best.pt"), map_location="cpu")
    save_checkpoint(best, str(epochs_dir / "epoch_0099.pt"))
    with pytest.raises(ValueError, match="diagnostic_only"):
        run_checkpoint_trajectory_audit(ctx.paths.run_dir, splits=("valid",))
    (epochs_dir / "epoch_0099.pt").unlink()

    foreign = load_checkpoint(str(epochs_dir / "epoch_0001.pt"), map_location="cpu")
    foreign["config_digest"] = "0" * 40
    save_checkpoint(foreign, str(epochs_dir / "epoch_0001.pt"))
    with pytest.raises(ValueError, match="digest mismatch"):
        run_checkpoint_trajectory_audit(ctx.paths.run_dir, splits=("valid",))
