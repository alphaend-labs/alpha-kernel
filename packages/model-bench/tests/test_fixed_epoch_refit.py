from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model_bench.core.artifact_spec import WINDOW_DATASET_SPEC, stamp_npz_payload
from model_bench.core.config import compute_config_digest
from model_bench.core.context import build_run_context
from model_bench.data.alpha150_transformer import save_uncompressed_window_dataset
from model_bench.training.config import resolve_train_defaults
from model_bench.training.refit import run_fixed_epoch_refit


def test_fixed_epoch_refit_rejects_disabled_training(tmp_path: Path) -> None:
    config = {
        "experiment": {"name": "disabled_refit"},
        "runtime": {
            "config_path": str(tmp_path / "config.yaml"),
            "log_level": "INFO",
            "seed": 42,
        },
        "artifacts": {"root_dir": str(tmp_path / "runs")},
        "train": {"enabled": False},
    }
    config["runtime"]["config_digest"] = compute_config_digest(config)
    ctx = build_run_context(config)

    with pytest.raises(ValueError, match="train.enabled=true"):
        run_fixed_epoch_refit(ctx, epochs=1)


def test_fixed_epoch_refit_merges_pretest_splits_and_predicts_test(tmp_path: Path) -> None:
    rng = np.random.default_rng(23)
    dates = pd.bdate_range("2020-01-01", periods=6)
    instruments = ["A", "B", "C", "D"]
    metadata = [(date, instrument) for date in dates for instrument in instruments]
    x = rng.normal(size=(len(metadata), 3, 4)).astype(np.float32)
    y = (x[:, -1, 0] - 0.3 * x[:, -1, 1]).reshape(-1, 1).astype(np.float32)
    split = np.repeat(["train", "train", "train", "valid", "valid", "test"], 4)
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
            "experiment": {"name": "refit_smoke", "tags": []},
            "runtime": {
                "seed": 5,
                "log_level": "INFO",
                "device": "cpu",
                "stage": "train",
                "config_path": str(tmp_path / "config.yaml"),
            },
            "artifacts": {
                "root_dir": str(tmp_path / "runs"),
                "run_name": "refit",
                "save_resolved_config": True,
            },
            "outputs": {"dataset_path": str(dataset_path)},
            "train": {
                "enabled": True,
                "backend": "pytorch",
                "model": {
                    "name": "refit_itransformer",
                    "module_path": "model_bench.models.itransformer",
                    "family": "window_seq",
                    "build_fn": "build_model",
                    "output_dim": 1,
                    "params": {
                        "d_model": 16,
                        "n_heads": 4,
                        "e_layers": 1,
                        "d_ff": 32,
                        "dropout": 0.0,
                    },
                },
                "loss": {"name": "mse"},
                "metric": {"names": ["mse"]},
                "batch_mode": "by_datetime",
                "batch_size": 16,
                "num_workers": 0,
                "lazy_load_dataset": True,
                "max_epochs": 2,
                "lr": 1.0e-3,
                "weight_decay": 0.0,
                "amp": False,
            },
        }
    )
    config["runtime"]["config_digest"] = compute_config_digest(config)
    ctx = build_run_context(config)

    summary = run_fixed_epoch_refit(ctx, epochs=2)

    assert summary["epochs"] == 2
    assert summary["train_rows"] == 20
    assert summary["test_rows"] == 4
    assert Path(summary["checkpoint_path"]).is_file()
    prediction = pd.read_parquet(summary["test_prediction_path"])
    assert len(prediction) == 4
    assert np.isfinite(prediction["pred"]).all()
