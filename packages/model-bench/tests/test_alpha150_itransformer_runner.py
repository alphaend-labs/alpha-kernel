from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from factor_kernel.config_tree import load_config_tree, load_config_tree_with_roots
from factor_kernel.factors.factor_matrix import FactorMatrix
from model_bench.core.config import compute_config_digest
from model_bench.core.context import build_run_context
from model_bench.data.alpha150_transformer import (
    build_alpha150_transformer_dataset,
    save_uncompressed_window_dataset,
)
from model_bench.training.config import resolve_train_defaults
from model_bench.training.pipeline import run_train_pipeline
from repo_env import REPO_ROOT, TEST_DATA_ROOT, TEST_ROOTS


def _load_runner() -> Any:
    scripts = REPO_ROOT / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    script = scripts / "run_alpha150_itransformer_portfolio.py"
    spec = importlib.util.spec_from_file_location("alpha150_itransformer_runner", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _small_matrix() -> tuple[FactorMatrix, pd.DatetimeIndex]:
    rng = np.random.default_rng(19)
    calendar = pd.bdate_range("2020-01-01", periods=22)
    instruments = [f"S{index:02d}" for index in range(6)]
    keys = pd.DataFrame(
        [(date, instrument) for date in calendar for instrument in instruments],
        columns=["datetime", "instrument"],
    )
    values = rng.normal(size=(len(keys), 4)).astype(np.float32)
    target = values[:, 0] - 0.4 * values[:, 1] + rng.normal(0.0, 0.05, len(keys))
    return (
        FactorMatrix(
            keys=keys,
            values=values,
            target=target,
            factor_ids=("1", "2", "3", "4"),
            factor_names=("one", "two", "three", "four"),
            coverage=np.ones(4),
            target_col="label_1d",
            target_transform="qlib_cs_rank",
        ),
        calendar,
    )


def test_itransformer_runner_rejects_unsafe_purge() -> None:
    runner = _load_runner()
    root = Path(__file__).resolve().parents[1]
    config = load_config_tree(root / "configs/factors/alpha150_itransformer_portfolio.yaml")
    config["factor_combination"]["training"]["purge_dates"] = 1

    with pytest.raises(ValueError, match="unrealized labels"):
        runner.validate_experiment_contract(config)


def test_prediction_to_factor_panel_preserves_market_keys() -> None:
    runner = _load_runner()
    prediction = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2022-01-04", "2022-01-04"]),
            "instrument": ["A", "B"],
            "horizon": ["1d", "1d"],
            "pred": [0.2, -0.1],
        }
    )
    panel = runner.prediction_to_factor_panel(
        prediction,
        composite_id="alpha150_itransformer",
        composite_name="Alpha150ITransformer",
    )

    assert panel["factor_value"].tolist() == [0.2, -0.1]
    assert panel["factor_id"].unique().tolist() == ["alpha150_itransformer"]


def test_itransformer_config_matches_existing_backtest_contract() -> None:
    root = Path(__file__).resolve().parents[1]
    transformer = load_config_tree_with_roots(
        root / "configs/factors/alpha150_itransformer_portfolio.yaml", environ=TEST_ROOTS
    )
    xgboost = load_config_tree_with_roots(
        root / "configs/factors/alpha150_xgboost_portfolio.yaml", environ=TEST_ROOTS
    )

    assert transformer["artifacts"]["root_dir"].startswith(TEST_DATA_ROOT + "/")
    assert transformer["outputs"]["dataset_path"].startswith(TEST_DATA_ROOT + "/")
    assert transformer["factor_combination"]["missing_policy"] == "neutral"
    assert transformer["factor_combination"]["training"]["purge_dates"] == 2
    assert transformer["train"]["model"]["module_path"] == "model_bench.models.itransformer"
    assert transformer["train"]["model"]["output_dim"] == 1
    assert transformer["train"]["batch_mode"] == "by_datetime"
    assert transformer["backtest"] == xgboost["backtest"]


def test_small_itransformer_training_pipeline_round_trip(tmp_path: Path) -> None:
    matrix, calendar = _small_matrix()
    built = build_alpha150_transformer_dataset(
        matrix,
        lookback=3,
        train_start=calendar[0],
        train_end=calendar[8],
        valid_start=calendar[9],
        valid_end=calendar[15],
        test_start=calendar[16],
        test_end=calendar[-1],
        purge_dates=1,
        min_factor_coverage=0.5,
        min_available_components=1,
    )
    dataset_path = tmp_path / "dataset.npz"
    save_uncompressed_window_dataset(built.dataset, dataset_path)

    config = resolve_train_defaults(
        {
            "experiment": {"name": "itransformer_smoke", "tags": []},
            "runtime": {
                "seed": 3,
                "log_level": "INFO",
                "device": "cpu",
                "stage": "train",
                "config_path": str(tmp_path / "config.yaml"),
            },
            "artifacts": {
                "root_dir": str(tmp_path / "runs"),
                "run_name": "smoke",
                "save_resolved_config": True,
            },
            "outputs": {"dataset_path": str(dataset_path)},
            "train": {
                "enabled": True,
                "backend": "pytorch",
                "model": {
                    "name": "alpha150_itransformer_smoke",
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
                "loss": {
                    "name": "ic_mse",
                    "ic_weight": 1.0,
                    "mse_weight": 0.1,
                    "min_group_size": 2,
                },
                "metric": {"names": ["ic", "mse"]},
                "batch_mode": "by_datetime",
                "batch_size": 16,
                "num_workers": 0,
                "lazy_load_dataset": True,
                "max_epochs": 2,
                "patience": 2,
                "primary_metric": "loss",
                "lr": 1.0e-3,
                "weight_decay": 0.0,
                "amp": False,
            },
        }
    )
    config["runtime"]["config_digest"] = compute_config_digest(config)
    ctx = build_run_context(config)
    summary = run_train_pipeline(ctx)

    assert summary["model_name"] == "alpha150_itransformer_smoke"
    assert summary["dataset_meta"]["input_dim"] == 4
    assert Path(summary["best_checkpoint_path"]).is_file()
    prediction = pd.read_parquet(summary["test_prediction_path"])
    assert set(prediction["horizon"]) == {"1d"}
    assert np.isfinite(prediction["pred"]).all()
