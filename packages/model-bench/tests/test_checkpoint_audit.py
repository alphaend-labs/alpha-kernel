from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from model_bench.training.adapters import WindowSeqAdapter
from model_bench.training.checkpoint_audit import (
    _missing_rankic_horizons,
    build_daily_checkpoint_metrics,
    compute_preregistered_relationships,
    compute_rank_consistency,
    summarize_daily_checkpoint_metrics,
)
from model_bench.training.config import resolve_train_defaults, validate_train_config
from model_bench.training.io import load_checkpoint
from model_bench.training.losses import MSELoss
from model_bench.training.metrics import MSEMetric
from model_bench.training.trainer import TorchTrainer


class _TinySequenceModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = torch.nn.Linear(2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x.mean(dim=1))


def _prediction_frame() -> pd.DataFrame:
    rows = []
    for date_idx, date in enumerate(pd.date_range("2025-01-01", periods=3)):
        target = np.array([-1.0, 0.0, 1.0]) + date_idx
        pred = 2.0 * target + 0.5
        for instrument_idx, instrument in enumerate(["A", "B", "C"]):
            rows.append(
                {
                    "datetime": date,
                    "instrument": instrument,
                    "split": "valid",
                    "horizon": "1d",
                    "pred": pred[instrument_idx],
                    "target": target[instrument_idx],
                    "model_name": "tiny",
                    "run_id": "run",
                }
            )
    return pd.DataFrame(rows)


def _metric_rows() -> pd.DataFrame:
    rows = []
    for epoch in range(1, 6):
        values = {
            ("valid", "loss", "all"): 6.0 - epoch,
            ("test", "loss", "all"): 12.0 - 2.0 * epoch,
            ("valid", "ic_mean", "1d"): float(epoch),
            ("test", "ic_mean", "1d"): float(epoch * 2),
            ("valid", "rankic_mean", "1d"): float(epoch),
            ("test", "rankic_mean", "1d"): float(epoch * 3),
            ("test", "top_information_ratio", "all"): float(epoch * 4),
        }
        for (split, metric, horizon), value in values.items():
            rows.append(
                {
                    "epoch": epoch,
                    "checkpoint": f"epoch_{epoch:04d}.pt",
                    "split": split,
                    "metric_group": "test",
                    "metric": metric,
                    "horizon": horizon,
                    "value": value,
                }
            )
    return pd.DataFrame(rows)


def test_daily_checkpoint_metrics_include_ic_rankic_and_dispersion() -> None:
    daily = build_daily_checkpoint_metrics(_prediction_frame())

    assert list(daily["observation_count"]) == [3, 3, 3]
    assert np.allclose(daily["ic"], 1.0)
    assert np.allclose(daily["rankic"], 1.0)
    assert (daily["pred_dispersion"] > daily["target_dispersion"]).all()

    rows = summarize_daily_checkpoint_metrics(
        daily,
        epoch=2,
        checkpoint_path="epoch_0002.pt",
        split="valid",
        recent_windows=(2,),
    )
    metrics = {(row["metric"], row["horizon"]): row["value"] for row in rows}
    assert metrics[("ic_mean", "1d")] == pytest.approx(1.0)
    assert metrics[("rankic_mean_recent_2", "1d")] == pytest.approx(1.0)
    assert metrics[("date_count", "all")] == 3.0


def test_daily_checkpoint_metrics_reuses_canonical_rankic_frame() -> None:
    prediction = _prediction_frame()
    rankic = prediction[["datetime", "horizon"]].drop_duplicates().assign(rankic=0.25)

    daily = build_daily_checkpoint_metrics(prediction, rankic_frame=rankic)

    assert np.allclose(daily["ic"], 1.0)
    assert np.allclose(daily["rankic"], 0.25)


@pytest.mark.parametrize(
    "rankic",
    [
        pd.DataFrame(),
        pd.DataFrame(
            {
                "datetime": [pd.Timestamp("2025-01-01")],
                "horizon": ["5d"],
                "rankic": [0.25],
            }
        ),
    ],
    ids=["empty", "missing-horizon"],
)
def test_daily_checkpoint_metrics_falls_back_for_missing_canonical_horizon(
    rankic: pd.DataFrame,
) -> None:
    daily = build_daily_checkpoint_metrics(_prediction_frame(), rankic_frame=rankic)

    assert np.allclose(daily["rankic"], 1.0)


def test_missing_rankic_horizons_are_derived_across_splits() -> None:
    prediction = _prediction_frame()
    prediction["horizon"] = "1d"
    rankic = prediction[["datetime", "horizon"]].drop_duplicates().assign(rankic=0.25)

    assert _missing_rankic_horizons(
        {"valid": prediction, "test": prediction.assign(horizon="5d")},
        {"valid": rankic, "test": pd.DataFrame()},
    ) == ["5d"]


def test_daily_checkpoint_metrics_preserves_missing_canonical_dates() -> None:
    prediction = _prediction_frame()
    rankic = prediction[["datetime", "horizon"]].drop_duplicates().iloc[:2].assign(rankic=0.25)

    daily = build_daily_checkpoint_metrics(prediction, rankic_frame=rankic)

    assert np.allclose(daily["rankic"].iloc[:2], 0.25)
    assert np.isnan(daily["rankic"].iloc[2])


def test_preregistered_relationships_and_rank_overlap_are_direction_aware() -> None:
    metrics = _metric_rows()

    correlations = compute_preregistered_relationships(
        metrics,
        strategy_horizon="1d",
        recent_windows=(),
    )
    by_name = correlations.set_index("name")
    assert by_name.loc["valid_loss_to_test_loss", "spearman"] == pytest.approx(1.0)
    assert by_name.loc["valid_neg_loss_to_test_ic", "spearman"] == pytest.approx(1.0)
    assert by_name.loc["valid_rankic_to_test_information_ratio", "spearman"] == pytest.approx(1.0)

    consistency = compute_rank_consistency(metrics, top_fraction=0.2)
    by_metric = consistency.set_index(["metric", "horizon"])
    assert by_metric.loc[("loss", "all"), "overlap_ratio"] == pytest.approx(1.0)
    assert by_metric.loc[("ic_mean", "1d"), "overlap_ratio"] == pytest.approx(1.0)


def test_checkpointing_defaults_off_and_rejects_invalid_interval() -> None:
    resolved = resolve_train_defaults({})

    assert resolved["train"]["checkpointing"] == {
        "retain_epochs": False,
        "interval": 1,
        "include_optimizer_state": False,
    }

    config = resolve_train_defaults(
        {
            "outputs": {"dataset_path": "dataset.npz"},
            "train": {
                "enabled": True,
                "model": {
                    "name": "tiny",
                    "module_path": "model_bench.models.mlp_baseline",
                },
                "metric": {"names": ["mse"]},
                "checkpointing": {"retain_epochs": True, "interval": 0},
            },
        }
    )
    with pytest.raises(ValueError, match="checkpointing.interval"):
        validate_train_config(config)


def test_trainer_retains_weight_only_epoch_checkpoints_without_changing_best_last(
    tmp_path: Path,
) -> None:
    samples = []
    for index in range(8):
        x = torch.tensor([[index, index + 1], [index + 2, index + 3]], dtype=torch.float32)
        samples.append(
            {
                "X": x,
                "y": torch.tensor([float(index)], dtype=torch.float32),
                "instrument": f"S{index}",
                "datetime": f"2025-01-{index + 1:02d}",
                "split": "train",
            }
        )
    loader = DataLoader(samples, batch_size=4, shuffle=False)
    checkpoints_dir = tmp_path / "checkpoints"
    checkpoints_dir.mkdir()
    ctx = SimpleNamespace(
        paths=SimpleNamespace(checkpoints_dir=checkpoints_dir),
        config_digest="digest",
        run_id="run",
        logger=logging.getLogger("test-checkpoint-retention"),
    )

    model = _TinySequenceModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)
    trainer = TorchTrainer(
        model=model,
        adapter=WindowSeqAdapter(),
        loss_fn=MSELoss(),
        metrics=[MSEMetric()],
        optimizer=optimizer,
        scheduler=None,
        train_config={
            "max_epochs": 3,
            "patience": 5,
            "primary_metric": "mse",
            "amp": False,
            "checkpointing": {
                "retain_epochs": True,
                "interval": 2,
                "include_optimizer_state": False,
            },
        },
        ctx=ctx,
        device=torch.device("cpu"),
        label_cols=["label_1d"],
        model_name="tiny",
    )

    summary = trainer.fit(loader, loader)

    assert summary["epoch_checkpoint_paths"] == [str(checkpoints_dir / "epochs" / "epoch_0002.pt")]
    epoch_checkpoint = load_checkpoint(summary["epoch_checkpoint_paths"][0], map_location="cpu")
    assert epoch_checkpoint["diagnostic_only"] is True
    assert "optimizer_state_dict" not in epoch_checkpoint
    assert epoch_checkpoint["validation_metrics"]["mse"] >= 0.0

    for path in [trainer.best_checkpoint_path, trainer.last_checkpoint_path]:
        checkpoint = load_checkpoint(str(path), map_location="cpu")
        assert checkpoint["diagnostic_only"] is False
        assert "optimizer_state_dict" in checkpoint
