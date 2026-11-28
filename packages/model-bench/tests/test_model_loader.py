import numpy as np
import pytest
import torch

from model_bench.core.context import build_run_context
from model_bench.training import model_loader
from model_bench.training.pipeline import run_train_pipeline
from model_bench.training.schemas import summarize_dataset_meta


def _dataset_meta(output_dim: int = 3) -> dict:
    return {
        "seq_len": 40,
        "input_dim": 158,
        "output_dim": output_dim,
        "feature_cols": ["feature_0"],
        "label_cols": ["label_1d", "label_5d", "label_10d"][:output_dim],
    }


def _classification_meta(num_classes: int = 3) -> dict:
    meta = _dataset_meta(output_dim=1)
    meta.update(
        {
            "task_type": "classification",
            "num_classes": num_classes,
            "label_cols": ["lob_label_h10"],
        }
    )
    return meta


def test_build_model_uses_dataset_output_dim_when_config_is_unset(monkeypatch) -> None:
    def fake_builder(config):
        return config

    monkeypatch.setattr(model_loader, "load_model_builder", lambda **_: fake_builder)

    model, resolved = model_loader.build_model_from_config(
        {"module_path": "fake.module", "output_dim": None},
        _dataset_meta(),
    )

    assert model["output_dim"] == 3
    assert resolved["output_dim"] == 3


def test_build_model_rejects_output_dim_mismatch(monkeypatch) -> None:
    monkeypatch.setattr(
        model_loader, "load_model_builder", lambda **_: pytest.fail("builder should not run")
    )

    with pytest.raises(ValueError, match="model.output_dim must match regression output dimension"):
        model_loader.build_model_from_config(
            {"module_path": "fake.module", "output_dim": 2},
            _dataset_meta(),
        )


def test_build_model_uses_class_count_for_classification(monkeypatch) -> None:
    def fake_builder(config):
        return config

    monkeypatch.setattr(model_loader, "load_model_builder", lambda **_: fake_builder)

    model, resolved = model_loader.build_model_from_config(
        {"module_path": "fake.module", "task_type": "classification", "output_dim": 3},
        _classification_meta(),
    )

    assert model["output_dim"] == 3
    assert resolved["output_dim"] == 3

    with pytest.raises(ValueError, match="classification output dimension"):
        model_loader.build_model_from_config(
            {"module_path": "fake.module", "task_type": "classification", "output_dim": 2},
            _classification_meta(),
        )


def test_build_model_rejects_task_type_mismatch(monkeypatch) -> None:
    monkeypatch.setattr(
        model_loader, "load_model_builder", lambda **_: pytest.fail("builder should not run")
    )

    with pytest.raises(ValueError, match="model.task_type must match dataset task type"):
        model_loader.build_model_from_config(
            {"module_path": "fake.module", "task_type": "regression", "output_dim": 1},
            _classification_meta(),
        )


def test_build_model_requires_class_count_for_classification(monkeypatch) -> None:
    monkeypatch.setattr(
        model_loader, "load_model_builder", lambda **_: pytest.fail("builder should not run")
    )
    meta = _classification_meta()
    meta.pop("num_classes")

    with pytest.raises(ValueError, match="must include num_classes"):
        model_loader.build_model_from_config(
            {"module_path": "fake.module", "task_type": "classification"},
            meta,
        )


def test_classification_training_pipeline_builds_and_trains_one_epoch(
    monkeypatch, tmp_path
) -> None:
    class TinyClassifier(torch.nn.Module):
        def __init__(self, input_dim: int, output_dim: int):
            super().__init__()
            self.head = torch.nn.Linear(input_dim, output_dim)

        def forward(self, x):
            return self.head(x[:, -1, :])

    monkeypatch.setattr(
        model_loader,
        "load_model_builder",
        lambda **_: lambda config: TinyClassifier(config["input_dim"], config["output_dim"]),
    )

    sample_count = 12
    dataset_path = tmp_path / "classification.npz"
    np.savez(
        dataset_path,
        X=np.random.default_rng(7).normal(size=(sample_count, 4, 2)).astype(np.float32),
        y=np.arange(sample_count, dtype=np.int64).reshape(-1, 1) % 3,
        split=np.array(["train"] * 8 + ["valid"] * 4, dtype=object),
        instrument=np.array([f"stock_{idx}" for idx in range(sample_count)], dtype=object),
        datetime=np.array([f"2025-01-{idx + 1:02d}" for idx in range(sample_count)], dtype=object),
        feature_cols=np.array(["f0", "f1"], dtype=object),
        label_cols=np.array(["lob_label_h10"], dtype=object),
        task_type=np.array("classification", dtype=object),
        class_names=np.array(["up", "stationary", "down"], dtype=object),
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text("{}\n", encoding="utf-8")
    config = {
        "experiment": {"name": "classification_loader_test"},
        "runtime": {
            "config_path": str(config_path),
            "config_digest": "b" * 40,
            "log_level": "WARNING",
            "seed": 7,
            "stage": "train",
            "device": "cpu",
        },
        "artifacts": {"root_dir": str(tmp_path / "artifacts"), "run_name": "test"},
        "outputs": {"dataset_path": str(dataset_path)},
        "train": {
            "enabled": True,
            "backend": "pytorch",
            "model": {
                "name": "tiny_classifier",
                "module_path": "fake.module",
                "family": "classification_seq",
                "build_fn": "build_model",
                "output_dim": 3,
                "task_type": "classification",
                "params": {},
            },
            "loss": {"name": "cross_entropy"},
            "metric": {"names": ["accuracy"]},
            "batch_size": 4,
            "num_workers": 0,
            "pin_memory": False,
            "shuffle_train": False,
            "max_epochs": 1,
            "patience": 1,
            "primary_metric": "loss",
            "lr": 1.0e-3,
            "amp": False,
            "optimizer": {"name": "adam"},
            "scheduler": {"name": "none"},
        },
    }
    summary = run_train_pipeline(build_run_context(config))

    assert summary["status"] == "completed"
    assert summary["resolved_model_config"]["output_dim"] == 3


def test_summarize_classification_meta_uses_class_names() -> None:
    dataset = {
        "X": np.zeros((3, 4, 2), dtype=np.float32),
        "y": np.array([[0], [1], [1]], dtype=np.int64),
        "feature_cols": np.array(["f0", "f1"], dtype=object),
        "label_cols": np.array(["label"], dtype=object),
        "task_type": np.array("classification", dtype=object),
        "class_names": np.array(["up", "stationary", "down"], dtype=object),
    }

    meta = summarize_dataset_meta(dataset)

    assert meta["task_type"] == "classification"
    assert meta["output_dim"] == 1
    assert meta["num_classes"] == 3


def test_summarize_classification_meta_falls_back_to_label_maximum() -> None:
    dataset = {
        "X": np.zeros((3, 4, 2), dtype=np.float32),
        "y": np.array([[0], [2], [1]], dtype=np.int64),
        "feature_cols": np.array(["f0", "f1"], dtype=object),
        "label_cols": np.array(["label"], dtype=object),
        "task_type": np.array("classification", dtype=object),
    }

    meta = summarize_dataset_meta(dataset)

    assert meta["num_classes"] == 3


def _classification_dataset(labels, *, class_names=None, label_cols=None):
    dataset = {
        "X": np.zeros((len(labels), 4, 2), dtype=np.float32),
        "y": np.asarray(labels),
        "feature_cols": np.array(["f0", "f1"], dtype=object),
        "label_cols": np.array(label_cols or ["label"], dtype=object),
        "task_type": np.array("classification", dtype=object),
    }
    if class_names is not None:
        dataset["class_names"] = np.array(class_names, dtype=object)
    return dataset


def test_summarize_classification_meta_rejects_multiple_label_columns() -> None:
    dataset = _classification_dataset(
        [[0, 1], [1, 0]],
        class_names=["up", "down"],
        label_cols=["label_a", "label_b"],
    )

    with pytest.raises(ValueError, match="exactly one label column"):
        summarize_dataset_meta(dataset)


@pytest.mark.parametrize(
    ("labels", "class_names", "message"),
    [
        ([[0.5], [1.0]], ["up", "down"], "non-negative integer"),
        ([[-1], [0]], ["up", "down"], "non-negative integer"),
        ([[0], [2]], ["up", "down"], "outside class_names"),
    ],
)
def test_summarize_classification_meta_rejects_invalid_labels(labels, class_names, message) -> None:
    with pytest.raises(ValueError, match=message):
        summarize_dataset_meta(_classification_dataset(labels, class_names=class_names))
