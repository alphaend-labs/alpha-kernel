"""Tests for reusable sequence-model configuration layers."""

from pathlib import Path

import pytest

from model_bench.core.config import resolve_config

ROOT = Path(__file__).parents[1]
MODEL_DEFAULTS = ROOT / "configs/defaults/models"


@pytest.mark.parametrize(
    ("filename", "name", "module_path"),
    [
        ("autoformer.yaml", "autoformer", "model_bench.models.autoformer"),
        ("crossformer_small.yaml", "crossformer_small", "model_bench.models.crossformer"),
        ("fedformer_small.yaml", "fedformer_small", "model_bench.models.fedformer"),
        ("informer.yaml", "informer", "model_bench.models.informer"),
        ("itransformer_small.yaml", "itransformer_small", "model_bench.models.itransformer"),
        ("mlp_baseline.yaml", "mlp_baseline", "model_bench.models.mlp_baseline"),
        (
            "multi_task_baseline.yaml",
            "multi_task_baseline",
            "model_bench.models.multi_task_baseline",
        ),
        ("timebridge.yaml", "timebridge", "model_bench.models.timebridge"),
        ("patchtst_small.yaml", "patchtst_small", "model_bench.models.patchtst"),
        (
            "vanilla_transformer_small.yaml",
            "vanilla_transformer_small",
            "model_bench.models.vanilla_transformer",
        ),
    ],
)
def test_model_default_resolves(filename: str, name: str, module_path: str) -> None:
    config = resolve_config(MODEL_DEFAULTS / filename)
    model = config["train"]["model"]

    assert model["name"] == name
    assert model["module_path"] == module_path
    assert model["family"] in {"window_seq", "multi_task"}
    assert model["output_dim"] is None
    assert model["params"]
