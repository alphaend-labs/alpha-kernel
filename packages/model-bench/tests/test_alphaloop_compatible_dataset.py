import numpy as np
import pandas as pd

from model_bench.core.config import resolve_config
from model_bench.data.preprocess import preprocess_features_alphaloop
from model_bench.data.window import build_flat_panel_dataset
from repo_env import config_file


def test_alphaloop_profile_preprocess_and_flat_dataset() -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2025-01-02", "2025-01-02", "2025-01-03", "2025-01-03"]),
            "instrument": ["A", "B", "A", "B"],
            "factor_001": [1.0, 3.0, np.nan, np.inf],
            "label_1d": [0.1, -0.2, 0.3, 0.4],
            "split": ["train", "train", "test", "unused"],
        }
    )

    processed, stats = preprocess_features_alphaloop(
        frame,
        ["factor_001"],
    )

    assert stats["profile"] == "alphaloop_compatible"
    assert stats["order"] == ["fillna_zero", "inf_zero", "cross_section_rank"]
    assert not processed[["factor_001"]].isna().any().any()
    assert np.isfinite(processed["factor_001"].to_numpy()).all()
    np.testing.assert_allclose(
        processed["factor_001"].to_numpy(),
        np.array([0.0, 0.5, 0.25, 0.25]),
    )

    dataset = build_flat_panel_dataset(
        processed,
        ["factor_001"],
        ["label_1d"],
    )

    assert dataset["X"].shape == (3, 1, 1)
    assert dataset["y"].shape == (3, 1)
    assert dataset["dataset_layout"].item() == "single_asset"
    assert dataset["dataset_profile"].item() == "alphaloop_compatible"
    assert set(dataset["split"].tolist()) == {"train", "test"}


def test_alphaloop_profile_resolves_with_contract_digests() -> None:
    config = resolve_config(
        config_file("templates/experiment/alphaloop_compatible_flat_csi300_1d.yaml")
    )

    assert config["dataset"]["profile"] == "alphaloop_compatible"
    assert len(config["runtime"]["contract_digest"]) == 40
    assert len(config["runtime"]["config_digest"]) == 40
