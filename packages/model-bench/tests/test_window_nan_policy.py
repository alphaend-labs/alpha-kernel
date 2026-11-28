from __future__ import annotations

import numpy as np
import pandas as pd

from model_bench.data.window import build_single_asset_windows


def _panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "instrument": ["A"] * 3,
            "datetime": pd.date_range("2020-01-01", periods=3),
            "split": ["train"] * 3,
            "feature": [np.nan, 2.0, 3.0],
            "label_1d": [0.1, 0.2, np.nan],
        }
    )


def test_nan_feature_and_label_policies_are_independent() -> None:
    dataset = build_single_asset_windows(
        _panel(),
        feature_cols=["feature"],
        label_cols=["label_1d"],
        lookback=2,
        drop_nan_window=True,
        drop_nan_features=False,
        drop_nan_labels=True,
    )

    # The first window is retained despite its missing feature, while the
    # second is dropped because its label is unavailable.
    assert dataset["X"].shape == (1, 2, 1)
    assert np.isnan(dataset["X"][0, 0, 0])
