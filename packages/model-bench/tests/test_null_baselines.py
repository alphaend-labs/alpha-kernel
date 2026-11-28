import pandas as pd
import pytest

from model_bench.evaluation.null_baselines import generate_null_predictions


def test_generate_persistent_null_broadcasts_prev_1d_return_across_horizons() -> None:
    template_df = pd.DataFrame(
        [
            {
                "datetime": datetime,
                "instrument": "AAA",
                "split": "test",
                "horizon": horizon,
                "pred": 0.0,
                "target": target,
                "model_name": "m",
                "run_id": "r",
            }
            for datetime, horizon, target in [
                ("2024-01-01", "1d", 0.01),
                ("2024-01-01", "5d", 0.10),
                ("2024-01-02", "1d", 0.02),
                ("2024-01-02", "5d", 0.20),
                ("2024-01-03", "1d", 0.03),
                ("2024-01-03", "5d", 0.30),
            ]
        ]
    )

    out = generate_null_predictions(template_df, kind="persistent")
    observed = {
        (str(row.datetime.date()), row.horizon): float(row.pred)
        for row in out.itertuples(index=False)
    }

    assert observed == {
        ("2024-01-02", "1d"): 0.01,
        ("2024-01-02", "5d"): 0.01,
        ("2024-01-03", "1d"): 0.02,
        ("2024-01-03", "5d"): 0.02,
    }


def test_generate_persistent_null_preserves_split_boundaries() -> None:
    template_df = pd.DataFrame(
        [
            {
                "datetime": datetime,
                "instrument": "AAA",
                "split": split,
                "horizon": "1d",
                "pred": 0.0,
                "target": target,
                "model_name": "m",
                "run_id": "r",
            }
            for datetime, split, target in [
                ("2024-01-01", "val", 0.01),
                ("2024-01-01", "test", 0.02),
                ("2024-01-02", "val", 0.03),
                ("2024-01-02", "test", 0.04),
            ]
        ]
    )

    out = generate_null_predictions(template_df, kind="persistent")
    observed = {
        (str(row.datetime.date()), row.split): float(row.pred)
        for row in out.itertuples(index=False)
    }

    assert len(out) == 2
    assert observed == {
        ("2024-01-02", "val"): 0.01,
        ("2024-01-02", "test"): 0.02,
    }


def test_generate_persistent_null_accepts_uppercase_one_day_horizon() -> None:
    template_df = pd.DataFrame(
        [
            {
                "datetime": "2024-01-01",
                "instrument": "AAA",
                "split": "test",
                "horizon": "1D",
                "pred": 0.0,
                "target": 0.01,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-02",
                "instrument": "AAA",
                "split": "test",
                "horizon": "1D",
                "pred": 0.0,
                "target": 0.02,
                "model_name": "m",
                "run_id": "r",
            },
        ]
    )

    out = generate_null_predictions(template_df, kind="persistent")

    assert len(out) == 1
    assert float(out.iloc[0]["pred"]) == 0.01


def test_generate_persistent_null_requires_one_day_horizon() -> None:
    template_df = pd.DataFrame(
        [
            {
                "datetime": "2024-01-01",
                "instrument": "AAA",
                "split": "test",
                "horizon": "5d",
                "pred": 0.0,
                "target": 0.10,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-02",
                "instrument": "AAA",
                "split": "test",
                "horizon": "5d",
                "pred": 0.0,
                "target": 0.20,
                "model_name": "m",
                "run_id": "r",
            },
        ]
    )

    with pytest.raises(ValueError, match="requires a '1d' horizon row"):
        generate_null_predictions(template_df, kind="persistent")
