from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from factor_kernel.config_tree import load_config_tree_with_roots
from factor_kernel.factors.factor_matrix import FactorMatrix
from repo_env import REPO_ROOT, TEST_DATA_ROOT, TEST_ROOTS


def _load_runner() -> Any:
    scripts = REPO_ROOT / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    script = scripts / "run_alpha150_xgboost_portfolio.py"
    spec = importlib.util.spec_from_file_location("alpha150_xgboost_runner", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _small_matrix() -> tuple[FactorMatrix, pd.DatetimeIndex]:
    rng = np.random.default_rng(31)
    calendar = pd.bdate_range("2019-01-01", periods=86)
    instruments = [f"S{index:02d}" for index in range(8)]
    keys = pd.DataFrame(
        [(date, instrument) for date in calendar for instrument in instruments],
        columns=["datetime", "instrument"],
    )
    values = rng.normal(size=(len(keys), 4)).astype(np.float32)
    target = np.where((values[:, 0] > 0.0) & (values[:, 1] > 0.0), 1.0, -0.5)
    target += rng.normal(0.0, 0.05, len(keys))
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


def _combination_config(calendar: pd.DatetimeIndex, *, missing_policy: str = "neutral"):
    return {
        "composite_id": "xgboost",
        "composite_name": "XGBoost",
        "missing_policy": missing_policy,
        "min_available_components": 1,
        "training": {
            "purge_dates": 2,
            "validation_start": str(calendar[55].date()),
            "validation_end": str(calendar[74].date()),
            "n_splits": 2,
            "min_train_dates": 30,
            "min_factor_coverage": 0.1,
            "min_rankic_observations": 5,
            "num_boost_round": 50,
            "early_stopping_rounds": 8,
            "device": "cpu",
            "nthread": 1,
            "seed": 9,
            "parameter_candidates": [
                {
                    "candidate_id": "small",
                    "max_depth": 2,
                    "eta": 0.1,
                    "min_child_weight": 4,
                    "subsample": 0.9,
                    "colsample_bytree": 0.8,
                    "reg_lambda": 5.0,
                }
            ],
        },
    }


def test_xgboost_runner_rejects_unsafe_purge() -> None:
    runner = _load_runner()
    matrix, calendar = _small_matrix()
    config = _combination_config(calendar)
    config["training"]["purge_dates"] = 1

    with pytest.raises(ValueError, match="unrealized labels"):
        runner.build_xgboost_combination(
            matrix,
            combination_cfg=config,
            backtest_cfg={"horizon": "1d", "execution": {"trade_delay": 1}},
            prediction_start=str(calendar[75].date()),
            prediction_end=str(calendar[-1].date()),
        )


def test_xgboost_runner_builds_frozen_out_of_sample_panel() -> None:
    pytest.importorskip("xgboost")
    runner = _load_runner()
    matrix, calendar = _small_matrix()
    panel, result = runner.build_xgboost_combination(
        matrix,
        combination_cfg=_combination_config(calendar),
        backtest_cfg={"horizon": "1d", "execution": {"trade_delay": 1}},
        prediction_start=str(calendar[75].date()),
        prediction_end=str(calendar[-1].date()),
    )

    assert panel["datetime"].min() == calendar[75]
    assert panel["datetime"].max() == calendar[-1]
    assert result.model.train_end == calendar[72]
    assert result.model.preprocessor.missing_policy == "neutral"
    assert result.model.used_feature_count >= 1
    stability = runner.importance_stability_frame(result)
    assert set(stability["factor_id"]) == {"1", "2", "3", "4"}
    assert stability["selection_frequency"].between(0.0, 1.0).all()
    payload = runner.model_payload(result)
    assert payload["latest_usable_label_date"] == calendar[72].isoformat()


def test_xgboost_native_model_round_trip(tmp_path: Path) -> None:
    xgboost = pytest.importorskip("xgboost")
    runner = _load_runner()
    matrix, calendar = _small_matrix()
    matrix.values[::7, 2] = np.nan
    panel, result = runner.build_xgboost_combination(
        matrix,
        combination_cfg=_combination_config(calendar, missing_policy="native"),
        backtest_cfg={"horizon": "1d", "execution": {"trade_delay": 1}},
        prediction_start=str(calendar[75].date()),
        prediction_end=str(calendar[-1].date()),
    )
    model_path = tmp_path / "model.ubj"
    result.model.booster.save_model(model_path)
    reloaded = xgboost.Booster()
    reloaded.load_model(model_path)
    output_mask = matrix.keys["datetime"].between(calendar[75], calendar[-1]).to_numpy()
    transformed = result.model.preprocessor.transform(matrix.values[output_mask])
    dmatrix = xgboost.DMatrix(
        transformed,
        feature_names=list(result.model.feature_names),
        missing=np.nan,
    )

    np.testing.assert_allclose(reloaded.predict(dmatrix), panel["factor_value"], atol=1.0e-7)


def test_xgboost_configs_use_data_root_and_native_overlay() -> None:
    root = Path(__file__).resolve().parents[1]
    neutral = load_config_tree_with_roots(
        root / "configs/factors/alpha150_xgboost_portfolio.yaml", environ=TEST_ROOTS
    )
    native = load_config_tree_with_roots(
        root / "configs/factors/alpha150_xgboost_native_missing_portfolio.yaml", environ=TEST_ROOTS
    )

    assert neutral["artifacts"]["root_dir"].startswith(TEST_DATA_ROOT + "/")
    assert neutral["factor_combination"]["missing_policy"] == "neutral"
    assert neutral["factor_combination"]["training"]["purge_dates"] == 2
    assert native["factor_combination"]["missing_policy"] == "native"
    assert native["factor_combination"]["training"] == neutral["factor_combination"]["training"]


def test_xgboost_run_delegates_to_shared_matrix_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _load_runner()
    sentinel = object()
    captured: dict[str, Any] = {}

    def fake_shared(args: Any, *, strategy: Any) -> object:
        captured["args"] = args
        captured["strategy"] = strategy
        return sentinel

    monkeypatch.setattr(runner, "run_matrix_based_combination", fake_shared)
    args = object()

    assert runner.run(args) is sentinel
    assert captured == {"args": args, "strategy": runner.XGBOOST_STRATEGY}
