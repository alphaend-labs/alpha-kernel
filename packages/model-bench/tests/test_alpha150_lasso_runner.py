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
    script = scripts / "run_alpha150_lasso_portfolio.py"
    spec = importlib.util.spec_from_file_location("alpha150_lasso_runner", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _small_matrix() -> FactorMatrix:
    rng = np.random.default_rng(19)
    calendar = pd.bdate_range("2019-01-01", periods=100)
    instruments = [f"S{index:02d}" for index in range(8)]
    keys = pd.DataFrame(
        [(date, instrument) for date in calendar for instrument in instruments],
        columns=["datetime", "instrument"],
    )
    values = rng.normal(size=(len(keys), 3)).astype(np.float32)
    target = 1.5 * values[:, 0] - values[:, 1] + rng.normal(0.0, 0.05, len(keys))
    return FactorMatrix(
        keys=keys,
        values=values,
        target=target,
        factor_ids=("1", "2", "3"),
        factor_names=("one", "two", "three"),
        coverage=np.ones(3),
        target_col="label_1d",
        target_transform="qlib_cs_rank",
    )


def test_lasso_runner_rejects_unsafe_purge() -> None:
    runner = _load_runner()
    matrix = _small_matrix()
    with pytest.raises(ValueError, match="unrealized labels"):
        runner.build_lasso_combination(
            matrix,
            combination_cfg={
                "composite_id": "lasso",
                "composite_name": "Lasso",
                "min_available_components": 1,
                "training": {
                    "purge_dates": 1,
                    "validation_start": "2019-03-01",
                    "validation_end": "2019-04-01",
                },
            },
            backtest_cfg={"horizon": "1d", "execution": {"trade_delay": 1}},
            prediction_start="2019-04-02",
            prediction_end="2019-05-01",
        )


def test_lasso_runner_builds_strictly_out_of_sample_panel() -> None:
    pytest.importorskip("sklearn")
    runner = _load_runner()
    matrix = _small_matrix()
    calendar = pd.DatetimeIndex(pd.unique(matrix.keys["datetime"])).sort_values()
    panel, result = runner.build_lasso_combination(
        matrix,
        combination_cfg={
            "composite_id": "lasso",
            "composite_name": "Lasso",
            "min_available_components": 1,
            "training": {
                "purge_dates": 2,
                "validation_start": str(calendar[55].date()),
                "validation_end": str(calendar[79].date()),
                "n_splits": 2,
                "min_train_dates": 30,
                "n_alphas": 8,
                "alpha_min_ratio": 0.001,
                "min_rankic_observations": 5,
            },
        },
        backtest_cfg={"horizon": "1d", "execution": {"trade_delay": 1}},
        prediction_start=str(calendar[80].date()),
        prediction_end=str(calendar[-1].date()),
    )

    assert panel["datetime"].min() == calendar[80]
    assert panel["datetime"].max() == calendar[-1]
    assert result.model.train_end == calendar[77]
    assert result.model.selected_count < len(matrix.factor_ids)
    coefficients = runner.coefficient_frame(matrix, result)
    assert list(coefficients["factor_id"]) == ["1", "2", "3"]
    assert np.isclose(coefficients["l1_normalized_coefficient"].abs().sum(), 1.0)
    assert runner.model_payload(result)["latest_usable_label_date"] == calendar[77].isoformat()


def test_lasso_config_writes_artifacts_under_data_root() -> None:
    config_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "factors"
        / "alpha150_lasso_portfolio.yaml"
    )
    config = load_config_tree_with_roots(config_path, environ=TEST_ROOTS)

    assert config["artifacts"]["root_dir"].startswith(TEST_DATA_ROOT + "/")
    assert config["factor_combination"]["training"]["purge_dates"] == 2
    assert config["factor_combination"]["training"]["target_transform"] == "qlib_cs_rank"


def test_lasso_run_delegates_to_shared_matrix_runner(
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
    assert captured == {"args": args, "strategy": runner.LASSO_STRATEGY}
