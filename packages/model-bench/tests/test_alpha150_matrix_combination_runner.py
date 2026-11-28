from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from repo_env import REPO_ROOT

SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import alpha150_matrix_combination_runner as runner  # noqa: E402

from factor_kernel.factors import FactorMatrix  # noqa: E402


def test_shared_matrix_runner_owns_common_lifecycle(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config = {
        "experiment": {"name": "shared_runner"},
        "artifacts": {"root_dir": str(tmp_path / "runs")},
        "data": {
            "matrix_start_date": "2020-01-01",
            "start_date": "2020-01-02",
            "end_date": "2020-01-03",
            "execution_end_date": "2020-01-06",
        },
        "factor_combination": {
            "method": "test_model",
            "normalization": "qlib_cs_rank",
            "composite_id": "combined",
            "composite_name": "Combined",
            "training": {"target_col": "custom_target", "target_transform": "raw_return"},
        },
        "backtest": {"benchmark": {"provider_uri": "/shared/provider"}},
        "metrics": {"portfolio": []},
    }
    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
    execution = pd.DataFrame(
        {
            "datetime": dates,
            "instrument": ["A", "A", "A"],
            "custom_target": [0.1, 0.2, 0.3],
        }
    )
    matrix = FactorMatrix(
        keys=execution[["datetime", "instrument"]].copy(),
        values=np.ones((3, 1), dtype=np.float32),
        target=np.array([0.1, 0.2, 0.3]),
        factor_ids=("1",),
        factor_names=("one",),
        coverage=np.ones(1),
        target_col="custom_target",
        target_transform="raw_return",
    )
    combined_panel = execution.loc[execution["datetime"] >= pd.Timestamp("2020-01-02")][
        ["datetime", "instrument"]
    ].copy()
    combined_panel["factor_value"] = [0.2, 0.3]
    prediction = pd.DataFrame(
        {
            "datetime": combined_panel["datetime"],
            "instrument": "A",
            "split": "test",
            "horizon": "1d",
            "pred": [0.2, 0.3],
            "target": [0.2, 0.3],
        }
    )
    empty = pd.DataFrame()
    backtest_result = SimpleNamespace(
        metrics={"top_sharpe": 1.0},
        diagnostics={"top_fill_rate": 1.0},
        portfolio_curve=empty,
        target_weights=empty,
        orders=empty,
        fills=empty,
        holdings=empty,
        account=empty,
    )
    portfolio = SimpleNamespace(prediction_df=prediction, backtest_result=backtest_result)
    captured: dict[str, Any] = {}
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    monkeypatch.setattr(runner, "resolve_config", lambda path: config)
    monkeypatch.setattr(runner, "load_alpha150_factors", lambda *args, **kwargs: [])
    monkeypatch.setattr(runner, "prepare_versioned_cache_dir", lambda *args, **kwargs: cache_dir)
    monkeypatch.setattr(runner, "validate_cache_files", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "iter_components", lambda *args, **kwargs: [])
    monkeypatch.setattr(runner, "build_factor_matrix", lambda *args, **kwargs: matrix)
    monkeypatch.setattr(
        runner,
        "_read_execution_panel",
        lambda *args, **kwargs: (
            captured.setdefault("target_cols", kwargs["target_cols"]) and execution
        ),
    )
    monkeypatch.setattr(runner, "_read_benchmark_panel", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        runner,
        "run_factor_portfolio_backtest",
        lambda *args, **kwargs: (
            captured.setdefault("backtest_target", kwargs["target_col"]) and portfolio
        ),
    )
    monkeypatch.setattr(
        runner,
        "compute_factor_metrics",
        lambda *args, **kwargs: ({"rankic_mean": 1.0}, pd.DataFrame({"rankic": [1.0]})),
    )

    selection = SimpleNamespace(value=7)

    def fit(matrix_arg: FactorMatrix, **kwargs: Any):
        captured["matrix"] = matrix_arg
        captured["prediction_start"] = kwargs["prediction_start"]
        return combined_panel, selection

    def write_artifacts(
        run_dir: Path,
        matrix_arg: FactorMatrix,
        selection_arg: Any,
        payload: dict[str, Any],
    ) -> None:
        captured["artifact_args"] = (matrix_arg, selection_arg, payload)
        (run_dir / "models" / "model.txt").write_text("ok", encoding="utf-8")

    strategy = runner.MatrixCombinationStrategy(
        method="test_model",
        metrics_key="test_model",
        fit=fit,
        model_payload=lambda result: {"value": result.value},
        metrics_payload=lambda result: {"selected": result.value},
        write_artifacts=write_artifacts,
        validate_configuration=lambda cfg: captured.setdefault("validated", cfg),
    )
    args = SimpleNamespace(
        config=tmp_path / "config.yaml",
        alpha150_json=tmp_path / "alpha150.json",
        max_factors=None,
        provider_uri=None,
        compute_missing=False,
        alphaloop_root=None,
        cache_dir=cache_dir,
        warmup_start="2016-01-01",
        execution_panel=tmp_path / "execution.parquet",
        output_root=None,
        run_name=None,
    )

    run_dir = runner.run_matrix_based_combination(args, strategy=strategy)

    assert captured["target_cols"] == "custom_target"
    assert captured["backtest_target"] == "custom_target"
    assert captured["matrix"] is matrix
    assert captured["prediction_start"] == "2020-01-02"
    assert captured["artifact_args"] == (matrix, selection, {"value": 7})
    assert (run_dir / "models" / "model.txt").read_text(encoding="utf-8") == "ok"
    metrics = json.loads((run_dir / "metrics" / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifests" / "run_manifest.json").read_text(encoding="utf-8"))
    assert metrics["test_model"] == {"selected": 7}
    assert manifest["matrix"]["target_col"] == "custom_target"
    assert manifest["model"] == {"value": 7}
