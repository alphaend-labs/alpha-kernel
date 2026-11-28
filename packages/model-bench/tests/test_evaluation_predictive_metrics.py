from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pandas as pd
import pytest

from model_bench.evaluation import eval_check
from model_bench.evaluation.config import resolve_eval_defaults
from model_bench.evaluation.evaluator import evaluate_split
from model_bench.evaluation.pipeline import run_eval_pipeline


def _prediction_frame() -> pd.DataFrame:
    rows = []
    values = [
        ("2024-01-02", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
        ("2024-01-03", [1.0, 2.0, 4.0], [4.0, 2.0, 1.0]),
    ]
    for date, predictions, targets in values:
        for instrument, prediction, target in zip(
            ["A", "B", "C"], predictions, targets, strict=True
        ):
            rows.append(
                {
                    "datetime": pd.Timestamp(date),
                    "instrument": instrument,
                    "split": "test",
                    "horizon": "1d",
                    "pred": prediction,
                    "target": target,
                    "model_name": "test-model",
                    "run_id": "test-run",
                }
            )
    return pd.DataFrame(rows)


def test_evaluate_split_emits_pearson_and_rank_predictive_metrics() -> None:
    result = evaluate_split(
        prediction_df=_prediction_frame(),
        split_name="test",
        eval_config={
            "horizons": ["1d"],
            "metrics": {
                "error": [],
                "factor": ["ic_mean", "ic_ir", "rankic_mean", "rankic_ir"],
                "backtest": [],
            },
            "backtest": {"enabled": False},
        },
    )

    assert set(result["factor_metrics"]) == {
        "ic_mean",
        "ic_mean/1d",
        "ic_ir",
        "ic_ir/1d",
        "rankic_mean",
        "rankic_mean/1d",
        "rankic_ir",
        "rankic_ir/1d",
    }
    assert result["ic_frame"]["ic"].tolist() == pytest.approx([1.0, -0.9285714286])
    assert result["rankic_frame"]["rankic"].tolist() == pytest.approx([1.0, -1.0])


def test_eval_defaults_include_both_predictive_metric_families() -> None:
    metrics = resolve_eval_defaults({})["eval"]["metrics"]["factor"]

    assert "ic_mean" in metrics
    assert "ic_ir" in metrics
    assert "rankic_mean" in metrics
    assert "rankic_ir" in metrics


def test_legacy_icir_keeps_rankic_meaning() -> None:
    metrics = resolve_eval_defaults({"eval": {"metrics": ["rankic", "icir"]}})["eval"]["metrics"][
        "factor"
    ]

    assert "rankic_mean" in metrics
    assert "rankic_ir" in metrics
    assert "ic_mean" not in metrics
    assert "ic_ir" not in metrics


def test_legacy_metric_list_can_request_both_ic_families() -> None:
    metrics = resolve_eval_defaults({"eval": {"metrics": ["ic", "rankic"]}})["eval"]["metrics"][
        "factor"
    ]

    assert "ic_mean" in metrics
    assert "ic_ir" in metrics
    assert "rankic_mean" in metrics
    assert "rankic_ir" in metrics


def _evaluation_context(tmp_path):
    prediction_path = tmp_path / "test_predictions.parquet"
    _prediction_frame().to_parquet(prediction_path, index=False)
    paths = SimpleNamespace(
        predictions_dir=tmp_path,
        metrics_dir=tmp_path / "metrics",
        figures_dir=tmp_path / "figures",
        manifests_dir=tmp_path / "manifests",
    )
    for path in (paths.metrics_dir, paths.figures_dir, paths.manifests_dir):
        path.mkdir()
    config = {
        "eval": {
            "enabled": True,
            "prediction_splits": ["test"],
            "prediction_paths": {"test": str(prediction_path)},
            "metrics": {
                "error": [],
                "factor": ["ic_mean", "ic_ir", "rankic_mean", "rankic_ir"],
                "backtest": [],
            },
            "backtest": {"enabled": False},
            "plots": {"enabled": False},
        }
    }
    return SimpleNamespace(
        config=config,
        paths=paths,
        logger=logging.getLogger(__name__),
        run_id="predictive-metrics-test",
    )


def test_eval_pipeline_writes_daily_ic_artifact(tmp_path) -> None:
    ctx = _evaluation_context(tmp_path)

    run_eval_pipeline(ctx)

    output_path = ctx.paths.metrics_dir / "test_ic.parquet"
    assert output_path.exists()
    output = pd.read_parquet(output_path)
    assert output.columns.tolist() == ["datetime", "horizon", "ic", "cumulative_ic"]
    assert output["ic"].tolist() == pytest.approx([1.0, -0.9285714286])


def test_eval_check_reports_daily_ic_rows(tmp_path, monkeypatch) -> None:
    ctx = _evaluation_context(tmp_path)
    monkeypatch.setattr(eval_check, "resolve_config", lambda **_: ctx.config)
    monkeypatch.setattr(eval_check, "build_run_context", lambda _: ctx)

    summary = eval_check.run_eval_contract_check("unused.yaml")

    assert summary["ic_rows"] == {"test": 2}
    manifest = json.loads(
        (ctx.paths.manifests_dir / "eval_check_summary.json").read_text(encoding="utf-8")
    )
    assert manifest["ic_rows"] == {"test": 2}
