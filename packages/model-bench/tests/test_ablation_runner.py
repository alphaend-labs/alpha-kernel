"""Tests for the concrete ablation train/evaluate adapter."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from model_bench.core import ablation_runner
from model_bench.core.ablation import AblationDimension, AblationManifest, AblationPlan

ROOT = Path(__file__).parents[1]
PROFILE = ROOT / "configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml"


def _materialize(tmp_path: Path) -> Path:
    plan = AblationPlan(
        name="lookback",
        base_config=PROFILE,
        dimensions=(
            AblationDimension(
                name="lookback",
                values=({"dataset.lookback": 20}, {"dataset.lookback": 60}),
            ),
        ),
    )
    return plan.materialize(tmp_path / "plan").write_json(tmp_path / "plan" / "manifest.json")


def test_runner_executes_pipeline_and_writes_comparison_artifacts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    manifest_path = _materialize(tmp_path)

    def fake_context(config):
        run_dir = tmp_path / "runs" / str(config["artifacts"]["run_name"])
        return SimpleNamespace(
            paths=SimpleNamespace(
                run_dir=run_dir,
                manifests_dir=run_dir / "manifests",
                metrics_dir=run_dir / "metrics",
            )
        )

    def fake_stage(stage, context):
        assert stage == "pipeline"
        return {
            "data": {"status": "completed"},
            "train": {
                "status": "completed",
                "best_metric": 0.125,
                "best_val_metrics": {"rankic": 0.42},
            },
            "eval": {
                "status": "completed",
                "factor_metrics": {
                    "valid": {"rankic_mean": 0.020},
                    "test": {"rankic_mean": 0.031, "rankic_mean/1d": 0.032},
                },
                "backtest_metrics": {
                    "valid": {"top_sharpe": 0.8},
                    "test": {"top_sharpe": 1.2, "top_max_drawdown": -0.15},
                },
            },
        }

    monkeypatch.setattr(ablation_runner, "build_run_context", fake_context)
    monkeypatch.setattr(ablation_runner, "run_stage", fake_stage)

    report = ablation_runner.run_ablation_manifest(
        manifest_path,
        table_metric_patterns=(
            "factor_metrics.rankic_mean",
            "backtest_metrics.top_sharpe",
        ),
    )

    assert report.status == "completed"
    assert all(record.status == "succeeded" for record in report.runs)
    assert (manifest_path.parent / "execution.json").exists()
    assert (manifest_path.parent / "comparison.json").exists()
    comparison_csv = (manifest_path.parent / "comparison.csv").read_text(encoding="utf-8")
    assert "config_digest" in comparison_csv
    assert "contract_digest" in comparison_csv
    assert "manifest_config_digest" in comparison_csv
    assert "manifest_contract_digest" in comparison_csv
    tex = (manifest_path.parent / "comparison.tex").read_text(encoding="utf-8")
    assert r"\begin{table}[htbp]" in tex
    assert "RankIC" in tex
    assert "Sharpe" in tex
    assert "MDD" not in tex
    assert "0.020" not in tex


def test_runner_rejects_max_workers_without_devices(tmp_path: Path) -> None:
    manifest_path = _materialize(tmp_path)

    with pytest.raises(ValueError, match="requires an explicit devices pool"):
        ablation_runner.run_ablation_manifest(manifest_path, max_workers=2)


def test_runner_preserves_run_dir_when_pipeline_fails(tmp_path: Path, monkeypatch) -> None:
    manifest_path = _materialize(tmp_path)

    def fake_context(config):
        run_dir = tmp_path / "runs" / str(config["artifacts"]["run_name"])
        return SimpleNamespace(
            paths=SimpleNamespace(
                run_dir=run_dir,
                logs_dir=run_dir / "logs",
                manifests_dir=run_dir / "manifests",
                metrics_dir=run_dir / "metrics",
            )
        )

    monkeypatch.setattr(ablation_runner, "build_run_context", fake_context)

    def fail_stage(stage, context):
        raise RuntimeError("pipeline exploded")

    monkeypatch.setattr(ablation_runner, "run_stage", fail_stage)
    report = ablation_runner.run_ablation_manifest(manifest_path)

    assert report.status == "failed"
    failed = report.runs[0]
    assert failed.status == "failed"
    assert failed.result is not None
    assert failed.result["run_dir"].endswith(failed.run_id)
    assert "Traceback" in failed.result["error"]["traceback"]


def test_runner_rejects_shared_writable_outputs_for_concurrency(tmp_path: Path) -> None:
    manifest_path = _materialize(tmp_path)
    manifest = AblationManifest.from_json(manifest_path)
    for run in manifest.runs:
        run.resolved_config["outputs"]["dataset_path"] = "/tmp/shared-ablation-dataset.npz"

    with pytest.raises(ValueError, match="run-isolated writable outputs"):
        ablation_runner._validate_concurrent_output_paths(manifest)


def test_runner_preserves_skipped_train_and_eval_stages(tmp_path: Path, monkeypatch) -> None:
    manifest_path = _materialize(tmp_path)

    def fake_context(config):
        run_dir = tmp_path / "runs" / str(config["artifacts"]["run_name"])
        return SimpleNamespace(
            paths=SimpleNamespace(
                run_dir=run_dir,
                manifests_dir=run_dir / "manifests",
                metrics_dir=run_dir / "metrics",
            )
        )

    monkeypatch.setattr(ablation_runner, "build_run_context", fake_context)
    monkeypatch.setattr(
        ablation_runner,
        "run_stage",
        lambda stage, context: {
            "data": {"status": "completed"},
            "train": {"status": "skipped"},
            "eval": {"status": "skipped"},
        },
    )

    report = ablation_runner.run_ablation_manifest(manifest_path)

    assert report.status == "completed"
    assert all(record.status == "skipped" for record in report.runs)


def test_latex_renderer_uses_default_strategy_metric_selection() -> None:
    comparison = {
        "rows": [
            {
                "label": "baseline",
                "metrics": {
                    "factor_metrics.test.ic_mean": 0.028,
                    "factor_metrics.test.ic_ir": 0.37,
                    "factor_metrics.test.rankic_mean": 0.031,
                    "backtest_metrics.test.top_sharpe": 1.2,
                    "backtest_metrics.test.top_max_drawdown": -0.15,
                    "train.best_metric": 0.4,
                },
            }
        ]
    }

    rendered = ablation_runner.render_latex_comparison(comparison)
    assert "IC" in rendered
    assert "ICIR" in rendered
    assert "RankIC" in rendered
    assert "Sharpe" in rendered
    assert "MDD" in rendered
    assert "train.best_metric" not in rendered
