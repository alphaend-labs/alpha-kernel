"""Tests for the resumable ablation executor."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import yaml

from model_bench.core.ablation import AblationDimension, AblationManifest, AblationPlan
from model_bench.core.ablation_executor import AblationExecutor
from model_bench.core.config_contract import AblationValidationError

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
    output_dir = tmp_path / "plan"
    plan.materialize(output_dir)
    return output_dir / "manifest.json"


def test_executor_persists_success_and_resumes(tmp_path: Path) -> None:
    manifest_path = _materialize(tmp_path)
    calls: list[str] = []

    def runner(run):
        calls.append(run.run_id)
        return {"metric": len(run.assignments)}

    first = AblationExecutor(manifest_path).execute(runner)

    assert first.status == "completed"
    assert len(calls) == 3
    assert all(run.status == "succeeded" for run in first.runs)
    assert (manifest_path.parent / "execution.json").exists()

    resumed_calls: list[str] = []
    resumed = AblationExecutor(manifest_path).execute(
        lambda run: resumed_calls.append(run.run_id) or {"unexpected": True}
    )

    assert resumed.status == "completed"
    assert resumed_calls == []
    assert [run.attempts for run in resumed.runs] == [1, 1, 1]


def test_executor_retries_failed_runs_without_repeating_successes(tmp_path: Path) -> None:
    manifest_path = _materialize(tmp_path)
    failed_run_id: str | None = None

    def fail_once(run):
        nonlocal failed_run_id
        if failed_run_id is None and run.label != "baseline":
            failed_run_id = run.run_id
            raise RuntimeError("temporary failure")
        return {"ok": True}

    first = AblationExecutor(manifest_path).execute(fail_once)

    assert first.status == "failed"
    assert sum(run.status == "failed" for run in first.runs) == 1
    assert all(run.status in {"succeeded", "failed"} for run in first.runs)

    retried_calls: list[str] = []
    second = AblationExecutor(manifest_path).execute(
        lambda run: retried_calls.append(run.run_id) or {"ok": True}
    )

    assert second.status == "completed"
    assert retried_calls == [failed_run_id]
    assert [run.attempts for run in second.runs] == [1, 2, 1]


def test_executor_fail_fast_leaves_remaining_runs_planned(tmp_path: Path) -> None:
    manifest_path = _materialize(tmp_path)

    def always_fail(run):
        raise RuntimeError("stop")

    report = AblationExecutor(manifest_path).execute(always_fail, fail_fast=True)

    assert report.status == "failed"
    statuses = [run.status for run in report.runs]
    assert statuses[0] == "failed"
    assert statuses[1:] == ["planned", "planned"]


def test_manifest_reload_validates_digests_and_exposes_absolute_config_path(
    tmp_path: Path,
) -> None:
    manifest_path = _materialize(tmp_path)
    manifest = AblationManifest.from_json(manifest_path)

    assert (
        manifest.runs[0].resolved_config_file
        == (manifest_path.parent / manifest.runs[0].resolved_config_path).resolve()
    )

    config_path = manifest.runs[0].resolved_config_file
    assert config_path is not None
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["dataset"]["lookback"] = 999
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    with pytest.raises(AblationValidationError, match="config_digest"):
        AblationExecutor(manifest_path)


def test_executor_normalizes_numpy_results_and_runner_statuses(tmp_path: Path) -> None:
    manifest_path = _materialize(tmp_path)

    def runner(run):
        if run.label == "baseline":
            return {
                "status": "failed",
                "error": "exit code 137",
                "score": np.float32(0.0421),
                "curve": np.arange(3),
            }
        return {"status": "skipped", "score": np.float64(0.5)}

    first = AblationExecutor(manifest_path).execute(runner)

    assert first.status == "failed"
    assert first.runs[0].status == "failed"
    assert first.runs[0].error == {
        "type": "RunnerFailure",
        "message": "exit code 137",
    }
    assert first.runs[0].result == {
        "status": "failed",
        "error": "exit code 137",
        "score": pytest.approx(0.0421),
        "curve": [0, 1, 2],
    }
    assert first.runs[1].status == "skipped"

    retried: list[str] = []
    second = AblationExecutor(manifest_path).execute(
        lambda run: retried.append(run.run_id) or {"status": "succeeded"}
    )
    assert second.status == "completed"
    assert retried == [first.runs[0].run_id]


def test_unknown_runner_status_is_recorded_as_failure(tmp_path: Path) -> None:
    manifest_path = _materialize(tmp_path)

    report = AblationExecutor(manifest_path).execute(lambda run: {"status": "running"})

    assert report.status == "failed"
    assert all(run.status == "failed" for run in report.runs)
    assert all(run.error is not None and run.error["type"] == "ValueError" for run in report.runs)


def test_executor_runs_concurrently_and_persists_each_result(tmp_path: Path) -> None:
    manifest_path = _materialize(tmp_path)
    calls: list[str] = []

    report = AblationExecutor(manifest_path).execute_concurrent(
        lambda run: calls.append(run.run_id) or {"status": "succeeded", "label": run.label},
        max_workers=2,
    )

    assert report.status == "completed"
    assert len(calls) == 3
    assert all(run.status == "succeeded" for run in report.runs)
    assert all(run.attempts == 1 for run in report.runs)


def test_executor_concurrent_fail_fast_leaves_unsubmitted_runs_planned(tmp_path: Path) -> None:
    manifest_path = _materialize(tmp_path)

    report = AblationExecutor(manifest_path).execute_concurrent(
        lambda run: (
            {"status": "failed", "error": "stop"}
            if run.label == "baseline"
            else {"status": "succeeded"}
        ),
        max_workers=1,
        fail_fast=True,
    )

    assert report.status == "failed"
    assert report.runs[0].status == "failed"
    assert [run.status for run in report.runs[1:]] == ["planned", "planned"]


def test_executor_normalizes_path_and_datetime_results(tmp_path: Path) -> None:
    manifest_path = _materialize(tmp_path)
    finished_at = datetime(2026, 9, 20, 12, 30, tzinfo=UTC)

    report = AblationExecutor(manifest_path).execute(
        lambda run: {
            "status": "succeeded",
            "artifact": Path("/tmp/result.json"),
            "finished_at": finished_at,
        }
    )

    assert report.status == "completed"
    assert report.runs[0].result == {
        "status": "succeeded",
        "artifact": "/tmp/result.json",
        "finished_at": "2026-09-20T12:30:00+00:00",
    }
