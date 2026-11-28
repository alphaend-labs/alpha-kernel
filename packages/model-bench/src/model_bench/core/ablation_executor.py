"""Resumable execution lifecycle for materialized ablation manifests."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .ablation import AblationManifest, AblationRun
from .config_contract import AblationValidationError

AblationRunStatus = Literal["planned", "running", "succeeded", "failed", "skipped"]
AblationRunner = Callable[[AblationRun], Mapping[str, Any] | None]


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _failure_error(result: Mapping[str, Any]) -> dict[str, str]:
    raw_error = result.get("error")
    if isinstance(raw_error, Mapping):
        return {str(key): str(value) for key, value in raw_error.items()}
    if raw_error is None:
        return {"type": "RunnerFailure", "message": "Runner returned status=failed."}
    return {"type": "RunnerFailure", "message": str(raw_error)}


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported ablation result value: {type(value).__name__}")


@dataclass(frozen=True)
class AblationExecutionRecord:
    """Persisted status and outcome for one planned run."""

    run_id: str
    label: str
    status: AblationRunStatus = "planned"
    attempts: int = 0
    started_at: str | None = None
    finished_at: str | None = None
    result: dict[str, Any] | None = None
    error: dict[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "label": self.label,
            "status": self.status,
            "attempts": self.attempts,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": self.result,
            "error": self.error,
        }


@dataclass(frozen=True)
class AblationExecutionReport:
    """Final in-memory view of one executor invocation."""

    manifest_path: str
    state_path: str
    plan_digest: str
    status: str
    runs: tuple[AblationExecutionRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1",
            "manifest_path": self.manifest_path,
            "state_path": self.state_path,
            "plan_digest": self.plan_digest,
            "status": self.status,
            "runs": [run.to_dict() for run in self.runs],
        }


class AblationExecutor:
    """Execute materialized runs serially with durable resume state."""

    def __init__(
        self,
        manifest_path: str | Path,
        state_path: str | Path | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        self.manifest = AblationManifest.from_json(self.manifest_path)
        self.state_path = (
            Path(state_path).resolve()
            if state_path is not None
            else self.manifest_path.with_name("execution.json")
        )
        self._records = self._load_state()

    def execute(
        self,
        runner: AblationRunner,
        *,
        resume: bool = True,
        fail_fast: bool = False,
    ) -> AblationExecutionReport:
        """Run each planned item and persist state after every transition."""
        records = self._records if resume else self._fresh_records()
        self._write_state(records)

        for run in self.manifest.runs:
            record = records[run.run_id]
            if resume and record.status in {"succeeded", "skipped"}:
                continue
            running = replace(
                record,
                status="running",
                attempts=record.attempts + 1,
                started_at=_now(),
                finished_at=None,
                error=None,
            )
            records[run.run_id] = running
            self._write_state(records)
            try:
                raw_result = runner(run)
                if raw_result is None:
                    result: dict[str, Any] = {}
                elif isinstance(raw_result, Mapping):
                    result = _json_safe(raw_result)
                else:
                    raise TypeError("Ablation runner must return a mapping or None.")

                raw_status = result.get("status")
                if raw_status is None or raw_status in {"succeeded", "skipped"}:
                    status: AblationRunStatus = (
                        "skipped" if raw_status == "skipped" else "succeeded"
                    )
                    records[run.run_id] = replace(
                        running,
                        status=status,
                        finished_at=_now(),
                        result=result,
                    )
                elif raw_status == "failed":
                    records[run.run_id] = replace(
                        running,
                        status="failed",
                        finished_at=_now(),
                        result=result,
                        error=_failure_error(result),
                    )
                else:
                    raise ValueError(
                        "Ablation runner result status must be one of: succeeded, skipped, failed."
                    )
            except Exception as error:  # noqa: BLE001 - persisted per-run failure
                records[run.run_id] = replace(
                    running,
                    status="failed",
                    finished_at=_now(),
                    error={"type": type(error).__name__, "message": str(error)},
                )
            self._write_state(records)
            if records[run.run_id].status == "failed" and fail_fast:
                break

        status = self._overall_status(records)
        self._records = records
        self._write_state(records, status=status)
        return AblationExecutionReport(
            manifest_path=str(self.manifest_path),
            state_path=str(self.state_path),
            plan_digest=self.manifest.plan_digest,
            status=status,
            runs=tuple(records[run.run_id] for run in self.manifest.runs),
        )

    def execute_concurrent(
        self,
        runner: AblationRunner,
        *,
        max_workers: int,
        resume: bool = True,
        fail_fast: bool = False,
    ) -> AblationExecutionReport:
        """Execute runs concurrently while keeping state writes in the parent."""
        if int(max_workers) < 1:
            raise ValueError("max_workers must be at least 1.")

        records = self._records if resume else self._fresh_records()
        pending = [
            run
            for run in self.manifest.runs
            if not (resume and records[run.run_id].status in {"succeeded", "skipped"})
        ]
        self._write_state(records)

        active: dict[Any, tuple[AblationRun, AblationExecutionRecord]] = {}
        pending_iter = iter(pending)
        stop_submitting = False

        def submit_next(pool: ThreadPoolExecutor) -> None:
            if stop_submitting:
                return
            try:
                run = next(pending_iter)
            except StopIteration:
                return
            record = records[run.run_id]
            running = replace(
                record,
                status="running",
                attempts=record.attempts + 1,
                started_at=_now(),
                finished_at=None,
                error=None,
            )
            records[run.run_id] = running
            active[pool.submit(runner, run)] = (run, running)

        pool = ThreadPoolExecutor(max_workers=int(max_workers))
        try:
            for _ in range(min(int(max_workers), len(pending))):
                submit_next(pool)
            self._write_state(records)

            while active:
                completed, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in completed:
                    run, running = active.pop(future)
                    try:
                        raw_result = future.result()
                        if raw_result is None:
                            result: dict[str, Any] = {}
                        elif isinstance(raw_result, Mapping):
                            result = _json_safe(raw_result)
                        else:
                            raise TypeError("Ablation runner must return a mapping or None.")

                        raw_status = result.get("status")
                        if raw_status is None or raw_status in {"succeeded", "skipped"}:
                            status: AblationRunStatus = (
                                "skipped" if raw_status == "skipped" else "succeeded"
                            )
                            records[run.run_id] = replace(
                                running,
                                status=status,
                                finished_at=_now(),
                                result=result,
                            )
                        elif raw_status == "failed":
                            records[run.run_id] = replace(
                                running,
                                status="failed",
                                finished_at=_now(),
                                result=result,
                                error=_failure_error(result),
                            )
                        else:
                            raise ValueError(
                                "Ablation runner result status must be one of: "
                                "succeeded, skipped, failed."
                            )
                    except Exception as error:  # noqa: BLE001 - persisted per-run failure
                        records[run.run_id] = replace(
                            running,
                            status="failed",
                            finished_at=_now(),
                            error={"type": type(error).__name__, "message": str(error)},
                        )
                    self._write_state(records)
                    if records[run.run_id].status == "failed" and fail_fast:
                        stop_submitting = True
                    if not stop_submitting:
                        submit_next(pool)

        except BaseException:
            owner = getattr(runner, "__self__", None)
            cleanup = getattr(owner, "close", None)
            if callable(cleanup):
                cleanup()
            for future in active:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)

        status = self._overall_status(records)
        self._records = records
        self._write_state(records, status=status)
        return AblationExecutionReport(
            manifest_path=str(self.manifest_path),
            state_path=str(self.state_path),
            plan_digest=self.manifest.plan_digest,
            status=status,
            runs=tuple(records[run.run_id] for run in self.manifest.runs),
        )

    def _fresh_records(self) -> dict[str, AblationExecutionRecord]:
        return {
            run.run_id: AblationExecutionRecord(run_id=run.run_id, label=run.label)
            for run in self.manifest.runs
        }

    def _load_state(self) -> dict[str, AblationExecutionRecord]:
        if not self.state_path.exists():
            return self._fresh_records()
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        if payload.get("plan_digest") != self.manifest.plan_digest:
            raise AblationValidationError(
                "Execution state plan_digest does not match the manifest."
            )
        records: dict[str, AblationExecutionRecord] = {}
        for item in payload.get("runs", []):
            record = AblationExecutionRecord(
                run_id=str(item["run_id"]),
                label=str(item["label"]),
                status=str(item["status"]),
                attempts=int(item.get("attempts", 0)),
                started_at=item.get("started_at"),
                finished_at=item.get("finished_at"),
                result=item.get("result"),
                error=item.get("error"),
            )
            if record.run_id not in {run.run_id for run in self.manifest.runs}:
                raise AblationValidationError(
                    f"Execution state contains unknown run_id: {record.run_id}"
                )
            records[record.run_id] = record
        for run in self.manifest.runs:
            records.setdefault(
                run.run_id,
                AblationExecutionRecord(run_id=run.run_id, label=run.label),
            )
        return records

    def _write_state(
        self,
        records: Mapping[str, AblationExecutionRecord],
        *,
        status: str | None = None,
    ) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1",
            "manifest_path": str(self.manifest_path),
            "plan_digest": self.manifest.plan_digest,
            "status": status or self._overall_status(records),
            "runs": [records[run.run_id].to_dict() for run in self.manifest.runs],
        }
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.state_path)

    def _overall_status(self, records: Mapping[str, AblationExecutionRecord]) -> str:
        statuses = [records[run.run_id].status for run in self.manifest.runs]
        if any(status == "failed" for status in statuses):
            return "failed"
        if any(status in {"planned", "running"} for status in statuses):
            return "partial"
        return "completed"
