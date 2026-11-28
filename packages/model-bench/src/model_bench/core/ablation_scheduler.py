"""Device-aware subprocess scheduling for materialized ablation runs."""

from __future__ import annotations

import atexit
import json
import os
import signal
import subprocess
import sys
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .ablation import AblationRun


@dataclass(frozen=True)
class DeviceSlot:
    """One exclusive execution slot identified by its physical device name."""

    name: str

    @property
    def kind(self) -> str:
        return self.name.split(":", 1)[0]


def parse_device_slots(raw_devices: str | Sequence[str]) -> tuple[DeviceSlot, ...]:
    """Parse and validate an explicit device pool."""
    values = [raw_devices] if isinstance(raw_devices, str) else list(raw_devices)
    names = [str(value).strip().lower() for value in values for value in str(value).split(",")]
    names = [name for name in names if name]
    if not names:
        raise ValueError("At least one device is required.")
    if len(names) != len(set(names)):
        raise ValueError("Device pool cannot contain duplicate devices.")

    slots: list[DeviceSlot] = []
    for name in names:
        if name == "cuda":
            name = "cuda:0"
        if (
            name != "cpu"
            and name != "mps"
            and not (name.startswith("cuda:") and name.split(":", 1)[1].isdigit())
        ):
            raise ValueError(f"Unsupported execution device: {name!r}")
        slots.append(DeviceSlot(name))
    return tuple(slots)


def _requested_device(config: Mapping[str, Any]) -> str:
    return str(config.get("runtime", {}).get("device", "auto")).strip().lower()


class AblationDeviceScheduler:
    """Run materialized configs in isolated subprocesses with exclusive devices."""

    def __init__(
        self,
        manifest_path: str | Path,
        devices: str | Sequence[str],
        *,
        worker_dir: str | Path | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        self.slots = parse_device_slots(devices)
        self.worker_dir = (
            Path(worker_dir).resolve()
            if worker_dir is not None
            else self.manifest_path.parent / "workers"
        )
        self.worker_dir.mkdir(parents=True, exist_ok=True)
        self._condition = threading.Condition()
        self._available = list(self.slots)
        self._closed = False
        self._process_lock = threading.Lock()
        self._active_processes: set[subprocess.Popen[str]] = set()
        atexit.register(self.close)

    def run(self, run: AblationRun) -> Mapping[str, Any]:
        """Acquire a compatible slot, execute one worker, and release it."""
        config = run.resolved_config
        requested = _requested_device(config)
        slot = self._acquire(requested)
        try:
            return self._run_subprocess(
                run,
                requested=requested,
                slot=slot,
                worker_device=self._worker_device(slot),
            )
        finally:
            self._release(slot)

    @staticmethod
    def _eligible_from(requested: str, slots: Sequence[DeviceSlot]) -> list[DeviceSlot]:
        if requested in {"auto", ""}:
            gpu_slots = [slot for slot in slots if slot.kind == "cuda"]
            return gpu_slots or list(slots)
        if requested == "cuda" or requested.startswith("cuda:"):
            return [slot for slot in slots if slot.kind == "cuda"]
        return [slot for slot in slots if slot.name == requested]

    def _eligible(self, requested: str) -> list[DeviceSlot]:
        return self._eligible_from(requested, self._available)

    def _acquire(self, requested: str) -> DeviceSlot:
        with self._condition:
            if self._closed:
                raise RuntimeError("Device scheduler is closed.")
            if not self._eligible_from(requested, self.slots):
                raise ValueError(
                    f"No compatible device in pool for runtime.device={requested!r}; "
                    f"available pool: {[slot.name for slot in self.slots]}"
                )
            while True:
                if self._closed:
                    raise RuntimeError("Device scheduler is closed.")
                eligible = self._eligible(requested)
                if eligible:
                    slot = eligible[0]
                    self._available.remove(slot)
                    return slot
                self._condition.wait()

    @staticmethod
    def _worker_device(slot: DeviceSlot) -> str:
        # CUDA_VISIBLE_DEVICES remaps the assigned physical card to cuda:0 in the worker.
        return "cuda:0" if slot.kind == "cuda" else slot.name

    def _register_process(self, process: subprocess.Popen[str]) -> None:
        with self._process_lock:
            self._active_processes.add(process)

    def _unregister_process(self, process: subprocess.Popen[str]) -> None:
        with self._process_lock:
            self._active_processes.discard(process)

    @staticmethod
    def _terminate_process(process: subprocess.Popen[str]) -> None:
        if process.poll() is not None:
            return
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
            process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)

    def close(self) -> None:
        """Stop accepting work and terminate all active workers."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        with self._process_lock:
            processes = list(self._active_processes)
        for process in processes:
            self._terminate_process(process)

    def _release(self, slot: DeviceSlot) -> None:
        with self._condition:
            self._available.append(slot)
            self._condition.notify()

    def _run_subprocess(
        self,
        run: AblationRun,
        *,
        requested: str,
        slot: DeviceSlot,
        worker_device: str,
    ) -> Mapping[str, Any]:
        attempt_id = uuid.uuid4().hex[:12]
        result_path = self.worker_dir / f"{run.run_id}.{attempt_id}.json"
        stdout_path = self.worker_dir / f"{run.run_id}.{attempt_id}.stdout.log"
        stderr_path = self.worker_dir / f"{run.run_id}.{attempt_id}.stderr.log"

        environment = os.environ.copy()
        if slot.kind == "cuda":
            environment["CUDA_VISIBLE_DEVICES"] = slot.name.split(":", 1)[1]
        elif slot.kind == "cpu":
            environment["CUDA_VISIBLE_DEVICES"] = ""

        command = [
            sys.executable,
            "-m",
            "model_bench.core.ablation_worker",
            "--manifest",
            str(self.manifest_path),
            "--run-id",
            run.run_id,
            "--result",
            str(result_path),
            "--device",
            worker_device,
        ]
        with self._condition:
            if self._closed:
                raise RuntimeError("Device scheduler is closed.")
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=environment,
            start_new_session=True,
        )
        self._register_process(process)
        try:
            stdout, stderr = process.communicate()
        except BaseException:
            self._terminate_process(process)
            raise
        finally:
            self._unregister_process(process)
        stdout_path.write_text(stdout or "", encoding="utf-8")
        stderr_path.write_text(stderr or "", encoding="utf-8")

        if result_path.exists():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                result = {
                    "status": "failed",
                    "error": {
                        "type": "WorkerResultError",
                        "message": f"Worker result is invalid JSON: {error}",
                    },
                }
            if not isinstance(result, dict):
                result = {
                    "status": "failed",
                    "error": {
                        "type": "WorkerResultError",
                        "message": "Worker result must be a mapping.",
                    },
                }
        else:
            result = {
                "status": "failed",
                "error": {
                    "type": "WorkerProcessError",
                    "message": (
                        f"Worker exited with code {process.returncode} without a result: "
                        f"{(stderr or '').strip()[-1000:]}"
                    ),
                },
            }

        result["worker"] = {
            "device": slot.name,
            "requested_device": requested,
            "returncode": process.returncode,
            "stdout_path": str(stdout_path),
            "stderr_path": str(stderr_path),
        }
        return result


__all__ = ["AblationDeviceScheduler", "DeviceSlot", "parse_device_slots"]
