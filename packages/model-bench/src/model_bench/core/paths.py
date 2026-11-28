"""Run path management for config-driven artifacts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(slots=True)
class RunPaths:
    """Standard paths for a single experiment run."""

    root_dir: Path
    run_dir: Path
    logs_dir: Path
    manifests_dir: Path
    metrics_dir: Path
    predictions_dir: Path
    checkpoints_dir: Path
    figures_dir: Path
    resolved_config_yaml: Path
    resolved_config_json: Path
    runtime_info_json: Path


class RunPathManager:
    """Build standardized run directories from config metadata."""

    def __init__(
        self,
        artifacts_root: str | Path,
        experiment_name: str,
        config_digest: str,
        run_name: str | None = None,
    ) -> None:
        self.artifacts_root = Path(artifacts_root)
        self.experiment_name = _sanitize_name(experiment_name or "experiment")
        self.config_digest = config_digest
        self.run_name = _sanitize_name(run_name) if run_name else None

    def build(self) -> RunPaths:
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        short_digest = self.config_digest[:8]
        run_id = f"{timestamp}_{short_digest}"
        if self.run_name:
            run_id = f"{run_id}_{self.run_name}"

        root_dir = self.artifacts_root / self.experiment_name
        run_dir = root_dir / run_id

        paths = RunPaths(
            root_dir=root_dir,
            run_dir=run_dir,
            logs_dir=run_dir / "logs",
            manifests_dir=run_dir / "manifests",
            metrics_dir=run_dir / "metrics",
            predictions_dir=run_dir / "predictions",
            checkpoints_dir=run_dir / "checkpoints",
            figures_dir=run_dir / "figures",
            resolved_config_yaml=run_dir / "resolved_config.yaml",
            resolved_config_json=run_dir / "resolved_config.json",
            runtime_info_json=run_dir / "runtime_info.json",
        )
        self._ensure_dirs(paths)
        return paths

    @staticmethod
    def _ensure_dirs(paths: RunPaths) -> None:
        for path in [
            paths.root_dir,
            paths.run_dir,
            paths.logs_dir,
            paths.manifests_dir,
            paths.metrics_dir,
            paths.predictions_dir,
            paths.checkpoints_dir,
            paths.figures_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)


def _sanitize_name(value: str | None) -> str:
    if not value:
        return "run"
    value = value.strip()
    value = re.sub(r"[^0-9A-Za-z_.-]+", "_", value)
    return value.strip("_") or "run"
