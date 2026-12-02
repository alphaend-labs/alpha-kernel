"""Runtime context for config-driven benchmark runs."""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .config import compute_config_digest
from .config_contract import compute_contract_digest, record_listing_age_basis
from .paths import RunPathManager, RunPaths


@dataclass(slots=True)
class RunContext:
    """Runtime context passed to pipeline stages."""

    config: dict[str, Any]
    config_path: Path
    config_digest: str
    stage: str
    run_id: str
    paths: RunPaths
    logger: logging.Logger


def build_run_context(config: dict[str, Any]) -> RunContext:
    """Build a run context and materialize run metadata on disk."""
    runtime = config["runtime"]
    stage = str(runtime.get("stage", "pipeline"))
    if stage in {"data", "pipeline"} and record_listing_age_basis(config):
        runtime["contract_digest"] = compute_contract_digest(config)
        runtime["config_digest"] = compute_config_digest(config)
    config_path = Path(runtime["config_path"])
    experiment_name = config["experiment"].get("name") or config_path.stem
    artifacts_root = config["artifacts"].get("root_dir", "artifacts")
    run_name = config["artifacts"].get("run_name")
    config_digest = config["runtime"]["config_digest"]

    path_manager = RunPathManager(
        artifacts_root=artifacts_root,
        experiment_name=experiment_name,
        config_digest=config_digest,
        run_name=run_name,
    )
    paths = path_manager.build()
    logger = _build_logger(paths.logs_dir / "run.log", config["runtime"]["log_level"])
    _seed_everything(int(config["runtime"]["seed"]))
    _write_resolved_config(config, paths)
    _write_runtime_info(config, paths)

    run_id = paths.run_dir.name
    return RunContext(
        config=config,
        config_path=config_path,
        config_digest=config_digest,
        stage=stage,
        run_id=run_id,
        paths=paths,
        logger=logger,
    )


def _build_logger(log_path: Path, log_level: str) -> logging.Logger:
    """Create a logger that writes to both stdout and a file."""
    logger = logging.getLogger("model_bench")
    logger.setLevel(getattr(logging, str(log_level).upper(), logging.INFO))
    logger.propagate = False

    if logger.handlers:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def _seed_everything(seed: int) -> None:
    """Seed common RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def _write_resolved_config(config: dict[str, Any], paths: RunPaths) -> None:
    """Save the resolved config in both YAML and JSON formats."""
    with paths.resolved_config_yaml.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh, allow_unicode=True, sort_keys=False)

    with paths.resolved_config_json.open("w", encoding="utf-8") as fh:
        json.dump(config, fh, ensure_ascii=False, indent=2, default=str)


def _write_runtime_info(config: dict[str, Any], paths: RunPaths) -> None:
    """Persist basic runtime metadata for reproducibility."""
    info = {
        "config_path": config["runtime"]["config_path"],
        "config_digest": config["runtime"]["config_digest"],
        "experiment_name": config["experiment"].get("name"),
        "stage": config["runtime"].get("stage"),
        "seed": config["runtime"].get("seed"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "git_commit": _git_commit(),
    }

    try:
        import torch

        info.update(
            {
                "torch_version": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_version": torch.version.cuda,
            }
        )
    except Exception:
        info.update(
            {
                "torch_version": None,
                "cuda_available": None,
                "cuda_version": None,
            }
        )

    with paths.runtime_info_json.open("w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=2, default=str)


def _git_commit() -> str | None:
    """Best-effort git commit lookup."""
    repo_root = _find_git_root(Path.cwd())
    if repo_root is None:
        return None

    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() or None
    except Exception:
        return None


def _find_git_root(start: Path) -> Path | None:
    """Find the nearest parent directory containing a .git folder."""
    for path in [start, *start.parents]:
        if (path / ".git").exists():
            return path
    return None
