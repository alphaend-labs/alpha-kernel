"""Core runtime utilities for config-driven model-bench workflows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .symbols import (
    add_converted_symbol_column,
    convert_symbol,
    convert_symbol_series,
    detect_symbol_format,
    to_joinquant_symbol,
    to_qlib_symbol,
    to_wind_symbol,
)

if TYPE_CHECKING:
    from .ablation import AblationDimension, AblationManifest, AblationPlan, AblationRun
    from .ablation_executor import (
        AblationExecutionRecord,
        AblationExecutionReport,
        AblationExecutor,
    )
    from .ablation_runner import (
        build_comparison,
        render_latex_comparison,
        run_ablation_manifest,
        write_comparison,
    )
    from .ablation_scheduler import AblationDeviceScheduler, DeviceSlot, parse_device_slots
    from .config import load_runtime_config, parse_overrides, resolve_config
    from .config_spec import ConfigValidationError, ExperimentConfig, validate_config
    from .context import RunContext, build_run_context
    from .paths import RunPathManager, RunPaths
    from .stages import run_stage

__all__ = [
    "AblationDimension",
    "AblationManifest",
    "AblationPlan",
    "AblationRun",
    "AblationExecutionRecord",
    "AblationExecutionReport",
    "AblationExecutor",
    "AblationDeviceScheduler",
    "DeviceSlot",
    "parse_device_slots",
    "build_comparison",
    "render_latex_comparison",
    "run_ablation_manifest",
    "write_comparison",
    "ConfigValidationError",
    "ExperimentConfig",
    "RunContext",
    "RunPathManager",
    "RunPaths",
    "add_converted_symbol_column",
    "build_run_context",
    "convert_symbol",
    "convert_symbol_series",
    "detect_symbol_format",
    "load_runtime_config",
    "parse_overrides",
    "resolve_config",
    "run_stage",
    "to_joinquant_symbol",
    "to_qlib_symbol",
    "to_wind_symbol",
    "validate_config",
]


def __getattr__(name: str) -> Any:
    if name in {"AblationDimension", "AblationManifest", "AblationPlan", "AblationRun"}:
        from . import ablation as _ablation

        return getattr(_ablation, name)
    if name in {"load_runtime_config", "parse_overrides", "resolve_config"}:
        from . import config as _config

        return getattr(_config, name)
    if name in {"ConfigValidationError", "ExperimentConfig", "validate_config"}:
        from . import config_spec as _config_spec

        return getattr(_config_spec, name)
    if name in {"AblationExecutionRecord", "AblationExecutionReport", "AblationExecutor"}:
        from . import ablation_executor as _ablation_executor

        return getattr(_ablation_executor, name)
    if name in {"AblationDeviceScheduler", "DeviceSlot", "parse_device_slots"}:
        from . import ablation_scheduler as _ablation_scheduler

        return getattr(_ablation_scheduler, name)
    if name in {
        "build_comparison",
        "render_latex_comparison",
        "run_ablation_manifest",
        "write_comparison",
    }:
        from . import ablation_runner as _ablation_runner

        return getattr(_ablation_runner, name)
    if name in {"RunPathManager", "RunPaths"}:
        from . import paths as _paths

        return getattr(_paths, name)
    if name in {"RunContext", "build_run_context"}:
        from . import context as _context

        return getattr(_context, name)
    if name == "run_stage":
        from . import stages as _stages

        return getattr(_stages, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
