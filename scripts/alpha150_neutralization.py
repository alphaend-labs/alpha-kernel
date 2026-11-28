"""Shared neutralization orchestration for Alpha150 combination runners."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from factor_kernel.factors import (
    FactorNeutralizationResult,
    NeutralizationEvaluation,
    NeutralizationSpec,
    evaluate_neutralization,
    neutralize_factor_panel,
)


@dataclass(frozen=True)
class AppliedNeutralization:
    """Raw/final signal pair and optional enabled-stage diagnostics."""

    raw_panel: pd.DataFrame
    panel: pd.DataFrame
    result: FactorNeutralizationResult | None
    evaluation: NeutralizationEvaluation | None
    exposure_panel_path: Path | None

    @property
    def enabled(self) -> bool:
        return self.result is not None

    def metrics_payload(self) -> dict[str, Any]:
        if self.result is None or self.evaluation is None:
            return {"enabled": False}
        return {
            "enabled": True,
            **self.result.summary,
            **self.evaluation.summary,
        }

    def manifest_payload(self) -> dict[str, Any]:
        if self.result is None:
            return {"enabled": False}
        return {
            "enabled": True,
            "exposure_panel": str(self.exposure_panel_path.resolve()),
            "summary": self.result.summary,
            "evaluation": self.evaluation.summary if self.evaluation else None,
        }


def validate_neutralization_configuration(
    combination_cfg: dict[str, Any],
    exposure_panel_path: Path | None,
) -> NeutralizationSpec | None:
    """Fail fast on enabled-stage configuration before expensive model work."""
    config = dict(combination_cfg.get("neutralization", {}) or {})
    if not bool(config.get("enabled", False)):
        return None
    if exposure_panel_path is None:
        raise ValueError(
            "--exposure-panel is required when factor_combination.neutralization.enabled=true."
        )
    if not exposure_panel_path.is_file():
        raise FileNotFoundError(
            f"Neutralization exposure panel does not exist: {exposure_panel_path}"
        )
    if exposure_panel_path.suffix.lower() not in {".parquet", ".csv"}:
        raise ValueError("Neutralization exposure panel must be parquet or CSV.")
    return NeutralizationSpec.from_config(config)


def apply_configured_neutralization(
    combined_panel: pd.DataFrame,
    *,
    combination_cfg: dict[str, Any],
    exposure_panel_path: Path | None,
    label_panel: pd.DataFrame,
    target_col: str,
) -> AppliedNeutralization:
    """Apply the optional post-combination, pre-construction OLS stage."""
    spec = validate_neutralization_configuration(combination_cfg, exposure_panel_path)
    if spec is None:
        return AppliedNeutralization(
            raw_panel=combined_panel,
            panel=combined_panel,
            result=None,
            evaluation=None,
            exposure_panel_path=None,
        )
    assert exposure_panel_path is not None
    exposure_panel = _read_exposure_panel(
        exposure_panel_path,
        columns=[item.column for item in spec.exposures],
        start_date=combined_panel["datetime"].min(),
        end_date=combined_panel["datetime"].max(),
    )
    result = neutralize_factor_panel(combined_panel, exposure_panel, spec=spec)
    evaluation = evaluate_neutralization(
        result,
        label_panel,
        target_col=target_col,
        min_observations=spec.min_observations,
    )
    return AppliedNeutralization(
        raw_panel=combined_panel,
        panel=result.panel,
        result=result,
        evaluation=evaluation,
        exposure_panel_path=exposure_panel_path,
    )


def write_neutralization_artifacts(run_dir: Path, applied: AppliedNeutralization) -> None:
    """Persist auditable transformation artifacts when neutralization is enabled."""
    if applied.result is None or applied.evaluation is None:
        return
    data_dir = run_dir / "data"
    metrics_dir = run_dir / "metrics"
    applied.raw_panel.to_parquet(data_dir / "combined_factor_raw.parquet", index=False)
    applied.result.daily_diagnostics.to_parquet(
        metrics_dir / "neutralization_daily.parquet", index=False
    )
    applied.result.coefficients.to_parquet(
        data_dir / "neutralization_coefficients.parquet", index=False
    )
    applied.evaluation.daily.to_parquet(
        metrics_dir / "neutralization_ic_daily.parquet", index=False
    )


def _read_exposure_panel(
    path: Path,
    *,
    columns: list[str],
    start_date: Any,
    end_date: Any,
) -> pd.DataFrame:
    required = list(dict.fromkeys(["datetime", "instrument", *columns]))
    if not path.is_file():
        raise FileNotFoundError(f"Neutralization exposure panel does not exist: {path}")
    if path.suffix.lower() == ".parquet":
        panel = pd.read_parquet(path, columns=required)
    elif path.suffix.lower() == ".csv":
        panel = pd.read_csv(path, usecols=required)
    else:
        raise ValueError("Neutralization exposure panel must be parquet or CSV.")
    panel["datetime"] = pd.to_datetime(panel["datetime"])
    return panel[panel["datetime"].between(pd.Timestamp(start_date), pd.Timestamp(end_date))].copy()


__all__ = [
    "AppliedNeutralization",
    "apply_configured_neutralization",
    "validate_neutralization_configuration",
    "write_neutralization_artifacts",
]
