"""Cross-sectional factor neutralization and auditable IC comparison."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from factor_kernel.metrics import compute_daily_correlation

_EPSILON = 1.0e-12
EXPOSURE_DIGEST_SCHEME = "neutralization-exposure-slice/v1"


@dataclass(frozen=True)
class NeutralizationExposure:
    """One point-in-time cross-sectional exposure used by the OLS design."""

    name: str
    column: str
    kind: Literal["categorical", "continuous"]
    transform: Literal["identity", "log"] = "identity"

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.column.strip():
            raise ValueError("Neutralization exposure name and column must be non-empty.")
        if self.kind not in {"categorical", "continuous"}:
            raise ValueError("Neutralization exposure kind must be categorical or continuous.")
        if self.transform not in {"identity", "log"}:
            raise ValueError("Neutralization exposure transform must be identity or log.")
        if self.kind == "categorical" and self.transform != "identity":
            raise ValueError(
                "Categorical neutralization exposures only support identity transform."
            )


@dataclass(frozen=True)
class NeutralizationSpec:
    """Numerical and missing-data contract for daily cross-sectional OLS."""

    exposures: tuple[NeutralizationExposure, ...]
    min_observations: int = 30
    min_residual_dof: int = 10
    missing_exposure_policy: Literal["drop", "raise"] = "drop"
    insufficient_policy: Literal["raise", "nan"] = "raise"

    def __post_init__(self) -> None:
        if not self.exposures:
            raise ValueError("At least one neutralization exposure is required.")
        names = [item.name for item in self.exposures]
        columns = [item.column for item in self.exposures]
        if len(set(names)) != len(names) or len(set(columns)) != len(columns):
            raise ValueError("Neutralization exposure names and columns must be unique.")
        if self.min_observations < 2:
            raise ValueError("min_observations must be at least 2.")
        if self.min_residual_dof < 1:
            raise ValueError("min_residual_dof must be positive.")
        if self.missing_exposure_policy not in {"drop", "raise"}:
            raise ValueError("missing_exposure_policy must be drop or raise.")
        if self.insufficient_policy not in {"raise", "nan"}:
            raise ValueError("insufficient_policy must be raise or nan.")

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> NeutralizationSpec:
        """Build the semantic spec from the structurally validated config section."""
        raw_exposures = config.get("exposures", [])
        if not isinstance(raw_exposures, list):
            raise ValueError("neutralization.exposures must be a list.")
        exposures = tuple(
            NeutralizationExposure(
                name=str(item["name"]),
                column=str(item["column"]),
                kind=str(item["kind"]).strip().lower(),  # type: ignore[arg-type]
                transform=str(item.get("transform", "identity")).strip().lower(),  # type: ignore[arg-type]
            )
            for item in raw_exposures
        )
        return cls(
            exposures=exposures,
            min_observations=int(config.get("min_observations", 30)),
            min_residual_dof=int(config.get("min_residual_dof", 10)),
            missing_exposure_policy=str(config.get("missing_exposure_policy", "drop"))
            .strip()
            .lower(),  # type: ignore[arg-type]
            insufficient_policy=str(config.get("insufficient_policy", "raise")).strip().lower(),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class FactorNeutralizationResult:
    """Neutralized values plus sufficient evidence to audit every daily regression."""

    panel: pd.DataFrame
    daily_diagnostics: pd.DataFrame
    coefficients: pd.DataFrame
    summary: dict[str, Any]


@dataclass(frozen=True)
class NeutralizationEvaluation:
    """Paired raw/neutralized daily IC series and aggregate retention metrics."""

    daily: pd.DataFrame
    summary: dict[str, Any]


def neutralize_factor_panel(
    factor_df: pd.DataFrame,
    exposure_df: pd.DataFrame,
    *,
    spec: NeutralizationSpec,
) -> FactorNeutralizationResult:
    """Regress factor values on point-in-time exposures separately on each date.

    The transformation is target-free. Missing exposure rows never receive the
    raw signal as a fallback: they are either rejected or retained with a NaN
    residual according to ``missing_exposure_policy``.
    """
    factor = _normalize_factor_panel(factor_df)
    exposure_columns = {item.column for item in spec.exposures}
    overlapping = sorted(exposure_columns & set(factor.columns))
    if overlapping:
        raise ValueError(f"Factor panel must not duplicate exposure columns: {overlapping}")
    exposures = _normalize_exposure_panel(exposure_df, spec=spec)
    group_columns = ["datetime"]
    if "factor_id" in factor.columns:
        group_columns.append("factor_id")
    merged = factor.merge(
        exposures,
        on=["datetime", "instrument"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    merged["raw_factor_value"] = pd.to_numeric(merged["factor_value"], errors="coerce")
    merged["factor_value"] = np.nan
    merged["neutralization_status"] = "missing_exposure"

    diagnostic_rows: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []
    grouped = merged.groupby(group_columns, sort=True, dropna=False)
    for group_key, positions in grouped.indices.items():
        group = merged.loc[positions]
        valid, transformed = _valid_exposure_rows(group, spec=spec)
        missing_count = int((~valid & group["raw_factor_value"].notna()).sum())
        if missing_count and spec.missing_exposure_policy == "raise":
            raise ValueError(
                f"Neutralization group {_format_group_key(group_key)} has "
                f"{missing_count} rows with missing or invalid exposures."
            )
        raw_finite = np.isfinite(group["raw_factor_value"].to_numpy(dtype=np.float64))
        merged.loc[group.index[valid & ~raw_finite], "neutralization_status"] = "missing_factor"
        valid &= raw_finite
        valid_group = group.loc[valid]
        design, design_names = _build_design(valid_group, transformed.loc[valid], spec=spec)
        values = valid_group["raw_factor_value"].to_numpy(dtype=np.float64)
        rank = int(np.linalg.matrix_rank(design)) if len(design) else 0
        residual_dof = int(len(values) - rank)
        status = "ok"
        reason: str | None = None
        if len(values) < spec.min_observations:
            reason = f"observations={len(values)} < min_observations={spec.min_observations}"
        elif residual_dof < spec.min_residual_dof:
            reason = f"residual_dof={residual_dof} < min_residual_dof={spec.min_residual_dof}"
        if reason is not None:
            status = "insufficient"
            if spec.insufficient_policy == "raise":
                raise ValueError(
                    f"Neutralization group {_format_group_key(group_key)} is insufficient: {reason}."
                )
            merged.loc[valid_group.index, "neutralization_status"] = "insufficient_group"
            diagnostic_rows.append(
                _diagnostic_row(
                    group_key,
                    group_columns,
                    input_rows=len(group),
                    valid_rows=len(values),
                    missing_exposure_rows=missing_count,
                    design_columns=design.shape[1],
                    design_rank=rank,
                    residual_dof=residual_dof,
                    status=status,
                )
            )
            continue

        coefficients, _, _, singular_values = np.linalg.lstsq(design, values, rcond=None)
        fitted = design @ coefficients
        residual = values - fitted
        merged.loc[valid_group.index, "factor_value"] = residual
        merged.loc[valid_group.index, "neutralization_status"] = "ok"
        for name, value in zip(design_names, coefficients, strict=True):
            row = _group_identity(group_key, group_columns)
            row.update({"exposure": name, "coefficient": float(value)})
            coefficient_rows.append(row)

        centered = values - float(values.mean())
        total_sum_squares = float(centered @ centered)
        residual_sum_squares = float(residual @ residual)
        raw_r2 = (
            1.0 - residual_sum_squares / total_sum_squares
            if total_sum_squares > _EPSILON
            else np.nan
        )
        residual_projection = design @ np.linalg.lstsq(design, residual, rcond=None)[0]
        residual_r2 = (
            float(residual_projection @ residual_projection) / residual_sum_squares
            if residual_sum_squares > _EPSILON
            else 0.0
        )
        scale = max(float(np.linalg.norm(design) * np.linalg.norm(residual)), _EPSILON)
        orthogonality = float(np.max(np.abs(design.T @ residual)) / scale)
        condition_number = (
            float(singular_values[0] / singular_values[-1])
            if len(singular_values) and singular_values[-1] > _EPSILON
            else np.inf
        )
        diagnostic_rows.append(
            _diagnostic_row(
                group_key,
                group_columns,
                input_rows=len(group),
                valid_rows=len(values),
                missing_exposure_rows=missing_count,
                design_columns=design.shape[1],
                design_rank=rank,
                residual_dof=residual_dof,
                status=status,
                condition_number=condition_number,
                raw_exposure_r2=raw_r2,
                residual_exposure_r2=residual_r2,
                max_abs_orthogonality_moment=orthogonality,
            )
        )

    output_columns = list(factor.columns)
    output_columns.remove("factor_value")
    output_columns.extend(["raw_factor_value", "factor_value", "neutralization_status"])
    panel = (
        merged[output_columns].sort_values(group_columns + ["instrument"]).reset_index(drop=True)
    )
    diagnostics = pd.DataFrame(diagnostic_rows).sort_values(group_columns).reset_index(drop=True)
    coefficients = pd.DataFrame(coefficient_rows)
    if not coefficients.empty:
        coefficients = coefficients.sort_values(group_columns + ["exposure"]).reset_index(drop=True)
    ok = diagnostics[diagnostics["status"] == "ok"]
    summary = {
        "input_rows": int(len(panel)),
        "output_rows": int(panel["factor_value"].notna().sum()),
        "dropped_rows": int(panel["factor_value"].isna().sum()),
        "groups": int(len(diagnostics)),
        "successful_groups": int(len(ok)),
        "insufficient_groups": int((diagnostics["status"] == "insufficient").sum()),
        "raw_exposure_r2_mean": _finite_mean(ok.get("raw_exposure_r2")),
        "residual_exposure_r2_mean": _finite_mean(ok.get("residual_exposure_r2")),
        "max_abs_orthogonality_moment": _finite_max(ok.get("max_abs_orthogonality_moment")),
    }
    return FactorNeutralizationResult(panel, diagnostics, coefficients, summary)


def evaluate_neutralization(
    result: FactorNeutralizationResult,
    label_df: pd.DataFrame,
    *,
    target_col: str = "label_1d",
    min_observations: int = 2,
    retention_epsilon: float = _EPSILON,
) -> NeutralizationEvaluation:
    """Compare raw and neutralized IC on exactly the same finite observations."""
    labels = _normalize_label_panel(label_df, target_col=target_col)

    panel = result.panel.copy()
    group_columns = []
    if "factor_id" in panel.columns:
        group_columns.append("factor_id")
    merged = panel.merge(labels, on=["datetime", "instrument"], how="left", validate="many_to_one")
    finite = (
        np.isfinite(pd.to_numeric(merged["raw_factor_value"], errors="coerce"))
        & np.isfinite(pd.to_numeric(merged["factor_value"], errors="coerce"))
        & np.isfinite(pd.to_numeric(merged[target_col], errors="coerce"))
    )
    common = merged.loc[finite].copy()
    if common.empty:
        raise ValueError("Neutralization IC comparison has no common finite observations.")

    if float(retention_epsilon) <= 0.0:
        raise ValueError("retention_epsilon must be positive.")
    daily_frames: list[pd.DataFrame] = []
    summaries: dict[str, dict[str, float]] = {}
    iterator = (
        common.groupby(group_columns[0], sort=True)
        if len(group_columns) == 1
        else [("factor", common)]
    )
    for factor_key, group in iterator:
        dates = group["datetime"]
        target = group[target_col]
        raw_ic = compute_daily_correlation(
            group["raw_factor_value"],
            target,
            dates=dates,
            method="pearson",
            min_observations=min_observations,
        )
        neutral_ic = compute_daily_correlation(
            group["factor_value"],
            target,
            dates=dates,
            method="pearson",
            min_observations=min_observations,
        )
        raw_rankic = compute_daily_correlation(
            group["raw_factor_value"],
            target,
            dates=dates,
            method="spearman",
            min_observations=min_observations,
        )
        neutral_rankic = compute_daily_correlation(
            group["factor_value"],
            target,
            dates=dates,
            method="spearman",
            min_observations=min_observations,
        )
        common_counts = group.groupby("datetime", sort=True).size().rename("common_observations")
        daily = pd.concat(
            [
                common_counts,
                raw_ic.rename("raw_ic"),
                neutral_ic.rename("neutralized_ic"),
                raw_rankic.rename("raw_rankic"),
                neutral_rankic.rename("neutralized_rankic"),
            ],
            axis=1,
        ).reset_index(names="datetime")
        if group_columns:
            daily["factor_id"] = str(factor_key)
        daily_frames.append(daily)
        key = str(factor_key)
        summaries[key] = _summarize_ic_comparison(daily, retention_epsilon=retention_epsilon)

    daily_output = pd.concat(daily_frames, ignore_index=True)
    sort_columns = (["factor_id"] if group_columns else []) + ["datetime"]
    daily_output = daily_output.sort_values(sort_columns).reset_index(drop=True)
    summary: dict[str, Any]
    if len(summaries) == 1:
        factor_key, factor_summary = next(iter(summaries.items()))
        summary = dict(factor_summary)
        if group_columns:
            summary["factor_id"] = factor_key
    else:
        summary = {"by_factor": summaries, "factor_count": len(summaries)}
    return NeutralizationEvaluation(daily=daily_output, summary=summary)


@dataclass(frozen=True)
class FactorMatrixNeutralizationResult:
    """Wide-form residuals for many factors that share one daily design matrix."""

    values: pd.DataFrame
    raw_values: pd.DataFrame
    row_status: pd.Series
    daily_diagnostics: pd.DataFrame
    summary: dict[str, Any]

    @property
    def factor_columns(self) -> list[str]:
        return [column for column in self.values.columns if column not in _MATRIX_KEYS]


_MATRIX_KEYS = ("datetime", "instrument")


def neutralize_factor_matrix(
    factor_wide: pd.DataFrame,
    exposure_df: pd.DataFrame,
    *,
    spec: NeutralizationSpec,
) -> FactorMatrixNeutralizationResult:
    """Neutralize every factor column at once, fitting one design matrix per date.

    ``factor_wide`` carries ``datetime``, ``instrument`` and one numeric column per
    factor. The design only depends on the exposures, so each date is a single
    multi-right-hand-side least squares; factor columns that share the same
    finite-row pattern are solved together. Residuals equal
    :func:`neutralize_factor_panel` applied to the corresponding long panel up to
    floating-point error, and the same missing / insufficient policies apply:
    rows without a valid exposure or dates (or columns) below the observation
    thresholds are ``NaN``, never the raw value.
    """
    work = _normalize_factor_matrix(factor_wide)
    factor_columns = [column for column in work.columns if column not in _MATRIX_KEYS]
    exposure_columns = {item.column for item in spec.exposures}
    overlapping = sorted(exposure_columns & set(factor_columns))
    if overlapping:
        raise ValueError(f"Factor matrix must not duplicate exposure columns: {overlapping}")
    exposures = _normalize_exposure_panel(exposure_df, spec=spec)
    merged = work.merge(
        exposures,
        on=list(_MATRIX_KEYS),
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    raw = merged[factor_columns].to_numpy(dtype=np.float64)
    residuals = np.full_like(raw, np.nan)
    status = np.full(len(merged), "missing_exposure", dtype=object)

    diagnostic_rows: list[dict[str, Any]] = []
    for date, positions in merged.groupby("datetime", sort=True).indices.items():
        positions = np.asarray(positions)
        group = merged.iloc[positions]
        valid, transformed = _valid_exposure_rows(group, spec=spec)
        missing_count = int((~valid).sum())
        if missing_count and spec.missing_exposure_policy == "raise":
            raise ValueError(
                f"Neutralization group {_format_group_key(date)} has "
                f"{missing_count} rows with missing or invalid exposures."
            )
        valid_positions = positions[valid]
        valid_group = group.loc[valid]
        design, _ = _build_design(valid_group, transformed.loc[valid], spec=spec)
        values = raw[valid_positions]
        rank = int(np.linalg.matrix_rank(design)) if len(design) else 0
        residual_dof = int(len(design) - rank)
        reason: str | None = None
        if len(design) < spec.min_observations:
            reason = f"observations={len(design)} < min_observations={spec.min_observations}"
        elif residual_dof < spec.min_residual_dof:
            reason = f"residual_dof={residual_dof} < min_residual_dof={spec.min_residual_dof}"
        diagnostic: dict[str, Any] = {
            "datetime": pd.Timestamp(date),
            "input_rows": int(len(group)),
            "valid_rows": int(len(design)),
            "missing_exposure_rows": missing_count,
            "design_columns": int(design.shape[1]) if len(design) else 0,
            "design_rank": rank,
            "residual_dof": residual_dof,
            "factor_columns": len(factor_columns),
            "neutralized_columns": 0,
            "insufficient_columns": 0,
            "status": "ok",
            "raw_exposure_r2_mean": np.nan,
            "max_abs_orthogonality_moment": np.nan,
        }
        if reason is not None:
            if spec.insufficient_policy == "raise":
                raise ValueError(
                    f"Neutralization group {_format_group_key(date)} is insufficient: {reason}."
                )
            status[valid_positions] = "insufficient_group"
            diagnostic["status"] = "insufficient"
            diagnostic["insufficient_columns"] = len(factor_columns)
            diagnostic_rows.append(diagnostic)
            continue

        status[valid_positions] = "ok"
        finite = np.isfinite(values)
        patterns: dict[bytes, list[int]] = {}
        for column_index in range(values.shape[1]):
            patterns.setdefault(finite[:, column_index].tobytes(), []).append(column_index)
        r2_values: list[float] = []
        orthogonality_values: list[float] = []
        for column_indices in patterns.values():
            rows = finite[:, column_indices[0]]
            row_count = int(rows.sum())
            if row_count == len(rows):
                pattern_design, pattern_rank = design, rank
            else:
                pattern_design = design[rows]
                pattern_rank = int(np.linalg.matrix_rank(pattern_design)) if row_count else 0
            pattern_dof = row_count - pattern_rank
            if row_count < spec.min_observations or pattern_dof < spec.min_residual_dof:
                if spec.insufficient_policy == "raise":
                    names = [factor_columns[index] for index in column_indices]
                    raise ValueError(
                        f"Neutralization group {_format_group_key(date)} is insufficient for "
                        f"factor columns {names}: finite observations={row_count}, "
                        f"residual_dof={pattern_dof}."
                    )
                diagnostic["insufficient_columns"] += len(column_indices)
                continue
            targets = values[np.ix_(rows, column_indices)]
            coefficients = np.linalg.lstsq(pattern_design, targets, rcond=None)[0]
            residual = targets - pattern_design @ coefficients
            residuals[np.ix_(valid_positions[rows], column_indices)] = residual
            diagnostic["neutralized_columns"] += len(column_indices)

            centered = targets - targets.mean(axis=0, keepdims=True)
            total_sum_squares = np.einsum("ij,ij->j", centered, centered)
            residual_sum_squares = np.einsum("ij,ij->j", residual, residual)
            with np.errstate(divide="ignore", invalid="ignore"):
                r2 = np.where(
                    total_sum_squares > _EPSILON,
                    1.0 - residual_sum_squares / total_sum_squares,
                    np.nan,
                )
            r2_values.extend(float(value) for value in r2)
            moments = np.abs(pattern_design.T @ residual).max(axis=0)
            scale = np.maximum(
                np.linalg.norm(pattern_design) * np.sqrt(residual_sum_squares), _EPSILON
            )
            orthogonality_values.extend(float(value) for value in moments / scale)
        diagnostic["raw_exposure_r2_mean"] = _finite_mean(pd.Series(r2_values, dtype=float))
        diagnostic["max_abs_orthogonality_moment"] = _finite_max(
            pd.Series(orthogonality_values, dtype=float)
        )
        diagnostic_rows.append(diagnostic)

    keys_frame = merged[list(_MATRIX_KEYS)].reset_index(drop=True)
    values_frame = pd.concat([keys_frame, pd.DataFrame(residuals, columns=factor_columns)], axis=1)
    raw_frame = pd.concat([keys_frame, pd.DataFrame(raw, columns=factor_columns)], axis=1)
    row_status = pd.Series(status, index=values_frame.index, name="neutralization_status")
    diagnostics = pd.DataFrame(diagnostic_rows).sort_values("datetime").reset_index(drop=True)
    ok = diagnostics[diagnostics["status"] == "ok"]
    finite_output = np.isfinite(residuals)
    summary = {
        "input_rows": int(len(values_frame)),
        "factor_columns": len(factor_columns),
        "input_cells": int(np.isfinite(raw).sum()),
        "output_cells": int(finite_output.sum()),
        "dropped_cells": int((np.isfinite(raw) & ~finite_output).sum()),
        "groups": int(len(diagnostics)),
        "successful_groups": int(len(ok)),
        "insufficient_groups": int((diagnostics["status"] == "insufficient").sum()),
        "insufficient_column_dates": int(ok["insufficient_columns"].sum()),
        "raw_exposure_r2_mean": _finite_mean(ok.get("raw_exposure_r2_mean")),
        "max_abs_orthogonality_moment": _finite_max(ok.get("max_abs_orthogonality_moment")),
    }
    return FactorMatrixNeutralizationResult(
        values=values_frame,
        raw_values=raw_frame,
        row_status=row_status,
        daily_diagnostics=diagnostics,
        summary=summary,
    )


def evaluate_neutralization_matrix(
    result: FactorMatrixNeutralizationResult,
    label_df: pd.DataFrame,
    *,
    target_col: str = "label_1d",
    min_observations: int = 2,
    retention_epsilon: float = _EPSILON,
) -> NeutralizationEvaluation:
    """Per-factor raw vs neutralized IC on each factor's own common finite sample.

    This is the retention interface for batch consumers: ``summary["by_factor"]``
    maps every factor column to the same keys :func:`evaluate_neutralization`
    reports (``ic_retention_ratio``, ``rankic_retention_ratio``, ...).
    """
    if float(retention_epsilon) <= 0.0:
        raise ValueError("retention_epsilon must be positive.")
    labels = _normalize_label_panel(label_df, target_col=target_col)
    keys = list(_MATRIX_KEYS)
    merged = result.values[keys].merge(labels, on=keys, how="left", validate="many_to_one")
    target = pd.to_numeric(merged[target_col], errors="coerce").to_numpy(dtype=np.float64)
    dates = merged["datetime"]
    factor_columns = result.factor_columns
    raw_all = result.raw_values[factor_columns].to_numpy(dtype=np.float64)
    neutral_all = result.values[factor_columns].to_numpy(dtype=np.float64)

    daily_frames: list[pd.DataFrame] = []
    summaries: dict[str, dict[str, Any]] = {}
    for index, column in enumerate(factor_columns):
        raw = raw_all[:, index]
        neutral = neutral_all[:, index]
        finite = np.isfinite(raw) & np.isfinite(neutral) & np.isfinite(target)
        if not finite.any():
            raise ValueError(
                f"Neutralization IC comparison has no common finite observations for {column!r}."
            )
        frame = pd.DataFrame(
            {
                "datetime": dates[finite].to_numpy(),
                "raw": raw[finite],
                "neutral": neutral[finite],
                "target": target[finite],
            }
        )
        series = {
            "raw_ic": ("raw", "pearson"),
            "neutralized_ic": ("neutral", "pearson"),
            "raw_rankic": ("raw", "spearman"),
            "neutralized_rankic": ("neutral", "spearman"),
        }
        parts = [frame.groupby("datetime", sort=True).size().rename("common_observations")]
        for name, (source, method) in series.items():
            parts.append(
                compute_daily_correlation(
                    frame[source],
                    frame["target"],
                    dates=frame["datetime"],
                    method=method,
                    min_observations=min_observations,
                ).rename(name)
            )
        daily = pd.concat(parts, axis=1).reset_index(names="datetime")
        daily["factor_id"] = column
        daily_frames.append(daily)
        summaries[column] = _summarize_ic_comparison(daily, retention_epsilon=retention_epsilon)

    daily_output = (
        pd.concat(daily_frames, ignore_index=True)
        .sort_values(["factor_id", "datetime"])
        .reset_index(drop=True)
    )
    summary: dict[str, Any]
    if len(summaries) == 1:
        factor_key, factor_summary = next(iter(summaries.items()))
        summary = {**factor_summary, "factor_id": factor_key}
    else:
        summary = {"by_factor": summaries, "factor_count": len(summaries)}
    return NeutralizationEvaluation(daily=daily_output, summary=summary)


def exposure_panel_digest(
    exposure_df: pd.DataFrame,
    *,
    columns: Iterable[str],
) -> str:
    """Content identity of the exposure rows a neutralization actually consumed.

    Hash the ``datetime, instrument, <columns>`` slice row-order-independently:
    rows sorted by key, datetimes as int64 nanoseconds, numeric columns as float64
    with ``-0.0`` and NaN payloads canonicalised, everything else as UTF-8 text with
    an explicit null marker. Extra columns are ignored. Callers pass the slice
    restricted to the keys they neutralized, so rows outside that slice (a later
    year appended to the panel, an instrument never predicted) leave the digest
    unchanged, while any edit inside it changes it. Not ``pd.util.hash_pandas_object``
    on purpose: its output is not promised to be stable across pandas versions.
    """
    value_columns = list(dict.fromkeys(str(column) for column in columns))
    missing = sorted({"datetime", "instrument", *value_columns} - set(exposure_df.columns))
    if missing:
        raise ValueError(f"Exposure panel missing columns for digest: {missing}")
    work = exposure_df[["datetime", "instrument", *value_columns]].copy()
    work["datetime"] = pd.to_datetime(work["datetime"]).astype("datetime64[ns]")
    work["instrument"] = work["instrument"].astype(str).str.strip()
    if work.duplicated(["datetime", "instrument"]).any():
        raise ValueError("Exposure panel contains duplicate market keys.")
    work = work.sort_values(["datetime", "instrument"]).reset_index(drop=True)

    sha = hashlib.sha256()
    header = {"scheme": EXPOSURE_DIGEST_SCHEME, "columns": value_columns, "rows": len(work)}
    sha.update(json.dumps(header, sort_keys=True).encode("utf-8"))
    sha.update(work["datetime"].to_numpy().view(np.int64).tobytes())
    for column in ["instrument", *value_columns]:
        sha.update(b"\x00column\x00" + column.encode("utf-8"))
        series = work[column]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            values = series.to_numpy(dtype=np.float64, na_value=np.nan) + 0.0
            values[np.isnan(values)] = np.nan
            sha.update(b"f8")
            sha.update(values.tobytes())
        else:
            text = [None if pd.isna(value) else str(value) for value in series.tolist()]
            sha.update(b"str")
            sha.update(json.dumps(text, ensure_ascii=False).encode("utf-8"))
    return f"sha256:{sha.hexdigest()}"


def _normalize_label_panel(frame: pd.DataFrame, *, target_col: str) -> pd.DataFrame:
    required = {"datetime", "instrument", target_col}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Neutralization label panel missing required columns: {missing}")
    labels = frame[["datetime", "instrument", target_col]].copy()
    labels["datetime"] = pd.to_datetime(labels["datetime"])
    labels["instrument"] = labels["instrument"].astype(str).str.strip()
    if labels.duplicated(["datetime", "instrument"]).any():
        raise ValueError("Neutralization label panel contains duplicate market keys.")
    return labels


def _normalize_factor_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Factor matrix is empty.")
    missing = sorted(set(_MATRIX_KEYS) - set(frame.columns))
    if missing:
        raise ValueError(f"Factor matrix missing required columns: {missing}")
    factor_columns = [column for column in frame.columns if column not in _MATRIX_KEYS]
    if not factor_columns:
        raise ValueError("Factor matrix needs at least one factor column.")
    reserved = {"neutralization_status", "_merge"}
    present_reserved = sorted(reserved & set(factor_columns))
    if present_reserved:
        raise ValueError(f"Factor matrix contains reserved columns: {present_reserved}")
    non_numeric = [
        column
        for column in factor_columns
        if not pd.api.types.is_numeric_dtype(frame[column])
        or pd.api.types.is_bool_dtype(frame[column])
    ]
    if non_numeric:
        raise ValueError(f"Factor matrix columns must be numeric: {non_numeric}")
    work = frame.copy()
    work["datetime"] = pd.to_datetime(work["datetime"])
    work["instrument"] = work["instrument"].astype(str).str.strip()
    if work.duplicated(list(_MATRIX_KEYS)).any():
        raise ValueError("Factor matrix contains duplicate market keys.")
    return work.sort_values(list(_MATRIX_KEYS)).reset_index(drop=True)


def _normalize_factor_panel(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Factor panel is empty.")
    required = {"datetime", "instrument", "factor_value"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Factor panel missing required columns: {missing}")
    reserved = {"raw_factor_value", "neutralization_status"}
    present_reserved = sorted(reserved & set(frame.columns))
    if present_reserved:
        raise ValueError(
            f"Factor panel already contains neutralization output columns: {present_reserved}"
        )
    work = frame.copy()
    work["datetime"] = pd.to_datetime(work["datetime"])
    work["instrument"] = work["instrument"].astype(str).str.strip()
    keys = ["datetime", "instrument"] + (["factor_id"] if "factor_id" in work.columns else [])
    if work.duplicated(keys).any():
        raise ValueError(f"Factor panel contains duplicate keys: {keys}")
    return work.sort_values(keys).reset_index(drop=True)


def _normalize_exposure_panel(frame: pd.DataFrame, *, spec: NeutralizationSpec) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Neutralization exposure panel is empty.")
    exposure_columns = [item.column for item in spec.exposures]
    required = {"datetime", "instrument", *exposure_columns}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Neutralization exposure panel missing required columns: {missing}")
    work = frame[["datetime", "instrument", *exposure_columns]].copy()
    work["datetime"] = pd.to_datetime(work["datetime"])
    work["instrument"] = work["instrument"].astype(str).str.strip()
    if work.duplicated(["datetime", "instrument"]).any():
        raise ValueError("Neutralization exposure panel contains duplicate market keys.")
    return work.sort_values(["datetime", "instrument"]).reset_index(drop=True)


def _valid_exposure_rows(
    group: pd.DataFrame,
    *,
    spec: NeutralizationSpec,
) -> tuple[np.ndarray, pd.DataFrame]:
    valid = group["_merge"].eq("both").to_numpy()
    transformed = pd.DataFrame(index=group.index)
    for exposure in spec.exposures:
        source = group[exposure.column]
        if exposure.kind == "categorical":
            values = source.astype("string").str.strip()
            exposure_valid = values.notna() & values.ne("")
            transformed[exposure.name] = values
        else:
            values = pd.to_numeric(source, errors="coerce").astype(np.float64)
            if exposure.transform == "log":
                exposure_valid = np.isfinite(values) & (values > 0.0)
                values = np.log(values.where(exposure_valid))
            else:
                exposure_valid = np.isfinite(values)
            transformed[exposure.name] = values
        valid &= exposure_valid.to_numpy()
    return valid, transformed


def _build_design(
    group: pd.DataFrame,
    transformed: pd.DataFrame,
    *,
    spec: NeutralizationSpec,
) -> tuple[np.ndarray, list[str]]:
    columns = [np.ones(len(group), dtype=np.float64)]
    names = ["intercept"]
    for exposure in spec.exposures:
        values = transformed[exposure.name]
        if exposure.kind == "categorical":
            dummies = pd.get_dummies(values, prefix=exposure.name, drop_first=True, dtype=float)
            for name in dummies.columns:
                columns.append(dummies[name].to_numpy(dtype=np.float64))
                names.append(str(name))
        else:
            numeric = values.to_numpy(dtype=np.float64)
            std = float(np.std(numeric))
            if std > _EPSILON:
                columns.append((numeric - float(np.mean(numeric))) / std)
                names.append(exposure.name)
    return np.column_stack(columns), names


def _diagnostic_row(
    group_key: Any,
    group_columns: list[str],
    **values: Any,
) -> dict[str, Any]:
    row = _group_identity(group_key, group_columns)
    row.update(values)
    return row


def _group_identity(group_key: Any, group_columns: list[str]) -> dict[str, Any]:
    keys = group_key if isinstance(group_key, tuple) else (group_key,)
    return {
        name: (pd.Timestamp(value) if name == "datetime" else str(value))
        for name, value in zip(group_columns, keys, strict=True)
    }


def _format_group_key(group_key: Any) -> str:
    keys = group_key if isinstance(group_key, tuple) else (group_key,)
    return "/".join(str(value) for value in keys)


def _finite_mean(values: pd.Series | None) -> float | None:
    if values is None:
        return None
    finite = pd.to_numeric(values, errors="coerce")
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if not finite.empty else None


def _finite_max(values: pd.Series | None) -> float | None:
    if values is None:
        return None
    finite = pd.to_numeric(values, errors="coerce")
    finite = finite[np.isfinite(finite)]
    return float(finite.max()) if not finite.empty else None


def _summarize_ic_comparison(
    daily: pd.DataFrame,
    *,
    retention_epsilon: float,
) -> dict[str, float | int | None]:
    means = {
        column: _finite_mean(daily[column])
        for column in ["raw_ic", "neutralized_ic", "raw_rankic", "neutralized_rankic"]
    }
    raw_ic = means["raw_ic"]
    neutral_ic = means["neutralized_ic"]
    raw_rankic = means["raw_rankic"]
    neutral_rankic = means["neutralized_rankic"]
    t_values = {
        f"{column}_t": _plain_t(daily[column])
        for column in ["raw_ic", "neutralized_ic", "raw_rankic", "neutralized_rankic"]
    }
    return {
        "dates": int(len(daily)),
        "ic_valid_dates": int(daily[["raw_ic", "neutralized_ic"]].notna().all(axis=1).sum()),
        "rankic_valid_dates": int(
            daily[["raw_rankic", "neutralized_rankic"]].notna().all(axis=1).sum()
        ),
        "raw_ic_mean": raw_ic,
        "neutralized_ic_mean": neutral_ic,
        "ic_delta": _difference(neutral_ic, raw_ic),
        "ic_retention_ratio": _safe_ratio(neutral_ic, raw_ic, retention_epsilon),
        "absolute_ic_retention_ratio": _safe_abs_ratio(neutral_ic, raw_ic, retention_epsilon),
        "raw_rankic_mean": raw_rankic,
        "neutralized_rankic_mean": neutral_rankic,
        "rankic_delta": _difference(neutral_rankic, raw_rankic),
        "rankic_retention_ratio": _safe_ratio(neutral_rankic, raw_rankic, retention_epsilon),
        "absolute_rankic_retention_ratio": _safe_abs_ratio(
            neutral_rankic, raw_rankic, retention_epsilon
        ),
        **t_values,
    }


def _plain_t(values: pd.Series) -> float | None:
    """t-statistic of a daily IC series against zero: ``mean / (std(ddof=1) / sqrt(T))``.

    Same statistic as alpha-loop's strict gate (``rank_icir * sqrt(T)``); ``None`` for
    fewer than two finite days or a constant series. Unlike the retention ratio it
    stays comparable across factors whose raw IC is close to zero.
    """
    finite = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    n = int(len(finite))
    if n < 2:
        return None
    spread = float(np.std(finite, ddof=1))
    if not np.isfinite(spread) or spread <= _EPSILON:
        return None
    return float(np.mean(finite) / (spread / np.sqrt(n)))


def _difference(left: float | None, right: float | None) -> float | None:
    return float(left - right) if left is not None and right is not None else None


def _safe_ratio(
    numerator: float | None,
    denominator: float | None,
    epsilon: float,
) -> float | None:
    if numerator is None or denominator is None or abs(denominator) <= epsilon:
        return None
    return float(numerator / denominator)


def _safe_abs_ratio(
    numerator: float | None,
    denominator: float | None,
    epsilon: float,
) -> float | None:
    ratio = _safe_ratio(numerator, denominator, epsilon)
    return abs(ratio) if ratio is not None else None


__all__ = [
    "EXPOSURE_DIGEST_SCHEME",
    "FactorMatrixNeutralizationResult",
    "FactorNeutralizationResult",
    "NeutralizationEvaluation",
    "NeutralizationExposure",
    "NeutralizationSpec",
    "evaluate_neutralization",
    "evaluate_neutralization_matrix",
    "exposure_panel_digest",
    "neutralize_factor_matrix",
    "neutralize_factor_panel",
]
