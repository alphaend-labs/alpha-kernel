#!/usr/bin/env python3
"""Fit and backtest a leakage-safe Alpha150 Lasso factor combination."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from alpha150_matrix_combination_runner import (
    MatrixCombinationStrategy,
    run_matrix_based_combination,
)
from run_alpha150_equal_weight_portfolio import ROOT, _parse_horizon_days, parse_args

from factor_kernel.factors import FactorMatrix, LassoSelectionResult, fit_lasso_with_walk_forward

DEFAULT_CONFIG = (
    ROOT / "packages" / "model-bench" / "configs" / "factors" / "alpha150_lasso_portfolio.yaml"
)


def build_lasso_combination(
    matrix: FactorMatrix,
    *,
    combination_cfg: dict[str, Any],
    backtest_cfg: dict[str, Any],
    prediction_start: str,
    prediction_end: str,
) -> tuple[pd.DataFrame, LassoSelectionResult]:
    """Fit a sparse combination and return only the requested out-of-sample panel."""
    training = dict(combination_cfg.get("training", {}))
    purge_dates = int(training.get("purge_dates", 2))
    trade_delay = int(backtest_cfg.get("execution", {}).get("trade_delay", 1))
    horizon_days = _parse_horizon_days(str(backtest_cfg.get("horizon", "1d")))
    minimum_safe_purge = trade_delay + horizon_days
    if purge_dates < minimum_safe_purge:
        raise ValueError(
            "Lasso purge_dates would expose unrealized labels: "
            f"configured={purge_dates}, required>={minimum_safe_purge}."
        )
    validation_end = pd.Timestamp(training["validation_end"])
    prediction_start_ts = pd.Timestamp(prediction_start)
    if validation_end >= prediction_start_ts:
        raise ValueError("Lasso validation_end must be before the prediction period.")

    result = fit_lasso_with_walk_forward(
        matrix.values,
        matrix.target,
        matrix.keys["datetime"].to_numpy(),
        matrix.factor_ids,
        validation_start=str(training["validation_start"]),
        validation_end=str(training["validation_end"]),
        prediction_start=prediction_start,
        n_splits=int(training.get("n_splits", 4)),
        purge_dates=purge_dates,
        min_train_dates=int(training.get("min_train_dates", 504)),
        alpha_min_ratio=float(training.get("alpha_min_ratio", 1.0e-4)),
        n_alphas=int(training.get("n_alphas", 60)),
        min_factor_coverage=float(training.get("min_factor_coverage", 0.05)),
        min_factor_std=float(training.get("min_factor_std", 1.0e-6)),
        min_rankic_observations=int(training.get("min_rankic_observations", 30)),
        max_iter=int(training.get("max_iter", 10_000)),
        tol=float(training.get("tolerance", 1.0e-6)),
        missing_policy=str(combination_cfg.get("missing_policy", "neutral")),
    )
    output_mask = (
        matrix.keys["datetime"]
        .between(pd.Timestamp(prediction_start), pd.Timestamp(prediction_end))
        .to_numpy()
    )
    if not output_mask.any():
        raise ValueError("Lasso prediction period has no rows in the factor matrix.")
    output_values = matrix.values[output_mask]
    prediction = result.model.predict(output_values)
    available_count = np.isfinite(output_values).sum(axis=1).astype(np.int32)
    minimum_available = int(combination_cfg.get("min_available_components", 1))
    if minimum_available <= 0 or minimum_available > len(matrix.factor_ids):
        raise ValueError("min_available_components must be within the factor count.")
    prediction[available_count < minimum_available] = np.nan

    panel = matrix.keys.loc[output_mask].copy()
    panel["factor_id"] = str(combination_cfg["composite_id"])
    panel["factor_name"] = str(combination_cfg["composite_name"])
    panel["factor_value"] = prediction
    panel["available_component_count"] = available_count
    return panel.reset_index(drop=True), result


def coefficient_frame(matrix: FactorMatrix, result: LassoSelectionResult) -> pd.DataFrame:
    """Create a coefficient table in original Alpha150 order."""
    model = result.model
    l1_norm = float(np.abs(model.coefficients).sum())
    normalized = model.coefficients / l1_norm if l1_norm > 0.0 else model.coefficients.copy()
    active = np.zeros(len(matrix.factor_ids), dtype=bool)
    active[model.preprocessor.active_indices] = True
    return pd.DataFrame(
        {
            "factor_id": matrix.factor_ids,
            "factor_name": matrix.factor_names,
            "raw_coefficient": model.coefficients,
            "l1_normalized_coefficient": normalized,
            "selected": np.abs(model.coefficients) > 1.0e-12,
            "eligible": active,
            "training_coverage": model.preprocessor.coverage,
            "training_mean_after_neutral_fill": model.preprocessor.means,
            "training_scale_after_neutral_fill": model.preprocessor.scales,
        }
    )


def model_payload(result: LassoSelectionResult) -> dict[str, Any]:
    """Serialize the fitted model without an unsafe pickle dependency."""
    model = result.model
    return {
        "schema_version": "alpha150_lasso_v1",
        "factor_ids": list(model.factor_ids),
        "coefficients": model.coefficients.tolist(),
        "intercept": model.intercept,
        "alpha": model.alpha,
        "alpha_ratio": model.alpha_ratio,
        "active_indices": model.preprocessor.active_indices.tolist(),
        "feature_means": model.preprocessor.means.tolist(),
        "feature_scales": model.preprocessor.scales.tolist(),
        "feature_coverage": model.preprocessor.coverage.tolist(),
        "missing_policy": model.preprocessor.missing_policy,
        "train_start": model.train_start.isoformat(),
        "train_end": model.train_end.isoformat(),
        "latest_usable_label_date": model.latest_usable_label_date.isoformat(),
        "selected_count": model.selected_count,
        "n_iter": model.n_iter,
        "dual_gap": model.dual_gap,
    }


def _validate_configuration(combination_cfg: dict[str, Any]) -> None:
    if str(combination_cfg.get("missing_policy", "neutral")).strip().lower() != "neutral":
        raise ValueError("The Lasso runner requires missing_policy 'neutral'.")


def _metrics_payload(selection: LassoSelectionResult) -> dict[str, Any]:
    return {
        "alpha": selection.model.alpha,
        "alpha_ratio": selection.model.alpha_ratio,
        "selected_count": selection.model.selected_count,
        "dual_gap": selection.model.dual_gap,
    }


def _write_artifacts(
    run_dir: Path,
    matrix: FactorMatrix,
    selection: LassoSelectionResult,
    resolved_model_payload: dict[str, Any],
) -> None:
    coefficient_frame(matrix, selection).to_parquet(
        run_dir / "data" / "factor_coefficients.parquet", index=False
    )
    selection.cv_results.to_parquet(run_dir / "metrics" / "lasso_cv_results.parquet", index=False)
    selection.fold_manifest.to_parquet(
        run_dir / "metrics" / "lasso_fold_manifest.parquet", index=False
    )
    (run_dir / "models" / "lasso_model.json").write_text(
        json.dumps(resolved_model_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


LASSO_STRATEGY = MatrixCombinationStrategy(
    method="lasso",
    metrics_key="lasso",
    fit=build_lasso_combination,
    model_payload=model_payload,
    metrics_payload=_metrics_payload,
    write_artifacts=_write_artifacts,
    validate_configuration=_validate_configuration,
)


def run(args: Any) -> Path:
    return run_matrix_based_combination(args, strategy=LASSO_STRATEGY)


if __name__ == "__main__":
    run(
        parse_args(
            default_config=DEFAULT_CONFIG,
            description="Fit and backtest Alpha150 with a leakage-safe Lasso combination.",
        )
    )
