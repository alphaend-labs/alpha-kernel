#!/usr/bin/env python3
"""Fit and backtest a leakage-safe Alpha150 XGBoost factor combination."""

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

from factor_kernel.factors import (
    FactorMatrix,
    XGBoostSelectionResult,
    fit_xgboost_with_walk_forward,
)

DEFAULT_CONFIG = (
    ROOT / "packages" / "model-bench" / "configs" / "factors" / "alpha150_xgboost_portfolio.yaml"
)


def build_xgboost_combination(
    matrix: FactorMatrix,
    *,
    combination_cfg: dict[str, Any],
    backtest_cfg: dict[str, Any],
    prediction_start: str,
    prediction_end: str,
) -> tuple[pd.DataFrame, XGBoostSelectionResult]:
    """Fit a nonlinear combination and return its frozen out-of-sample panel."""
    training = dict(combination_cfg.get("training", {}))
    purge_dates = int(training.get("purge_dates", 2))
    trade_delay = int(backtest_cfg.get("execution", {}).get("trade_delay", 1))
    horizon_days = _parse_horizon_days(str(backtest_cfg.get("horizon", "1d")))
    minimum_safe_purge = trade_delay + horizon_days
    if purge_dates < minimum_safe_purge:
        raise ValueError(
            "XGBoost purge_dates would expose unrealized labels: "
            f"configured={purge_dates}, required>={minimum_safe_purge}."
        )
    validation_end = pd.Timestamp(training["validation_end"])
    prediction_start_ts = pd.Timestamp(prediction_start)
    if validation_end >= prediction_start_ts:
        raise ValueError("XGBoost validation_end must be before the prediction period.")

    result = fit_xgboost_with_walk_forward(
        matrix.values,
        matrix.target,
        matrix.keys["datetime"].to_numpy(),
        matrix.factor_ids,
        validation_start=str(training["validation_start"]),
        validation_end=str(training["validation_end"]),
        prediction_start=prediction_start,
        parameter_candidates=list(training["parameter_candidates"]),
        missing_policy=str(combination_cfg.get("missing_policy", "neutral")),
        n_splits=int(training.get("n_splits", 4)),
        purge_dates=purge_dates,
        min_train_dates=int(training.get("min_train_dates", 504)),
        min_factor_coverage=float(training.get("min_factor_coverage", 0.05)),
        min_rankic_observations=int(training.get("min_rankic_observations", 30)),
        num_boost_round=int(training.get("num_boost_round", 2_000)),
        early_stopping_rounds=int(training.get("early_stopping_rounds", 100)),
        device=str(training.get("device", "cpu")),
        nthread=int(training.get("nthread", 0)),
        seed=int(training.get("seed", 42)),
    )
    output_mask = (
        matrix.keys["datetime"]
        .between(pd.Timestamp(prediction_start), pd.Timestamp(prediction_end))
        .to_numpy()
    )
    if not output_mask.any():
        raise ValueError("XGBoost prediction period has no rows in the factor matrix.")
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


def importance_stability_frame(result: XGBoostSelectionResult) -> pd.DataFrame:
    """Aggregate fold-level use and gain for the selected candidate only."""
    selected = result.fold_importance[
        result.fold_importance["candidate_id"] == result.model.candidate_id
    ]
    fold_count = int(selected["fold"].nunique())
    if fold_count <= 0:
        raise ValueError("Selected XGBoost candidate has no fold importance records.")
    stability = selected.groupby("factor_id", sort=False).agg(
        eligible_folds=("eligible", "sum"),
        used_folds=("used", "sum"),
        mean_split_count=("split_count", "mean"),
        mean_total_gain=("total_gain", "mean"),
        training_coverage_mean=("training_coverage", "mean"),
    )
    stability["selection_frequency"] = stability["used_folds"] / float(fold_count)
    stability["fold_count"] = fold_count
    return stability.reset_index()


def model_payload(result: XGBoostSelectionResult) -> dict[str, Any]:
    """Serialize the inference contract separately from the native tree model."""
    model = result.model
    return {
        "schema_version": "alpha150_xgboost_v1",
        "factor_ids": list(model.factor_ids),
        "feature_names": list(model.feature_names),
        "active_indices": model.preprocessor.active_indices.tolist(),
        "feature_coverage": model.preprocessor.coverage.tolist(),
        "missing_policy": model.preprocessor.missing_policy,
        "candidate_id": model.candidate_id,
        "parameters": model.parameters,
        "num_boost_round": model.num_boost_round,
        "train_start": model.train_start.isoformat(),
        "train_end": model.train_end.isoformat(),
        "latest_usable_label_date": model.latest_usable_label_date.isoformat(),
        "used_feature_count": model.used_feature_count,
    }


def _validate_configuration(combination_cfg: dict[str, Any]) -> None:
    missing_policy = str(combination_cfg.get("missing_policy", "neutral")).strip().lower()
    if missing_policy not in {"neutral", "native"}:
        raise ValueError("The XGBoost runner requires missing_policy 'neutral' or 'native'.")


def _metrics_payload(selection: XGBoostSelectionResult) -> dict[str, Any]:
    return {
        "candidate_id": selection.model.candidate_id,
        "num_boost_round": selection.model.num_boost_round,
        "used_feature_count": selection.model.used_feature_count,
        "missing_policy": selection.model.preprocessor.missing_policy,
    }


def _write_artifacts(
    run_dir: Path,
    _matrix: FactorMatrix,
    selection: XGBoostSelectionResult,
    resolved_model_payload: dict[str, Any],
) -> None:
    selection.model.importance_frame().to_parquet(
        run_dir / "data" / "feature_importance.parquet", index=False
    )
    selection.fold_importance.to_parquet(
        run_dir / "data" / "feature_importance_by_fold.parquet", index=False
    )
    importance_stability_frame(selection).to_parquet(
        run_dir / "data" / "feature_importance_stability.parquet", index=False
    )
    selection.cv_results.to_parquet(run_dir / "metrics" / "xgboost_cv_results.parquet", index=False)
    selection.fold_manifest.to_parquet(
        run_dir / "metrics" / "xgboost_fold_manifest.parquet", index=False
    )
    selection.model.booster.save_model(run_dir / "models" / "xgboost_model.ubj")
    (run_dir / "models" / "xgboost_model_contract.json").write_text(
        json.dumps(resolved_model_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


XGBOOST_STRATEGY = MatrixCombinationStrategy(
    method="xgboost",
    metrics_key="xgboost",
    fit=build_xgboost_combination,
    model_payload=model_payload,
    metrics_payload=_metrics_payload,
    write_artifacts=_write_artifacts,
    validate_configuration=_validate_configuration,
)


def run(args: Any) -> Path:
    return run_matrix_based_combination(args, strategy=XGBOOST_STRATEGY)


if __name__ == "__main__":
    run(
        parse_args(
            default_config=DEFAULT_CONFIG,
            description="Fit and backtest Alpha150 with leakage-safe XGBoost.",
        )
    )
