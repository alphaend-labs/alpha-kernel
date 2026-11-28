"""Training backend for tabular machine-learning baselines."""

from __future__ import annotations

import json
import os
import pickle
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np
import pandas as pd

from model_bench.core.artifact_spec import write_stage_summary
from model_bench.core.context import RunContext

from .io import load_dataset_npz, save_metrics, save_prediction_frame
from .lightgbm_alphaloop import (
    AlphaLoopLightGBMRegressor,
)
from .metrics import BaseMetric, build_metrics
from .schemas import (
    label_col_to_horizon,
    summarize_dataset_meta,
    validate_prediction_frame,
    validate_training_dataset,
)

_TABULAR_MODEL_ALIASES = {
    "xgboost": "xgboost",
    "xgb": "xgboost",
    "lightgbm": "lightgbm",
    "lgbm": "lightgbm",
    "lightgbm_ranker": "lightgbm_ranker",
    "lgbm_ranker": "lightgbm_ranker",
    "lightgbm_alphaloop": "lightgbm_alphaloop",
    "lgbm_alphaloop": "lightgbm_alphaloop",
    "random_forest": "random_forest",
    "randomforest": "random_forest",
    "rf": "random_forest",
    "ridge": "ridge",
    "ridge_regression": "ridge",
}


QLIB_CS_RANK_SCALE = 3.46


@dataclass
class TabularFeatureTransformer:
    """Convert sequence windows to tabular rows using train-only preprocessing."""

    input_mode: str
    missing_policy: str
    fill_values: np.ndarray | None = None
    cross_section_rank: bool = False
    feature_preprocess: dict[str, Any] | None = None

    def fit_transform(
        self,
        values: np.ndarray,
        *,
        datetimes: np.ndarray | None = None,
    ) -> np.ndarray:
        matrix = _reshape_features(values, self.input_mode)
        if self.missing_policy == "median":
            finite = np.where(np.isfinite(matrix), matrix, np.nan)
            with np.errstate(all="ignore"):
                fill_values = np.nanmedian(finite, axis=0)
            self.fill_values = np.where(np.isfinite(fill_values), fill_values, 0.0)
        return self.transform(values, datetimes=datetimes)

    def transform(
        self,
        values: np.ndarray,
        *,
        datetimes: np.ndarray | None = None,
    ) -> np.ndarray:
        matrix = _reshape_features(values, self.input_mode)
        preprocess_cfg = self.feature_preprocess
        if preprocess_cfg is None and self.cross_section_rank:
            # Preserve the pre-switch constructor behavior for callers that
            # instantiate the transformer directly. Configured runs must use
            # feature_preprocess to select each step explicitly.
            preprocess_cfg = {
                "fillna": {"enabled": True, "value": 0.0},
                "process_inf": {"enabled": True, "method": "cross_section_mean"},
                "cross_section_rank": {"enabled": True, "scale": QLIB_CS_RANK_SCALE},
            }
        if preprocess_cfg:
            transformed = _apply_feature_preprocess(matrix, datetimes, preprocess_cfg)
            if _feature_preprocess_enabled(preprocess_cfg, "cross_section_rank"):
                return transformed
            if any(
                _feature_preprocess_enabled(preprocess_cfg, step)
                for step in ("fillna", "process_inf")
            ):
                matrix = transformed

        if self.missing_policy == "native":
            if np.isinf(matrix).any():
                matrix = matrix.copy()
                matrix[np.isinf(matrix)] = np.nan
            transformed = matrix
        elif self.missing_policy == "raise":
            if not np.isfinite(matrix).all():
                raise ValueError("Tabular features contain non-finite values.")
            transformed = matrix
        elif self.missing_policy == "median":
            if self.fill_values is None:
                raise RuntimeError("Median feature transformer must be fitted before transform.")
            finite = np.isfinite(matrix)
            transformed = matrix if finite.all() else np.where(finite, matrix, self.fill_values)
        else:
            raise ValueError(f"Unsupported tabular missing_policy: {self.missing_policy!r}")
        return transformed


@dataclass(frozen=True)
class PreparedTrainingTarget:
    """Target values and row order required by one estimator fit."""

    row_indices: np.ndarray
    values: np.ndarray
    sample_weight: np.ndarray | None
    group_sizes: list[int] | None


def run_tabular_train_pipeline(
    ctx: RunContext,
    resolved_config: dict[str, Any],
) -> dict[str, Any]:
    """Fit one tabular regressor per target and write standard prediction artifacts."""
    train_cfg = resolved_config["train"]
    tabular_cfg = train_cfg["tabular"]
    model_cfg = train_cfg["model"]
    model_name = canonical_tabular_model_name(str(model_cfg["name"]))
    target_transform = str(tabular_cfg["target_transform"]).strip().lower()
    target_rank_scale = float(tabular_cfg.get("target_rank_scale", 1.0))
    alpha_loop_mode = model_name == "lightgbm_alphaloop"
    dataset = load_dataset_npz(
        resolved_config["outputs"]["dataset_path"],
        lazy=bool(train_cfg.get("lazy_load_dataset", False)),
    )
    validate_training_dataset(dataset, allow_non_finite_features=True)
    dataset_meta = summarize_dataset_meta(dataset)
    if dataset_meta["dataset_layout"] != "single_asset":
        raise ValueError("The tabular backend currently requires dataset.layout='single_asset'.")

    split_values = np.asarray(dataset["split"]).astype(str)
    split_indices = {
        split: np.flatnonzero(split_values == split)
        for split in ("train", "valid", "test")
        if np.any(split_values == split)
    }
    if "train" not in split_indices or "valid" not in split_indices:
        raise ValueError("The tabular backend requires train and valid dataset splits.")

    transformer = TabularFeatureTransformer(
        input_mode=str(tabular_cfg["input_mode"]),
        missing_policy=str(tabular_cfg["missing_policy"]),
        feature_preprocess=tabular_cfg.get("feature_preprocess"),
    )
    all_label_cols = [str(value) for value in dataset["label_cols"]]
    label_indices, label_cols = _select_label_columns(
        all_label_cols,
        requested=tabular_cfg.get("target_horizons"),
    )
    target_matrix = np.asarray(dataset["y"])[:, label_indices]

    train_indices = split_indices["train"]
    train_y = target_matrix[train_indices]
    train_dates = np.asarray(dataset["datetime"])[train_indices]
    train_x = transformer.fit_transform(
        np.asarray(dataset["X"])[train_indices],
        datetimes=train_dates,
    )
    n_jobs = _resolve_n_jobs(int(tabular_cfg.get("n_jobs", 0)))

    started = time.monotonic()
    estimators: list[Any] = []
    train_rows_by_target: dict[str, int] = {}
    train_groups_by_target: dict[str, int] = {}
    for target_idx, label_col in enumerate(label_cols):
        prepared = prepare_training_target(
            target=np.asarray(train_y[:, target_idx], dtype=np.float64),
            datetimes=train_dates,
            target_transform=target_transform,
            target_rank_scale=target_rank_scale,
            rank_bins=int(tabular_cfg["rank_bins"]),
            date_equal_weight=bool(tabular_cfg["date_equal_weight"]),
            ranking=model_name == "lightgbm_ranker",
        )
        estimator = build_tabular_estimator(
            model_name,
            params=dict(model_cfg.get("params", {})),
            seed=int(resolved_config["runtime"].get("seed", 42)),
            n_jobs=n_jobs,
        )
        validation_features = None
        validation_target = None
        if alpha_loop_mode:
            valid_indices = split_indices["valid"]
            valid_dates = np.asarray(dataset["datetime"])[valid_indices]
            valid_values = np.asarray(target_matrix[valid_indices, target_idx], dtype=np.float64)
            valid_prepared = prepare_training_target(
                target=valid_values,
                datetimes=valid_dates,
                target_transform=target_transform,
                target_rank_scale=target_rank_scale,
                rank_bins=int(tabular_cfg["rank_bins"]),
                date_equal_weight=False,
                ranking=False,
            )
            validation_features = transformer.transform(
                np.asarray(dataset["X"])[valid_indices],
                datetimes=valid_dates,
            )[valid_prepared.row_indices]
            validation_target = valid_prepared.values
        _fit_estimator(
            estimator,
            train_x,
            prepared,
            validation_features=validation_features,
            validation_target=validation_target,
        )
        estimators.append(estimator)
        train_rows_by_target[label_col] = int(prepared.values.size)
        if prepared.group_sizes is not None:
            train_groups_by_target[label_col] = len(prepared.group_sizes)
    fit_seconds = time.monotonic() - started

    predictions: dict[str, pd.DataFrame] = {}
    prediction_matrices: dict[str, np.ndarray] = {}
    for split in ("valid", "test"):
        indices = split_indices.get(split)
        if indices is None:
            continue
        features = transformer.transform(
            np.asarray(dataset["X"])[indices],
            datetimes=np.asarray(dataset["datetime"])[indices],
        )
        pred = np.column_stack(
            [
                estimator.predict(_estimator_feature_input(estimator, features))
                for estimator in estimators
            ]
        )
        prediction_matrices[split] = pred
        frame = _prediction_frame(
            targets=target_matrix[indices],
            datetimes=np.asarray(dataset["datetime"])[indices],
            instruments=np.asarray(dataset["instrument"])[indices],
            predictions=pred,
            split=split,
            model_name=model_name,
            run_id=ctx.run_id,
            label_cols=label_cols,
            label_indices=label_indices,
        )
        validate_prediction_frame(frame)
        output_name = "val_predictions.parquet" if split == "valid" else "test_predictions.parquet"
        save_prediction_frame(
            frame,
            str(ctx.paths.predictions_dir / output_name),
        )
        predictions[split] = frame

    metrics = build_metrics(list(train_cfg["metric"]["names"]))
    val_indices = split_indices["valid"]
    val_metrics = _compute_metrics(
        predictions=prediction_matrices["valid"],
        targets=target_matrix[val_indices],
        datetimes=np.asarray(dataset["datetime"])[val_indices],
        label_cols=label_cols,
        metrics=metrics,
    )
    primary_metric = str(train_cfg["primary_metric"])
    if primary_metric not in val_metrics:
        raise ValueError(
            f"train.primary_metric={primary_metric!r} is not available in validation metrics."
        )

    model_dir = ctx.paths.run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_artifact_path = model_dir / "tabular_models.pkl"
    model_contract_path = model_dir / "tabular_model_contract.json"
    model_payload = {
        "schema_version": "tabular_model_bundle_v2",
        "model_name": model_name,
        "estimators": estimators,
        "feature_transformer": transformer,
        "label_cols": label_cols,
        "feature_cols": [str(value) for value in dataset["feature_cols"]],
        "model_params": dict(model_cfg.get("params", {})),
        "target_transform": target_transform,
        "feature_preprocess": tabular_cfg.get("feature_preprocess"),
        "target_rank_scale": target_rank_scale,
        "rank_bins": int(tabular_cfg["rank_bins"]),
    }
    with model_artifact_path.open("wb") as stream:
        pickle.dump(model_payload, stream, protocol=pickle.HIGHEST_PROTOCOL)

    contract = {
        "schema_version": "tabular_model_bundle_v2",
        "model_name": model_name,
        "model_params": dict(model_cfg.get("params", {})),
        "input_mode": transformer.input_mode,
        "missing_policy": transformer.missing_policy,
        "feature_preprocess": transformer.feature_preprocess,
        "input_dim": int(train_x.shape[1]),
        "label_cols": label_cols,
        "feature_cols": [str(value) for value in dataset["feature_cols"]],
        "target_transform": target_transform,
        "rank_bins": int(tabular_cfg["rank_bins"]),
        "date_equal_weight": bool(tabular_cfg["date_equal_weight"]),
        "train_rows_by_target": train_rows_by_target,
        "train_groups_by_target": train_groups_by_target,
        "n_jobs": n_jobs,
        "library_versions": _library_versions(model_name),
    }
    model_contract_path.write_text(
        json.dumps(contract, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    fit_summary = {
        "backend": "tabular",
        "model_name": model_name,
        "fit_seconds": fit_seconds,
        "train_rows_by_target": train_rows_by_target,
        "train_groups_by_target": train_groups_by_target,
        "target_transform": target_transform,
        "primary_metric": primary_metric,
        "validation_metric": val_metrics[primary_metric],
        "model_artifact_path": str(model_artifact_path),
        "model_contract_path": str(model_contract_path),
        "n_jobs": n_jobs,
    }
    save_metrics(fit_summary, str(ctx.paths.metrics_dir / "train_metrics.json"))
    save_metrics(val_metrics, str(ctx.paths.metrics_dir / "val_metrics.json"))

    summary = {
        "stage": "train",
        "status": "completed",
        "backend": "tabular",
        "model_name": model_name,
        "model_family": "tabular",
        "resolved_model_config": model_cfg,
        "resolved_tabular_config": tabular_cfg,
        "dataset_meta": dataset_meta,
        **fit_summary,
        "val_metrics": val_metrics,
        "val_prediction_path": str(ctx.paths.predictions_dir / "val_predictions.parquet"),
        "test_prediction_path": (
            str(ctx.paths.predictions_dir / "test_predictions.parquet")
            if "test" in predictions
            else None
        ),
    }
    write_stage_summary(ctx.paths.manifests_dir, "train_stage_summary.json", summary)
    ctx.logger.info("Tabular training completed for %s in %.2fs.", model_name, fit_seconds)
    return summary


def build_tabular_estimator(
    model_name: str,
    *,
    params: dict[str, Any],
    seed: int,
    n_jobs: int,
) -> Any:
    """Build a supported estimator without importing optional libraries eagerly."""
    normalized = canonical_tabular_model_name(model_name)
    resolved = dict(params)
    if normalized == "xgboost":
        from xgboost import XGBRegressor

        resolved.setdefault("random_state", seed)
        resolved.setdefault("n_jobs", n_jobs)
        return XGBRegressor(**resolved)
    if normalized == "lightgbm":
        from lightgbm import LGBMRegressor

        resolved.setdefault("random_state", seed)
        resolved.setdefault("n_jobs", n_jobs)
        return LGBMRegressor(**resolved)
    if normalized == "lightgbm_ranker":
        from lightgbm import LGBMRanker

        resolved.setdefault("objective", "lambdarank")
        resolved.setdefault("random_state", seed)
        resolved.setdefault("n_jobs", n_jobs)
        return LGBMRanker(**resolved)
    if normalized == "lightgbm_alphaloop":
        resolved.setdefault("seed", seed)
        return AlphaLoopLightGBMRegressor(**resolved)
    if normalized == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        resolved.setdefault("random_state", seed)
        resolved.setdefault("n_jobs", n_jobs)
        return RandomForestRegressor(**resolved)
    if normalized == "ridge":
        from sklearn.linear_model import Ridge

        return Ridge(**resolved)
    raise AssertionError(f"Unhandled canonical tabular model: {normalized}")


def canonical_tabular_model_name(model_name: str) -> str:
    normalized = str(model_name).strip().lower().replace("-", "_")
    try:
        return _TABULAR_MODEL_ALIASES[normalized]
    except KeyError as error:
        supported = ", ".join(sorted(set(_TABULAR_MODEL_ALIASES.values())))
        raise ValueError(
            f"Unsupported tabular model {model_name!r}. Supported models: {supported}."
        ) from error


def _select_label_columns(
    label_cols: list[str],
    *,
    requested: list[str] | None,
) -> tuple[list[int], list[str]]:
    if requested is None:
        return list(range(len(label_cols))), list(label_cols)

    aliases: dict[str, tuple[int, str]] = {}
    for index, label_col in enumerate(label_cols):
        horizon = label_col_to_horizon(label_col, index)
        aliases[label_col.strip().lower()] = (index, label_col)
        aliases[horizon.strip().lower()] = (index, label_col)

    selected: list[tuple[int, str]] = []
    for raw_value in requested:
        key = str(raw_value).strip().lower()
        if key not in aliases:
            available = sorted(
                {label_col_to_horizon(col, idx) for idx, col in enumerate(label_cols)}
            )
            raise ValueError(
                f"Unknown tabular target horizon {raw_value!r}; available={available}."
            )
        candidate = aliases[key]
        if candidate not in selected:
            selected.append(candidate)
    if not selected:
        raise ValueError("Tabular target_horizons did not select any labels.")
    return [item[0] for item in selected], [item[1] for item in selected]


def prepare_training_target(
    *,
    target: np.ndarray,
    datetimes: np.ndarray,
    target_transform: str,
    target_rank_scale: float | None = None,
    rank_bins: int = 10,
    date_equal_weight: bool = False,
    ranking: bool = False,
) -> PreparedTrainingTarget:
    """Transform train labels within date without changing evaluation targets."""
    raw_target = np.asarray(target, dtype=np.float64)
    date_values = np.asarray(datetimes).astype(str)
    if raw_target.ndim != 1 or date_values.ndim != 1:
        raise ValueError("Tabular target and datetimes must both be one-dimensional.")
    if raw_target.shape[0] != date_values.shape[0]:
        raise ValueError("Tabular target and datetimes must have the same length.")

    transform = str(target_transform).strip().lower()
    if ranking != (transform == "relevance_bucket"):
        raise ValueError("Ranking estimators require relevance_bucket targets and vice versa.")

    usable_indices = np.flatnonzero(np.isfinite(raw_target))
    if usable_indices.size == 0:
        raise ValueError("Tabular training target has no finite rows.")
    values = raw_target[usable_indices]
    usable_dates = date_values[usable_indices]

    frame = pd.DataFrame({"datetime": usable_dates, "target": values})
    grouped = frame.groupby("datetime", sort=False)["target"]
    group_count = grouped.transform("size").to_numpy(dtype=np.float64)

    if transform in {
        "cross_section_rank",
        "centered_cross_section_rank",
        "alphaloop_cs_rank",
        "relevance_bucket",
    }:
        rank_position = grouped.rank(method="average").to_numpy(dtype=np.float64)
        rank_values = np.where(
            group_count > 1.0,
            (rank_position - 1.0) / np.maximum(group_count - 1.0, 1.0),
            0.5,
        )
        if transform == "cross_section_rank":
            values = rank_values
        elif transform == "centered_cross_section_rank":
            scale = 1.0 if target_rank_scale is None else float(target_rank_scale)
            values = (rank_position / group_count - 0.5) * scale
        elif transform == "alphaloop_cs_rank":
            # Keep the legacy scale as the default, while honoring an explicit override.
            scale = QLIB_CS_RANK_SCALE if target_rank_scale is None else float(target_rank_scale)
            values = (rank_position / group_count - 0.5) * scale
        else:
            if rank_bins < 2:
                raise ValueError("rank_bins must be at least 2.")
            values = np.minimum(
                np.floor(rank_values * rank_bins),
                rank_bins - 1,
            ).astype(np.int32)
    elif transform != "raw_return":
        raise ValueError(f"Unsupported tabular target_transform: {target_transform!r}")

    sample_weight = None
    if date_equal_weight:
        sample_weight = 1.0 / group_count
        sample_weight *= sample_weight.size / sample_weight.sum()

    group_sizes = None
    order = np.arange(usable_indices.size)
    if ranking:
        order = np.argsort(usable_dates, kind="stable")
        sorted_dates = usable_dates[order]
        group_sizes = (
            pd.Series(sorted_dates, copy=False)
            .groupby(sorted_dates, sort=False)
            .size()
            .astype(int)
            .tolist()
        )
        if not group_sizes or max(group_sizes) < 2:
            raise ValueError("Ranking training requires at least one multi-row datetime group.")

    return PreparedTrainingTarget(
        row_indices=usable_indices[order],
        values=np.asarray(values)[order],
        sample_weight=(
            np.asarray(sample_weight, dtype=np.float64)[order]
            if sample_weight is not None
            else None
        ),
        group_sizes=group_sizes,
    )


def _fit_estimator(
    estimator: Any,
    features: np.ndarray,
    prepared: PreparedTrainingTarget,
    *,
    validation_features: np.ndarray | None = None,
    validation_target: np.ndarray | None = None,
) -> None:
    fit_kwargs: dict[str, Any] = {}
    if prepared.sample_weight is not None:
        fit_kwargs["sample_weight"] = prepared.sample_weight
    if prepared.group_sizes is not None:
        fit_kwargs["group"] = prepared.group_sizes
    if validation_features is not None or validation_target is not None:
        if validation_features is None or validation_target is None:
            raise ValueError("Validation features and target must be provided together.")
        fit_kwargs["eval_set"] = [(validation_features, validation_target)]
    fit_features = features[prepared.row_indices]
    estimator.fit(
        _estimator_feature_input(estimator, fit_features),
        prepared.values,
        **fit_kwargs,
    )


def _feature_preprocess_enabled(config: dict[str, Any], step: str) -> bool:
    """Read a feature preprocessing switch from bool or mapping syntax."""
    value = config.get(step, {})
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if not isinstance(value, dict):
        raise ValueError(f"feature_preprocess.{step} must be a bool or mapping.")
    return bool(value.get("enabled", False))


def _apply_feature_preprocess(
    values: np.ndarray,
    datetimes: np.ndarray | None,
    config: dict[str, Any],
) -> np.ndarray:
    """Apply explicitly selected Fillna -> ProcessInf -> CSRankNorm steps."""
    matrix = np.asarray(values, dtype=np.float64).copy()
    if matrix.ndim != 2:
        raise ValueError(f"Feature preprocessing expects a 2D matrix, got {matrix.shape}.")

    fill_cfg = config.get("fillna", {})
    if _feature_preprocess_enabled(config, "fillna"):
        fill_value = float(fill_cfg.get("value", 0.0)) if isinstance(fill_cfg, dict) else 0.0
        matrix[np.isnan(matrix)] = fill_value

    process_cfg = config.get("process_inf", {})
    if _feature_preprocess_enabled(config, "process_inf"):
        method = (
            str(process_cfg.get("method", "cross_section_mean")).strip().lower()
            if isinstance(process_cfg, dict)
            else "cross_section_mean"
        )
        fallback = (
            float(process_cfg.get("fallback_value", 0.0)) if isinstance(process_cfg, dict) else 0.0
        )
        if method not in {"cross_section_mean", "constant"}:
            raise ValueError(
                "feature_preprocess.process_inf.method must be cross_section_mean or constant."
            )
        if method == "constant":
            matrix[np.isinf(matrix)] = fallback
        else:
            if datetimes is None:
                raise ValueError("datetimes are required for cross-section ProcessInf.")
            date_values = np.asarray(datetimes).astype(str)
            if len(matrix) != len(date_values):
                raise ValueError("Feature matrix and datetimes have incompatible shapes.")
            date_series = pd.Series(date_values)
            frame = pd.DataFrame(matrix)
            for column in frame.columns:
                infinite = np.isinf(frame[column].to_numpy())
                if not infinite.any():
                    continue
                finite_values = frame[column].where(np.isfinite(frame[column]))
                means = finite_values.groupby(date_series, sort=False).transform("mean")
                replacement = means.fillna(fallback).to_numpy()
                frame.loc[infinite, column] = replacement[infinite]
            matrix = frame.to_numpy(dtype=np.float64)

    if _feature_preprocess_enabled(config, "cross_section_rank"):
        if datetimes is None:
            raise ValueError("datetimes are required for cross-section rank features.")
        date_values = np.asarray(datetimes).astype(str)
        if len(matrix) != len(date_values):
            raise ValueError("Feature matrix and datetimes have incompatible shapes.")
        rank_cfg = config.get("cross_section_rank", {})
        scale = (
            float(rank_cfg.get("scale", QLIB_CS_RANK_SCALE))
            if isinstance(rank_cfg, dict)
            else QLIB_CS_RANK_SCALE
        )
        ranked = (
            pd.DataFrame(matrix)
            .groupby(pd.Series(date_values), sort=False)
            .rank(method="average", pct=True)
        )
        return (ranked.to_numpy(dtype=np.float64) - 0.5) * scale
    return matrix


def _qlib_cross_section_rank(
    values: np.ndarray,
    datetimes: np.ndarray | None,
) -> np.ndarray:
    """Backward-compatible Qlib processor composition for direct callers."""
    return _apply_feature_preprocess(
        values,
        datetimes,
        {
            "fillna": {"enabled": True, "value": 0.0},
            "process_inf": {"enabled": True, "method": "cross_section_mean"},
            "cross_section_rank": {"enabled": True, "scale": QLIB_CS_RANK_SCALE},
        },
    )


def _estimator_feature_input(estimator: Any, features: np.ndarray) -> Any:
    """Keep LightGBM feature names stable across fit and predict."""
    if estimator.__class__.__module__.startswith("lightgbm"):
        feature_names = getattr(estimator, "feature_name_", None)
        if not feature_names:
            feature_names = [f"feature_{index:04d}" for index in range(features.shape[1])]
        return pd.DataFrame(features, columns=feature_names, copy=False)
    return features


def _reshape_features(values: np.ndarray, input_mode: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 3:
        raise ValueError(f"Tabular backend expects X with shape [N, T, F], got {array.shape}.")
    normalized = str(input_mode).strip().lower()
    if normalized == "last_step":
        return np.asarray(array[:, -1, :])
    if normalized == "flatten":
        return np.asarray(array.reshape(array.shape[0], -1))
    raise ValueError(f"Unsupported tabular input_mode: {input_mode!r}")


def _resolve_n_jobs(configured: int) -> int:
    if configured > 0:
        return configured
    return min(os.cpu_count() or 1, 32)


def _prediction_frame(
    *,
    targets: np.ndarray,
    datetimes: np.ndarray,
    instruments: np.ndarray,
    predictions: np.ndarray,
    split: str,
    model_name: str,
    run_id: str,
    label_cols: list[str],
    label_indices: list[int] | None = None,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for target_idx, label_col in enumerate(label_cols):
        pred = np.asarray(predictions[:, target_idx], dtype=np.float64)
        target = np.asarray(targets[:, target_idx], dtype=np.float64)
        usable = np.isfinite(pred) & np.isfinite(target)
        if not usable.all():
            raise ValueError(
                f"Non-finite tabular prediction or target: split={split}, label={label_col}"
            )
        frames.append(
            pd.DataFrame(
                {
                    "datetime": datetimes[usable],
                    "instrument": instruments[usable].astype(str),
                    "split": split,
                    "horizon": label_col_to_horizon(
                        label_col,
                        target_idx if label_indices is None else label_indices[target_idx],
                    ),
                    "pred": pred[usable],
                    "target": target[usable],
                    "model_name": model_name,
                    "run_id": run_id,
                }
            )
        )
    if not frames:
        raise ValueError(f"Tabular prediction split {split!r} has no finite rows.")
    return pd.concat(frames, ignore_index=True)


def _compute_metrics(
    *,
    predictions: np.ndarray,
    targets: np.ndarray,
    datetimes: np.ndarray,
    label_cols: list[str],
    metrics: list[BaseMetric],
) -> dict[str, float]:
    result: dict[str, float] = {}
    by_metric: dict[str, list[float]] = {metric.name: [] for metric in metrics}
    for target_idx, label_col in enumerate(label_cols):
        pred = np.asarray(predictions[:, target_idx], dtype=np.float64)
        target = np.asarray(targets[:, target_idx], dtype=np.float64)
        usable = np.isfinite(pred) & np.isfinite(target)
        if not usable.all():
            raise ValueError(f"Non-finite tabular prediction or target for metrics: {label_col}")
        metadata = {"datetime": np.asarray(datetimes)[usable].astype(str).tolist()}
        for metric in metrics:
            value = metric.compute(pred[usable], target[usable], metadata=metadata)
            result[f"{metric.name}/{label_col}"] = value
            if np.isfinite(value):
                by_metric[metric.name].append(value)
    for metric_name, values in by_metric.items():
        result[metric_name] = float(np.mean(values)) if values else float("nan")
    return result


def _library_versions(model_name: str) -> dict[str, str]:
    normalized = canonical_tabular_model_name(model_name)
    packages = {
        "xgboost": ["xgboost"],
        "lightgbm": ["lightgbm"],
        "lightgbm_ranker": ["lightgbm"],
        "lightgbm_alphaloop": ["lightgbm"],
        "random_forest": ["scikit-learn"],
        "ridge": ["scikit-learn"],
    }[normalized]
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "unknown"
    return versions
