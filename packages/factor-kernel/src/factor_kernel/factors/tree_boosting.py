"""Leakage-safe gradient-boosted tree factor combinations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .sparse_linear import build_purged_walk_forward_splits, mean_daily_rankic


@dataclass(frozen=True)
class TreeFeaturePreprocessor:
    """Training-only feature eligibility and missing-value policy."""

    active_indices: np.ndarray
    coverage: np.ndarray
    missing_policy: str
    min_coverage: float

    def transform(self, values: np.ndarray) -> np.ndarray:
        matrix = _validate_matrix(values)
        if matrix.shape[1] != len(self.coverage):
            raise ValueError("Feature count differs from the fitted tree preprocessor.")
        selected = matrix[:, self.active_indices].astype(np.float32, copy=True)
        if self.missing_policy == "neutral":
            selected[~np.isfinite(selected)] = 0.0
        else:
            selected[np.isinf(selected)] = np.nan
        return selected


@dataclass
class XGBoostFactorModel:
    """Frozen XGBoost model plus the feature contract needed for inference."""

    booster: Any
    factor_ids: tuple[str, ...]
    feature_names: tuple[str, ...]
    preprocessor: TreeFeaturePreprocessor
    candidate_id: str
    parameters: dict[str, Any]
    num_boost_round: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    latest_usable_label_date: pd.Timestamp

    def predict(self, values: np.ndarray) -> np.ndarray:
        xgboost = _import_xgboost()
        transformed = self.preprocessor.transform(values)
        matrix = xgboost.DMatrix(
            transformed,
            feature_names=list(self.feature_names),
            missing=np.nan,
        )
        return self.booster.predict(matrix)

    @property
    def used_feature_count(self) -> int:
        return len(self.booster.get_score(importance_type="weight"))

    def importance_frame(self) -> pd.DataFrame:
        """Return all factors, including factors unused by every tree split."""
        active_lookup = {
            name: int(index)
            for name, index in zip(
                self.feature_names,
                self.preprocessor.active_indices,
                strict=True,
            )
        }
        importance_types = ["weight", "gain", "cover", "total_gain", "total_cover"]
        scores = {kind: self.booster.get_score(importance_type=kind) for kind in importance_types}
        rows: list[dict[str, Any]] = []
        active_names = set(active_lookup)
        for index, factor_id in enumerate(self.factor_ids):
            feature_name = _feature_name(factor_id, index)
            row: dict[str, Any] = {
                "factor_id": factor_id,
                "feature_name": feature_name,
                "eligible": feature_name in active_names,
                "used": feature_name in scores["weight"],
                "training_coverage": float(self.preprocessor.coverage[index]),
            }
            for kind in importance_types:
                row[kind] = float(scores[kind].get(feature_name, 0.0))
            rows.append(row)
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class XGBoostSelectionResult:
    """Final model and complete walk-forward selection diagnostics."""

    model: XGBoostFactorModel
    cv_results: pd.DataFrame
    fold_manifest: pd.DataFrame
    fold_importance: pd.DataFrame


def fit_xgboost_with_walk_forward(
    values: np.ndarray,
    target: np.ndarray,
    dates: np.ndarray | pd.Series,
    factor_ids: tuple[str, ...] | list[str],
    *,
    validation_start: str | pd.Timestamp,
    validation_end: str | pd.Timestamp,
    prediction_start: str | pd.Timestamp,
    parameter_candidates: list[dict[str, Any]],
    missing_policy: str = "neutral",
    n_splits: int = 4,
    purge_dates: int = 2,
    min_train_dates: int = 252,
    min_factor_coverage: float = 0.05,
    min_rankic_observations: int = 30,
    num_boost_round: int = 2_000,
    early_stopping_rounds: int = 100,
    device: str = "cpu",
    nthread: int = 0,
    seed: int = 42,
) -> XGBoostSelectionResult:
    """Select a conservative tree candidate by purged walk-forward RankIC."""
    xgboost = _import_xgboost()
    matrix = _validate_matrix(values)
    targets = np.asarray(target, dtype=np.float64)
    normalized_dates = _normalize_dates(dates)
    ids = tuple(str(value) for value in factor_ids)
    if len(targets) != matrix.shape[0] or len(normalized_dates) != matrix.shape[0]:
        raise ValueError("XGBoost values, target, and dates must have identical row counts.")
    if len(ids) != matrix.shape[1] or len(set(ids)) != len(ids):
        raise ValueError("factor_ids must be unique and match the feature count.")
    normalized_missing = str(missing_policy).strip().lower()
    if normalized_missing not in {"neutral", "native"}:
        raise ValueError("missing_policy must be 'neutral' or 'native'.")
    if int(num_boost_round) <= 0 or int(early_stopping_rounds) <= 0:
        raise ValueError("num_boost_round and early_stopping_rounds must be positive.")
    candidates = _normalize_candidates(parameter_candidates)
    common_parameters: dict[str, Any] = {
        "booster": "gbtree",
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "eval_metric": "rmse",
        "device": str(device),
        "seed": int(seed),
        "validate_parameters": True,
    }

    if int(nthread) > 0:
        common_parameters["nthread"] = int(nthread)

    splits = build_purged_walk_forward_splits(
        normalized_dates,
        validation_start=validation_start,
        validation_end=validation_end,
        n_splits=n_splits,
        purge_dates=purge_dates,
        min_train_dates=min_train_dates,
    )
    records: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    importance_rows: list[pd.DataFrame] = []
    for split in splits:
        train_idx = split.train_indices[np.isfinite(targets[split.train_indices])]
        valid_idx = split.validation_indices[np.isfinite(targets[split.validation_indices])]
        if not len(train_idx) or not len(valid_idx):
            raise ValueError(f"Fold {split.fold} has no finite training or validation targets.")
        preprocessor = fit_tree_preprocessor(
            matrix[train_idx],
            missing_policy=normalized_missing,
            min_coverage=min_factor_coverage,
        )
        feature_names = tuple(
            _feature_name(ids[index], index) for index in preprocessor.active_indices
        )
        train_matrix = xgboost.DMatrix(
            preprocessor.transform(matrix[train_idx]),
            label=targets[train_idx],
            weight=_equal_date_sample_weights(normalized_dates[train_idx]),
            feature_names=list(feature_names),
            missing=np.nan,
        )
        validation_matrix = xgboost.DMatrix(
            preprocessor.transform(matrix[valid_idx]),
            label=targets[valid_idx],
            weight=_equal_date_sample_weights(normalized_dates[valid_idx]),
            feature_names=list(feature_names),
            missing=np.nan,
        )
        for candidate_order, candidate in enumerate(candidates):
            parameters = common_parameters | candidate["parameters"]
            booster = xgboost.train(
                parameters,
                train_matrix,
                num_boost_round=int(num_boost_round),
                evals=[(validation_matrix, "validation")],
                early_stopping_rounds=int(early_stopping_rounds),
                verbose_eval=False,
            )
            best_iteration = int(booster.best_iteration)
            best_rounds = best_iteration + 1
            best_validation_rmse = float(booster.best_score)
            # Training retains the extra early-stopping rounds; slice them so
            # validation predictions and importance describe the same model.
            booster = booster[:best_rounds]
            prediction = booster.predict(validation_matrix)
            rankic, rankic_days = mean_daily_rankic(
                prediction,
                targets[valid_idx],
                normalized_dates[valid_idx],
                min_observations=min_rankic_observations,
            )
            records.append(
                {
                    "fold": split.fold,
                    "candidate_id": candidate["candidate_id"],
                    "candidate_order": candidate_order,
                    "tree_leaf_capacity": candidate["tree_leaf_capacity"],
                    "tree_depth": candidate["tree_depth"],
                    "mean_daily_rankic": rankic,
                    "rankic_days": rankic_days,
                    "best_iteration": best_iteration,
                    "best_num_boost_round": best_rounds,
                    "best_validation_rmse": best_validation_rmse,
                    "date_equal_mse": _date_equal_mse(
                        prediction,
                        targets[valid_idx],
                        normalized_dates[valid_idx],
                    ),
                    "eligible_feature_count": len(preprocessor.active_indices),
                    "used_feature_count": len(booster.get_score(importance_type="weight")),
                }
            )
            importance_rows.append(
                _fold_importance_frame(
                    booster,
                    ids,
                    preprocessor,
                    feature_names,
                    fold=split.fold,
                    candidate_id=candidate["candidate_id"],
                )
            )
        fold_rows.append(
            {
                "fold": split.fold,
                "train_start": split.train_start,
                "train_end": split.train_end,
                "validation_start": split.validation_start,
                "validation_end": split.validation_end,
                "purged_dates": ",".join(value.date().isoformat() for value in split.purged_dates),
                "train_rows": len(train_idx),
                "validation_rows": len(valid_idx),
            }
        )

    cv_results = _summarize_cv_results(pd.DataFrame.from_records(records))
    selected_id = _select_one_standard_error_candidate(cv_results)
    selected_candidate = next(item for item in candidates if item["candidate_id"] == selected_id)
    selected_rows = cv_results[cv_results["candidate_id"] == selected_id]
    final_rounds = max(1, int(np.rint(np.median(selected_rows["best_num_boost_round"]))))

    prediction_start_ts = pd.Timestamp(prediction_start)
    pre_prediction_calendar = pd.DatetimeIndex(
        pd.unique(normalized_dates[normalized_dates < prediction_start_ts])
    ).sort_values()
    if len(pre_prediction_calendar) <= int(purge_dates):
        raise ValueError("No final training dates remain before prediction_start after purging.")
    final_calendar = (
        pre_prediction_calendar[: len(pre_prediction_calendar) - int(purge_dates)]
        if int(purge_dates)
        else pre_prediction_calendar
    )
    final_mask = np.isin(normalized_dates, final_calendar.to_numpy()) & np.isfinite(targets)
    final_idx = np.flatnonzero(final_mask)
    final_preprocessor = fit_tree_preprocessor(
        matrix[final_idx],
        missing_policy=normalized_missing,
        min_coverage=min_factor_coverage,
    )
    final_feature_names = tuple(
        _feature_name(ids[index], index) for index in final_preprocessor.active_indices
    )
    final_matrix = xgboost.DMatrix(
        final_preprocessor.transform(matrix[final_idx]),
        label=targets[final_idx],
        weight=_equal_date_sample_weights(normalized_dates[final_idx]),
        feature_names=list(final_feature_names),
        missing=np.nan,
    )
    final_parameters = common_parameters | selected_candidate["parameters"]
    final_booster = xgboost.train(
        final_parameters,
        final_matrix,
        num_boost_round=final_rounds,
        verbose_eval=False,
    )
    model = XGBoostFactorModel(
        booster=final_booster,
        factor_ids=ids,
        feature_names=final_feature_names,
        preprocessor=final_preprocessor,
        candidate_id=selected_id,
        parameters=final_parameters,
        num_boost_round=final_rounds,
        train_start=pd.Timestamp(final_calendar[0]),
        train_end=pd.Timestamp(final_calendar[-1]),
        latest_usable_label_date=pd.Timestamp(final_calendar[-1]),
    )
    return XGBoostSelectionResult(
        model=model,
        cv_results=cv_results,
        fold_manifest=pd.DataFrame(fold_rows),
        fold_importance=pd.concat(importance_rows, ignore_index=True),
    )


def fit_tree_preprocessor(
    values: np.ndarray,
    *,
    missing_policy: str = "neutral",
    min_coverage: float = 0.05,
) -> TreeFeaturePreprocessor:
    """Fit a training-only coverage filter without scaling tree inputs."""
    matrix = _validate_matrix(values)
    normalized_missing = str(missing_policy).strip().lower()
    if normalized_missing not in {"neutral", "native"}:
        raise ValueError("missing_policy must be 'neutral' or 'native'.")
    if not 0.0 <= float(min_coverage) <= 1.0:
        raise ValueError("min_coverage must be between zero and one.")
    coverage = np.isfinite(matrix).mean(axis=0, dtype=np.float64)
    active_indices = np.flatnonzero(coverage >= float(min_coverage))
    if not len(active_indices):
        raise ValueError("No factors pass the XGBoost coverage filter.")
    return TreeFeaturePreprocessor(
        active_indices=active_indices,
        coverage=coverage,
        missing_policy=normalized_missing,
        min_coverage=float(min_coverage),
    )


def _normalize_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not candidates:
        raise ValueError("parameter_candidates must contain at least one candidate.")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    forbidden = {"booster", "objective", "tree_method", "eval_metric", "device", "seed", "nthread"}
    for index, raw in enumerate(candidates):
        candidate_id = str(raw.get("candidate_id", f"candidate_{index}")).strip()
        if not candidate_id or candidate_id in seen:
            raise ValueError("XGBoost candidate ids must be non-empty and unique.")
        seen.add(candidate_id)
        parameters = {key: value for key, value in raw.items() if key != "candidate_id"}
        invalid = forbidden.intersection(parameters)
        if invalid:
            raise ValueError(f"XGBoost candidate overrides protected parameters: {sorted(invalid)}")
        tree_leaf_capacity, tree_depth = _candidate_tree_complexity(parameters)
        normalized.append(
            {
                "candidate_id": candidate_id,
                "parameters": parameters,
                "tree_leaf_capacity": tree_leaf_capacity,
                "tree_depth": tree_depth,
            }
        )
    return normalized


def _candidate_tree_complexity(parameters: dict[str, Any]) -> tuple[float, float]:
    """Return an orderable upper bound on one tree structural complexity."""
    max_leaves = int(parameters.get("max_leaves", 0))
    max_depth = int(parameters.get("max_depth", 6))
    if max_leaves > 0:
        leaf_capacity = float(max_leaves)
    elif max_depth > 0:
        leaf_capacity = float(2**max_depth)
    else:
        leaf_capacity = float("inf")
    depth = float(max_depth) if max_depth > 0 else float("inf")
    return leaf_capacity, depth


def _summarize_cv_results(records: pd.DataFrame) -> pd.DataFrame:
    summary = records.groupby(["candidate_id", "candidate_order"], sort=False).agg(
        mean_rankic=("mean_daily_rankic", "mean"),
        rankic_std=("mean_daily_rankic", "std"),
        valid_folds=("mean_daily_rankic", "count"),
        mean_validation_rmse=("best_validation_rmse", "mean"),
        median_num_boost_round=("best_num_boost_round", "median"),
        mean_used_feature_count=("used_feature_count", "mean"),
    )
    summary["rankic_standard_error"] = summary["rankic_std"] / np.sqrt(summary["valid_folds"])
    return records.merge(
        summary.reset_index(),
        on=["candidate_id", "candidate_order"],
        validate="many_to_one",
    )


def _select_one_standard_error_candidate(cv_results: pd.DataFrame) -> str:
    summary = cv_results.drop_duplicates("candidate_id")
    finite = summary[np.isfinite(summary["mean_rankic"])]
    if finite.empty:
        raise ValueError("All XGBoost validation RankIC values are undefined.")
    best = finite.loc[finite["mean_rankic"].idxmax()]
    standard_error = float(best["rankic_standard_error"])
    if not np.isfinite(standard_error):
        standard_error = 0.0
    threshold = float(best["mean_rankic"]) - standard_error
    eligible = finite[finite["mean_rankic"] >= threshold].sort_values(
        ["tree_leaf_capacity", "tree_depth", "median_num_boost_round", "candidate_id"],
        kind="mergesort",
    )
    return str(eligible.iloc[0]["candidate_id"])


def _fold_importance_frame(
    booster: Any,
    factor_ids: tuple[str, ...],
    preprocessor: TreeFeaturePreprocessor,
    feature_names: tuple[str, ...],
    *,
    fold: int,
    candidate_id: str,
) -> pd.DataFrame:
    active_names = set(feature_names)
    weight = booster.get_score(importance_type="weight")
    total_gain = booster.get_score(importance_type="total_gain")
    return pd.DataFrame(
        {
            "fold": fold,
            "candidate_id": candidate_id,
            "factor_id": factor_ids,
            "eligible": [
                _feature_name(factor_id, index) in active_names
                for index, factor_id in enumerate(factor_ids)
            ],
            "used": [
                _feature_name(factor_id, index) in weight
                for index, factor_id in enumerate(factor_ids)
            ],
            "split_count": [
                float(weight.get(_feature_name(factor_id, index), 0.0))
                for index, factor_id in enumerate(factor_ids)
            ],
            "total_gain": [
                float(total_gain.get(_feature_name(factor_id, index), 0.0))
                for index, factor_id in enumerate(factor_ids)
            ],
            "training_coverage": preprocessor.coverage,
        }
    )


def _feature_name(factor_id: str, index: int) -> str:
    return f"factor_{index:03d}_{factor_id}".replace("[", "_").replace("]", "_").replace("<", "_")


def _equal_date_sample_weights(dates: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(dates, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse].astype(np.float64)
    return weights / weights.mean()


def _date_equal_mse(prediction: np.ndarray, target: np.ndarray, dates: np.ndarray) -> float:
    frame = pd.DataFrame({"datetime": dates, "squared_error": (prediction - target) ** 2})
    return float(frame.groupby("datetime", sort=False)["squared_error"].mean().mean())


def _normalize_dates(dates: np.ndarray | pd.Series) -> np.ndarray:
    normalized = pd.to_datetime(np.asarray(dates), errors="coerce")
    if pd.isna(normalized).any():
        raise ValueError("XGBoost dates contain invalid values.")
    return normalized.to_numpy(dtype="datetime64[ns]")


def _validate_matrix(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values)
    if matrix.ndim != 2 or not matrix.shape[0] or not matrix.shape[1]:
        raise ValueError("XGBoost feature values must be a non-empty two-dimensional matrix.")
    return matrix


def _import_xgboost() -> Any:
    try:
        import xgboost
    except ImportError as exc:  # pragma: no cover - depends on deployment environment
        raise ImportError("XGBoost combination requires the 'xgboost' dependency.") from exc
    return xgboost


__all__ = [
    "TreeFeaturePreprocessor",
    "XGBoostFactorModel",
    "XGBoostSelectionResult",
    "fit_tree_preprocessor",
    "fit_xgboost_with_walk_forward",
]
