"""Leakage-safe sparse linear factor combination utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DateWalkForwardSplit:
    """One expanding-window split whose boundary is expressed in trading dates."""

    fold: int
    train_indices: np.ndarray
    validation_indices: np.ndarray
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp
    purged_dates: tuple[pd.Timestamp, ...]


@dataclass(frozen=True)
class LassoPreprocessor:
    """Training-only feature eligibility and scaling statistics."""

    active_indices: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    coverage: np.ndarray
    min_coverage: float
    min_std: float
    missing_policy: str = "neutral"

    def transform(self, values: np.ndarray) -> np.ndarray:
        matrix = _validate_matrix(values)
        if matrix.shape[1] != len(self.means):
            raise ValueError("Feature count differs from the fitted Lasso preprocessor.")
        selected = matrix[:, self.active_indices].astype(np.float64, copy=True)
        selected[~np.isfinite(selected)] = 0.0
        selected -= self.means[self.active_indices]
        selected /= self.scales[self.active_indices]
        return np.asfortranarray(selected)


@dataclass(frozen=True)
class SparseLinearModel:
    """A fitted sparse combination with coefficients in original factor order."""

    factor_ids: tuple[str, ...]
    coefficients: np.ndarray
    intercept: float
    alpha: float
    alpha_ratio: float
    preprocessor: LassoPreprocessor
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    latest_usable_label_date: pd.Timestamp
    n_iter: int
    dual_gap: float

    def predict(self, values: np.ndarray) -> np.ndarray:
        transformed = self.preprocessor.transform(values)
        active_coefs = self.coefficients[self.preprocessor.active_indices]
        return transformed @ active_coefs + float(self.intercept)

    @property
    def selected_count(self) -> int:
        return int(np.count_nonzero(np.abs(self.coefficients) > 1.0e-12))


@dataclass(frozen=True)
class LassoSelectionResult:
    """Final model and complete cross-validation audit tables."""

    model: SparseLinearModel
    cv_results: pd.DataFrame
    fold_manifest: pd.DataFrame


def build_purged_walk_forward_splits(
    dates: np.ndarray | pd.Series,
    *,
    validation_start: str | pd.Timestamp,
    validation_end: str | pd.Timestamp,
    n_splits: int = 4,
    purge_dates: int = 2,
    min_train_dates: int = 252,
) -> list[DateWalkForwardSplit]:
    """Split a panel by whole trading dates with an expanding training window."""
    normalized_dates = _normalize_dates(dates)
    if int(n_splits) < 2:
        raise ValueError("n_splits must be at least 2.")
    if int(purge_dates) < 0:
        raise ValueError("purge_dates cannot be negative.")
    if int(min_train_dates) <= 0:
        raise ValueError("min_train_dates must be positive.")
    start = pd.Timestamp(validation_start)
    end = pd.Timestamp(validation_end)
    if start > end:
        raise ValueError("validation_start must not be after validation_end.")

    calendar = pd.DatetimeIndex(pd.unique(normalized_dates)).sort_values()
    validation_calendar = calendar[(calendar >= start) & (calendar <= end)]
    if len(validation_calendar) < int(n_splits):
        raise ValueError("Validation period has fewer trading dates than n_splits.")

    splits: list[DateWalkForwardSplit] = []
    for fold, block in enumerate(np.array_split(validation_calendar, int(n_splits))):
        validation_dates = pd.DatetimeIndex(block)
        earlier = calendar[calendar < validation_dates[0]]
        if len(earlier) <= int(purge_dates):
            raise ValueError(f"Fold {fold} has no training dates after purging.")
        purged = earlier[-int(purge_dates) :] if int(purge_dates) else earlier[:0]
        training_dates = earlier[: len(earlier) - int(purge_dates)] if int(purge_dates) else earlier
        if len(training_dates) < int(min_train_dates):
            raise ValueError(
                f"Fold {fold} has {len(training_dates)} training dates; "
                f"minimum is {min_train_dates}."
            )
        train_mask = np.isin(normalized_dates, training_dates.to_numpy())
        validation_mask = np.isin(normalized_dates, validation_dates.to_numpy())
        splits.append(
            DateWalkForwardSplit(
                fold=fold,
                train_indices=np.flatnonzero(train_mask),
                validation_indices=np.flatnonzero(validation_mask),
                train_start=pd.Timestamp(training_dates[0]),
                train_end=pd.Timestamp(training_dates[-1]),
                validation_start=pd.Timestamp(validation_dates[0]),
                validation_end=pd.Timestamp(validation_dates[-1]),
                purged_dates=tuple(pd.Timestamp(value) for value in purged),
            )
        )
    return splits


def fit_lasso_with_walk_forward(
    values: np.ndarray,
    target: np.ndarray,
    dates: np.ndarray | pd.Series,
    factor_ids: tuple[str, ...] | list[str],
    *,
    validation_start: str | pd.Timestamp,
    validation_end: str | pd.Timestamp,
    prediction_start: str | pd.Timestamp,
    n_splits: int = 4,
    purge_dates: int = 2,
    min_train_dates: int = 252,
    alpha_min_ratio: float = 1.0e-4,
    n_alphas: int = 60,
    min_factor_coverage: float = 0.05,
    min_factor_std: float = 1.0e-6,
    min_rankic_observations: int = 30,
    max_iter: int = 10_000,
    tol: float = 1.0e-6,
    missing_policy: str = "neutral",
) -> LassoSelectionResult:
    """Tune a Lasso path by daily RankIC and refit before the prediction period."""
    try:
        from sklearn.linear_model import Lasso
    except ImportError as exc:  # pragma: no cover - depends on deployment environment
        raise ImportError("Lasso combination requires the 'scikit-learn' dependency.") from exc

    matrix = _validate_matrix(values)
    targets = np.asarray(target, dtype=np.float64)
    normalized_dates = _normalize_dates(dates)
    ids = tuple(str(value) for value in factor_ids)
    normalized_missing = str(missing_policy).strip().lower()
    if normalized_missing != "neutral":
        raise ValueError(
            "Lasso missing_policy currently only supports 'neutral'; "
            "scikit-learn Lasso cannot consume native NaN values."
        )
    if len(targets) != matrix.shape[0] or len(normalized_dates) != matrix.shape[0]:
        raise ValueError("Lasso values, target, and dates must have identical row counts.")
    if len(ids) != matrix.shape[1] or len(set(ids)) != len(ids):
        raise ValueError("factor_ids must be unique and match the feature count.")
    if not 0.0 < float(alpha_min_ratio) < 1.0:
        raise ValueError("alpha_min_ratio must be between zero and one.")
    if int(n_alphas) < 2:
        raise ValueError("n_alphas must be at least 2.")
    if int(min_rankic_observations) < 2:
        raise ValueError("min_rankic_observations must be at least 2.")

    ratios = np.geomspace(1.0, float(alpha_min_ratio), int(n_alphas))
    splits = build_purged_walk_forward_splits(
        normalized_dates,
        validation_start=validation_start,
        validation_end=validation_end,
        n_splits=n_splits,
        purge_dates=purge_dates,
        min_train_dates=min_train_dates,
    )
    records: list[dict[str, float | int | str]] = []
    fold_rows: list[dict[str, object]] = []

    for split in splits:
        train_idx = split.train_indices[np.isfinite(targets[split.train_indices])]
        valid_idx = split.validation_indices[np.isfinite(targets[split.validation_indices])]
        if not len(train_idx) or not len(valid_idx):
            raise ValueError(f"Fold {split.fold} has no finite training or validation targets.")
        preprocessor = fit_lasso_preprocessor(
            matrix[train_idx],
            missing_policy=normalized_missing,
            min_coverage=min_factor_coverage,
            min_std=min_factor_std,
        )
        x_train = preprocessor.transform(matrix[train_idx])
        x_valid = preprocessor.transform(matrix[valid_idx])
        y_train = targets[train_idx]
        y_valid = targets[valid_idx]
        sample_weight = _equal_date_sample_weights(normalized_dates[train_idx])
        alpha_max = _weighted_alpha_max(x_train, y_train, sample_weight)
        estimator = Lasso(
            alpha=alpha_max,
            fit_intercept=False,
            copy_X=False,
            max_iter=int(max_iter),
            tol=float(tol),
            warm_start=True,
            positive=False,
            selection="cyclic",
        )
        for ratio in ratios:
            alpha = max(alpha_max * float(ratio), np.finfo(np.float64).eps)
            estimator.set_params(alpha=alpha)
            estimator.fit(x_train, y_train, sample_weight=sample_weight)
            prediction = estimator.predict(x_valid)
            rankic, rankic_days = mean_daily_rankic(
                prediction,
                y_valid,
                normalized_dates[valid_idx],
                min_observations=min_rankic_observations,
            )
            records.append(
                {
                    "fold": split.fold,
                    "alpha_ratio": float(ratio),
                    "alpha": float(alpha),
                    "mean_daily_rankic": rankic,
                    "rankic_days": rankic_days,
                    "date_equal_mse": _date_equal_mse(
                        prediction, y_valid, normalized_dates[valid_idx]
                    ),
                    "selected_count": int(np.count_nonzero(np.abs(estimator.coef_) > 1.0e-12)),
                    "active_feature_count": int(len(preprocessor.active_indices)),
                    "n_iter": int(estimator.n_iter_),
                    "dual_gap": float(estimator.dual_gap_),
                }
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
    selected_ratio = _select_one_standard_error_ratio(cv_results)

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
    final_preprocessor = fit_lasso_preprocessor(
        matrix[final_idx],
        missing_policy=normalized_missing,
        min_coverage=min_factor_coverage,
        min_std=min_factor_std,
    )
    x_final = final_preprocessor.transform(matrix[final_idx])
    y_final = targets[final_idx]
    final_weights = _equal_date_sample_weights(normalized_dates[final_idx])
    final_alpha_max = _weighted_alpha_max(x_final, y_final, final_weights)
    final_alpha = max(final_alpha_max * selected_ratio, np.finfo(np.float64).eps)
    final_estimator = Lasso(
        alpha=final_alpha,
        fit_intercept=False,
        copy_X=False,
        max_iter=int(max_iter),
        tol=float(tol),
        positive=False,
        selection="cyclic",
    ).fit(x_final, y_final, sample_weight=final_weights)
    coefficients = np.zeros(matrix.shape[1], dtype=np.float64)
    coefficients[final_preprocessor.active_indices] = final_estimator.coef_
    model = SparseLinearModel(
        factor_ids=ids,
        coefficients=coefficients,
        intercept=float(final_estimator.intercept_),
        alpha=float(final_alpha),
        alpha_ratio=float(selected_ratio),
        preprocessor=final_preprocessor,
        train_start=pd.Timestamp(final_calendar[0]),
        train_end=pd.Timestamp(final_calendar[-1]),
        latest_usable_label_date=pd.Timestamp(final_calendar[-1]),
        n_iter=int(final_estimator.n_iter_),
        dual_gap=float(final_estimator.dual_gap_),
    )
    return LassoSelectionResult(
        model=model,
        cv_results=cv_results,
        fold_manifest=pd.DataFrame(fold_rows),
    )


def fit_lasso_preprocessor(
    values: np.ndarray,
    *,
    missing_policy: str = "neutral",
    min_coverage: float = 0.05,
    min_std: float = 1.0e-6,
) -> LassoPreprocessor:
    """Fit neutral imputation and standardization using training rows only."""
    matrix = _validate_matrix(values)
    normalized_missing = str(missing_policy).strip().lower()
    if normalized_missing != "neutral":
        raise ValueError(
            "Lasso missing_policy currently only supports 'neutral'; "
            "scikit-learn Lasso cannot consume native NaN values."
        )
    if not 0.0 <= float(min_coverage) <= 1.0:
        raise ValueError("min_coverage must be between zero and one.")
    if float(min_std) <= 0.0:
        raise ValueError("min_std must be positive.")
    finite = np.isfinite(matrix)
    coverage = finite.mean(axis=0, dtype=np.float64)
    neutral = np.where(finite, matrix, 0.0).astype(np.float64, copy=False)
    means = neutral.mean(axis=0)
    scales = neutral.std(axis=0)
    active = (coverage >= float(min_coverage)) & (scales >= float(min_std))
    active_indices = np.flatnonzero(active)
    if not len(active_indices):
        raise ValueError("No factors pass the Lasso coverage and variance filters.")
    safe_scales = scales.copy()
    safe_scales[~active] = 1.0
    return LassoPreprocessor(
        active_indices=active_indices,
        means=means,
        scales=safe_scales,
        coverage=coverage,
        min_coverage=float(min_coverage),
        min_std=float(min_std),
        missing_policy="neutral",
    )


def mean_daily_rankic(
    prediction: np.ndarray,
    target: np.ndarray,
    dates: np.ndarray | pd.Series,
    *,
    min_observations: int = 30,
) -> tuple[float, int]:
    """Return the unweighted mean of valid daily Spearman correlations."""
    frame = pd.DataFrame(
        {
            "datetime": _normalize_dates(dates),
            "prediction": np.asarray(prediction, dtype=np.float64),
            "target": np.asarray(target, dtype=np.float64),
        }
    ).dropna(subset=["prediction", "target"])
    if frame.empty:
        return float("nan"), 0
    grouped = frame.groupby("datetime", sort=True)
    frame["prediction_rank"] = grouped["prediction"].rank(method="average")
    frame["target_rank"] = grouped["target"].rank(method="average")
    correlations = (
        frame.groupby("datetime", sort=True)[["prediction_rank", "target_rank"]]
        .corr()
        .iloc[0::2, -1]
    )
    counts = grouped.size()
    correlations.index = correlations.index.droplevel(1)
    valid = correlations[(counts >= int(min_observations)) & correlations.notna()]
    return (float(valid.mean()), int(len(valid))) if len(valid) else (float("nan"), 0)


def _summarize_cv_results(records: pd.DataFrame) -> pd.DataFrame:
    summary = records.groupby("alpha_ratio", sort=False).agg(
        mean_daily_rankic=("mean_daily_rankic", "mean"),
        rankic_std=("mean_daily_rankic", "std"),
        valid_folds=("mean_daily_rankic", "count"),
        mean_date_equal_mse=("date_equal_mse", "mean"),
        mean_selected_count=("selected_count", "mean"),
        max_dual_gap=("dual_gap", "max"),
    )
    summary["rankic_standard_error"] = summary["rankic_std"] / np.sqrt(summary["valid_folds"])
    summary = summary.reset_index()
    return records.merge(summary, on="alpha_ratio", suffixes=("_fold", ""), validate="many_to_one")


def _select_one_standard_error_ratio(cv_results: pd.DataFrame) -> float:
    summary = cv_results.drop_duplicates("alpha_ratio").sort_values("alpha_ratio", ascending=False)
    finite = summary[np.isfinite(summary["mean_daily_rankic"])]
    if finite.empty:
        raise ValueError("All Lasso validation RankIC values are undefined.")
    best = finite.loc[finite["mean_daily_rankic"].idxmax()]
    standard_error = float(best["rankic_standard_error"])
    if not np.isfinite(standard_error):
        standard_error = 0.0
    threshold = float(best["mean_daily_rankic"]) - standard_error
    eligible = finite[finite["mean_daily_rankic"] >= threshold]
    return float(eligible["alpha_ratio"].max())


def _weighted_alpha_max(values: np.ndarray, target: np.ndarray, weights: np.ndarray) -> float:
    weighted_cross_product = values.T @ (weights * target)
    alpha_max = float(np.max(np.abs(weighted_cross_product)) / weights.sum())
    if not np.isfinite(alpha_max) or alpha_max <= 0.0:
        raise ValueError("Training data produces a non-positive Lasso alpha_max.")
    return alpha_max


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
        raise ValueError("Lasso dates contain invalid values.")
    return normalized.to_numpy(dtype="datetime64[ns]")


def _validate_matrix(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values)
    if matrix.ndim != 2 or not matrix.shape[0] or not matrix.shape[1]:
        raise ValueError("Lasso feature values must be a non-empty two-dimensional matrix.")
    return matrix


__all__ = [
    "DateWalkForwardSplit",
    "LassoPreprocessor",
    "LassoSelectionResult",
    "SparseLinearModel",
    "build_purged_walk_forward_splits",
    "fit_lasso_preprocessor",
    "fit_lasso_with_walk_forward",
    "mean_daily_rankic",
]
