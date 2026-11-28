"""Cross-sectional factor combination utilities.

The combination layer reuses the canonical signal preprocessing and metric
implementations but remains independent of portfolio construction. Callers
provide already-computed component panels;
this module normalizes and combines them into one ordinary factor panel that
can be passed to the existing evaluation/backtest APIs.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from factor_kernel.metrics import compute_daily_correlation

from .eval.signal import qlib_cs_rank_norm


@dataclass
class FactorComponent:
    """One computed factor supplied to a combination strategy."""

    factor_id: str
    factor_name: str
    frame: pd.DataFrame


@dataclass
class FactorCombinationResult:
    """Composite factor panel plus auditable component diagnostics."""

    panel: pd.DataFrame
    component_weights: dict[str, float]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    weight_history: pd.DataFrame | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "component_weights": dict(self.component_weights),
            "diagnostics": dict(self.diagnostics),
            "weight_history_rows": (
                int(len(self.weight_history)) if self.weight_history is not None else 0
            ),
        }


def build_equal_weight_factor(
    components: Iterable[FactorComponent],
    universe_df: pd.DataFrame,
    *,
    composite_id: str = "factor_combination_equal",
    composite_name: str = "EqualWeightFactorCombination",
    normalization: str = "qlib_cs_rank",
    missing_policy: str = "neutral",
    min_available_components: int = 1,
) -> FactorCombinationResult:
    """Build an equal-weight composite factor without materializing a wide panel.

    Each component is normalized independently within each date before it is
    averaged. This prevents high-scale factors (for example, volume factors)
    from dominating low-scale factors. ``missing_policy='neutral'`` assigns a
    zero normalized score to a missing component and retains the fixed 1/N
    weight, so factor weights do not vary by stock or date.

    Components are consumed as an iterable and accumulated one at a time. The
    streaming shape is important for libraries such as AlphaLoop alpha150,
    where a date/instrument-by-factor matrix can be prohibitively large.
    """
    normalized_method = str(normalization).strip().lower()
    if normalized_method != "qlib_cs_rank":
        raise ValueError("normalization currently only supports 'qlib_cs_rank'.")
    normalized_missing = str(missing_policy).strip().lower()
    if normalized_missing != "neutral":
        raise ValueError("missing_policy currently only supports 'neutral'.")
    if int(min_available_components) <= 0:
        raise ValueError("min_available_components must be positive.")

    universe = normalize_universe(universe_df)
    universe_index = pd.MultiIndex.from_frame(universe[["datetime", "instrument"]])
    dates = pd.Series(universe["datetime"].to_numpy(), index=universe_index)
    score_sum = np.zeros(len(universe), dtype=np.float64)
    available_count = np.zeros(len(universe), dtype=np.int32)
    seen_ids: set[str] = set()
    component_stats: list[dict[str, Any]] = []

    for component in components:
        factor_id = str(component.factor_id).strip()
        if not factor_id:
            raise ValueError("Factor component has an empty factor_id.")
        if factor_id in seen_ids:
            raise ValueError(f"Duplicate factor component id: {factor_id!r}.")
        seen_ids.add(factor_id)

        raw = component_series(component.frame, factor_id=factor_id).reindex(universe_index)
        present = raw.notna().to_numpy(dtype=bool)
        available_count += present.astype(np.int32)
        normalized = qlib_cs_rank_norm(raw, dates=dates)
        normalized = normalized.where(raw.notna(), 0.0)
        score_sum += normalized.to_numpy(dtype=np.float64)
        component_stats.append(
            {
                "factor_id": factor_id,
                "factor_name": str(component.factor_name),
                "input_rows": int(component.frame.shape[0]),
                "available_rows": int(present.sum()),
                "coverage": float(present.mean()),
            }
        )

    component_count = len(component_stats)
    if component_count == 0:
        raise ValueError("At least one factor component is required.")
    if int(min_available_components) > component_count:
        raise ValueError(
            "min_available_components cannot exceed the number of components: "
            f"minimum={min_available_components}, components={component_count}."
        )

    combined = score_sum / float(component_count)
    combined[available_count < int(min_available_components)] = np.nan
    panel = universe.copy()
    panel["factor_id"] = str(composite_id)
    panel["factor_name"] = str(composite_name)
    panel["factor_value"] = combined
    panel["available_component_count"] = available_count
    panel = panel[
        [
            "datetime",
            "instrument",
            "factor_id",
            "factor_name",
            "factor_value",
            "available_component_count",
        ]
    ]

    equal_weight = 1.0 / float(component_count)
    diagnostics = {
        "method": "equal_weight",
        "normalization": normalized_method,
        "missing_policy": normalized_missing,
        "min_available_components": int(min_available_components),
        "num_components": component_count,
        "num_universe_rows": int(len(universe)),
        "num_output_rows": int(panel["factor_value"].notna().sum()),
        "mean_available_components": float(available_count.mean()),
        "min_available_components_observed": int(available_count.min()),
        "max_available_components_observed": int(available_count.max()),
        "components": component_stats,
    }
    return FactorCombinationResult(
        panel=panel,
        component_weights={item["factor_id"]: equal_weight for item in component_stats},
        diagnostics=diagnostics,
    )


def _build_rolling_correlation_weighted_factor(
    components: Iterable[FactorComponent],
    universe_df: pd.DataFrame,
    label_df: pd.DataFrame,
    *,
    correlation_method: str = "spearman",
    target_col: str = "label_1d",
    rolling_window: int = 252,
    min_periods: int = 126,
    label_availability_lag: int = 2,
    min_cross_section_observations: int = 30,
    weight_clip: float | None = None,
    composite_id: str = "factor_combination_rolling_rankic",
    composite_name: str = "RollingRankICFactorCombination",
    normalization: str = "qlib_cs_rank",
    missing_policy: str = "neutral",
    min_available_components: int = 1,
    min_active_components: int = 1,
) -> FactorCombinationResult:
    """Combine factors using strictly lagged rolling daily correlation weights.

    For each component, the signal-date raw weight is::

        rolling_mean(daily_correlation, rolling_window).shift(label_availability_lag)

    The shift is applied on the sorted trading-date calendar before output
    dates are selected. A one-day label with ``trade_delay=1`` is realized two
    trading dates after its signal date, so that setup requires a lag of two.
    Daily weights use cross-factor L1 normalization. Negative correlation
    reverses a component. Components are streamed to bound peak memory.
    """
    normalized_correlation = str(correlation_method).strip().lower()
    if normalized_correlation not in {"pearson", "spearman"}:
        raise ValueError("correlation_method must be 'pearson' or 'spearman'.")
    metric_name = "ic" if normalized_correlation == "pearson" else "rankic"
    normalized_method = str(normalization).strip().lower()
    if normalized_method != "qlib_cs_rank":
        raise ValueError("normalization currently only supports 'qlib_cs_rank'.")
    normalized_missing = str(missing_policy).strip().lower()
    if normalized_missing != "neutral":
        raise ValueError("missing_policy currently only supports 'neutral'.")
    if int(rolling_window) <= 0:
        raise ValueError("rolling_window must be positive.")
    if int(min_periods) <= 0 or int(min_periods) > int(rolling_window):
        raise ValueError("min_periods must satisfy 1 <= min_periods <= rolling_window.")
    if int(label_availability_lag) < 1:
        raise ValueError("label_availability_lag must be at least one trading date.")
    if int(min_cross_section_observations) < 2:
        raise ValueError("min_cross_section_observations must be at least 2.")
    if int(min_available_components) <= 0:
        raise ValueError("min_available_components must be positive.")
    if int(min_active_components) <= 0:
        raise ValueError("min_active_components must be positive.")
    if weight_clip is not None and float(weight_clip) <= 0.0:
        raise ValueError("weight_clip must be positive when provided.")

    universe = normalize_universe(universe_df)
    labels = normalize_label_panel(label_df, target_col=target_col)
    universe_index = pd.MultiIndex.from_frame(universe[["datetime", "instrument"]])
    label_index = pd.MultiIndex.from_frame(labels[["datetime", "instrument"]])
    universe_dates = pd.Series(universe["datetime"].to_numpy(), index=universe_index)
    label_dates = pd.Series(labels["datetime"].to_numpy(), index=label_index)
    targets = labels.set_index(["datetime", "instrument"])[target_col]
    estimation_calendar = pd.Index(labels["datetime"].drop_duplicates().sort_values())
    output_calendar = pd.Index(universe["datetime"].drop_duplicates().sort_values())

    weighted_score_sum = np.zeros(len(universe), dtype=np.float64)
    raw_weight_l1_sum = np.zeros(len(universe), dtype=np.float64)
    available_count = np.zeros(len(universe), dtype=np.int32)
    active_count = np.zeros(len(universe), dtype=np.int32)
    seen_ids: set[str] = set()
    component_stats: list[dict[str, Any]] = []
    weight_history_frames: list[pd.DataFrame] = []

    for component in components:
        factor_id = str(component.factor_id).strip()
        if not factor_id:
            raise ValueError("Factor component has an empty factor_id.")
        if factor_id in seen_ids:
            raise ValueError(f"Duplicate factor component id: {factor_id!r}.")
        seen_ids.add(factor_id)

        source = component_series(component.frame, factor_id=factor_id)
        estimation_raw = source.reindex(label_index)
        daily_correlation = compute_daily_correlation(
            estimation_raw,
            targets,
            dates=label_dates,
            method=normalized_correlation,
            min_observations=int(min_cross_section_observations),
        ).reindex(estimation_calendar)
        rolling_count = daily_correlation.rolling(window=int(rolling_window), min_periods=1).count()
        rolling_correlation = daily_correlation.rolling(
            window=int(rolling_window), min_periods=int(min_periods)
        ).mean()
        lagged_correlation = daily_correlation.shift(int(label_availability_lag))
        raw_weight = rolling_correlation.shift(int(label_availability_lag))
        lagged_count = rolling_count.shift(int(label_availability_lag))
        if weight_clip is not None:
            raw_weight = raw_weight.clip(-float(weight_clip), float(weight_clip))

        output_weight = raw_weight.reindex(output_calendar).fillna(0.0)
        row_weight = universe["datetime"].map(output_weight).to_numpy(dtype=np.float64)
        output_raw = source.reindex(universe_index)
        present = output_raw.notna().to_numpy(dtype=bool)
        output_score = qlib_cs_rank_norm(output_raw, dates=universe_dates)
        output_score = output_score.where(output_raw.notna(), 0.0).to_numpy(dtype=np.float64)

        weighted_score_sum += row_weight * output_score
        raw_weight_l1_sum += np.abs(row_weight)
        available_count += present.astype(np.int32)
        active_count += (np.abs(row_weight) > 1.0e-12).astype(np.int32)

        eligible_dates = pd.Series(estimation_calendar, index=estimation_calendar).shift(
            int(label_availability_lag)
        )
        history = pd.DataFrame(
            {
                "signal_date": output_calendar,
                "factor_id": factor_id,
                "factor_name": str(component.factor_name),
                "raw_weight": output_weight.to_numpy(dtype=np.float64),
                f"lagged_daily_{metric_name}": lagged_correlation.reindex(output_calendar).to_numpy(
                    dtype=np.float64
                ),
                f"{metric_name}_observations": lagged_count.reindex(output_calendar)
                .fillna(0.0)
                .to_numpy(dtype=np.int32),
                f"latest_eligible_{metric_name}_date": eligible_dates.reindex(
                    output_calendar
                ).to_numpy(),
            }
        )
        weight_history_frames.append(history)
        component_stats.append(
            {
                "factor_id": factor_id,
                "factor_name": str(component.factor_name),
                "input_rows": int(component.frame.shape[0]),
                "available_rows": int(present.sum()),
                "coverage": float(present.mean()),
                f"{metric_name}_observations": int(daily_correlation.notna().sum()),
                "active_weight_dates": int((output_weight.abs() > 1.0e-12).sum()),
            }
        )

    component_count = len(component_stats)
    if component_count == 0:
        raise ValueError("At least one factor component is required.")
    if int(min_available_components) > component_count:
        raise ValueError(
            "min_available_components cannot exceed the number of components: "
            f"minimum={min_available_components}, components={component_count}."
        )
    if int(min_active_components) > component_count:
        raise ValueError(
            "min_active_components cannot exceed the number of components: "
            f"minimum={min_active_components}, components={component_count}."
        )

    valid_denominator = raw_weight_l1_sum > 1.0e-12
    combined = np.full(len(universe), np.nan, dtype=np.float64)
    combined[valid_denominator] = (
        weighted_score_sum[valid_denominator] / raw_weight_l1_sum[valid_denominator]
    )
    valid_output = (
        valid_denominator
        & (available_count >= int(min_available_components))
        & (active_count >= int(min_active_components))
    )
    combined[~valid_output] = np.nan

    panel = universe.copy()
    panel["factor_id"] = str(composite_id)
    panel["factor_name"] = str(composite_name)
    panel["factor_value"] = combined
    panel["available_component_count"] = available_count
    panel["active_weight_count"] = active_count
    panel = panel[
        [
            "datetime",
            "instrument",
            "factor_id",
            "factor_name",
            "factor_value",
            "available_component_count",
            "active_weight_count",
        ]
    ]

    weight_history = pd.concat(weight_history_frames, ignore_index=True)
    daily_l1 = weight_history.groupby("signal_date", sort=False)["raw_weight"].transform(
        lambda values: values.abs().sum()
    )
    weight_history["normalized_weight"] = np.where(
        daily_l1 > 1.0e-12,
        weight_history["raw_weight"] / daily_l1,
        0.0,
    )
    weight_history = weight_history.sort_values(
        ["signal_date", "factor_id"], kind="mergesort"
    ).reset_index(drop=True)
    weight_summary = (
        weight_history.groupby(["factor_id", "factor_name"], as_index=False, sort=False)
        .agg(
            mean_normalized_weight=("normalized_weight", "mean"),
            mean_absolute_normalized_weight=(
                "normalized_weight",
                lambda values: values.abs().mean(),
            ),
            active_dates=("normalized_weight", lambda values: int((values.abs() > 1.0e-12).sum())),
        )
        .sort_values("factor_id", kind="mergesort")
    )
    component_weights = dict(
        zip(
            weight_summary["factor_id"].astype(str),
            weight_summary["mean_normalized_weight"].astype(float),
            strict=True,
        )
    )
    diagnostics = {
        "method": f"rolling_{metric_name}",
        "correlation_method": normalized_correlation,
        "normalization": normalized_method,
        "weight_normalization": "daily_l1",
        "missing_policy": normalized_missing,
        "target_col": str(target_col),
        "rolling_window": int(rolling_window),
        "min_periods": int(min_periods),
        "label_availability_lag": int(label_availability_lag),
        "min_cross_section_observations": int(min_cross_section_observations),
        "weight_clip": float(weight_clip) if weight_clip is not None else None,
        "min_available_components": int(min_available_components),
        "min_active_components": int(min_active_components),
        "num_components": component_count,
        "num_estimation_dates": int(len(estimation_calendar)),
        "num_output_dates": int(len(output_calendar)),
        "num_universe_rows": int(len(universe)),
        "num_output_rows": int(panel["factor_value"].notna().sum()),
        "mean_available_components": float(available_count.mean()),
        "mean_active_components": float(active_count.mean()),
        "first_active_date": _first_valid_date(panel),
        "components": component_stats,
        "weight_summary": weight_summary.to_dict(orient="records"),
    }
    return FactorCombinationResult(
        panel=panel,
        component_weights=component_weights,
        diagnostics=diagnostics,
        weight_history=weight_history,
    )


def build_rolling_rankic_weighted_factor(
    components: Iterable[FactorComponent],
    universe_df: pd.DataFrame,
    label_df: pd.DataFrame,
    *,
    target_col: str = "label_1d",
    rolling_window: int = 252,
    min_periods: int = 126,
    label_availability_lag: int = 2,
    min_cross_section_observations: int = 30,
    weight_clip: float | None = None,
    composite_id: str = "factor_combination_rolling_rankic",
    composite_name: str = "RollingRankICFactorCombination",
    normalization: str = "qlib_cs_rank",
    missing_policy: str = "neutral",
    min_available_components: int = 1,
    min_active_components: int = 1,
) -> FactorCombinationResult:
    """Combine factors using strictly lagged rolling daily Spearman RankIC weights."""
    return _build_rolling_correlation_weighted_factor(
        components,
        universe_df,
        label_df,
        correlation_method="spearman",
        target_col=target_col,
        rolling_window=rolling_window,
        min_periods=min_periods,
        label_availability_lag=label_availability_lag,
        min_cross_section_observations=min_cross_section_observations,
        weight_clip=weight_clip,
        composite_id=composite_id,
        composite_name=composite_name,
        normalization=normalization,
        missing_policy=missing_policy,
        min_available_components=min_available_components,
        min_active_components=min_active_components,
    )


def build_rolling_ic_weighted_factor(
    components: Iterable[FactorComponent],
    universe_df: pd.DataFrame,
    label_df: pd.DataFrame,
    *,
    target_col: str = "label_1d",
    rolling_window: int = 252,
    min_periods: int = 126,
    label_availability_lag: int = 2,
    min_cross_section_observations: int = 30,
    weight_clip: float | None = None,
    composite_id: str = "factor_combination_rolling_ic",
    composite_name: str = "RollingICFactorCombination",
    normalization: str = "qlib_cs_rank",
    missing_policy: str = "neutral",
    min_available_components: int = 1,
    min_active_components: int = 1,
) -> FactorCombinationResult:
    """Combine factors using strictly lagged rolling daily Pearson IC weights."""
    return _build_rolling_correlation_weighted_factor(
        components,
        universe_df,
        label_df,
        correlation_method="pearson",
        target_col=target_col,
        rolling_window=rolling_window,
        min_periods=min_periods,
        label_availability_lag=label_availability_lag,
        min_cross_section_observations=min_cross_section_observations,
        weight_clip=weight_clip,
        composite_id=composite_id,
        composite_name=composite_name,
        normalization=normalization,
        missing_policy=missing_policy,
        min_available_components=min_available_components,
        min_active_components=min_active_components,
    )


def normalize_universe(universe_df: pd.DataFrame) -> pd.DataFrame:
    if universe_df.empty:
        raise ValueError("Combination universe is empty.")
    required = ["datetime", "instrument"]
    missing = [column for column in required if column not in universe_df.columns]
    if missing:
        raise ValueError(f"Combination universe missing required columns: {missing}")
    universe = universe_df[required].copy()
    universe["datetime"] = pd.to_datetime(universe["datetime"])
    universe["instrument"] = universe["instrument"].astype(str).str.strip()
    if universe.duplicated(required, keep=False).any():
        raise ValueError("Combination universe contains duplicate (datetime, instrument) rows.")
    return universe.sort_values(required, kind="mergesort").reset_index(drop=True)


def normalize_label_panel(label_df: pd.DataFrame, *, target_col: str) -> pd.DataFrame:
    if label_df.empty:
        raise ValueError("RankIC label panel is empty.")
    required = ["datetime", "instrument", target_col]
    missing = [column for column in required if column not in label_df.columns]
    if missing:
        raise ValueError(f"RankIC label panel missing required columns: {missing}")
    labels = label_df[required].copy()
    labels["datetime"] = pd.to_datetime(labels["datetime"])
    labels["instrument"] = labels["instrument"].astype(str).str.strip()
    labels[target_col] = pd.to_numeric(labels[target_col], errors="coerce")
    if labels.duplicated(["datetime", "instrument"], keep=False).any():
        raise ValueError("RankIC label panel contains duplicate (datetime, instrument) rows.")
    return labels.sort_values(["datetime", "instrument"], kind="mergesort").reset_index(drop=True)


def _first_valid_date(panel: pd.DataFrame) -> str | None:
    valid = panel.loc[panel["factor_value"].notna(), "datetime"]
    return pd.Timestamp(valid.min()).isoformat() if not valid.empty else None


def component_series(frame: pd.DataFrame, *, factor_id: str) -> pd.Series:
    if frame.empty:
        raise ValueError(f"Factor component {factor_id!r} is empty.")
    value_column = "factor_value" if "factor_value" in frame.columns else "value"
    required = ["datetime", "instrument", value_column]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Factor component {factor_id!r} missing columns: {missing}")
    work = frame[required].copy()
    work["datetime"] = pd.to_datetime(work["datetime"])
    work["instrument"] = work["instrument"].astype(str).str.strip()
    if work.duplicated(["datetime", "instrument"], keep=False).any():
        raise ValueError(
            f"Factor component {factor_id!r} contains duplicate (datetime, instrument) rows."
        )
    work[value_column] = pd.to_numeric(work[value_column], errors="coerce")
    return work.set_index(["datetime", "instrument"])[value_column].sort_index()


__all__ = [
    "FactorCombinationResult",
    "FactorComponent",
    "build_equal_weight_factor",
    "build_rolling_ic_weighted_factor",
    "build_rolling_rankic_weighted_factor",
    "component_series",
    "normalize_label_panel",
    "normalize_universe",
]
