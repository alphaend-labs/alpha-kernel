"""Build auditable wide factor matrices for supervised factor combinations."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .eval.signal import qlib_cs_rank_norm
from .factor_combination import (
    FactorComponent,
    component_series,
    normalize_label_panel,
    normalize_universe,
)


@dataclass(frozen=True)
class FactorMatrix:
    """A market-keyed factor matrix with missing values deliberately retained."""

    keys: pd.DataFrame
    values: np.ndarray
    target: np.ndarray
    factor_ids: tuple[str, ...]
    factor_names: tuple[str, ...]
    coverage: np.ndarray
    target_col: str
    target_transform: str

    def __post_init__(self) -> None:
        rows, columns = self.values.shape
        if rows != len(self.keys) or rows != len(self.target):
            raise ValueError("FactorMatrix keys, values, and target must have the same row count.")
        if columns != len(self.factor_ids) or columns != len(self.factor_names):
            raise ValueError("FactorMatrix metadata must match the number of value columns.")
        if self.coverage.shape != (columns,):
            raise ValueError("FactorMatrix coverage must contain one value per factor.")


def build_factor_matrix(
    components: Iterable[FactorComponent],
    universe_df: pd.DataFrame,
    label_df: pd.DataFrame,
    *,
    target_col: str = "label_1d",
    normalization: str = "qlib_cs_rank",
    target_transform: str = "qlib_cs_rank",
) -> FactorMatrix:
    """Materialize normalized component values on a common market universe.

    Missing component observations remain ``NaN`` in ``values``. The model
    preprocessor later applies its model-specific missing-value policy after
    estimating feature eligibility from training rows only. Missing-value
    policy intentionally is not part of this matrix-building contract.
    """
    normalized_method = str(normalization).strip().lower()
    if normalized_method != "qlib_cs_rank":
        raise ValueError("normalization currently only supports 'qlib_cs_rank'.")
    universe = normalize_universe(universe_df)
    labels = normalize_label_panel(label_df, target_col=target_col)
    index = pd.MultiIndex.from_frame(universe[["datetime", "instrument"]])
    dates = pd.Series(universe["datetime"].to_numpy(), index=index)
    target = labels.set_index(["datetime", "instrument"])[target_col].reindex(index)
    transformed_target = transform_cross_sectional_target(
        target,
        dates=dates,
        method=target_transform,
    )

    columns: list[np.ndarray] = []
    factor_ids: list[str] = []
    factor_names: list[str] = []
    coverage: list[float] = []
    seen_ids: set[str] = set()
    for component in components:
        factor_id = str(component.factor_id).strip()
        if not factor_id:
            raise ValueError("Factor component has an empty factor_id.")
        if factor_id in seen_ids:
            raise ValueError(f"Duplicate factor component id: {factor_id!r}.")
        seen_ids.add(factor_id)

        raw = component_series(component.frame, factor_id=factor_id).reindex(index)
        present = raw.notna()
        normalized = qlib_cs_rank_norm(raw, dates=dates).where(present)
        columns.append(normalized.to_numpy(dtype=np.float32))
        factor_ids.append(factor_id)
        factor_names.append(str(component.factor_name))
        coverage.append(float(present.mean()))

    if not columns:
        raise ValueError("At least one factor component is required.")
    values = np.column_stack(columns).astype(np.float32, copy=False)
    return FactorMatrix(
        keys=universe,
        values=values,
        target=transformed_target.to_numpy(dtype=np.float64),
        factor_ids=tuple(factor_ids),
        factor_names=tuple(factor_names),
        coverage=np.asarray(coverage, dtype=np.float64),
        target_col=str(target_col),
        target_transform=str(target_transform).strip().lower(),
    )


def transform_cross_sectional_target(
    target: pd.Series,
    *,
    dates: pd.Series,
    method: str,
) -> pd.Series:
    """Transform a forward-return target without mixing information across dates."""
    normalized = str(method).strip().lower()
    numeric = pd.to_numeric(target, errors="coerce")
    if not numeric.index.equals(dates.index):
        raise ValueError("Target values and dates must have identical indices.")
    if normalized == "raw_return":
        return numeric.astype(np.float64)
    if normalized == "qlib_cs_rank":
        # Target NaNs must not participate in the ranking operation.
        return (
            numeric.groupby(dates, sort=False).rank(pct=True, method="average").sub(0.5).mul(3.46)
        )
    if normalized == "cs_zscore":
        grouped = numeric.groupby(dates, sort=False)
        mean = grouped.transform("mean")
        std = grouped.transform("std")
        return ((numeric - mean) / std).where(std > 1.0e-12)
    raise ValueError("target_transform must be 'qlib_cs_rank', 'cs_zscore', or 'raw_return'.")


__all__ = ["FactorMatrix", "build_factor_matrix", "transform_cross_sectional_target"]
