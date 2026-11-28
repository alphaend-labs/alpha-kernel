from __future__ import annotations

import numpy as np
import pandas as pd

from factor_kernel.factors.factor_combination import FactorComponent
from factor_kernel.factors.factor_matrix import build_factor_matrix


def test_factor_matrix_preserves_missing_mask_after_cross_sectional_rank() -> None:
    dates = pd.to_datetime(["2022-01-04", "2022-01-05"])
    universe = pd.DataFrame(
        [(date, stock) for date in dates for stock in ["A", "B", "C"]],
        columns=["datetime", "instrument"],
    )
    labels = universe.copy()
    labels["label_1d"] = [0.1, 0.2, 0.3, -0.1, 0.0, 0.1]
    factor = universe.copy()
    factor["factor_value"] = [1.0, np.nan, 3.0, 2.0, 1.0, 3.0]

    result = build_factor_matrix(
        [FactorComponent("1", "factor", factor)],
        universe,
        labels,
    )

    assert result.values.dtype == np.float32
    assert np.isnan(result.values[1, 0])
    assert np.isfinite(result.values[[0, 2, 3, 4, 5], 0]).all()
    assert result.coverage[0] == 5 / 6
    assert np.isfinite(result.target).all()


def test_factor_matrix_target_transform_is_date_local() -> None:
    dates = pd.to_datetime(["2022-01-04", "2022-01-05"])
    universe = pd.DataFrame(
        [(date, stock) for date in dates for stock in ["A", "B", "C"]],
        columns=["datetime", "instrument"],
    )
    labels = universe.copy()
    labels["label_1d"] = [1.0, 2.0, 3.0, 100.0, 200.0, 300.0]
    factor = universe.copy()
    factor["factor_value"] = np.arange(6, dtype=float)

    result = build_factor_matrix(
        [FactorComponent("1", "factor", factor)],
        universe,
        labels,
        target_transform="qlib_cs_rank",
    )

    np.testing.assert_allclose(result.target[:3], result.target[3:])
