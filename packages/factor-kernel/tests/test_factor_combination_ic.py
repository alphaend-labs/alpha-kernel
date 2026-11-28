from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.factors import (
    FactorComponent,
    build_rolling_ic_weighted_factor,
    build_rolling_rankic_weighted_factor,
)
from factor_kernel.metrics import compute_daily_correlation

DATES = pd.date_range("2024-01-02", periods=6, freq="B")
INSTRUMENTS = ["AAA", "BBB", "CCC", "DDD"]


def _universe() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"datetime": date, "instrument": instrument}
            for date in DATES
            for instrument in INSTRUMENTS
        ]
    )


def _component(factor_id: str, values: list[float]) -> FactorComponent:
    frame = _universe()
    frame["factor_value"] = values * len(DATES)
    return FactorComponent(factor_id, factor_id.upper(), frame)


def _labels(*, reverse_third_day: bool = True) -> pd.DataFrame:
    frame = _universe()
    values: list[float] = []
    for position in range(len(DATES)):
        if position == 2 and reverse_third_day:
            values.extend([4.0, 3.0, 2.0, 1.0])
        else:
            values.extend([1.0, 2.0, 3.0, 4.0])
    frame["label_1d"] = values
    return frame


def _build(*, reverse_third_day: bool = True):
    return build_rolling_ic_weighted_factor(
        [
            _component("convex", [1.0, 2.0, 4.0, 8.0]),
            _component("inverse", [8.0, 4.0, 2.0, 1.0]),
        ],
        _universe(),
        _labels(reverse_third_day=reverse_third_day),
        rolling_window=2,
        min_periods=2,
        label_availability_lag=2,
        min_cross_section_observations=4,
    )


def test_rolling_ic_uses_pearson_and_l1_normalizes_weights() -> None:
    result = _build()
    history = result.weight_history
    assert history is not None
    day_four = history[history["signal_date"] == DATES[3]].set_index("factor_id")

    expected_ic = np.corrcoef([1.0, 2.0, 4.0, 8.0], [1.0, 2.0, 3.0, 4.0])[0, 1]
    assert day_four.loc["convex", "raw_weight"] == pytest.approx(expected_ic)
    assert day_four.loc["inverse", "raw_weight"] == pytest.approx(-expected_ic)
    assert day_four.loc["convex", "normalized_weight"] == pytest.approx(0.5)
    assert day_four.loc["inverse", "normalized_weight"] == pytest.approx(-0.5)
    assert day_four["normalized_weight"].abs().sum() == pytest.approx(1.0)
    assert day_four.loc["convex", "ic_observations"] == 2
    assert pd.Timestamp(day_four.loc["convex", "latest_eligible_ic_date"]) == DATES[1]
    assert result.diagnostics["method"] == "rolling_ic"
    assert result.diagnostics["correlation_method"] == "pearson"


def test_rolling_ic_does_not_use_unrealized_labels() -> None:
    reversed_result = _build(reverse_third_day=True)
    positive_result = _build(reverse_third_day=False)
    first = reversed_result.weight_history
    second = positive_result.weight_history
    assert first is not None and second is not None

    day_four_first = first[first["signal_date"] == DATES[3]]["normalized_weight"].tolist()
    day_four_second = second[second["signal_date"] == DATES[3]]["normalized_weight"].tolist()
    assert day_four_first == pytest.approx(day_four_second)

    day_five_first = first[first["signal_date"] == DATES[4]].set_index("factor_id")[
        "normalized_weight"
    ]
    day_five_second = second[second["signal_date"] == DATES[4]].set_index("factor_id")[
        "normalized_weight"
    ]
    assert day_five_first.to_dict() == pytest.approx({"convex": 0.0, "inverse": 0.0})
    assert day_five_second.to_dict() == pytest.approx({"convex": 0.5, "inverse": -0.5})


def test_rolling_ic_differs_from_rankic_for_nonlinear_cross_section() -> None:
    component = _component("convex", [1.0, 2.0, 4.0, 8.0])
    options = {
        "rolling_window": 2,
        "min_periods": 2,
        "label_availability_lag": 2,
        "min_cross_section_observations": 4,
    }
    ic_result = build_rolling_ic_weighted_factor(
        [component], _universe(), _labels(reverse_third_day=False), **options
    )
    rankic_result = build_rolling_rankic_weighted_factor(
        [component], _universe(), _labels(reverse_third_day=False), **options
    )
    assert ic_result.weight_history is not None
    assert rankic_result.weight_history is not None
    ic_weight = ic_result.weight_history.loc[3, "raw_weight"]
    rankic_weight = rankic_result.weight_history.loc[3, "raw_weight"]
    assert ic_weight < rankic_weight
    assert rankic_weight == pytest.approx(1.0)


def test_daily_pearson_is_pairwise_valid_and_rejects_constant_cross_sections() -> None:
    index = pd.MultiIndex.from_product([DATES[:2], INSTRUMENTS], names=["datetime", "instrument"])
    values = pd.Series([1.0, 2.0, np.nan, 4.0, 1.0, 1.0, 1.0, 1.0], index=index)
    targets = pd.Series([2.0, 4.0, 9.0, 8.0, 1.0, 2.0, 3.0, 4.0], index=index)
    dates = pd.Series(index.get_level_values("datetime"), index=index)

    result = compute_daily_correlation(
        values, targets, dates=dates, method="pearson", min_observations=3
    )

    assert result.loc[DATES[0]] == pytest.approx(1.0)
    assert pd.isna(result.loc[DATES[1]])
