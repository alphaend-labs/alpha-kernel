from __future__ import annotations

import pandas as pd
import pytest

from factor_kernel.factors import (
    FactorComponent,
    build_rolling_rankic_weighted_factor,
)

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


def _component(factor_id: str, daily_values: list[float]) -> FactorComponent:
    frame = _universe()
    frame["factor_value"] = daily_values * len(DATES)
    return FactorComponent(factor_id, factor_id.upper(), frame)


def _labels(*, third_day_reversed: bool = True) -> pd.DataFrame:
    frame = _universe()
    targets: list[float] = []
    for position, _date in enumerate(DATES):
        if position == 2 and third_day_reversed:
            targets.extend([4.0, 3.0, 2.0, 1.0])
        else:
            targets.extend([1.0, 2.0, 3.0, 4.0])
    frame["label_1d"] = targets
    return frame


def _build(*, third_day_reversed: bool = True):
    return build_rolling_rankic_weighted_factor(
        [
            _component("up", [1.0, 2.0, 3.0, 4.0]),
            _component("down", [4.0, 3.0, 2.0, 1.0]),
        ],
        _universe(),
        _labels(third_day_reversed=third_day_reversed),
        rolling_window=2,
        min_periods=2,
        label_availability_lag=2,
        min_cross_section_observations=4,
    )


def test_rolling_rankic_weights_are_lagged_and_l1_normalized() -> None:
    result = _build()
    history = result.weight_history
    assert history is not None

    day_four = history[history["signal_date"] == DATES[3]].set_index("factor_id")
    assert day_four.loc["up", "raw_weight"] == pytest.approx(1.0)
    assert day_four.loc["down", "raw_weight"] == pytest.approx(-1.0)
    assert day_four.loc["up", "normalized_weight"] == pytest.approx(0.5)
    assert day_four.loc["down", "normalized_weight"] == pytest.approx(-0.5)
    assert day_four["normalized_weight"].abs().sum() == pytest.approx(1.0)
    assert pd.Timestamp(day_four.loc["up", "latest_eligible_rankic_date"]) == DATES[1]
    assert day_four.loc["up", "rankic_observations"] == 2


def test_rolling_rankic_does_not_use_unrealized_label() -> None:
    reversed_day_three = _build(third_day_reversed=True)
    positive_day_three = _build(third_day_reversed=False)
    first_history = reversed_day_three.weight_history
    second_history = positive_day_three.weight_history
    assert first_history is not None and second_history is not None

    # Changing day-three labels cannot affect day-four weights: day four may
    # use only RankIC observations through day two when availability_lag=2.
    day_four_first = first_history[first_history["signal_date"] == DATES[3]][
        "normalized_weight"
    ].tolist()
    day_four_second = second_history[second_history["signal_date"] == DATES[3]][
        "normalized_weight"
    ].tolist()
    assert day_four_first == pytest.approx(day_four_second)

    # The changed observation becomes eligible on day five.
    day_five_first = first_history[first_history["signal_date"] == DATES[4]].set_index("factor_id")[
        "normalized_weight"
    ]
    day_five_second = second_history[second_history["signal_date"] == DATES[4]].set_index(
        "factor_id"
    )["normalized_weight"]
    assert day_five_first.to_dict() == pytest.approx({"up": 0.0, "down": 0.0})
    assert day_five_second.to_dict() == pytest.approx({"up": 0.5, "down": -0.5})


def test_negative_rankic_reverses_factor_and_cold_start_is_missing() -> None:
    result = _build()
    panel = result.panel

    cold_start = panel[panel["datetime"] < DATES[3]]
    assert cold_start["factor_value"].isna().all()
    assert (cold_start["active_weight_count"] == 0).all()

    day_four = panel[panel["datetime"] == DATES[3]].sort_values("instrument")
    assert day_four["active_weight_count"].tolist() == [2, 2, 2, 2]
    assert day_four["factor_value"].is_monotonic_increasing
    assert result.diagnostics["first_active_date"] == DATES[3].isoformat()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"rolling_window": 0}, "rolling_window"),
        ({"rolling_window": 2, "min_periods": 3}, "min_periods"),
        ({"label_availability_lag": 0}, "label_availability_lag"),
        ({"min_cross_section_observations": 1}, "min_cross_section_observations"),
        ({"weight_clip": 0.0}, "weight_clip"),
    ],
)
def test_rolling_rankic_rejects_invalid_configuration(
    kwargs: dict[str, int | float], message: str
) -> None:
    options: dict[str, int | float] = {"min_cross_section_observations": 4}
    options.update(kwargs)
    with pytest.raises(ValueError, match=message):
        build_rolling_rankic_weighted_factor(
            [_component("up", [1.0, 2.0, 3.0, 4.0])],
            _universe(),
            _labels(),
            **options,
        )
