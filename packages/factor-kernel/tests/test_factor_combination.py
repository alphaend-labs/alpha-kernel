from __future__ import annotations

import pandas as pd
import pytest

from factor_kernel.factors.factor_combination import FactorComponent, build_equal_weight_factor


def _universe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": ["2024-01-01"] * 3 + ["2024-01-02"] * 3,
            "instrument": ["AAA", "BBB", "CCC"] * 2,
        }
    )


def _component(factor_id: str, values: list[float | None]) -> FactorComponent:
    frame = _universe().copy()
    frame["factor_value"] = values
    return FactorComponent(factor_id, factor_id.upper(), frame)


def test_equal_weight_combination_is_scale_invariant() -> None:
    result = build_equal_weight_factor(
        [
            _component("small", [1.0, 2.0, 3.0, 3.0, 2.0, 1.0]),
            _component("large", [100.0, 200.0, 300.0, 300.0, 200.0, 100.0]),
        ],
        _universe(),
    )

    assert result.component_weights == {"small": 0.5, "large": 0.5}
    assert result.panel["factor_value"].tolist() == pytest.approx(
        [-0.5766666667, 0.5766666667, 1.73, 1.73, 0.5766666667, -0.5766666667]
    )
    assert result.panel["available_component_count"].tolist() == [2] * 6


def test_equal_weight_combination_cancels_opposite_rankings() -> None:
    result = build_equal_weight_factor(
        [
            _component("up", [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]),
            _component("down", [3.0, 2.0, 1.0, 3.0, 2.0, 1.0]),
        ],
        _universe(),
    )

    for _, daily in result.panel.groupby("datetime"):
        assert float(daily["factor_value"].max() - daily["factor_value"].min()) < 1.0e-12


def test_equal_weight_combination_keeps_fixed_weights_for_missing_values() -> None:
    result = build_equal_weight_factor(
        [
            _component("complete", [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]),
            _component("sparse", [None, 2.0, 3.0, None, 2.0, 3.0]),
        ],
        _universe(),
    )

    assert result.component_weights == {"complete": 0.5, "sparse": 0.5}
    assert result.panel["available_component_count"].tolist() == [1, 2, 2, 1, 2, 2]
    assert result.diagnostics["mean_available_components"] == pytest.approx(5.0 / 3.0)


def test_equal_weight_combination_applies_minimum_coverage_gate() -> None:
    result = build_equal_weight_factor(
        [
            _component("complete", [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]),
            _component("sparse", [None, 2.0, 3.0, None, 2.0, 3.0]),
        ],
        _universe(),
        min_available_components=2,
    )

    assert result.panel["factor_value"].isna().tolist() == [True, False, False] * 2
    assert result.diagnostics["num_output_rows"] == 4


def test_equal_weight_combination_rejects_duplicate_component_ids() -> None:
    with pytest.raises(ValueError, match="Duplicate factor component"):
        build_equal_weight_factor(
            [
                _component("same", [1.0] * 6),
                _component("same", [2.0] * 6),
            ],
            _universe(),
        )
