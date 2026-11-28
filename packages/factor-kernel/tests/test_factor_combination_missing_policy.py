from __future__ import annotations

import pandas as pd
import pytest

from factor_kernel.factors import FactorComponent, build_equal_weight_factor


def test_missing_component_contributes_neutral_score_with_fixed_denominator() -> None:
    universe = pd.DataFrame(
        {
            "datetime": ["2024-01-01"] * 3,
            "instrument": ["AAA", "BBB", "CCC"],
        }
    )
    complete = universe.assign(factor_value=[1.0, 2.0, 3.0])
    sparse = universe.assign(factor_value=[None, 2.0, 3.0])

    result = build_equal_weight_factor(
        [
            FactorComponent("complete", "Complete", complete),
            FactorComponent("sparse", "Sparse", sparse),
        ],
        universe,
    )

    # AAA receives half of the complete component's score. The missing sparse
    # component contributes exactly zero instead of changing AAA's denominator.
    assert result.panel.loc[0, "factor_value"] == pytest.approx(-0.5766666667 / 2.0)
    assert result.panel.loc[0, "available_component_count"] == 1
    assert result.component_weights == {"complete": 0.5, "sparse": 0.5}
