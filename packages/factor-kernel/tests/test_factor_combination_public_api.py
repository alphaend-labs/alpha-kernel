from __future__ import annotations

import pytest

import factor_kernel.factors.factor_combination as combination_module
from factor_kernel import factors


@pytest.mark.parametrize(
    "name",
    [
        "FactorMatrix",
        "build_factor_matrix",
        "transform_cross_sectional_target",
        "DateWalkForwardSplit",
        "LassoPreprocessor",
        "LassoSelectionResult",
        "SparseLinearModel",
        "fit_lasso_preprocessor",
        "fit_lasso_with_walk_forward",
        "TreeFeaturePreprocessor",
        "XGBoostFactorModel",
        "XGBoostSelectionResult",
        "fit_tree_preprocessor",
        "fit_xgboost_with_walk_forward",
        "component_series",
        "normalize_label_panel",
        "normalize_universe",
        "qlib_cs_rank_norm",
    ],
)
def test_factor_combination_api_is_exported_from_package(name: str) -> None:
    assert name in factors.__all__
    assert getattr(factors, name) is not None


def test_factor_combination_uses_canonical_rank_normalizer() -> None:
    assert combination_module.qlib_cs_rank_norm is factors.qlib_cs_rank_norm
