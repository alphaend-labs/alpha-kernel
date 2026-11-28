"""The ``factor_kernel.api`` export list is the compatibility promise (internal #427)."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import pytest

import factor_kernel.api as fk
from factor_kernel.factors.expr.field_frame import field_frame_evaluator
from factor_kernel.factors.specs import FactorRunSpec

pytestmark = pytest.mark.spec("SPEC-0019")

# Changing this list is changing the public API: do it on purpose.
PUBLIC_NAMES = {
    "__version__",
    "DEFAULT_OPERATOR_REGISTRY",
    "KERNEL_CAPABILITIES_SCHEMA",
    "capabilities_fingerprint_of",
    "get_kernel_capabilities",
    "registry_fingerprint",
    "ExecutionPlan",
    "build_execution_plan",
    "CANONICAL_DAILY_V1",
    "FactorBatchEvaluationResult",
    "FactorEvaluationPolicy",
    "FactorEvaluationResult",
    "FactorRunSpec",
    "FactorSpec",
    "QlibExpressionEvaluator",
    "evaluate_factor_batch",
    "field_frame_evaluator",
    "init_qlib",
    "NeutralizationSpec",
    "build_prediction_frame_from_factor",
    "compute_daily_rankic",
    "exposure_panel_digest",
    "neutralize_factor_matrix",
    "summarize_rankic",
    "DailyBacktestRequest",
    "DailyBacktestResult",
    "DailyExecutionSpec",
    "MarketDataSpec",
    "PORTFOLIO_V1_BACKEND",
    "QLIB_DAILY_BACKEND",
    "TopkDropoutStrategySpec",
    "normalize_score_artifact",
    "run_daily_backtest",
    "scope_score_frame",
    "score_hash",
}

_TESTS = Path(__file__).parent


def test_export_list_is_pinned() -> None:
    assert len(fk.__all__) == len(set(fk.__all__))
    assert set(fk.__all__) == PUBLIC_NAMES
    for name in fk.__all__:
        assert getattr(fk, name) is not None, name
    namespace: dict = {}
    exec("from factor_kernel.api import *", namespace)
    assert set(namespace) - {"__builtins__"} == PUBLIC_NAMES


def test_no_private_name_is_exported() -> None:
    assert not [name for name in fk.__all__ if name.startswith("_") and name != "__version__"]


def test_closed_loop_test_imports_only_the_facade() -> None:
    # The acceptance test is the quickstart's proof: it may not reach past
    # the facade into module paths that carry no compatibility promise.
    tree = ast.parse((_TESTS / "test_public_api_closed_loop.py").read_text(encoding="utf-8"))
    kernel_imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            kernel_imports |= {a.name for a in node.names if a.name.startswith("factor_kernel")}
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("factor_kernel"):
            kernel_imports.add(node.module)
    assert kernel_imports == {"factor_kernel.api"}


def _market() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-04"],
            "instrument": ["SH600000", "SZ000001", "SH600000", "SH600000"],
            "$close": [10.0, 20.0, 10.5, 11.0],
            "volume": [1.0, 2.0, 3.0, 4.0],
        }
    )


def _spec(start: str, end: str) -> FactorRunSpec:
    return FactorRunSpec(provider_uri="unused", market="x", start_time=start, end_time=end)


def test_field_frame_evaluator_serves_leaves_within_the_window() -> None:
    evaluate = field_frame_evaluator(_market())
    close = evaluate("$close", _spec("2024-01-03", "2024-01-04"))
    assert list(close.columns) == ["datetime", "instrument", "value"]
    assert close["value"].tolist() == [10.5, 11.0]
    # Bare and ``$``-prefixed column names both serve the field.
    assert evaluate(" $VOLUME ", _spec("2024-01-02", "2024-01-02"))["value"].tolist() == [1.0, 2.0]


def test_field_frame_evaluator_refuses_what_it_cannot_answer() -> None:
    evaluate = field_frame_evaluator(_market())
    with pytest.raises(ValueError, match="requires_qlib_expression_engine"):
        evaluate("Mean($close, 5)", _spec("2024-01-02", "2024-01-04"))
    with pytest.raises(KeyError, match=r"\$open"):
        evaluate("$open", _spec("2024-01-02", "2024-01-04"))
    with pytest.raises(ValueError, match="duplicate"):
        field_frame_evaluator(pd.concat([_market(), _market()]))
    with pytest.raises(ValueError, match=r"both name field \$close"):
        field_frame_evaluator(_market().assign(close=1.0))
    with pytest.raises(ValueError, match=r"both name field \$volume"):
        field_frame_evaluator(_market().assign(Volume=1.0))
    with pytest.raises(ValueError, match="key columns"):
        field_frame_evaluator(_market().drop(columns="instrument"))
