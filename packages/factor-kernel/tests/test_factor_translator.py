from __future__ import annotations

import pytest

from factor_kernel.factors import translate_expression, translate_to_qlib_expression


def test_translate_ts_operators_to_qlib() -> None:
    raw = "TS_MEAN((ABS(2*$close - $high - $low) + ABS($open - DELAY($close, 1))) / $close, 20)"

    translated = translate_to_qlib_expression(raw)

    assert "Mean(" in translated
    assert "Abs(" in translated
    assert "Ref(" in translated
    assert "TS_MEAN" not in translated


def test_translate_elementwise_max_and_min() -> None:
    raw = "MAX($open / DELAY($close, 1) - 1, 0) - MIN($close / $open - 1, 0)"

    translated = translate_to_qlib_expression(raw)

    assert "Greater(" in translated
    assert "Less(" in translated
    assert "If(Gt(" not in translated
    assert "If(Lt(" not in translated


def test_translate_numeric_canonical_extremes_as_elementwise() -> None:
    assert translate_to_qlib_expression("MAX($close, 2)") == "Greater($close, 2)"
    assert translate_to_qlib_expression("MIN($close, 2)") == "Less($close, 2)"


def test_translate_lowers_legacy_arithmetic_aliases_to_symbols() -> None:
    translated = translate_to_qlib_expression("DIVIDE($close, MULTIPLY($open, INV($volume)))")

    assert "DIVIDE" not in translated
    assert "MULTIPLY" not in translated
    assert "INV" not in translated
    assert "/" in translated
    assert "*" in translated


def test_translate_lowers_logical_aliases_to_qlib_logical_calls() -> None:
    translated = translate_to_qlib_expression("$close > $open & $volume > 0")

    assert translated == "And($close > $open, $volume > 0)"
    assert "&&" not in translated
    assert "||" not in translated


def test_translate_lowers_nested_function_style_syntax_to_qlib() -> None:
    translated = translate_to_qlib_expression(
        "WHERE(AND(GT($close, $open), NE($close, 2)), ADD($close, $open), SUBTRACT($close, $open))"
    )

    assert translated.startswith("If(")
    assert "And(" in translated
    assert all(
        f"{name}(" not in translated for name in ("WHERE", "AND", "GT", "NE", "ADD", "SUBTRACT")
    )


def test_translate_lowers_unary_not_to_qlib_not_call() -> None:
    translated = translate_to_qlib_expression("!($close > $open) && $volume > 0")

    assert translated == "And(Not(($close > $open)), $volume > 0)"
    assert "!" not in translated


def test_translate_lowers_sqrt_to_builtin_qlib_power() -> None:
    translated = translate_to_qlib_expression("SQRT(ABS($close - $open))")

    assert translated == "Power((Abs($close - $open)), 0.5)"
    assert "Sqrt" not in translated


def test_translate_lowers_unary_minus_over_arithmetic_subtree() -> None:
    translated = translate_to_qlib_expression("-($close - $open)")

    assert translated == "(0 - (($close - $open)))"


def test_translate_normalizes_zero_lag_before_qlib_lowering() -> None:
    assert translate_to_qlib_expression("DELAY($close, 0)") == "($close)"
    assert translate_to_qlib_expression("DELTA($close, 0)") == "(($close) - ($close))"


@pytest.mark.parametrize(
    "expression",
    ["DELAY($close, -1)", "TS_PCTCHANGE($close, -1)", "TS_PCTCHANGE_ZERO_FILL($close, -1)"],
)
def test_translate_rejects_negative_lag_before_qlib_lowering(expression: str) -> None:
    translated = translate_expression(expression)

    assert translated.execution_plan.status == "unsupported"
    assert translated.execution_plan.root.reason_code == "invalid_operator_argument"
    assert translated.qlib_expression is None


def test_translate_ts_zscore_preserves_zero_variance_as_missing() -> None:
    translated = translate_to_qlib_expression("TS_ZSCORE($close, 20)")

    assert "Std(($close), 20)" in translated
    assert "1e-12" not in translated


def test_translate_log1p_to_qlib_log_rewrite() -> None:
    translated = translate_to_qlib_expression("LOG1P($volume)")

    assert translated == "Log(($volume) + 1)"
    assert "LOG1P" not in translated


def test_translate_marks_median_mad_as_local_compatibility() -> None:
    translated = translate_expression("TS_MAD_MEDIAN($close, 5)")

    assert translated.qlib_expression is None
    assert translated.execution_plan.status == "hybrid"


def test_translate_distinguishes_canonical_and_biased_ts_skew() -> None:
    canonical = translate_expression("TS_SKEW($close, 60)")
    biased = translate_expression("TS_SKEW_BIASED($close, 60)")

    assert canonical.qlib_expression == "Skew($close, 60)"
    assert biased.qlib_expression is None
    assert biased.execution_plan.status == "hybrid"


def test_translate_distinguishes_canonical_and_biased_ts_kurt() -> None:
    canonical = translate_expression("TS_KURT($close, 60)")
    biased = translate_expression("TS_KURT_BIASED($close, 60)")

    assert canonical.qlib_expression == "Kurt($close, 60)"
    assert biased.qlib_expression is None
    assert biased.execution_plan.status == "hybrid"


def test_pyqlib_kurt_accepts_the_registry_minimum_window() -> None:
    """Fail CI if a pyqlib upgrade changes the executable 3/4 boundary."""
    from qlib.data.ops import Feature, Kurt

    operator = Kurt(Feature("close"), 4)

    assert operator.N == 4


def test_translate_marks_exponential_decay_wma_as_local_compatibility() -> None:
    translated = translate_expression("WMA_EXP_DECAY($close, 5, 0.9)")

    assert translated.qlib_expression is None
    assert translated.execution_plan.status == "hybrid"


def test_translate_rejects_numeric_unary_not() -> None:
    translated = translate_expression("!$close")

    assert translated.execution_plan.status == "unsupported"
    assert translated.execution_plan.root.reason_code == "operand_type_not_boolean"
    assert translated.qlib_expression is None


def test_translate_preserves_window_extremes() -> None:
    assert translate_to_qlib_expression("TS_MAX($return, 60)") == (
        "Max(($close / Ref($close, 1) - 1), 60)"
    )
    assert translate_to_qlib_expression("TS_MIN($return, 20)") == (
        "Min(($close / Ref($close, 1) - 1), 20)"
    )


@pytest.mark.parametrize(
    "raw,needle",
    [
        ("TS_CORR($volume, DELAY($volume, 1), 60)", "Corr($volume, Ref($volume, 1), 60)"),
        (
            "TS_COVARIANCE($return, DELAY($return, 1), 20)",
            "Cov(($close / Ref($close, 1) - 1), Ref(($close / Ref($close, 1) - 1), 1), 20)",
        ),
        ("TS_RANK($volume, 20)", "Rank($volume, 20)"),
        ("TS_MAD($volume, 20)", "Mad($volume, 20)"),
        ("TS_PCTCHANGE($close, 20)", "Ref(($close), 20) - 1"),
        ("TS_ZSCORE($return, 20)", "Std((($close / Ref($close, 1) - 1)), 20)"),
        ("TS_MEDIAN($volume, 10)", "Quantile($volume, 10, 0.5)"),
        (
            "COUNT($volume > TS_MEAN($volume, 20), 5)",
            "Sum((If(($volume > Mean($volume, 20)), (1), (0))), 5)",
        ),
        ("EXP(MAX($return, 0))", "Power(2.718281828459045"),
        ("EXP(MAX($return, 0))", "Greater(($close / Ref($close, 1) - 1), 0)"),
        ("-TS_MEAN($return, 5)", "0 - (Mean(($close / Ref($close, 1) - 1), 5))"),
    ],
)
def test_translate_common_patterns(raw: str, needle: str) -> None:
    translated = translate_to_qlib_expression(raw)
    assert needle in translated


def test_translate_preserves_scientific_notation_literals() -> None:
    translated = translate_to_qlib_expression("$close / ($volume + 1e-8)")

    assert "1e-8" in translated


def test_translate_marks_zero_fill_pct_change_as_local_compatibility() -> None:
    translated = translate_expression("TS_PCTCHANGE_ZERO_FILL($close, 5)")

    assert translated.qlib_expression is None
    assert translated.execution_plan.status == "hybrid"


def test_translate_expression_returns_analysis() -> None:
    translated = translate_expression("RANK(TS_ZSCORE($close, 20))")

    assert translated.analysis.support_status == "supported"
    assert translated.analysis.operators == ["RANK", "TS_ZSCORE"]
    assert translated.execution_plan.status == "hybrid"
    assert translated.qlib_expression is None


def test_translate_to_qlib_expression_rejects_hybrid_root() -> None:
    with pytest.raises(ValueError, match="not directly executable"):
        translate_to_qlib_expression("RANK(TS_MEAN($close, 20))")


def test_translate_ternary_expression_to_qlib_if() -> None:
    raw = (
        "(TS_CORR($volume, DELAY($volume, 1), 20) > "
        "TS_MEDIAN(TS_CORR($volume, DELAY($volume, 1), 20), 60)) "
        "? (DELTA($close, 20) / (DELAY($close, 20) + 1e-8)) : 0"
    )

    translated = translate_to_qlib_expression(raw)

    assert translated.startswith("If(")
    assert "?" not in translated
    assert " : " not in translated
    assert "Corr($volume, Ref($volume, 1), 20)" in translated
    assert "Quantile(Corr($volume, Ref($volume, 1), 20), 60, 0.5)" in translated


def test_translate_nested_function_and_ternary_forms() -> None:
    """Nested calls and a logical-and ternary must parse to completion.

    Both forms once raised RecursionError in the recursive-descent parser (internal #93).
    """
    assert translate_to_qlib_expression("SQRT(ABS($close - $open))") == (
        "Power((Abs($close - $open)), 0.5)"
    )

    translated = translate_expression(
        "(($close > $open) && ($volume > TS_MEAN($volume, 20))) ? (RANK($close)) : (ZSCORE($close))"
    )

    assert translated.execution_plan.status == "hybrid"
    assert translated.qlib_expression is None


def test_translate_rejects_bad_rewrite_arity() -> None:
    with pytest.raises(ValueError, match="TS_PCTCHANGE"):
        translate_to_qlib_expression("TS_PCTCHANGE($close)")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ADV($volume, 20)", "Mean($volume, 20)"),
        ("RETURNS($close)", "((($close) / Ref($close, 1)) - 1)"),
        (
            "SIGNED_POWER($close, 2)",
            "(Sign($close) * Power(Abs($close), 2))",
        ),
        ("IF($close > 0, $close, 0)", "(If(($close > 0), ($close), (0)))"),
    ],
)
def test_translate_operators_added_from_static_registry(raw: str, expected: str) -> None:
    assert translate_to_qlib_expression(raw) == expected


@pytest.mark.parametrize("operator", ["TS_ARGMAX", "TS_ARGMIN"])
def test_translate_keeps_arg_position_operators_on_local_semantics(operator: str) -> None:
    translated = translate_expression(f"{operator}($close, 20)")

    assert translated.qlib_expression is None
    assert translated.execution_plan.status == "hybrid"
    with pytest.raises(ValueError, match="not directly executable"):
        translate_to_qlib_expression(f"{operator}($close, 20)")


def test_translate_rejects_registered_custom_operator_before_qlib() -> None:
    with pytest.raises(ValueError, match="CUM_SUM"):
        translate_to_qlib_expression("CUM_SUM($close)")


def test_translate_rejects_unknown_operator_before_qlib() -> None:
    with pytest.raises(ValueError, match="MISSING_OP"):
        translate_to_qlib_expression("MISSING_OP($close)")
