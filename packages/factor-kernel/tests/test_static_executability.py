from __future__ import annotations

from typing import Any

from factor_kernel.data.static_executability import (
    check_factor_executability,
    summarize_executability,
)


def _factor(
    expression: str,
    *,
    source_key: str = "alpha158",
    fields: list[str] | None = None,
    output: dict[str, Any] | None = None,
    canonicalization_issues: list[str] | None = None,
    source_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "factor_id": "demo_001",
        "source_key": source_key,
        "canonical_formula": expression,
        "input_fields": fields or ["close"],
        "canonicalization_issues": canonicalization_issues or [],
        "source_metadata": source_metadata or {},
        "output": output
        or {
            "column": "demo_001",
            "source_column": "demo",
            "selector": "demo",
            "is_multi_output": False,
            "sibling_outputs": ["demo"],
        },
    }


def test_qlib_factor_is_directly_executable() -> None:
    result = check_factor_executability(_factor("TS_MEAN($close, 20)"))

    assert result["classification"] == "direct_executable"
    assert result["classification_label"] == "直接可执行"
    assert result["checks"] == {
        "structure_valid": True,
        "fields_valid": True,
        "operators_supported": True,
        "parameters_valid": True,
        "variables_valid": True,
        "output_valid": True,
    }


def test_source_dialect_and_fractional_window_require_syntax_rewrite() -> None:
    result = check_factor_executability(
        _factor(
            "TS_CORR($close, $volume, 4.25)",
            source_key="wq101",
            fields=["close", "volume"],
        )
    )

    assert result["classification"] == "syntax_rewrite_required"
    assert result["issues"] == [
        {
            "code": "argument_fractional_window",
            "severity": "rewrite",
            "operator": "TS_CORR",
            "position": 3,
            "actual": "4.25",
        }
    ]


def test_external_field_or_cross_section_operator_requires_custom_implementation() -> None:
    result = check_factor_executability(
        _factor(
            "INDUSTRY_NEUTRALIZE($close, $industry)",
            source_key="wq101",
            fields=["close", "industry"],
        )
    )

    assert result["classification"] == "custom_implementation_required"
    assert result["fields"]["external"] == ["industry"]
    assert result["operators"]["custom"] == ["INDUSTRY_NEUTRALIZE"]


def test_bad_arity_tuple_and_unknown_variable_are_unparseable() -> None:
    bad_arity = check_factor_executability(_factor("TS_MEAN($close)"))
    tuple_result = check_factor_executability(_factor("($close, $open)", fields=["close", "open"]))
    variable = check_factor_executability(_factor("TS_MEAN(x, 20)"))
    assignment = check_factor_executability(_factor("x=$close"))

    assert bad_arity["classification"] == "unparseable"
    assert bad_arity["issues"][0]["code"] == "argument_count"
    assert tuple_result["classification"] == "unparseable"
    assert tuple_result["issues"][0]["code"] == "tuple_expression"
    assert variable["classification"] == "unparseable"
    assert variable["issues"][0] == {
        "code": "unknown_variable",
        "severity": "error",
        "variable": "x",
    }
    assert assignment["classification"] == "unparseable"
    assert assignment["issues"][0]["code"] == "intermediate_assignment"


def test_talib_multi_output_selector_is_checked() -> None:
    output = {
        "column": "demo_001",
        "source_column": "upperband",
        "selector": "BBANDS.upperband",
        "is_multi_output": True,
        "sibling_outputs": ["upperband", "middleband", "lowerband"],
    }
    valid = check_factor_executability(
        _factor(
            'TALIB("BBANDS", inputs=[$close], timeperiod=5, output="upperband")',
            source_key="talib",
            output=output,
            source_metadata={"parameters": {"timeperiod": 5}},
        )
    )
    invalid = check_factor_executability(
        _factor(
            'TALIB("BBANDS", inputs=[$close], timeperiod=5, output="lowerband")',
            source_key="talib",
            output=output,
            source_metadata={"parameters": {"timeperiod": 5}},
        )
    )

    assert valid["classification"] == "custom_implementation_required"
    assert valid["checks"]["output_valid"] is True
    assert invalid["classification"] == "unparseable"
    assert invalid["checks"]["output_valid"] is False


def test_summary_has_all_four_stable_buckets() -> None:
    factors = []
    for source, expression in (
        ("alpha158", "$close"),
        ("gtja191", "$close"),
        ("wq101", "CUM_SUM($close)"),
        ("gtja191", "TS_MEAN($close)"),
    ):
        factor = _factor(expression, source_key=source)
        factor["static_executability"] = check_factor_executability(factor)
        factors.append(factor)

    summary = summarize_executability(factors)

    assert summary["counts"] == {
        "direct_executable": 1,
        "syntax_rewrite_required": 1,
        "custom_implementation_required": 1,
        "unparseable": 1,
    }


def test_translator_only_qlib_operator_is_classified_from_shared_registry() -> None:
    result = check_factor_executability(_factor("SQRT($close)"))

    assert result["classification"] == "direct_executable"
    assert result["operators"]["unknown"] == []
