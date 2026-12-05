from __future__ import annotations

from dataclasses import replace

import pytest

from factor_kernel.factors import (
    DEFAULT_OPERATOR_REGISTRY,
    SOURCE_CALL_SYNTAX_ALIASES,
    SOURCE_CONTEXTUAL_CALL_OPERATORS,
    FactorSpec,
    OperatorRegistry,
    OperatorSpec,
    RecursiveMissingSemantics,
    RollingDropMissingSemantics,
    analyze_factor_support_batch,
    analyze_operator_usage,
    audit_operator_missing_semantics,
)


def test_source_call_syntax_aliases_are_public_and_complete() -> None:
    assert SOURCE_CALL_SYNTAX_ALIASES == frozenset(
        {
            "ADD",
            "SUB",
            "SUBTRACT",
            "MUL",
            "MULTIPLY",
            "DIV",
            "DIVIDE",
            "GT",
            "LT",
            "GE",
            "LE",
            "EQ",
            "NE",
            "AND",
            "OR",
            "WHERE",
        }
    )


def test_source_contextual_call_operators_are_public_and_derived() -> None:
    assert SOURCE_CONTEXTUAL_CALL_OPERATORS == frozenset({"SEQUENCE"})


def test_analyze_operator_usage_extracts_fields_and_supported_ops() -> None:
    analysis = analyze_operator_usage(
        "RANK(TS_MEAN($close, 5) - DELAY($open, 1) / ($volume + 1e-8))"
    )

    assert analysis.fields == ["$close", "$open", "$volume"]
    assert analysis.operators == ["DELAY", "RANK", "TS_MEAN"]
    assert analysis.support_status == "supported"
    assert analysis.unsupported_operators == []


@pytest.mark.parametrize(
    "expression_language",
    ["canonical", "alphaend_formula/v1", "alphaloop"],
)
def test_analyze_operator_usage_normalizes_function_style_syntax(
    expression_language: str,
) -> None:
    analysis = analyze_operator_usage(
        "WHERE(GT(ADD($close, $open), 0), MULTIPLY($close, 2), DIVIDE($open, 2))",
        expression_language=expression_language,
    )

    assert analysis.support_status == "supported"
    assert analysis.unknown_operators == []
    assert analysis.operators == []
    assert "WHERE(" not in analysis.expression
    assert "?" in analysis.expression


def test_analyze_operator_usage_reports_composite_and_unknown_ops() -> None:
    composite = analyze_operator_usage("RANK(SUMIF($return, 20, $return > 0))")
    unknown = analyze_operator_usage("CUSTOM_OP($close, 5)")

    assert composite.support_status == "supported"
    assert composite.planned_operators == []
    assert composite.operators == ["RANK", "SUMIF"]
    assert unknown.support_status == "unknown_operator"
    assert unknown.unknown_operators == ["CUSTOM_OP"]


def test_analyze_operator_usage_tracks_known_native_gaps() -> None:
    analysis = analyze_operator_usage("PERCENTILE($return, 0.05, 60) + SEQUENCE(20)")

    assert analysis.support_status == "planned_operator"
    assert analysis.planned_operators == ["SEQUENCE"]
    assert analysis.unknown_operators == []
    assert "PERCENTILE" in analysis.operators


def test_analyze_operator_usage_routes_runnable_time_series_ops() -> None:
    analysis = analyze_operator_usage(
        "TS_COVARIANCE($return, DELAY($return, 1), 20) + "
        "TS_SKEW($return, 60) + TS_KURT($return, 60) + "
        "TS_ARGMAX($close, 20) + HIGHDAY($high, 20)"
    )

    assert analysis.support_status == "supported"
    assert analysis.operators == [
        "DELAY",
        "HIGHDAY",
        "TS_ARGMAX",
        "TS_COVARIANCE",
        "TS_KURT",
        "TS_SKEW",
    ]
    assert analysis.planned_operators == []


def test_runnable_operators_resolve_under_observation_continuity() -> None:
    from factor_kernel.factors.expr.execution_plan import runnable_operator_runtime_gaps

    assert runnable_operator_runtime_gaps() == ()


def test_runtime_guard_reports_unmaterialized_operator() -> None:
    from factor_kernel.factors.expr.execution_plan import runnable_operator_runtime_gaps

    cumulative = replace(DEFAULT_OPERATOR_REGISTRY.require("CUM_SUM"), support_level="native")

    assert runnable_operator_runtime_gaps(OperatorRegistry([cumulative])) == ("CUM_SUM",)


def test_runtime_guard_resolves_rewrite_through_its_canonical_dependencies() -> None:
    from factor_kernel.factors.expr.execution_plan import runnable_operator_runtime_gaps

    adv = DEFAULT_OPERATOR_REGISTRY.require("ADV")
    ts_mean = DEFAULT_OPERATOR_REGISTRY.require("TS_MEAN")

    assert runnable_operator_runtime_gaps(OperatorRegistry([adv, ts_mean])) == ()


def test_remaining_aggregate_operator_specs_are_runnable_and_explicit() -> None:
    expected = {
        "KURT": ("pandas_post", 1, 1),
        "KURT_BIASED": ("pandas_post", 1, 1),
        "MEDIAN": ("pandas_post", 1, 1),
        "SCALE": ("pandas_post", 1, 2),
        "CS_SCALE": ("pandas_post", 1, 2),
        "PROD": ("native", 2, 2),
        "TS_PRODUCT": ("native", 2, 2),
    }

    for name, (support_level, min_args, max_args) in expected.items():
        spec = DEFAULT_OPERATOR_REGISTRY.require(name)
        assert spec.is_runnable
        assert (spec.support_level, spec.min_args, spec.max_args) == (
            support_level,
            min_args,
            max_args,
        )

    assert DEFAULT_OPERATOR_REGISTRY.require("PROD").canonical_lowering_expression == (
        "TS_PRODUCT($0, $1)"
    )


def test_issue93_regression_operators_are_runnable_but_sequence_stays_contextual() -> None:
    for name in ("REGBETA", "REGRESI", "REGRESSION_BETA", "REGRESSION_BETA_SEQUENCE"):
        assert DEFAULT_OPERATOR_REGISTRY.is_runnable(name), name
    assert DEFAULT_OPERATOR_REGISTRY.is_runnable("REGRESSION_RESIDUAL_SEQUENCE")
    assert DEFAULT_OPERATOR_REGISTRY.require("SEQUENCE").support_level == "planned"


def test_preplanning_rewrites_compile_from_operator_spec_expressions() -> None:
    templates = {
        name: spec.canonical_lowering
        for name, spec in DEFAULT_OPERATOR_REGISTRY.items()
        if spec.lower_before_planning
    }

    assert {
        name: DEFAULT_OPERATOR_REGISTRY.require(name).canonical_lowering_expression
        for name in templates
    } == {
        "ADV": "TS_MEAN($0, $1)",
        "BB_LOWER": "TS_MEAN($0, $1) - TS_STD($0, $1)",
        "BB_MIDDLE": "TS_MEAN($0, $1)",
        "BB_UPPER": "TS_MEAN($0, $1) + TS_STD($0, $1)",
        "COUNT": "TS_SUM(IF($0, 1, 0), $1)",
        "DECAYLINEAR": "DECAY_LINEAR($0, $1)",
        "FILTER": "$0 * $1",
        "HIGHDAY": "TS_ARGMAX($0, $1) + 1",
        "HIGH_DAY": "TS_ARGMAX($0, $1) + 1",
        "IF": "IF($0, $1, $2)",
        "INV": "1 / $0",
        "LOWDAY": "TS_ARGMIN($0, $1) + 1",
        "LOW_DAY": "TS_ARGMIN($0, $1) + 1",
        "MACD": "EMA($0, $1) - EMA($0, $2)",
        "PERCENTILE": "TS_QUANTILE($0, $2, $1)",
        "PROD": "TS_PRODUCT($0, $1)",
        "REGBETA": "REGRESSION_BETA($0, $1, $2)",
        "RETURNS": "($0 / DELAY($0, 1)) - 1",
        "RSI": (
            "IF((RMA(MAX(DELTA($0, 1), 0), $1) + "
            "RMA(MAX(0 - DELTA($0, 1), 0), $1)) == 0, 0, "
            "(100 * RMA(MAX(DELTA($0, 1), 0), $1)) / "
            "(RMA(MAX(DELTA($0, 1), 0), $1) + "
            "RMA(MAX(0 - DELTA($0, 1), 0), $1)))"
        ),
        "RSI_EMA_SPAN": (
            "(100 * EMA(MAX(DELTA($0, 1), 0), $1)) / "
            "(EMA(MAX(DELTA($0, 1), 0), $1) + "
            "EMA(MAX(0 - DELTA($0, 1), 0), $1))"
        ),
        "SIGNED_POWER": "SIGN($0) * POW(ABS($0), $1)",
        "SUMAC": "TS_SUM($0, $1)",
        "SUMIF": "TS_SUM($0 * $2, $1)",
    }
    assert all(template is not None for template in templates.values())
    assert all(DEFAULT_OPERATOR_REGISTRY.require(name).execution == "rewrite" for name in templates)
    assert all(
        template.argument_indexes == frozenset(range(template.arity))
        for template in templates.values()
        if template is not None
    )
    serialized_count = DEFAULT_OPERATOR_REGISTRY.require("COUNT").to_dict()
    assert serialized_count["lower_before_planning"] is True
    assert serialized_count["canonical_lowering_expression"] == "TS_SUM(IF($0, 1, 0), $1)"
    assert serialized_count["canonical_lowering"]["operator"] == "TS_SUM"


def test_preplanning_rewrite_compiles_the_spec_expression_generically() -> None:
    from factor_kernel.factors.expr.normalizer import rewrite_canonical_expression
    from factor_kernel.factors.specs import compile_canonical_rewrite_templates

    registry = OperatorRegistry(
        compile_canonical_rewrite_templates(
            [
                OperatorSpec(
                    "FUTURE_REWRITE",
                    "rewrite",
                    None,
                    "unary",
                    "native",
                    canonical_lowering_expression="IF($0 == 0, 0, ABS($0))",
                )
            ]
        )
    )

    assert (
        rewrite_canonical_expression("FUTURE_REWRITE($close)", registry=registry)
        == "(((($close) == 0)) ? (0) : (ABS($close)))"
    )


def test_analyze_factor_support_batch_counts_unsupported_ops() -> None:
    specs = [
        FactorSpec("factor_001", "ok", "RANK(TS_MEAN($close, 5))"),
        FactorSpec("factor_002", "composite", "RANK(SUMIF($volume, 10, $return > 0))"),
        FactorSpec("factor_003", "bad", "CUM_SUM($close)"),
    ]

    report = analyze_factor_support_batch(specs)

    assert report.total_factors == 3
    assert report.supported_factors == 2
    assert report.unsupported_factors == 1
    assert report.operator_counts["RANK"] == 2
    assert report.unsupported_operator_counts == {"CUM_SUM": 1}
    assert report.by_factor[0].support_status == "supported"


def test_static_executability_uses_the_authoritative_registry() -> None:
    from factor_kernel.data.static_executability import OPERATOR_SIGNATURES
    from factor_kernel.factors import DEFAULT_OPERATOR_REGISTRY

    assert set(OPERATOR_SIGNATURES) == set(DEFAULT_OPERATOR_REGISTRY.to_dict())
    assert all(
        OPERATOR_SIGNATURES[name] is spec for name, spec in DEFAULT_OPERATOR_REGISTRY.items()
    )
    assert DEFAULT_OPERATOR_REGISTRY.require("COUNT").execution == "rewrite"
    assert DEFAULT_OPERATOR_REGISTRY.require("INDUSTRY_NEUTRALIZE").execution == "custom"


def test_operator_registry_exposes_complete_prompt_metadata() -> None:
    from factor_kernel.factors import DEFAULT_OPERATOR_REGISTRY

    specs = [spec for _, spec in DEFAULT_OPERATOR_REGISTRY.items()]

    assert specs
    assert all(spec.scope for spec in specs)
    assert all(spec.description for spec in specs)
    assert all(spec.argument_kinds for spec in specs)

    rank = DEFAULT_OPERATOR_REGISTRY.require("RANK")
    assert rank.scope == "cross_sectional"
    assert rank.argument_kinds == ("series",)

    ts_mean = DEFAULT_OPERATOR_REGISTRY.require("TS_MEAN")
    assert ts_mean.scope == "time_series"
    assert ts_mean.description == "Rolling simple mean."
    assert ts_mean.argument_kinds == ("series", "window")
    assert ts_mean.window_semantics == "rolling"
    assert ts_mean.min_window is None

    filter_operator = DEFAULT_OPERATOR_REGISTRY.require("FILTER")
    assert filter_operator.description == (
        "Multiply by a condition mask, setting finite values to zero where false."
    )
    sumac = DEFAULT_OPERATOR_REGISTRY.require("SUMAC")
    assert sumac.description == "Rolling sum alias for TS_SUM."

    macd = DEFAULT_OPERATOR_REGISTRY.require("MACD")
    assert macd.scope == "time_series"
    assert macd.argument_kinds == ("series", "window", "window")
    assert macd.window_semantics == "recursive"
    rma = DEFAULT_OPERATOR_REGISTRY.require("RMA")
    assert rma.support_level == "native"
    assert rma.min_window == 2
    assert rma.argument_kinds == ("series", "window")
    assert rma.window_semantics == "recursive"
    assert rma.description == (
        "Wilder moving average seeded by the first full-window arithmetic mean in run history, then alpha = 1/n."
    )
    rsi = DEFAULT_OPERATOR_REGISTRY.require("RSI")
    assert rsi.support_level == "native"
    assert rsi.min_window == 2
    assert rsi.scope == "time_series"
    assert rsi.argument_kinds == ("series", "window")
    assert rsi.description == "Classic Wilder RSI with initial window means and alpha = 1/n."
    assert rsi.window_semantics == "recursive"
    rsi_ema_span = DEFAULT_OPERATOR_REGISTRY.require("RSI_EMA_SPAN")
    assert rsi_ema_span.support_level == "native"
    assert rsi_ema_span.scope == "time_series"
    assert rsi_ema_span.argument_kinds == ("series", "window")
    assert rsi_ema_span.description == (
        "AlphaLoop-compatible RSI from adjusted span-based EMA gain/loss means (alpha = 2/(n+1)), retaining the recursive value across source gaps."
    )
    assert rsi_ema_span.window_semantics == "recursive"

    assert DEFAULT_OPERATOR_REGISTRY.require("DELAY").window_semantics == "lag"

    ts_skew = DEFAULT_OPERATOR_REGISTRY.require("TS_SKEW")
    assert ts_skew.min_window == 3
    assert DEFAULT_OPERATOR_REGISTRY.require("TS_SKEW_BIASED").min_window == 3
    assert DEFAULT_OPERATOR_REGISTRY.require("TS_KURT").min_window == 4
    assert DEFAULT_OPERATOR_REGISTRY.require("TS_KURT_BIASED").min_window == 4

    for name in ("TS_ARGMAX", "TS_ARGMIN", "HIGHDAY", "LOWDAY", "HIGH_DAY", "LOW_DAY"):
        spec = DEFAULT_OPERATOR_REGISTRY.require(name)
        assert spec.is_runnable
        assert spec.argument_kinds == ("series", "window")
        assert spec.window_semantics == "rolling"

    assert DEFAULT_OPERATOR_REGISTRY.require("TS_ARGMAX").backend == "pandas"
    assert DEFAULT_OPERATOR_REGISTRY.require("TS_ARGMAX").qlib_name is None

    for name in ("INV", "FLOOR"):
        spec = DEFAULT_OPERATOR_REGISTRY.require(name)
        assert spec.is_runnable
        assert spec.scope == "elementwise"
        assert spec.argument_kinds == ("series",)
        assert spec.window_semantics == "none"

    assert DEFAULT_OPERATOR_REGISTRY.require("INV").lower_before_planning
    assert DEFAULT_OPERATOR_REGISTRY.require("FLOOR").backend == "pandas"

    serialized = DEFAULT_OPERATOR_REGISTRY.to_dict()["TS_MEAN"]
    assert serialized["scope"] == ts_mean.scope
    assert serialized["description"] == ts_mean.description
    assert serialized["window_semantics"] == "rolling"
    assert serialized["min_window"] is None
    assert DEFAULT_OPERATOR_REGISTRY.to_dict()["TS_SKEW"]["min_window"] == 3


def test_temporal_primitives_have_a_complete_missing_semantics_contract() -> None:
    audit_operator_missing_semantics(DEFAULT_OPERATOR_REGISTRY)

    rolling = DEFAULT_OPERATOR_REGISTRY.resolve_missing_semantics("TS_MEAN")
    assert rolling == RollingDropMissingSemantics(
        clock="factual_rows",
        output="emit_reduction",
    )
    assert DEFAULT_OPERATOR_REGISTRY.resolve_missing_semantics("TS_RANK") == replace(
        rolling,
        output="require_current",
    )
    assert DEFAULT_OPERATOR_REGISTRY.resolve_missing_semantics(
        "TS_MAD_MEDIAN"
    ) == RollingDropMissingSemantics(
        clock="factual_rows",
        output="emit_reduction",
    )

    assert DEFAULT_OPERATOR_REGISTRY.resolve_missing_semantics("RMA") == RecursiveMissingSemantics(
        transition="hold",
        output="mask",
        eligibility="rolling_valid",
    )
    assert DEFAULT_OPERATOR_REGISTRY.resolve_missing_semantics(
        "SMA_EWM_ADJUSTED"
    ) == RecursiveMissingSemantics(
        transition="decay",
        output="emit_state",
        eligibility="cumulative_valid",
    )


@pytest.mark.parametrize(
    ("alias", "source"),
    [
        ("MEAN", "TS_MEAN"),
        ("STD", "TS_STD"),
        ("VAR", "TS_VAR"),
        ("SUM", "TS_SUM"),
        ("WMA_EXP_DECAY_0P9", "WMA_EXP_DECAY"),
    ],
)
def test_primitive_aliases_inherit_one_missing_semantics_declaration(
    alias: str,
    source: str,
) -> None:
    alias_spec = DEFAULT_OPERATOR_REGISTRY.require(alias)

    assert alias_spec.missing_semantics is None
    assert alias_spec.missing_semantics_source == source
    assert (
        DEFAULT_OPERATOR_REGISTRY.resolve_missing_semantics(alias)
        is DEFAULT_OPERATOR_REGISTRY.require(source).missing_semantics
    )


@pytest.mark.parametrize("name", ["ADV", "BB_UPPER", "DECAYLINEAR", "MACD", "RSI", "RSI_EMA_SPAN"])
def test_lowered_dags_do_not_duplicate_primitive_missing_semantics(name: str) -> None:
    spec = DEFAULT_OPERATOR_REGISTRY.require(name)

    assert spec.lower_before_planning
    assert spec.missing_semantics is None
    assert spec.missing_semantics_source is None
    assert DEFAULT_OPERATOR_REGISTRY.resolve_missing_semantics(name) is None


def test_missing_semantics_are_serialized_as_a_tagged_contract() -> None:
    direct = DEFAULT_OPERATOR_REGISTRY.to_dict()["TS_MEAN"]
    inherited = DEFAULT_OPERATOR_REGISTRY.to_dict()["MEAN"]

    assert direct["missing_semantics"] == {
        "model": "rolling",
        "clock": "factual_rows",
        "members": "drop_missing",
        "output": "emit_reduction",
    }
    assert direct["missing_semantics_source"] is None
    assert DEFAULT_OPERATOR_REGISTRY.to_dict()["TS_MAD_MEDIAN"]["missing_semantics"] == {
        "model": "rolling",
        "clock": "factual_rows",
        "members": "drop_missing",
        "output": "emit_reduction",
    }
    assert inherited["missing_semantics"] is None
    assert inherited["missing_semantics_source"] == "TS_MEAN"


def test_missing_semantics_audit_rejects_an_unowned_temporal_primitive() -> None:
    registry = OperatorRegistry(
        [
            OperatorSpec(
                "BROKEN",
                "custom",
                None,
                "binary",
                "native",
                window_semantics="rolling",
            )
        ]
    )

    with pytest.raises(RuntimeError, match="has no missing-semantics contract"):
        audit_operator_missing_semantics(registry)


def test_missing_semantics_audit_rejects_a_model_mismatch() -> None:
    registry = OperatorRegistry(
        [
            OperatorSpec(
                "BROKEN",
                "custom",
                None,
                "binary",
                "native",
                window_semantics="rolling",
                missing_semantics=RecursiveMissingSemantics(
                    transition="hold",
                    output="mask",
                    eligibility="rolling_valid",
                ),
            )
        ]
    )

    with pytest.raises(RuntimeError, match="declares non-rolling missing semantics"):
        audit_operator_missing_semantics(registry)


def test_missing_semantics_rejects_ambiguous_ownership() -> None:
    with pytest.raises(ValueError, match="cannot declare and inherit"):
        OperatorSpec(
            "BROKEN",
            "custom",
            None,
            "binary",
            "native",
            window_semantics="rolling",
            missing_semantics=RollingDropMissingSemantics(
                clock="factual_rows",
                output="emit_reduction",
            ),
            missing_semantics_source="TS_MEAN",
        )


@pytest.mark.parametrize("source", ["UNKNOWN", "SELF"])
def test_missing_semantics_audit_reports_invalid_inheritance(source: str) -> None:
    registry = OperatorRegistry(
        [
            OperatorSpec(
                "SELF",
                "custom",
                None,
                "binary",
                "native",
                window_semantics="rolling",
                missing_semantics_source=source,
            )
        ]
    )

    with pytest.raises(RuntimeError, match="invalid missing-semantics source"):
        audit_operator_missing_semantics(registry)


@pytest.mark.parametrize(
    "declaration",
    [
        lambda: RollingDropMissingSemantics("calendar_rows", "emit_reduction"),
        lambda: RollingDropMissingSemantics("factual_rows", "carry_current"),
        lambda: RecursiveMissingSemantics("reset", "mask", "rolling_valid"),
        lambda: RecursiveMissingSemantics("hold", "carry", "rolling_valid"),
        lambda: RecursiveMissingSemantics("hold", "mask", "window_length"),
    ],
)
def test_missing_semantics_reject_unknown_contract_values(declaration) -> None:
    with pytest.raises(ValueError):
        declaration()


def test_operator_side_tables_cover_exactly_the_registry() -> None:
    """Guard against drift between the three operator-name-keyed structures.

    ``_with_signature`` already raises if a registry operator lacks a signature or
    prompt metadata (registry ⊆ both). This asserts the reverse too, so an orphan or
    typo'd key in either side table (a name absent from the registry) fails CI rather
    than sitting as dead metadata.
    """
    from factor_kernel.factors import DEFAULT_OPERATOR_REGISTRY
    from factor_kernel.factors.expr.operators import (
        _CANONICAL_SIGNATURES,
        _OPERATOR_PROMPT_METADATA,
        _WINDOW_SEMANTICS,
    )

    registry_names = {name for name, _ in DEFAULT_OPERATOR_REGISTRY.items()}

    assert set(_CANONICAL_SIGNATURES) == registry_names
    assert set(_OPERATOR_PROMPT_METADATA) == registry_names
    assert set(_WINDOW_SEMANTICS) == registry_names


@pytest.mark.parametrize("name", ["DECAY_LINEAR", "DECAYLINEAR"])
def test_linear_decay_spellings_are_declared_runnable(name: str) -> None:
    spec = DEFAULT_OPERATOR_REGISTRY.require(name)

    assert spec.is_runnable
    assert spec.support_level == "native"
    assert spec.argument_kinds == ("series", "window")
    assert spec.window_semantics == "rolling"
    assert spec.scope == "time_series"

    if name == "DECAYLINEAR":
        assert spec.canonical_lowering_expression == "DECAY_LINEAR($0, $1)"
    else:
        assert spec.backend == "custom"


@pytest.mark.parametrize(
    ("name", "backend", "support_level"),
    [("SMA", "custom", "native"), ("SMA_EWM_ADJUSTED", "pandas", "pandas_post")],
)
def test_smoothed_moving_average_operators_are_declared_runnable(
    name: str,
    backend: str,
    support_level: str,
) -> None:
    spec = DEFAULT_OPERATOR_REGISTRY.require(name)

    assert spec.support_level == support_level
    assert spec.backend == backend
    assert spec.is_runnable
    assert (spec.min_args, spec.max_args) == (3, 3)
    assert spec.argument_kinds == ("series", "window", "smoothing_numerator")
    assert spec.window_semantics == "recursive"
    assert spec.scope == "time_series"


@pytest.mark.parametrize(
    ("name", "expected_fragment"),
    [
        ("SMA", "seeded by the first observed value (unadjusted, adjust=False)"),
        (
            "SMA_EWM_ADJUSTED",
            "adjusted weights (adjust=True), cumulative min-periods, and pandas gap emission",
        ),
    ],
)
def test_smoothing_operator_descriptions_state_the_implemented_convention(
    name: str,
    expected_fragment: str,
) -> None:
    """The registry description reaches the LLM prompt, so it must not drift.

    An operator whose prompt text describes a different seeding convention than
    the kernel implements will make callers generate or read the wrong formula.
    """
    description = DEFAULT_OPERATOR_REGISTRY.require(name).description

    assert expected_fragment in description
    assert "full-window arithmetic mean" not in description
