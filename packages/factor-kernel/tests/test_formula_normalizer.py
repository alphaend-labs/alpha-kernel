from __future__ import annotations

from factor_kernel.data.formula_normalizer import (
    MISSING_VALUE_POLICY,
    normalize_factor_formula,
    validate_operator_alias_targets,
)


def test_qlib_formula_uses_canonical_fields_and_operator_names() -> None:
    normalized = normalize_factor_formula(
        {"factor_id": "alpha158_001"},
        factor_set="alpha158",
        source_formula="Mean(Ref($close, 1) / $close, 5)",
    )

    assert normalized.expression == "TS_MEAN(DELAY($close, 1)/$close, 5)"
    assert normalized.operators == ["DELAY", "TS_MEAN"]
    assert normalized.fields == ["close"]
    assert normalized.status == "normalized"


def test_worldquant_formula_normalizes_fields_operators_and_industry_level() -> None:
    normalized = normalize_factor_formula(
        {"factor_id": "wq101_058"},
        factor_set="wq101",
        source_formula=(
            "-Ts_Rank(decay_linear(correlation(IndNeutralize(vwap, "
            "IndClass.sector), adv20, 4), 8), 6)"
        ),
    )

    assert normalized.expression == (
        "-TS_RANK(DECAY_LINEAR(TS_CORR(INDUSTRY_NEUTRALIZE($vwap, "
        "$industry_sector), ADV($volume, 20), 4), 8), 6)"
    )
    assert normalized.fields == ["industry_sector", "volume", "vwap"]
    assert normalized.status == "normalized"


def test_wq_formula_lowers_power_and_rounds_only_window_literals() -> None:
    normalized = normalize_factor_formula(
        {"factor_id": "wq101_demo"},
        factor_set="wq101",
        source_formula=("rank((vwap-ts_min(vwap,16.1219))^0.5)+Ts_Rank(close*0.728317,5.50322)"),
    )

    assert normalized.expression == (
        "RANK(POW(($vwap-TS_MIN($vwap, 16)), 0.5))+TS_RANK($close*0.728317, 6)"
    )
    assert normalized.status == "normalized"


def test_gtja_formula_normalizes_dolphindb_arithmetic_and_typo() -> None:
    normalized = normalize_factor_formula(
        {"factor_id": "gtja191_demo", "implemented": True},
        factor_set="gtja191",
        source_formula="SUM(((CLOSE-LOW)./(HIGH-LOW).*VOLUME),6)+DELAT(VWAP,1)",
    )

    assert normalized.expression == (
        "TS_SUM((($close-$low)/($high-$low)*$volume), 6)+DELTA($vwap, 1)"
    )
    assert normalized.status == "normalized"


def test_gtja_formula_fixes_argument_defaults_and_sequence_order() -> None:
    normalized = normalize_factor_formula(
        {"factor_id": "gtja191_116", "implemented": True},
        factor_set="gtja191",
        source_formula="REGBETA(CLOSE/DELAY(CLOSE),SEQUENCE,20)",
    )

    assert normalized.expression == ("REGRESSION_BETA($close/DELAY($close, 1), SEQUENCE(20), 20)")
    assert normalized.status == "normalized"


def test_gtja_two_argument_sequence_regression_lowers_to_existing_primitive() -> None:
    normalized = normalize_factor_formula(
        {"factor_id": "gtja191_021", "implemented": True},
        factor_set="gtja191",
        source_formula="REGBETA(MEAN(CLOSE,6),SEQUENCE(6))",
    )

    assert normalized.expression == "REGRESSION_BETA_SEQUENCE(TS_MEAN($close, 6), 6, 6)"
    assert normalized.status == "normalized"


def test_alpha_aliases_target_canonical_runnable_operators() -> None:
    normalized = normalize_factor_formula(
        {"factor_id": "gtja191_aliases"},
        factor_set="gtja191",
        source_formula=(
            "rank($close) + rowrank($open) + pow($close, 2) + "
            "sumac($close, 3) + regresi($close, $open, 3)"
        ),
    )

    assert normalized.expression == (
        "RANK($close)+RANK($open)+POW($close, 2)+TS_SUM($close, 3)+REGRESI($close, $open, 3)"
    )
    assert normalized.operators == ["POW", "RANK", "REGRESI", "TS_SUM"]
    assert normalized.status == "normalized"


def test_formula_operator_alias_registry_is_self_consistent() -> None:
    validate_operator_alias_targets()


def test_talib_formula_orders_inputs_parameters_then_explicit_output() -> None:
    normalized = normalize_factor_formula(
        {
            "factor_id": "talib_001",
            "talib_name": "BBANDS",
            "input_names": {"price": "close"},
            "parameters": {"timeperiod": 5, "nbdevup": 2.0, "nbdevdn": 2.0},
            "output_name": "upperband",
        },
        factor_set="talib",
        source_formula="talib.BBANDS(..., output='upperband')",
    )

    assert normalized.expression == (
        'TALIB("BBANDS", inputs=[$close], nbdevdn=2.0, nbdevup=2.0, '
        'timeperiod=5, output="upperband")'
    )
    assert normalized.operators == ["TALIB"]
    assert normalized.fields == ["close"]


def test_missing_value_policy_is_backend_neutral_and_explicit() -> None:
    assert MISSING_VALUE_POLICY == {
        "input_missing": "propagate",
        "arithmetic_missing": "propagate",
        "division_by_zero": "nan",
        "non_finite_output": "coerce_to_nan",
        "rolling_min_periods": 1,
        "cross_sectional_missing": "exclude_then_restore_nan",
        "condition_missing": "two_valued_false",
        "panel_alignment": "outer_union",
        "final_missing": "preserve_nan",
    }
