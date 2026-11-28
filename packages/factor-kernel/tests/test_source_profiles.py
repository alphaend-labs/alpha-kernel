from __future__ import annotations

import json
import sys

import pandas as pd
import pytest

from factor_kernel.factors import (
    ALPHALOOP_FUNCTION_LIB_V1,
    FactorRunSpec,
    FactorSpec,
    SourceProfile,
    SourceProfileCallMapping,
    SourceProfileDeclaration,
    apply_source_profile,
    build_execution_plan,
    build_operator_plan,
    evaluate_factor_expression,
    resolve_bundle_source_profile,
    resolve_factor_spec_execution_context,
    resolve_source_profile,
    source_profile_declaration,
    translate_expression,
)


def test_alphaloop_source_profile_rewrites_only_exact_nested_call_shapes() -> None:
    applied = apply_source_profile(
        "TS_MAD(LOG($close), 20) + WMA($volume, 5) + STD($return) + TS_STD($return, 5)",
        source_profile="alphaloop_function_lib_v1",
    )

    assert applied.profiled_expression == (
        "TS_MAD_MEDIAN(LOG1P($close), 20) + WMA_EXP_DECAY_0P9($volume, 5) + "
        "CS_STD_SAMPLE($return) + TS_STD($return, 5)"
    )
    assert applied.applied_mappings == (
        "LOG/1->LOG1P",
        "TS_MAD/2->TS_MAD_MEDIAN",
        "WMA/2->WMA_EXP_DECAY_0P9",
        "STD/1->CS_STD_SAMPLE",
    )


def test_alphaloop_latest_v1_revision_maps_ts_skew_to_explicit_biased_variant() -> None:
    applied = apply_source_profile(
        "TS_SKEW($close, 20) + TS_STD($close, 20)",
        source_profile="alphaloop_function_lib_v1",
    )
    plan = build_execution_plan("TS_SKEW($close, 20)", source_profile="alphaloop_function_lib_v1")

    assert applied.profiled_expression == "TS_SKEW_BIASED($close, 20) + TS_STD($close, 20)"
    assert applied.applied_mappings == ("TS_SKEW/2->TS_SKEW_BIASED",)
    assert applied.source_profile_version == "1"
    assert applied.source_profile_fingerprint == ALPHALOOP_FUNCTION_LIB_V1.fingerprint
    assert plan.normalized_expression == "TS_SKEW_BIASED($close, 20)"
    assert plan.evaluation_status == "ready"


def test_alphaloop_latest_v1_revision_maps_cross_sectional_skew_to_biased_variant() -> None:
    applied = apply_source_profile(
        "SKEW($return) + TS_SKEW($return, 20)",
        source_profile="alphaloop_function_lib_v1",
    )
    plan = build_execution_plan("SKEW($return)", source_profile="alphaloop_function_lib_v1")

    assert applied.profiled_expression == ("SKEW_BIASED($return) + TS_SKEW_BIASED($return, 20)")
    assert applied.applied_mappings == (
        "SKEW/1->SKEW_BIASED",
        "TS_SKEW/2->TS_SKEW_BIASED",
    )
    assert plan.normalized_expression == "SKEW_BIASED($return)"
    assert plan.evaluation_status == "ready"


def test_alphaloop_latest_v1_revision_maps_ts_kurt_to_explicit_biased_variant() -> None:
    applied = apply_source_profile(
        "TS_KURT($close, 20) + TS_VAR($close, 20)",
        source_profile="alphaloop_function_lib_v1",
    )
    plan = build_execution_plan("TS_KURT($close, 20)", source_profile="alphaloop_function_lib_v1")

    assert applied.profiled_expression == "TS_KURT_BIASED($close, 20) + TS_VAR($close, 20)"
    assert applied.applied_mappings == ("TS_KURT/2->TS_KURT_BIASED",)
    assert applied.source_profile_version == "1"
    assert applied.source_profile_fingerprint == ALPHALOOP_FUNCTION_LIB_V1.fingerprint
    assert plan.normalized_expression == "TS_KURT_BIASED($close, 20)"
    assert plan.evaluation_status == "ready"


def test_alphaloop_latest_v1_revision_maps_cross_sectional_kurt_to_biased_variant() -> None:
    applied = apply_source_profile(
        "KURT($return) + TS_KURT($return, 20)",
        source_profile="alphaloop_function_lib_v1",
    )
    plan = build_execution_plan("KURT($return)", source_profile="alphaloop_function_lib_v1")

    assert applied.profiled_expression == ("KURT_BIASED($return) + TS_KURT_BIASED($return, 20)")
    assert applied.applied_mappings == (
        "KURT/1->KURT_BIASED",
        "TS_KURT/2->TS_KURT_BIASED",
    )
    assert plan.normalized_expression == "KURT_BIASED($return)"
    assert plan.evaluation_status == "ready"


def test_alphaloop_latest_v1_revision_maps_rsi_to_explicit_span_ema_variant() -> None:
    applied = apply_source_profile(
        "RSI($close, 14) + TS_VAR($close, 14)",
        source_profile="alphaloop_function_lib_v1",
    )
    plan = build_execution_plan("RSI($close, 14)", source_profile="alphaloop_function_lib_v1")

    assert applied.profiled_expression == "RSI_EMA_SPAN($close, 14) + TS_VAR($close, 14)"
    assert applied.applied_mappings == ("RSI/2->RSI_EMA_SPAN",)
    assert applied.source_profile_version == "1"
    assert applied.source_profile_fingerprint == ALPHALOOP_FUNCTION_LIB_V1.fingerprint
    assert plan.normalized_expression.startswith("((100 * EMA(MAX(DELTA($close, 1), 0), 14)) /")
    assert plan.source_profile_mappings == ("RSI/2->RSI_EMA_SPAN",)
    assert plan.evaluation_status == "ready"


def test_alphaloop_latest_v1_revision_blocks_two_argument_percentile_semantics() -> None:
    applied = apply_source_profile(
        "PERCENTILE($return, 0.95)",
        source_profile="alphaloop_function_lib_v1",
    )
    plan = build_execution_plan(
        "PERCENTILE($return, 0.95)",
        source_profile="alphaloop_function_lib_v1",
    )

    assert applied.profiled_expression == "TS_QUANTILE_FULL_DOMAIN($return, 0.95)"
    assert applied.applied_mappings == ("PERCENTILE/2->TS_QUANTILE_FULL_DOMAIN",)
    assert plan.normalized_expression == "TS_QUANTILE_FULL_DOMAIN($return, 0.95)"
    assert plan.source_profile_mappings == ("PERCENTILE/2->TS_QUANTILE_FULL_DOMAIN",)
    assert plan.evaluation_status == "blocked"
    assert plan.root.reason_code == "planned_operator"


def test_alphaloop_previous_v1_revision_remains_resolvable_by_declaration() -> None:
    previous = SourceProfileDeclaration(
        name="alphaloop_function_lib_v1",
        version="1",
        fingerprint="2016e017acc39098ee7cef497b743b88c9ca481974a12fe4833dbb709213c940",
    )
    applied = apply_source_profile("TS_SKEW($close, 20)", source_profile=previous)

    assert resolve_source_profile(previous).fingerprint == previous.fingerprint
    assert ALPHALOOP_FUNCTION_LIB_V1.fingerprint != previous.fingerprint
    assert applied.profiled_expression == "TS_SKEW($close, 20)"
    assert not applied.applied_mappings


def test_alphaloop_skew_v1_revision_remains_resolvable_by_declaration() -> None:
    previous = SourceProfileDeclaration(
        name="alphaloop_function_lib_v1",
        version="1",
        fingerprint="e8e34d8b19d3292443d73dcd9a14adb77723af9b27ef1176a9974662ad7ba9ad",
    )
    applied = apply_source_profile(
        "TS_SKEW($close, 20) + TS_KURT($close, 20)", source_profile=previous
    )

    assert resolve_source_profile(previous).fingerprint == previous.fingerprint
    assert ALPHALOOP_FUNCTION_LIB_V1.fingerprint != previous.fingerprint
    assert applied.profiled_expression == ("TS_SKEW_BIASED($close, 20) + TS_KURT($close, 20)")
    assert applied.applied_mappings == ("TS_SKEW/2->TS_SKEW_BIASED",)


def test_alphaloop_kurt_v1_revision_remains_resolvable_by_declaration() -> None:
    previous = SourceProfileDeclaration(
        name="alphaloop_function_lib_v1",
        version="1",
        fingerprint="704cbf2f42ca77fcf90bcf87ce8425311c57c76f48b40a94d8b23500257d3c37",
    )
    applied = apply_source_profile("TS_KURT($close, 20) + RSI($close, 14)", source_profile=previous)

    assert resolve_source_profile(previous).fingerprint == previous.fingerprint
    assert ALPHALOOP_FUNCTION_LIB_V1.fingerprint != previous.fingerprint
    assert applied.profiled_expression == ("TS_KURT_BIASED($close, 20) + RSI($close, 14)")
    assert applied.applied_mappings == ("TS_KURT/2->TS_KURT_BIASED",)


def test_alphaloop_rsi_v1_revision_remains_resolvable_by_declaration() -> None:
    previous = SourceProfileDeclaration(
        name="alphaloop_function_lib_v1",
        version="1",
        fingerprint="6ee82ad48dac442d907aa8dc72db43a5fb95e319d5a3e061c35a91c60b319b5c",
    )
    applied = apply_source_profile("PERCENTILE($return, 0.95)", source_profile=previous)

    assert resolve_source_profile(previous).fingerprint == previous.fingerprint
    assert ALPHALOOP_FUNCTION_LIB_V1.fingerprint != previous.fingerprint
    assert applied.profiled_expression == "PERCENTILE($return, 0.95)"
    assert not applied.applied_mappings


def test_alphaloop_pre_kurt_latest_revision_remains_resolvable_by_declaration() -> None:
    previous = SourceProfileDeclaration(
        name="alphaloop_function_lib_v1",
        version="1",
        fingerprint="3389d00a4d5b119f566993fd6753b3034ee784d447be1fd67dbed701c693f1e9",
    )
    applied = apply_source_profile("KURT($return) + SMA($close, 14, 1)", source_profile=previous)

    assert resolve_source_profile(previous).fingerprint == previous.fingerprint
    assert ALPHALOOP_FUNCTION_LIB_V1.fingerprint != previous.fingerprint
    assert applied.profiled_expression == "KURT($return) + SMA_EWM_ADJUSTED($close, 14, 1)"
    assert applied.applied_mappings == ("SMA/3->SMA_EWM_ADJUSTED",)


def test_source_profile_does_not_rewrite_fields_or_wrong_arity_calls() -> None:
    applied = apply_source_profile(
        "$WMA + WMA($close, 5, 0.9) + TS_PCTCHANGE($close)",
        source_profile="alphaloop_function_lib_v1",
    )

    assert applied.profiled_expression == "$WMA + WMA($close, 5, 0.9) + TS_PCTCHANGE($close)"
    assert not applied.applied_mappings


@pytest.mark.parametrize(
    ("expression", "expected", "mapping_id"),
    [
        (
            "ts_pctchange($close, 20)",
            "TS_PCTCHANGE_ZERO_FILL($close, 20)",
            "TS_PCTCHANGE/2->TS_PCTCHANGE_ZERO_FILL",
        ),
        (
            "Mad($close, 20)",
            "TS_MAD_MEDIAN($close, 20)",
            "TS_MAD/2->TS_MAD_MEDIAN",
        ),
        ("Log($close)", "LOG1P($close)", "LOG/1->LOG1P"),
        (
            "Wma($close, 5)",
            "WMA_EXP_DECAY_0P9($close, 5)",
            "WMA/2->WMA_EXP_DECAY_0P9",
        ),
        ("Std($close)", "CS_STD_SAMPLE($close)", "STD/1->CS_STD_SAMPLE"),
    ],
)
def test_execution_plan_applies_profile_after_normalizing_source_operator_aliases(
    expression: str,
    expected: str,
    mapping_id: str,
) -> None:
    plan = build_execution_plan(expression, source_profile="alphaloop_function_lib_v1")

    assert plan.normalized_expression == expected
    assert plan.source_profile_mappings == (mapping_id,)


def test_execution_plan_records_source_profile_and_mappings() -> None:
    plan = build_execution_plan(
        "RANK(WMA(LOG($close), 5))",
        source_profile="alphaloop_function_lib_v1",
    )

    assert plan.raw_expression == "RANK(WMA(LOG($close), 5))"
    assert plan.normalized_expression == "RANK(WMA_EXP_DECAY_0P9(LOG1P($close), 5))"
    assert plan.source_profile == "alphaloop_function_lib_v1"
    assert plan.source_profile_version == "1"
    assert plan.source_profile_fingerprint == ALPHALOOP_FUNCTION_LIB_V1.fingerprint
    assert plan.source_profile_mappings == ("LOG/1->LOG1P", "WMA/2->WMA_EXP_DECAY_0P9")
    assert plan.plan_version == "execution_plan_v7"
    assert plan.to_dict()["source_profile_fingerprint"] == ALPHALOOP_FUNCTION_LIB_V1.fingerprint
    assert plan.to_dict()["source_profile_mappings"] == [
        "LOG/1->LOG1P",
        "WMA/2->WMA_EXP_DECAY_0P9",
    ]


def test_operator_plan_analyzes_profiled_operators() -> None:
    plan = build_operator_plan(
        "TS_PCTCHANGE($close, 5)", source_profile="alphaloop_function_lib_v1"
    )

    assert plan.operators == ["TS_PCTCHANGE_ZERO_FILL"]
    assert plan.execution_status == "hybrid"
    assert plan.evaluation_status == "ready"


def test_translation_consumes_the_profiled_expression_once() -> None:
    translated = translate_expression("LOG($close)", source_profile="alphaloop_function_lib_v1")

    assert translated.execution_plan.normalized_expression == "LOG1P($close)"
    assert translated.qlib_expression == "Log(($close) + 1)"


def test_unknown_source_profile_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown source_profile"):
        build_execution_plan("$close", source_profile="not_a_profile")


def test_another_factor_library_can_supply_its_own_versioned_profile() -> None:
    profile = SourceProfile(
        name="other_factor_library_v1",
        version="1",
        call_mappings=(SourceProfileCallMapping("LEGACY_LOG", 1, "LOG1P"),),
    )

    plan = build_execution_plan("LEGACY_LOG($close)", source_profile=profile)

    assert plan.normalized_expression == "LOG1P($close)"
    assert plan.source_profile == "other_factor_library_v1"
    assert plan.source_profile_mappings == ("LEGACY_LOG/1->LOG1P",)


def test_source_profile_rejects_duplicate_operator_arity_mappings() -> None:
    with pytest.raises(ValueError, match="duplicate source operator/arity mappings"):
        SourceProfile(
            name="invalid_profile",
            version="1",
            call_mappings=(
                SourceProfileCallMapping("LEGACY_LOG", 1, "LOG1P"),
                SourceProfileCallMapping("legacy_log", 1, "EXP"),
            ),
        )


def test_builtin_profile_latest_revisions_are_additive_supersets() -> None:
    import factor_kernel.factors.expr.source_profiles as profiles

    for revision in profiles._SOURCE_PROFILE_REVISIONS.values():
        latest = profiles.SOURCE_PROFILES[revision.name]
        if revision.version == latest.version:
            assert set(revision.call_mappings).issubset(latest.call_mappings)


def test_profile_latest_revision_preserves_persisted_history(monkeypatch) -> None:
    import factor_kernel.factors.expr.source_profiles as profiles

    monkeypatch.setattr(profiles, "SOURCE_PROFILES", profiles.SOURCE_PROFILES.copy())
    monkeypatch.setattr(
        profiles, "_SOURCE_PROFILE_REVISIONS", profiles._SOURCE_PROFILE_REVISIONS.copy()
    )
    initial = SourceProfile(
        name="revisioned_library_v1",
        version="1",
        call_mappings=(SourceProfileCallMapping("LEGACY_LOG", 1, "LOG1P"),),
    )
    extended = SourceProfile(
        name=initial.name,
        version=initial.version,
        call_mappings=(
            *initial.call_mappings,
            SourceProfileCallMapping("LEGACY_SQRT", 1, "SQRT"),
        ),
    )

    profiles.register_source_profile(initial)
    initial_declaration = initial.declaration()
    profiles.register_source_profile(extended, replace=True)

    assert profiles.resolve_source_profile(initial.name) == extended
    assert profiles.resolve_source_profile(initial_declaration) == initial
    assert profiles.resolve_source_profile(extended.declaration()) == extended
    assert (
        apply_source_profile(
            "LEGACY_SQRT($close)", source_profile=initial_declaration
        ).profiled_expression
        == "LEGACY_SQRT($close)"
    )
    assert (
        apply_source_profile("LEGACY_SQRT($close)", source_profile=initial.name).profiled_expression
        == "SQRT($close)"
    )


def test_profile_revision_requires_explicit_latest_replacement(monkeypatch) -> None:
    import factor_kernel.factors.expr.source_profiles as profiles

    monkeypatch.setattr(profiles, "SOURCE_PROFILES", profiles.SOURCE_PROFILES.copy())
    monkeypatch.setattr(
        profiles, "_SOURCE_PROFILE_REVISIONS", profiles._SOURCE_PROFILE_REVISIONS.copy()
    )
    initial = SourceProfile("explicit_revision_v1", "1", ())
    extended = SourceProfile(
        initial.name,
        initial.version,
        (SourceProfileCallMapping("LEGACY_LOG", 1, "LOG1P"),),
    )
    profiles.register_source_profile(initial)

    with pytest.raises(ValueError, match="already registered with a different contract"):
        profiles.register_source_profile(extended)


def test_profile_latest_revision_cannot_roll_back_to_registered_history(monkeypatch) -> None:
    import factor_kernel.factors.expr.source_profiles as profiles

    monkeypatch.setattr(profiles, "SOURCE_PROFILES", profiles.SOURCE_PROFILES.copy())
    monkeypatch.setattr(
        profiles, "_SOURCE_PROFILE_REVISIONS", profiles._SOURCE_PROFILE_REVISIONS.copy()
    )
    initial = SourceProfile("no_rollback_v1", "1", ())
    extended = SourceProfile(
        initial.name,
        initial.version,
        (SourceProfileCallMapping("LEGACY_LOG", 1, "LOG1P"),),
    )
    profiles.register_source_profile(initial)
    profiles.register_source_profile(extended, replace=True)

    with pytest.raises(ValueError, match="is historical; it cannot replace the latest"):
        profiles.register_source_profile(initial, replace=True)


def test_same_version_revision_must_be_additive(monkeypatch) -> None:
    import factor_kernel.factors.expr.source_profiles as profiles

    monkeypatch.setattr(profiles, "SOURCE_PROFILES", profiles.SOURCE_PROFILES.copy())
    monkeypatch.setattr(
        profiles, "_SOURCE_PROFILE_REVISIONS", profiles._SOURCE_PROFILE_REVISIONS.copy()
    )
    initial = SourceProfile(
        "additive_only_v1",
        "1",
        (SourceProfileCallMapping("LEGACY_LOG", 1, "LOG1P"),),
    )
    incompatible = SourceProfile(
        initial.name,
        initial.version,
        (SourceProfileCallMapping("LEGACY_LOG", 1, "EXP"),),
    )
    profiles.register_source_profile(initial)

    with pytest.raises(ValueError, match="may only add mappings"):
        profiles.register_source_profile(incompatible, replace=True)


def test_unknown_profile_revision_fingerprint_still_fails_closed(monkeypatch) -> None:
    import factor_kernel.factors.expr.source_profiles as profiles

    monkeypatch.setattr(profiles, "SOURCE_PROFILES", profiles.SOURCE_PROFILES.copy())
    monkeypatch.setattr(
        profiles, "_SOURCE_PROFILE_REVISIONS", profiles._SOURCE_PROFILE_REVISIONS.copy()
    )
    profile = SourceProfile("closed_revision_v1", "1", ())
    profiles.register_source_profile(profile)
    declaration = profile.declaration().to_dict()
    declaration["fingerprint"] = "0" * 64

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        profiles.resolve_source_profile(profiles.SourceProfileDeclaration(**declaration))


def test_factor_spec_accepts_a_verified_serialized_source_profile_declaration() -> None:
    declaration = source_profile_declaration("alphaloop_function_lib_v1").to_dict()
    spec = FactorSpec(
        factor_id="demo",
        factor_name="demo",
        expression="STD($close)",
        metadata={"source_profile": declaration},
    )

    context = resolve_factor_spec_execution_context(spec)

    assert context.expression_language == "canonical"
    assert context.source_profile == ALPHALOOP_FUNCTION_LIB_V1


def test_factor_spec_rejects_a_stale_source_profile_fingerprint() -> None:
    declaration = source_profile_declaration("alphaloop_function_lib_v1").to_dict()
    declaration["fingerprint"] = "0" * 64
    spec = FactorSpec(
        factor_id="demo",
        factor_name="demo",
        expression="STD($close)",
        metadata={"source_profile": declaration},
    )

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        resolve_factor_spec_execution_context(spec)


def test_factor_spec_rejects_source_profile_on_qlib_passthrough_expression() -> None:
    spec = FactorSpec(
        factor_id="demo",
        factor_name="demo",
        expression="STD($close)",
        metadata={
            "expression_language": "qlib",
            "source_profile": source_profile_declaration("alphaloop_function_lib_v1").to_dict(),
        },
    )

    with pytest.raises(ValueError, match="source profiles require canonical"):
        resolve_factor_spec_execution_context(spec)


@pytest.mark.parametrize("expression_language", ["alphaloop", "alphaend_formula/v1"])
def test_factor_spec_accepts_canonical_language_aliases_with_source_profile(
    expression_language: str,
) -> None:
    spec = FactorSpec(
        factor_id="demo",
        factor_name="demo",
        expression="LOG($close)",
        metadata={
            "expression_language": expression_language,
            "source_profile": source_profile_declaration("alphaloop_function_lib_v1").to_dict(),
        },
    )

    context = resolve_factor_spec_execution_context(spec)

    assert context.expression_language == "canonical"
    assert context.source_profile == ALPHALOOP_FUNCTION_LIB_V1


@pytest.mark.parametrize("expression_language", ["canonical", "alphaloop", "alphaend_formula/v1"])
def test_bundle_profile_declaration_is_verified_for_canonical_language_aliases(
    expression_language: str,
) -> None:
    declaration = source_profile_declaration("alphaloop_function_lib_v1").to_dict()

    assert (
        resolve_bundle_source_profile(
            {"expression_language": expression_language, "source_profile": declaration}
        )
        == ALPHALOOP_FUNCTION_LIB_V1
    )


def test_bundle_profile_declaration_rejects_noncanonical_language() -> None:
    declaration = source_profile_declaration("alphaloop_function_lib_v1").to_dict()

    with pytest.raises(ValueError, match="source profiles require canonical"):
        resolve_bundle_source_profile(
            {"expression_language": "qlib", "source_profile": declaration}
        )


def test_cache_manifest_records_selected_source_profile(tmp_path, monkeypatch) -> None:
    import factor_kernel.factors.expr.evaluator as evaluator

    def backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        assert expression == "$close"
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02"]),
                "instrument": ["AAA"],
                "value": [1.0],
            }
        )

    monkeypatch.setattr(evaluator, "_evaluate_qlib_expression", backend)
    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-02",
        end_time="2024-01-02",
    )

    evaluate_factor_expression(
        "$close",
        run_spec,
        source_profile="alphaloop_function_lib_v1",
        cache_dir=tmp_path,
    )

    manifest = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert manifest["source_profiles"] == [
        {
            "name": "alphaloop_function_lib_v1",
            "version": "1",
            "fingerprint": ALPHALOOP_FUNCTION_LIB_V1.fingerprint,
        }
    ]


def test_cache_identity_follows_profiled_expression(tmp_path, monkeypatch) -> None:
    import factor_kernel.factors.expr.evaluator as evaluator

    backend_expressions: list[str] = []

    def backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        backend_expressions.append(expression)
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02"]),
                "instrument": ["AAA"],
                "value": [1.0],
            }
        )

    monkeypatch.setattr(evaluator, "_evaluate_qlib_expression", backend)
    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-02",
        end_time="2024-01-02",
    )
    first = SourceProfile(
        name="same_identity",
        version="1",
        call_mappings=(SourceProfileCallMapping("LEGACY_LOG", 1, "LOG1P"),),
    )
    second = SourceProfile(
        name="same_identity",
        version="1",
        call_mappings=(SourceProfileCallMapping("LEGACY_LOG", 1, "EXP"),),
    )

    evaluate_factor_expression(
        "LEGACY_LOG($close)", run_spec, source_profile=first, cache_dir=tmp_path
    )
    evaluate_factor_expression(
        "LEGACY_LOG($close)", run_spec, source_profile=second, cache_dir=tmp_path
    )

    manifests = [json.loads(path.read_text(encoding="utf-8")) for path in tmp_path.glob("*.json")]
    assert len(manifests) == 2
    assert len(backend_expressions) == 2
    assert {manifest["expression"] for manifest in manifests} == {"LOG1P($close)", "EXP($close)"}


def test_cache_reuses_equivalent_normalized_expression_and_records_all_profiles(
    tmp_path, monkeypatch
) -> None:
    import factor_kernel.factors.expr.evaluator as evaluator

    backend_calls: list[str] = []

    def backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        backend_calls.append(expression)
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02"]),
                "instrument": ["AAA"],
                "value": [1.0],
            }
        )

    monkeypatch.setattr(evaluator, "_evaluate_qlib_expression", backend)
    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-02",
        end_time="2024-01-02",
    )
    first = SourceProfile(
        name="producer_one",
        version="1",
        call_mappings=(SourceProfileCallMapping("LEGACY_LOG", 1, "LOG1P"),),
    )
    second = SourceProfile(
        name="producer_two",
        version="1",
        call_mappings=(SourceProfileCallMapping("LEGACY_LOG", 1, "EXP"),),
    )

    evaluate_factor_expression("$close", run_spec, cache_dir=tmp_path)
    evaluate_factor_expression("$close", run_spec, source_profile=first, cache_dir=tmp_path)
    evaluate_factor_expression("$close", run_spec, source_profile=second, cache_dir=tmp_path)
    evaluate_factor_expression("$close", run_spec, source_profile=first, cache_dir=tmp_path)

    assert backend_calls == ["$close"]
    manifests = [json.loads(path.read_text(encoding="utf-8")) for path in tmp_path.glob("*.json")]
    assert len(manifests) == 1
    assert manifests[0]["source_profiles"] == [
        {"name": first.name, "version": first.version, "fingerprint": first.fingerprint},
        {"name": second.name, "version": second.version, "fingerprint": second.fingerprint},
    ]


def _cache_backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02"]),
            "instrument": ["AAA"],
            "value": [1.0],
        }
    )


def _cache_run_spec() -> FactorRunSpec:
    return FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-02",
        end_time="2024-01-02",
    )


@pytest.mark.parametrize(
    ("break_cache", "expected_warning"),
    [
        pytest.param(
            lambda cache_dir, manifest: cache_dir.chmod(0o555),
            "PermissionError",
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason="Directory chmod is not supported on Windows",
            ),
        ),
        (
            lambda cache_dir, manifest: manifest.write_text("{ truncated", encoding="utf-8"),
            "JSONDecodeError",
        ),
        (
            lambda cache_dir, manifest: manifest.write_text(
                '{"source_profiles": {}}', encoding="utf-8"
            ),
            "ValueError",
        ),
    ],
)
def test_unwritable_or_damaged_manifest_never_fails_a_cache_hit(
    tmp_path, monkeypatch, break_cache, expected_warning
) -> None:
    """Provenance is an audit record; it must not gate the cached value."""
    import factor_kernel.factors.expr.evaluator as evaluator

    monkeypatch.setattr(evaluator, "_evaluate_qlib_expression", _cache_backend)
    run_spec = _cache_run_spec()
    evaluate_factor_expression("$close", run_spec, cache_dir=tmp_path)
    manifest_path = next(tmp_path.glob("*.json"))
    break_cache(tmp_path, manifest_path)

    try:
        with pytest.warns(RuntimeWarning, match=expected_warning):
            cached = evaluate_factor_expression(
                "$close",
                run_spec,
                source_profile="alphaloop_function_lib_v1",
                cache_dir=tmp_path,
            )
    finally:
        tmp_path.chmod(0o755)

    assert cached["value"].tolist() == [1.0]


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="os.replace cannot atomically overwrite read-only files on Windows",
)
def test_read_only_manifest_file_is_still_updated_through_the_atomic_rename(
    tmp_path, monkeypatch
) -> None:
    """Renaming into place does not need write permission on the old document."""
    import factor_kernel.factors.expr.evaluator as evaluator

    monkeypatch.setattr(evaluator, "_evaluate_qlib_expression", _cache_backend)
    run_spec = _cache_run_spec()
    evaluate_factor_expression("$close", run_spec, cache_dir=tmp_path)
    manifest_path = next(tmp_path.glob("*.json"))
    manifest_path.chmod(0o444)

    evaluate_factor_expression(
        "$close",
        run_spec,
        source_profile="alphaloop_function_lib_v1",
        cache_dir=tmp_path,
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert [entry["name"] for entry in manifest["source_profiles"]] == ["alphaloop_function_lib_v1"]


def test_incomplete_provenance_argument_still_raises(tmp_path) -> None:
    """A half-populated profile triple is an evaluator defect, not a disk state."""
    import factor_kernel.factors.expr.evaluator as evaluator

    with pytest.raises(ValueError, match="must be complete"):
        evaluator._append_cache_source_profile(
            tmp_path / "missing.parquet",
            source_profile="alphaloop_function_lib_v1",
            source_profile_version=None,
            source_profile_fingerprint=None,
        )


def test_cache_manifest_is_never_observed_half_written(tmp_path, monkeypatch) -> None:
    """An interrupted manifest write leaves the previously visible document intact."""
    import factor_kernel.factors.expr.evaluator as evaluator

    monkeypatch.setattr(evaluator, "_evaluate_qlib_expression", _cache_backend)
    run_spec = _cache_run_spec()
    evaluate_factor_expression("$close", run_spec, cache_dir=tmp_path)
    manifest_path = next(tmp_path.glob("*.json"))
    before = json.loads(manifest_path.read_text(encoding="utf-8"))

    def exploding_replace(*_args, **_kwargs):
        raise OSError("interrupted rename")

    monkeypatch.setattr(evaluator.os, "replace", exploding_replace)
    with pytest.warns(RuntimeWarning, match="OSError"):
        evaluate_factor_expression(
            "$close",
            run_spec,
            source_profile="alphaloop_function_lib_v1",
            cache_dir=tmp_path,
        )

    assert json.loads(manifest_path.read_text(encoding="utf-8")) == before
    assert list(tmp_path.glob("*.tmp")) == []


def test_alphaloop_latest_v1_revision_maps_three_argument_sma_to_adjusted_variant() -> None:
    applied = apply_source_profile(
        "SMA($close, 6, 2)",
        source_profile="alphaloop_function_lib_v1",
    )
    plan = build_execution_plan("SMA($close, 6, 2)", source_profile="alphaloop_function_lib_v1")

    assert applied.profiled_expression == "SMA_EWM_ADJUSTED($close, 6, 2)"
    assert applied.applied_mappings == ("SMA/3->SMA_EWM_ADJUSTED",)
    assert plan.normalized_expression == "SMA_EWM_ADJUSTED($close, 6, 2)"
    assert plan.evaluation_status == "ready"


def test_alphaloop_latest_v1_revision_maps_two_argument_sma_to_equal_weight_mean() -> None:
    """The source two-argument overload is rolling(p).mean(), not smoothing."""
    applied = apply_source_profile(
        "SMA($close, 20)",
        source_profile="alphaloop_function_lib_v1",
    )
    plan = build_execution_plan("SMA($close, 20)", source_profile="alphaloop_function_lib_v1")

    assert applied.profiled_expression == "TS_MEAN($close, 20)"
    assert applied.applied_mappings == ("SMA/2->TS_MEAN",)
    assert plan.evaluation_status == "ready"


def test_canonical_sma_is_untouched_without_an_explicit_source_profile() -> None:
    plan = build_execution_plan("SMA($close, 6, 2)")

    assert plan.normalized_expression == "SMA($close, 6, 2)"
    assert plan.evaluation_status == "ready"
