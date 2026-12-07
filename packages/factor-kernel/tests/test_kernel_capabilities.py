"""``get_kernel_capabilities`` reports the planner's verdicts, deterministically."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import re

import pytest

from factor_kernel import kernel_capabilities as caps
from factor_kernel.factors import evaluate_factor_expression
from factor_kernel.factors.expr import build_execution_plan
from factor_kernel.factors.expr.evaluator import ExpressionEvaluationBlockedError
from factor_kernel.factors.expr.operators import DEFAULT_OPERATOR_REGISTRY, OperatorRegistry
from factor_kernel.factors.specs import FactorRunSpec
from factor_kernel.semantics import FactorEvaluationPolicy

pytestmark = pytest.mark.spec("SPEC-0019")

_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_RUN_SPEC = FactorRunSpec(
    provider_uri="unused", market="unused", start_time="2020-01-01", end_time="2020-12-31"
)


@pytest.fixture(scope="module")
def capabilities() -> dict:
    return caps.get_kernel_capabilities(include_environment=False)


def _operator(capabilities: dict, name: str) -> dict:
    return next(item for item in capabilities["operators"] if item["name"] == name)


def test_every_runnable_operator_has_a_legal_probe() -> None:
    # A malformed probe would report a runnable operator as blocked; this is
    # the guard that the probe, not the operator, is never the failing part.
    for name, spec in DEFAULT_OPERATOR_REGISTRY.items():
        if not spec.is_runnable:
            continue
        expression = caps.probe_expression(name, spec.argument_kinds)
        assert expression is not None, f"{name}: argument kind without probe binding"
        plan = build_execution_plan(expression, registry=DEFAULT_OPERATOR_REGISTRY)
        assert plan.evaluation_status == "ready", (name, expression, plan.evaluation_reason_code)
        # Rewrite operators are lowered before planning, so the plan names
        # their targets; every other probe must reach the operator itself.
        assert name in plan.operators or spec.backend == "rewrite", (name, plan.operators)


def test_backend_verdicts_are_the_planners(capabilities: dict) -> None:
    for item in capabilities["operators"]:
        if item["probe_expression"] is None:
            continue
        plan = build_execution_plan(item["probe_expression"], registry=DEFAULT_OPERATOR_REGISTRY)
        assert item["static_status"] == plan.status
        for backend in caps.EXECUTION_BACKENDS:
            resolved = plan.resolve(dataclasses.replace(_RUN_SPEC, execution_backend=backend))
            ready = resolved.runtime_status == "ready" and resolved.numeric_backend_status in (
                None,
                "ready",
            )
            verdict = item["backends"][backend]
            assert verdict["executable"] is ready, (item["name"], backend)
            assert verdict["route"] == resolved.root.runtime_route
            if not ready:
                assert verdict["reason_code"] in (
                    resolved.runtime_reason_code,
                    resolved.numeric_backend_reason_code,
                )


def test_known_operator_shapes(capabilities: dict) -> None:
    ts_mean = _operator(capabilities, "TS_MEAN")
    assert {b: v["route"] for b, v in ts_mean["backends"].items()} == {
        "numpy": "qlib",
        "pandas": "qlib",
        "torch": "qlib",
    }
    assert ts_mean["backends"]["torch"]["conditions"] == [
        {"code": caps.CONDITION_QLIB_EXPRESSION_ENGINE}
    ]

    rank = _operator(capabilities, "RANK")
    assert rank["backends"]["pandas"] == {
        "executable": True,
        "route": "frame",
        "reason_code": None,
        "conditions": [],
    }
    assert rank["backends"]["torch"]["executable"] is False
    assert rank["backends"]["torch"]["reason_code"] == "numeric_backend_capability_unavailable"

    neutralize = _operator(capabilities, "INDUSTRY_NEUTRALIZE")
    for backend in ("numpy", "pandas"):
        assert neutralize["backends"][backend]["executable"] is True
        assert neutralize["backends"][backend]["conditions"] == [
            {"code": caps.CONDITION_EXTERNAL_FIELD, "dtype": "category"}
        ]


def test_planned_operators_are_registered_but_never_executable(capabilities: dict) -> None:
    planned = {name for name, spec in DEFAULT_OPERATOR_REGISTRY.items() if not spec.is_runnable}
    assert planned
    names = [item["name"] for item in capabilities["operators"]]
    assert set(names) == {name for name, _ in DEFAULT_OPERATOR_REGISTRY.items()}
    for item in capabilities["operators"]:
        if item["name"] not in planned:
            continue
        assert item["probe_expression"] is None
        for verdict in item["backends"].values():
            assert verdict == {
                "executable": False,
                "route": None,
                "reason_code": caps.REASON_PLANNED,
                "conditions": [],
            }


def test_external_fields_are_listed_with_their_provider(capabilities: dict) -> None:
    providers = {item["name"]: item["provider"] for item in capabilities["fields"]}
    assert providers["close"] == "qlib"
    assert providers["industry"] == "external"
    assert providers["market_cap"] == "external"


def test_payload_is_sorted_json_and_byte_stable(capabilities: dict) -> None:
    text = caps.canonical_json(capabilities)
    assert json.loads(text) == capabilities
    assert text == caps.canonical_json(caps.get_kernel_capabilities(include_environment=False))
    for key in ("operators", "fields", "source_profiles"):
        names = [item["name"] for item in capabilities[key]]
        assert names == sorted(names), key
    assert [item["name"] for item in capabilities["execution_backends"]] == [
        "numpy",
        "pandas",
        "torch",
    ]
    # Nothing environment-dependent may reach a fingerprinted payload.
    assert not re.search(r"0x[0-9a-f]{6,}|object at|/Users/|/home/|/shared/", text)


def test_fingerprints_are_content_hashes(capabilities: dict) -> None:
    for key in (
        "registry_fingerprint",
        "operator_registry_fingerprint",
        "field_registry_fingerprint",
        "source_profiles_fingerprint",
        "capabilities_fingerprint",
    ):
        assert _SHA256.match(capabilities[key]), key
    assert capabilities["registry_fingerprint"] == caps.registry_fingerprint()
    body = {
        key: value
        for key, value in capabilities.items()
        if key not in {"kernel_version", "capabilities_fingerprint"}
    }
    assert capabilities["capabilities_fingerprint"] == caps.content_fingerprint(body)
    assert (
        caps.capabilities_fingerprint_of(capabilities) == capabilities["capabilities_fingerprint"]
    )


def test_operator_change_moves_registry_and_capabilities_fingerprints(
    capabilities: dict,
) -> None:
    specs = dict(DEFAULT_OPERATOR_REGISTRY.items())
    specs["TS_MEAN"] = dataclasses.replace(specs["TS_MEAN"], description="changed meaning")
    changed = caps.get_kernel_capabilities(
        registry=OperatorRegistry(specs.values()), include_environment=False
    )
    assert changed["operator_registry_fingerprint"] != capabilities["operator_registry_fingerprint"]
    assert changed["registry_fingerprint"] != capabilities["registry_fingerprint"]
    assert changed["capabilities_fingerprint"] != capabilities["capabilities_fingerprint"]
    assert changed["field_registry_fingerprint"] == capabilities["field_registry_fingerprint"]
    assert changed["source_profiles_fingerprint"] == capabilities["source_profiles_fingerprint"]


def test_operator_removal_moves_registry_and_capabilities_fingerprints(
    capabilities: dict,
) -> None:
    specs = dict(DEFAULT_OPERATOR_REGISTRY.items())
    del specs["CS_STD_POPULATION"]
    removed = caps.get_kernel_capabilities(
        registry=OperatorRegistry(specs.values()), include_environment=False
    )
    assert "CS_STD_POPULATION" not in {item["name"] for item in removed["operators"]}
    assert removed["schema"] == capabilities["schema"]
    assert removed["operator_registry_fingerprint"] != capabilities["operator_registry_fingerprint"]
    assert removed["capabilities_fingerprint"] != capabilities["capabilities_fingerprint"]
    assert removed["field_registry_fingerprint"] == capabilities["field_registry_fingerprint"]


# Removed by the audit of the compatibility operators alphaloop_function_lib_v1
# left behind. The mapping table's "Removed compatibility operators" section
# gives each one's replacement and the last kernel commit that registers it.
_REMOVED_OPERATORS = {
    "RSI_EMA_SPAN": "RSI_EMA_SPAN($close, 14)",
    "TS_PCTCHANGE_ZERO_FILL": "TS_PCTCHANGE_ZERO_FILL($close, 1)",
    "TS_QUANTILE_FULL_DOMAIN": "TS_QUANTILE_FULL_DOMAIN($close, 0.5)",
    "WMA_EXP_DECAY_0P9": "WMA_EXP_DECAY_0P9($close, 5)",
}


@pytest.mark.parametrize(("name", "call"), sorted(_REMOVED_OPERATORS.items()))
def test_removed_operators_fail_at_planning_as_unknown(
    capabilities: dict, name: str, call: str
) -> None:
    assert name not in {registered for registered, _ in DEFAULT_OPERATOR_REGISTRY.items()}
    assert name not in {item["name"] for item in capabilities["operators"]}
    for expression in (call, f"RANK({call})"):
        plan = build_execution_plan(expression)
        assert plan.status == "unsupported"
        assert plan.root.reason_code == "unknown_operator"

    def no_data(expression: str, _: FactorRunSpec):
        raise AssertionError(f"a formula with a removed operator reached the data: {expression}")

    with pytest.raises(
        ExpressionEvaluationBlockedError,
        match=rf"^unknown_operator: Operator {name} is not registered\.$",
    ):
        evaluate_factor_expression(f"RANK({call})", _RUN_SPEC, qlib_evaluator=no_data)


def test_run_contract_moves_only_the_capabilities_fingerprint(capabilities: dict) -> None:
    run_spec = dataclasses.replace(
        _RUN_SPEC, evaluation_policy=FactorEvaluationPolicy(rolling_min_periods="window")
    )
    changed = caps.get_kernel_capabilities(run_spec=run_spec, include_environment=False)
    assert changed["run_contract"]["evaluation_policy"]["rolling_min_periods"] == "window"
    assert changed["registry_fingerprint"] == capabilities["registry_fingerprint"]
    assert changed["capabilities_fingerprint"] != capabilities["capabilities_fingerprint"]


def test_data_coordinates_do_not_enter_the_payload(capabilities: dict) -> None:
    other = dataclasses.replace(_RUN_SPEC, provider_uri="/somewhere/else", market="csi500")
    assert caps.get_kernel_capabilities(run_spec=other, include_environment=False) == capabilities


def test_environment_is_reported_but_never_fingerprinted(
    capabilities: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        caps.importlib.util,
        "find_spec",
        lambda name, *args: None if name == "torch" else real_find_spec(name, *args),
    )
    # Pretend torch had a declared frame capability for RANK, so the missing
    # dependency is the only thing between the operator and execution.
    real_verdict = caps._backend_verdict

    def verdict_with_torch_rank(plan, backend, run_spec):
        result = real_verdict(plan, backend, run_spec)
        if backend == "torch" and "RANK" in plan.operators and result["route"] == "frame":
            result = {**result, "executable": True, "reason_code": None}
        return result

    monkeypatch.setattr(caps, "_backend_verdict", verdict_with_torch_rank)
    reported = caps.get_kernel_capabilities()
    declared = caps.get_kernel_capabilities(include_environment=False)
    torch_env = reported["environment"]["backends"]["torch"]
    assert torch_env["optional_dependency"] == "torch"
    assert torch_env["dependency_available"] is False
    assert torch_env["reason_code"] == caps.REASON_OPTIONAL_DEPENDENCY_MISSING
    # The blocked list carries the frame-routed RANK family; a node delegated
    # to Qlib never runs on the numeric backend, so TS_MEAN is not blocked.
    assert "RANK" in torch_env["blocked_operators"]
    assert "TS_MEAN" not in torch_env["blocked_operators"]
    assert reported["environment"]["backends"]["pandas"]["blocked_operators"] == []

    # The overlay never rewrites the declared verdicts...
    assert reported["operators"] == declared["operators"]
    assert _operator(reported, "RANK")["backends"]["torch"]["executable"] is True
    # ...so the returned payload matches its own fingerprint, whatever the machine.
    assert reported["capabilities_fingerprint"] == declared["capabilities_fingerprint"]
    assert caps.capabilities_fingerprint_of(reported) == reported["capabilities_fingerprint"]


def test_bundle_manifest_records_registry_fingerprints(tmp_path) -> None:
    import jsonschema

    from factor_kernel.artifact_schemas import load_schema
    from factor_kernel.data import factor_library

    result = factor_library.sync_public_factor_bundle(
        factor_set="wq101", config={"factor_library": {"root_dir": str(tmp_path)}}
    )
    bundle = json.loads(open(result["bundle_meta_path"], encoding="utf-8").read())
    # The legacy label keeps its meaning; the content identity sits beside it.
    assert bundle["operator_registry_version"] == factor_library.OPERATOR_REGISTRY_VERSION
    assert bundle["operator_registry_fingerprint"] == caps.operator_registry_fingerprint()
    assert bundle["field_registry_fingerprint"] == caps.field_registry_fingerprint()

    schema = load_schema("bundle.schema.json")
    legacy = {
        key: value
        for key, value in bundle.items()
        if key not in {"operator_registry_fingerprint", "field_registry_fingerprint"}
    }
    jsonschema.validate(legacy, schema)  # bundles written before internal #427 stay valid
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**bundle, "operator_registry_fingerprint": "abc"}, schema)
