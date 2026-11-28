"""Machine-readable statement of what this kernel build can evaluate (internal #427).

``get_kernel_capabilities()`` is the contract downstream formula producers
(alpha-loop, coco-alpha) read instead of re-deriving executability from
``OperatorSpec`` flags.  It owns no executability rule of its own: every
operator is probed with a minimal expression built from its declared
``argument_kinds`` and handed to the execution planner, and the per-backend
verdict is whatever ``build_execution_plan(...).resolve(run_spec)`` says.

The probe answers "can this operator run on this backend in its minimal legal
form".  It does not validate a concrete factor expression: that question is
still ``build_execution_plan(expression).resolve(run_spec)``.

Identity
--------
Three content fingerprints, each a SHA-256 over canonical JSON (sorted keys,
compact separators) that contains no paths, reprs or other environment
accidents:

- ``registry_fingerprint`` — operator specs plus the field registry: what a
  formula *means*.  Its two halves, ``operator_registry_fingerprint`` and
  ``field_registry_fingerprint``, are also what a factor bundle manifest
  records next to the legacy ``operator_registry_version`` string.
- ``source_profiles[].fingerprint`` (and ``source_profiles_fingerprint``) —
  how a producer's dialect maps onto canonical operators.
- ``capabilities_fingerprint`` — the whole declared payload (the above, the
  run contract the probes were resolved under and every per-backend verdict):
  what this build can *run*.

The ``environment`` section is a separate runtime overlay (whether an
optional backend dependency is importable here and which operators that
blocks).  It never rewrites ``operators`` and is excluded from every
fingerprint, so a payload always matches its own fingerprint.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
from collections.abc import Iterator, Mapping
from typing import Any

import yaml

from . import __version__
from .factors.expr.execution_plan import ExecutionPlanNode, build_execution_plan
from .factors.expr.operators import DEFAULT_OPERATOR_REGISTRY, OperatorRegistry
from .factors.expr.source_profiles import SOURCE_PROFILES
from .factors.external_fields import field_registry_entries
from .factors.specs import FactorRunSpec
from .registry import registry_path

KERNEL_CAPABILITIES_SCHEMA = "kernel_capabilities/v1"

# Backends ``FactorRunSpec.execution_backend`` accepts.  Listing a backend
# means the kernel knows it, not that any operator runs on it: the verdict is
# ``operators[].backends[<backend>]``.
EXECUTION_BACKENDS: tuple[str, ...] = ("numpy", "pandas", "torch")

# Module a backend needs beyond the kernel's own dependencies.
_BACKEND_OPTIONAL_DEPENDENCY: dict[str, str | None] = {
    "numpy": None,
    "pandas": None,
    "torch": "torch",
}

# Why a backend cannot execute an operator.  Planner reason codes pass
# through verbatim; these are the codes this module adds.
REASON_PLANNED = "operator_planned"
REASON_OPTIONAL_DEPENDENCY_MISSING = "optional_dependency_missing"

# What a caller must provide for an executable operator to produce values.
CONDITION_QLIB_EXPRESSION_ENGINE = "requires_qlib_expression_engine"
CONDITION_EXTERNAL_FIELD = "requires_external_field"

# Minimal legal argument per declared argument kind.  ``category_field`` uses
# a category-dtype external field, which is the only legal binding for it.
_PROBE_ARGUMENTS: dict[str, str] = {
    "series": "$close",
    "window": "5",
    "positive_integer": "5",
    "number": "2",
    "quantile": "0.5",
    "sequence_length": "5",
    "smoothing_numerator": "1",
    "decay": "0.5",
    "condition": "$close > $open",
    "category_field": "$industry",
}

# Placeholder data coordinates.  Routing never reads them; they are not
# recorded in the payload.
_PROBE_DATA_COORDINATES = {
    "provider_uri": "capability-probe",
    "market": "capability-probe",
    "start_time": "2020-01-01",
    "end_time": "2020-12-31",
}


def canonical_json(payload: Any) -> str:
    """Serialize ``payload`` the way every capabilities fingerprint hashes it."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_fingerprint(payload: Any) -> str:
    """Return ``sha256:<hex>`` over :func:`canonical_json` of ``payload``."""
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def probe_expression(operator: str, argument_kinds: tuple[str, ...] | list[str]) -> str | None:
    """Return the minimal probe expression for ``operator``, or ``None``.

    ``None`` means some declared argument kind has no probe binding; the
    capability is then reported as ``probe_unavailable`` rather than guessed.
    """
    arguments = []
    for kind in argument_kinds:
        argument = _PROBE_ARGUMENTS.get(kind)
        if argument is None:
            return None
        arguments.append(argument)
    return f"{operator}({', '.join(arguments)})"


def _field_registry_payload() -> dict[str, Any]:
    payload = yaml.safe_load(registry_path("field_registry.yaml").read_text(encoding="utf-8"))
    fields = sorted(
        (dict(item) for item in payload.get("fields", []) if isinstance(item, dict)),
        key=lambda item: str(item.get("name", "")),
    )
    return {"registry_version": payload.get("registry_version"), "fields": fields}


def _operator_registry_payload(registry: OperatorRegistry) -> list[dict[str, Any]]:
    return [spec.to_dict() for _, spec in sorted(registry.items())]


def operator_registry_fingerprint(registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY) -> str:
    """Content identity of every ``OperatorSpec.to_dict()`` in ``registry``."""
    return content_fingerprint(_operator_registry_payload(registry))


def field_registry_fingerprint() -> str:
    """Content identity of the packaged ``field_registry.yaml``."""
    return content_fingerprint(_field_registry_payload())


def registry_fingerprint(registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY) -> str:
    """Content identity of what a formula means: operator specs plus fields."""
    return content_fingerprint(
        {
            "operator_registry": operator_registry_fingerprint(registry),
            "field_registry": field_registry_fingerprint(),
        }
    )


def _iter_nodes(node: ExecutionPlanNode) -> Iterator[ExecutionPlanNode]:
    yield node
    for child in node.children:
        yield from _iter_nodes(child)


def _conditions(root: ExecutionPlanNode) -> list[dict[str, str]]:
    conditions: dict[tuple[str, str], dict[str, str]] = {}
    if root.runtime_route == "qlib":
        conditions[(CONDITION_QLIB_EXPRESSION_ENGINE, "")] = {
            "code": CONDITION_QLIB_EXPRESSION_ENGINE
        }
    externals = field_registry_entries()
    for node in _iter_nodes(root):
        if node.node_kind != "field" or node.runtime_reason_code != "external_field_input":
            continue
        entry = externals.get(node.raw_expression.lstrip("$").strip().lower())
        dtype = entry.dtype if entry is not None else ""
        conditions[(CONDITION_EXTERNAL_FIELD, dtype)] = {
            "code": CONDITION_EXTERNAL_FIELD,
            "dtype": dtype,
        }
    return [conditions[key] for key in sorted(conditions)]


def _backend_verdict(plan: Any, backend: str, run_spec: FactorRunSpec) -> dict[str, Any]:
    resolved = plan.resolve(dataclasses.replace(run_spec, execution_backend=backend))
    if resolved.runtime_status != "ready":
        reason = resolved.runtime_reason_code or "runtime_blocked"
    elif resolved.numeric_backend_status not in (None, "ready"):
        reason = resolved.numeric_backend_reason_code or "numeric_backend_blocked"
    else:
        reason = None
    return {
        "executable": reason is None,
        "route": resolved.root.runtime_route,
        "reason_code": reason,
        "conditions": _conditions(resolved.root) if reason is None else [],
    }


def _operator_capability(
    spec: Any, registry: OperatorRegistry, run_spec: FactorRunSpec
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": spec.name,
        "support_level": spec.support_level,
        "argument_kinds": list(spec.argument_kinds),
        "probe_expression": None,
        "static_status": None,
        "backends": {},
    }
    if not spec.is_runnable:
        entry["backends"] = {
            backend: {
                "executable": False,
                "route": None,
                "reason_code": REASON_PLANNED,
                "conditions": [],
            }
            for backend in EXECUTION_BACKENDS
        }
        return entry
    expression = probe_expression(spec.name, spec.argument_kinds)
    entry["probe_expression"] = expression
    if expression is None:
        entry["backends"] = {
            backend: {
                "executable": False,
                "route": None,
                "reason_code": "probe_unavailable",
                "conditions": [],
            }
            for backend in EXECUTION_BACKENDS
        }
        return entry
    plan = build_execution_plan(expression, registry=registry)
    entry["static_status"] = plan.status
    entry["backends"] = {
        backend: _backend_verdict(plan, backend, run_spec) for backend in EXECUTION_BACKENDS
    }
    return entry


def _field_capability(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "name": str(item.get("name")),
        "dtype": item.get("dtype"),
        "provider": str(item.get("provider") or "qlib"),
        "scope": item.get("scope"),
        "aliases": sorted(str(alias) for alias in item.get("aliases") or ()),
        "semantic_version": item.get("semantic_version"),
    }


def _run_contract(run_spec: FactorRunSpec) -> dict[str, Any]:
    return {
        "evaluation_policy": dataclasses.asdict(run_spec.evaluation_policy),
        "history_policy": run_spec.history_policy,
        "freq": run_spec.freq,
        "region": run_spec.region,
    }


def _environment(operators: list[dict[str, Any]]) -> dict[str, Any]:
    """Runtime overlay for this machine; never written into ``operators``.

    Only a locally materialized (``frame``) node runs on the numeric backend;
    a node delegated to Qlib never touches it, so a missing backend
    dependency cannot block it.
    """
    backends = {}
    for backend in EXECUTION_BACKENDS:
        module = _BACKEND_OPTIONAL_DEPENDENCY[backend]
        available = module is None or importlib.util.find_spec(module) is not None
        blocked = (
            []
            if available
            else [
                operator["name"]
                for operator in operators
                if operator["backends"][backend]["executable"]
                and operator["backends"][backend]["route"] == "frame"
            ]
        )
        backends[backend] = {
            "optional_dependency": module,
            "dependency_available": available,
            "reason_code": None if available else REASON_OPTIONAL_DEPENDENCY_MISSING,
            "blocked_operators": blocked,
        }
    return {"backends": backends}


# Keys a capabilities fingerprint never covers: the release label, the
# fingerprint itself and the machine-specific runtime overlay.
_UNFINGERPRINTED_KEYS = frozenset({"kernel_version", "capabilities_fingerprint", "environment"})


def capabilities_fingerprint_of(payload: Mapping[str, Any]) -> str:
    """Recompute ``capabilities_fingerprint`` from a capabilities payload.

    A consumer can check a stored payload against its own fingerprint; the
    ``environment`` overlay is ignored, so the answer is the same on every
    machine.
    """
    return content_fingerprint(
        {key: value for key, value in payload.items() if key not in _UNFINGERPRINTED_KEYS}
    )


def get_kernel_capabilities(
    *,
    run_spec: FactorRunSpec | None = None,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
    include_environment: bool = True,
) -> dict[str, Any]:
    """Return this kernel's capabilities as a JSON-serializable mapping.

    ``run_spec`` supplies the run contract the probes are resolved under
    (evaluation policy, history policy); its data coordinates are ignored and
    not recorded.  The default is ``FactorRunSpec``'s own defaults.

    ``operators[].backends`` is always the declared verdict of this build and
    is identical on every machine.  With ``include_environment`` (the
    default) an ``environment`` overlay is added: per backend, whether its
    optional dependency is importable here and, if not, which declared-
    executable operators that blocks (``optional_dependency_missing``).  An
    operator runs here when it is declared executable and not listed there.
    The overlay never enters a fingerprint: fingerprints describe the build,
    not the machine.
    """
    if run_spec is None:
        run_spec = FactorRunSpec(**_PROBE_DATA_COORDINATES)
    operators = [
        _operator_capability(spec, registry, run_spec) for _, spec in sorted(registry.items())
    ]
    fields = [_field_capability(item) for item in _field_registry_payload()["fields"]]
    source_profiles = [
        {
            "name": profile.name,
            "version": profile.version,
            "fingerprint": profile.fingerprint,
            "call_mappings": [
                mapping.mapping_id
                for mapping in sorted(
                    profile.call_mappings,
                    key=lambda mapping: (mapping.source_operator, mapping.arity),
                )
            ],
        }
        for _, profile in sorted(SOURCE_PROFILES.items())
    ]
    payload: dict[str, Any] = {
        "schema": KERNEL_CAPABILITIES_SCHEMA,
        "kernel_version": __version__,
        "plan_version": build_execution_plan("$close", registry=registry).plan_version,
        "run_contract": _run_contract(run_spec),
        "registry_fingerprint": registry_fingerprint(registry),
        "operator_registry_fingerprint": operator_registry_fingerprint(registry),
        "field_registry_fingerprint": field_registry_fingerprint(),
        "source_profiles_fingerprint": content_fingerprint(source_profiles),
        "execution_backends": [
            {"name": backend, "optional_dependency": _BACKEND_OPTIONAL_DEPENDENCY[backend]}
            for backend in EXECUTION_BACKENDS
        ],
        "source_profiles": source_profiles,
        "fields": fields,
        "operators": operators,
    }
    payload["capabilities_fingerprint"] = capabilities_fingerprint_of(payload)
    if include_environment:
        payload["environment"] = _environment(operators)
    return payload


__all__ = [
    "CONDITION_EXTERNAL_FIELD",
    "CONDITION_QLIB_EXPRESSION_ENGINE",
    "EXECUTION_BACKENDS",
    "KERNEL_CAPABILITIES_SCHEMA",
    "REASON_OPTIONAL_DEPENDENCY_MISSING",
    "REASON_PLANNED",
    "canonical_json",
    "capabilities_fingerprint_of",
    "content_fingerprint",
    "field_registry_fingerprint",
    "get_kernel_capabilities",
    "operator_registry_fingerprint",
    "probe_expression",
    "registry_fingerprint",
]
