"""Compile canonical factor-catalog records into Qlib expressions.

This module owns the catalog-to-Qlib system contract.  It deliberately does
not initialize a Qlib provider or execute ``D.features``; runtime execution is
the next layer and may only consume records compiled here.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..factors.expr.execution_plan import build_execution_plan
from ..factors.expr.operator_plan import build_operator_plan
from ..factors.expr.operators import DEFAULT_OPERATOR_REGISTRY, OperatorRegistry
from ..factors.expr.translator import translate_to_qlib_expression
from ..factors.specs import FactorRunSpec
from .formula_normalizer import CANONICAL_FORMULA_LANGUAGE

COMPILER_VERSION = "1.1.0"
SUPPORTED_STATIC_CLASSIFICATIONS = frozenset({"direct_executable", "syntax_rewrite_required"})


@dataclass(frozen=True)
class CatalogCompilePolicy:
    """Allowlist gate plus run provenance supplied by the factor owner.

    ``semantic_profile`` is recorded in C-1 reports and digests only. Later
    Qlib runtime and semantic-validation stages will consume it explicitly.
    """

    allowed_factor_ids: frozenset[str] = frozenset()
    semantic_profile: str = "qlib_v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed_factor_ids": sorted(self.allowed_factor_ids),
            "semantic_profile": self.semantic_profile,
        }


@dataclass(frozen=True)
class CatalogCompileResult:
    """One catalog factor's deterministic compile outcome."""

    factor_id: str
    source_key: str | None
    canonical_formula: str | None
    canonical_formula_hash: str | None
    status: str
    route: str
    qlib_expression: str | None
    reason_code: str | None
    reason_detail: str | None
    referenced_fields: list[str] = field(default_factory=list)
    referenced_operators: list[str] = field(default_factory=list)
    rewrite_steps: list[str] = field(default_factory=list)
    execution_status: str | None = None
    execution_plan: dict[str, Any] | None = None
    catalog_digest: str = ""
    registry_digest: str = ""
    run_spec_digest: str = ""
    policy_digest: str = ""
    compiler_version: str = COMPILER_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_id": self.factor_id,
            "source_key": self.source_key,
            "canonical_formula": self.canonical_formula,
            "canonical_formula_hash": self.canonical_formula_hash,
            "status": self.status,
            "route": self.route,
            "qlib_expression": self.qlib_expression,
            "reason_code": self.reason_code,
            "reason_detail": self.reason_detail,
            "referenced_fields": self.referenced_fields,
            "referenced_operators": self.referenced_operators,
            "rewrite_steps": self.rewrite_steps,
            "execution_status": self.execution_status,
            "execution_plan": self.execution_plan,
            "catalog_digest": self.catalog_digest,
            "registry_digest": self.registry_digest,
            "run_spec_digest": self.run_spec_digest,
            "policy_digest": self.policy_digest,
            "compiler_version": self.compiler_version,
        }


@dataclass(frozen=True)
class CatalogCompileBatchResult:
    """Batch compile report that preserves catalog factor order."""

    catalog_digest: str
    registry_digest: str
    run_spec: dict[str, Any]
    run_spec_digest: str
    policy: dict[str, Any]
    policy_digest: str
    results: list[CatalogCompileResult]

    @property
    def counts(self) -> dict[str, int]:
        return {
            status: sum(item.status == status for item in self.results)
            for status in ("compiled", "blocked", "invalid")
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "compiler_version": COMPILER_VERSION,
            "catalog_digest": self.catalog_digest,
            "registry_digest": self.registry_digest,
            "run_spec": self.run_spec,
            "run_spec_digest": self.run_spec_digest,
            "policy": self.policy,
            "policy_digest": self.policy_digest,
            "counts": self.counts,
            "results": [item.to_dict() for item in self.results],
        }


@dataclass(frozen=True)
class _CompileContext:
    """Batch-invariant digests reused by individual factor compilation."""

    catalog_digest: str
    registry_digest: str
    run_spec_digest: str
    policy_digest: str


def compile_catalog_factor(
    record: dict[str, Any],
    *,
    run_spec: FactorRunSpec,
    policy: CatalogCompilePolicy,
    catalog_digest: str,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
) -> CatalogCompileResult:
    """Compile one normalized catalog record without calling a Qlib provider."""
    context = _build_compile_context(
        catalog_digest=catalog_digest,
        registry=registry,
        run_spec=run_spec,
        policy=policy,
    )
    return _compile_catalog_factor(
        record,
        run_spec=run_spec,
        policy=policy,
        registry=registry,
        context=context,
    )


def _compile_catalog_factor(
    record: dict[str, Any],
    *,
    run_spec: FactorRunSpec,
    policy: CatalogCompilePolicy,
    registry: OperatorRegistry,
    context: _CompileContext,
) -> CatalogCompileResult:
    factor_id = str(record.get("factor_id") or "").strip()
    source_key = _optional_string(record.get("source_key"))
    formula = _optional_string(record.get("canonical_formula"))
    formula_hash = _optional_string(record.get("canonical_formula_hash"))
    formula_language = _optional_string(record.get("canonical_formula_language"))
    static = record.get("static_executability")

    def result(
        *,
        status: str,
        route: str,
        qlib_expression: str | None = None,
        reason_code: str | None = None,
        reason_detail: str | None = None,
        fields: list[str] | None = None,
        operators: list[str] | None = None,
        rewrite_steps: list[str] | None = None,
        execution_status: str | None = None,
        execution_plan: dict[str, Any] | None = None,
    ) -> CatalogCompileResult:
        return CatalogCompileResult(
            factor_id=factor_id,
            source_key=source_key,
            canonical_formula=formula,
            canonical_formula_hash=formula_hash,
            status=status,
            route=route,
            qlib_expression=qlib_expression,
            reason_code=reason_code,
            reason_detail=reason_detail,
            referenced_fields=fields or [],
            referenced_operators=operators or [],
            rewrite_steps=rewrite_steps or [],
            execution_status=execution_status,
            execution_plan=execution_plan,
            catalog_digest=context.catalog_digest,
            registry_digest=context.registry_digest,
            run_spec_digest=context.run_spec_digest,
            policy_digest=context.policy_digest,
        )

    if not factor_id:
        return result(
            status="invalid",
            route="unsupported",
            reason_code="missing_factor_id",
            reason_detail="Catalog record must provide a non-empty factor_id.",
        )
    if not formula or not formula_hash:
        return result(
            status="invalid",
            route="unsupported",
            reason_code="missing_canonical_formula",
            reason_detail="Catalog record must provide canonical_formula and canonical_formula_hash.",
        )
    if _digest_text(formula) != formula_hash:
        return result(
            status="invalid",
            route="unsupported",
            reason_code="canonical_formula_hash_mismatch",
            reason_detail="canonical_formula_hash does not match canonical_formula.",
        )
    if formula_language != CANONICAL_FORMULA_LANGUAGE:
        return result(
            status="invalid",
            route="unsupported",
            reason_code="unsupported_canonical_language",
            reason_detail=(
                "Qlib catalog compilation requires canonical_formula_language="
                f"{CANONICAL_FORMULA_LANGUAGE!r}."
            ),
        )
    if not isinstance(record.get("input_fields"), list):
        return result(
            status="invalid",
            route="unsupported",
            reason_code="invalid_input_fields",
            reason_detail="Catalog record must provide input_fields as a list.",
        )
    if not isinstance(static, dict):
        return result(
            status="invalid",
            route="unsupported",
            reason_code="missing_static_executability",
            reason_detail="Catalog record must include static_executability metadata.",
        )
    if not isinstance(static.get("fields"), dict) or not isinstance(static.get("operators"), dict):
        return result(
            status="invalid",
            route="unsupported",
            reason_code="invalid_static_executability",
            reason_detail="static_executability must include fields and operators mappings.",
        )

    fields = _string_list(static["fields"].get("referenced"))
    operators = _string_list(static["operators"].get("referenced"))
    external_fields = _string_list(static["fields"].get("external"))
    undeclared_fields = _string_list(static["fields"].get("not_declared_in_metadata"))
    classification = _optional_string(static.get("classification"))

    if factor_id not in policy.allowed_factor_ids:
        return result(
            status="blocked",
            route="unsupported",
            reason_code="not_allowlisted",
            reason_detail="Factor is not present in the supplied execution allowlist.",
            fields=fields,
            operators=operators,
        )
    if external_fields:
        return result(
            status="blocked",
            route="unsupported",
            reason_code="external_field_dependency",
            reason_detail="Factor requires fields outside the current Qlib data contract: "
            + ", ".join(external_fields),
            fields=fields,
            operators=operators,
        )
    if undeclared_fields:
        return result(
            status="invalid",
            route="unsupported",
            reason_code="field_metadata_mismatch",
            reason_detail="Canonical formula references fields absent from input_fields: "
            + ", ".join(undeclared_fields),
            fields=fields,
            operators=operators,
        )
    if classification not in SUPPORTED_STATIC_CLASSIFICATIONS:
        return result(
            status="blocked",
            route="unsupported",
            reason_code="static_execution_not_supported",
            reason_detail="Static executability classification is not eligible for the Qlib adapter: "
            + str(classification),
            fields=fields,
            operators=operators,
        )

    execution_plan = build_execution_plan(formula, registry=registry)
    operator_plan = build_operator_plan(formula, registry=registry)
    if execution_plan.root.reason_code == "parse_error":
        return result(
            status="blocked",
            route="unsupported",
            reason_code="parse_error",
            reason_detail=execution_plan.root.reason_detail,
            fields=fields,
            operators=operators,
            execution_status=execution_plan.status,
            execution_plan=execution_plan.to_dict(),
        )
    if execution_plan.status != "supported":
        unsupported = sorted(
            route.name
            for route in operator_plan.routes
            if route.route in {"native_gap", "native_postprocess"}
        )
        if not unsupported:
            unsupported = execution_plan.operators
        return result(
            status="blocked",
            route="unsupported",
            reason_code="operator_route_not_qlib",
            reason_detail="Operator route is outside the Qlib adapter: " + ", ".join(unsupported),
            fields=fields,
            operators=operators,
            execution_status=execution_plan.status,
            execution_plan=execution_plan.to_dict(),
        )
    route = (
        "rewrite" if operator_plan.rewrite_operators or operator_plan.mixed_operators else "direct"
    )
    try:
        qlib_expression = translate_to_qlib_expression(formula, registry=registry)
    except ValueError as exc:
        return result(
            status="blocked",
            route="unsupported",
            reason_code="translation_rejected",
            reason_detail=str(exc),
            fields=fields,
            operators=operators,
        )
    return result(
        status="compiled",
        route=route,
        qlib_expression=qlib_expression,
        fields=fields,
        operators=operators,
        rewrite_steps=sorted({*operator_plan.rewrite_operators, *operator_plan.mixed_operators}),
        execution_status=execution_plan.status,
        execution_plan=execution_plan.to_dict(),
    )


def compile_catalog_batch(
    catalog: dict[str, Any],
    *,
    run_spec: FactorRunSpec,
    policy: CatalogCompilePolicy,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
) -> CatalogCompileBatchResult:
    """Compile all factors in a catalog and retain every individual outcome."""
    factors = catalog.get("factors")
    if not isinstance(factors, list):
        raise ValueError("Unified catalog must contain a list-valued 'factors' field.")
    if not all(isinstance(record, dict) for record in factors):
        raise ValueError("Unified catalog factors must be object mappings.")
    factor_ids = [str(record.get("factor_id") or "").strip() for record in factors]
    duplicates = sorted({factor_id for factor_id in factor_ids if factor_ids.count(factor_id) > 1})
    if duplicates:
        raise ValueError(
            "Unified catalog factor_id values must be unique: " + ", ".join(duplicates)
        )

    context = _build_compile_context(
        catalog_digest=_digest(catalog),
        registry=registry,
        run_spec=run_spec,
        policy=policy,
    )
    results = [
        _compile_catalog_factor(
            record,
            run_spec=run_spec,
            policy=policy,
            registry=registry,
            context=context,
        )
        for record in factors
    ]
    return CatalogCompileBatchResult(
        catalog_digest=context.catalog_digest,
        registry_digest=context.registry_digest,
        run_spec=run_spec.to_dict(),
        run_spec_digest=context.run_spec_digest,
        policy=policy.to_dict(),
        policy_digest=context.policy_digest,
        results=results,
    )


def write_compile_report(
    report: CatalogCompileBatchResult,
    output_dir: str | Path,
) -> dict[str, str]:
    """Write JSON and flat CSV reports for a completed compile batch."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "compile_report.json"
    csv_path = destination / "compile_report.csv"
    json_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    fieldnames = [
        "factor_id",
        "source_key",
        "status",
        "route",
        "qlib_expression",
        "reason_code",
        "reason_detail",
        "canonical_formula_hash",
        "referenced_fields",
        "referenced_operators",
        "rewrite_steps",
        "execution_status",
        "catalog_digest",
        "registry_digest",
        "run_spec_digest",
        "policy_digest",
        "compiler_version",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in report.results:
            row = item.to_dict()
            row["referenced_fields"] = json.dumps(row["referenced_fields"], ensure_ascii=False)
            row["referenced_operators"] = json.dumps(
                row["referenced_operators"], ensure_ascii=False
            )
            row["rewrite_steps"] = json.dumps(row["rewrite_steps"], ensure_ascii=False)
            writer.writerow({name: row[name] for name in fieldnames})
    return {"json_path": str(json_path), "csv_path": str(csv_path)}


def _digest(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    )
    return _digest_text(payload)


def _build_compile_context(
    *,
    catalog_digest: str,
    registry: OperatorRegistry,
    run_spec: FactorRunSpec,
    policy: CatalogCompilePolicy,
) -> _CompileContext:
    return _CompileContext(
        catalog_digest=catalog_digest,
        registry_digest=_digest(registry.to_dict()),
        run_spec_digest=_digest(run_spec.to_dict()),
        policy_digest=_digest(policy.to_dict()),
    )


def _digest_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _optional_string(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


__all__ = [
    "COMPILER_VERSION",
    "CatalogCompileBatchResult",
    "CatalogCompilePolicy",
    "CatalogCompileResult",
    "compile_catalog_batch",
    "compile_catalog_factor",
    "write_compile_report",
]
