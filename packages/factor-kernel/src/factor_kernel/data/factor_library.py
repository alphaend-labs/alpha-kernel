"""Factor library: store factor formulas/metadata; panel values are built separately."""

from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from factor_kernel.config_tree import config_root_path, environment_root_path
from factor_kernel.factors.expr.execution_plan import build_execution_plan
from factor_kernel.factors.expr.operators import DEFAULT_OPERATOR_REGISTRY, analyze_operator_usage
from factor_kernel.factors.expr.source_profiles import (
    GTJA191_DOLPHINDB_V1,
    resolve_bundle_source_profile,
    source_profile_declaration_from_value,
)
from factor_kernel.kernel_capabilities import (
    field_registry_fingerprint,
    operator_registry_fingerprint,
)
from factor_kernel.registry import registry_path

from ..artifact_schemas import (
    BUNDLE_SCHEMA,
    FACTOR_SCHEMA,
    validate_instance,
    validate_instances,
)
from .config import load_config
from .formula_normalizer import CANONICAL_FORMULA_LANGUAGE, normalize_factor_formula
from .gtja191_factors import GTJA191_FACTOR_SET, extract_gtja191_factor_definitions
from .io import load_json, save_json
from .qlib_public_factors import PUBLIC_FACTOR_SETS as QLIB_PUBLIC_FACTOR_SETS
from .qlib_public_factors import extract_public_factor_definitions
from .talib_factors import TALIB_FACTOR_SET, extract_talib_factor_definitions
from .wq101_factors import WQ101_FACTOR_SET, extract_wq101_factor_definitions

PUBLIC_FACTOR_SETS = QLIB_PUBLIC_FACTOR_SETS | {
    WQ101_FACTOR_SET,
    GTJA191_FACTOR_SET,
    TALIB_FACTOR_SET,
}


def default_library_root() -> Path:
    """``$ALPHA_KERNEL_DATA_ROOT/factor_library``: the library root when a caller passes none."""
    return environment_root_path("factor_library", what="library_root")


FACTOR_SCHEMA_VERSION = "1.0.0"
BUNDLE_SCHEMA_VERSION = "1.1.0"
OPERATOR_REGISTRY_VERSION = "code:factor_kernel.factors.expr.operators"
FIELD_REGISTRY_VERSION = "1.2.0"

_FIELD_PATTERN = re.compile(r"\$?[A-Za-z_][A-Za-z0-9_]*\b")
_FIELD_ALIASES: dict[str, str] = {
    "open": "open",
    "$open": "open",
    "high": "high",
    "$high": "high",
    "low": "low",
    "$low": "low",
    "close": "close",
    "$close": "close",
    "volume": "volume",
    "vol": "volume",
    "$volume": "volume",
    "$vol": "volume",
    "amount": "amount",
    "money": "amount",
    "$amount": "amount",
    "$money": "amount",
    "vwap": "vwap",
    "$vwap": "vwap",
    "returns": "returns",
    "return": "returns",
    "$returns": "returns",
    "$return": "returns",
    "pre_close": "pre_close",
    "$pre_close": "pre_close",
    "adj_factor": "adj_factor",
    "$adj_factor": "adj_factor",
    "turnover": "turnover",
    "$turnover": "turnover",
    "market_cap": "market_cap",
    "cap": "market_cap",
    "$market_cap": "market_cap",
    "$cap": "market_cap",
    "industry": "industry",
    "indclass": "industry",
    "$industry": "industry",
    "$indclass": "industry",
    "industry_sector": "industry_sector",
    "$industry_sector": "industry_sector",
    "industry_subindustry": "industry_subindustry",
    "$industry_subindustry": "industry_subindustry",
    "index_open": "benchmark_open",
    "$index_open": "benchmark_open",
    "index_close": "benchmark_close",
    "$index_close": "benchmark_close",
    "benchmark_open": "benchmark_open",
    "$benchmark_open": "benchmark_open",
    "benchmark_close": "benchmark_close",
    "$benchmark_close": "benchmark_close",
    "mkt": "market_return",
    "$mkt": "market_return",
    "market_return": "market_return",
    "$market_return": "market_return",
    "smb": "smb",
    "$smb": "smb",
    "hml": "hml",
    "$hml": "hml",
    "is_st": "is_st",
    "$is_st": "is_st",
    "is_paused": "is_paused",
    "paused": "is_paused",
    "$is_paused": "is_paused",
    "$paused": "is_paused",
    "high_limit": "high_limit",
    "$high_limit": "high_limit",
    "low_limit": "low_limit",
    "$low_limit": "low_limit",
}


@lru_cache(maxsize=1)
def _registered_fields() -> frozenset[str]:
    """Load canonical field names from the packaged field registry."""
    payload = yaml.safe_load(registry_path("field_registry.yaml").read_text(encoding="utf-8"))
    return frozenset(
        str(item["name"]).strip().lower()
        for item in payload.get("fields", [])
        if isinstance(item, dict) and item.get("name")
    )


_SUPPORTED_FIELDS = _registered_fields()
_STATUS_BY_OPERATOR_STATUS = {
    "supported": "supported",
    "planned_operator": "partially_supported",
    "unsupported_operator": "unsupported_operator",
    "unknown_operator": "unsupported_operator",
}


def resolve_library_root(config: dict[str, Any]) -> Path:
    """Resolve factor library root from config paths or factor_library section."""
    lib_cfg = config.get("factor_library", {})
    explicit = lib_cfg.get("root_dir")
    if explicit:
        return Path(str(explicit))
    paths = config.get("paths", {})
    if "shared_data_root" in paths:
        return Path(str(paths["shared_data_root"])) / "factor_library"
    return Path(config_root_path(config, "factor_library", what="factor_library.root_dir"))


def bundle_dir(library_root: Path, factor_set: str) -> Path:
    """Return on-disk directory for one factor set bundle (market-agnostic)."""
    return library_root / "public" / str(factor_set).strip().lower()


def bundle_paths(library_root: Path, factor_set: str) -> dict[str, Path]:
    """Standard artifact paths for one factor set bundle."""
    root = bundle_dir(library_root, factor_set)
    return {
        "bundle_dir": root,
        "factors_path": root / "factors.json",
        "bundle_meta_path": root / "bundle.json",
        "operator_coverage_path": root / "operator_coverage.json",
        "field_coverage_path": root / "field_coverage.json",
        "panels_dir": root / "panels",
    }


def load_factor_definitions(
    library_root: Path | str, factor_set: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load stored factor formulas from the factor library."""
    paths = bundle_paths(Path(library_root), factor_set)
    if not paths["factors_path"].is_file():
        raise FileNotFoundError(
            f"Factor definitions not found for {factor_set!r}: {paths['factors_path']}"
        )
    payload = load_json(str(paths["factors_path"]))
    factors = payload.get("factors")
    if not isinstance(factors, list) or not factors:
        raise ValueError(
            f"Invalid factors.json for {factor_set!r}: missing non-empty 'factors' list."
        )
    meta = {
        "factor_set": payload.get("factor_set", factor_set),
        "bundle_id": payload.get("bundle_id"),
        "num_factors": len(factors),
        "factors_path": str(paths["factors_path"]),
        "bundle_meta_path": str(paths["bundle_meta_path"]),
    }
    if paths["bundle_meta_path"].is_file():
        meta.update(load_json(str(paths["bundle_meta_path"])))
        profile = resolve_bundle_source_profile(meta)
        if profile is not None:
            meta["source_profile"] = profile.declaration().to_dict()
    return factors, meta


def sync_public_factor_bundle(
    *,
    factor_set: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Sync one public factor set into the factor library (formulas + metadata only)."""
    key = str(factor_set).strip().lower()
    if key not in PUBLIC_FACTOR_SETS:
        raise ValueError(
            f"Unsupported factor_set={factor_set!r}. Supported: {sorted(PUBLIC_FACTOR_SETS)}"
        )

    library_root = resolve_library_root(config)
    paths = bundle_paths(library_root, key)
    raw_factors, meta = _extract_factor_definitions(key, config)
    bundle_id = _bundle_id_for_factor_set(key, meta)
    synced_at = _utc_now()

    paths["bundle_dir"].mkdir(parents=True, exist_ok=True)
    paths["panels_dir"].mkdir(parents=True, exist_ok=True)

    factors = normalize_factor_definitions(
        raw_factors,
        bundle_id=bundle_id,
        factor_set=key,
        source=str(meta.get("source", "unknown")),
        source_version=meta.get("source_version"),
        frequency=str(meta.get("frequency", "daily")),
    )
    bundle_source_profile = (
        GTJA191_DOLPHINDB_V1 if key == GTJA191_FACTOR_SET else meta.get("source_profile")
    )
    bundle_expression_language = _bundle_expression_language(key, meta, factors)
    _attach_execution_readiness(
        factors,
        source_profile=bundle_source_profile,
        expression_language=bundle_expression_language,
    )
    validation = validate_factor_bundle(factors, expected_count=len(raw_factors))
    operator_coverage = build_operator_coverage(bundle_id=bundle_id, factors=factors)
    field_coverage = build_field_coverage(bundle_id=bundle_id, factors=factors)

    factors_payload = {
        "bundle_id": bundle_id,
        "factor_set": key,
        "schema_version": FACTOR_SCHEMA_VERSION,
        "version": 1,
        "source": meta.get("source", "unknown"),
        "factors": factors,
    }
    # Validate before writing: a bundle that violates its own schema should not
    # reach disk, where downstream consumers would treat it as authoritative.
    validate_instances(FACTOR_SCHEMA, factors, label=f"{bundle_id}.factors")
    save_json(factors_payload, str(paths["factors_path"]))
    save_json(operator_coverage, str(paths["operator_coverage_path"]))
    save_json(field_coverage, str(paths["field_coverage_path"]))

    feature_cols = [str(item["factor_id"]) for item in factors]
    bundle_meta = {
        "bundle_id": bundle_id,
        "name": str(meta.get("factor_set", key)),
        "description": f"Public factor definitions for {key}.",
        "kind": "public",
        "storage": "formulas",
        "source": meta.get("source", "unknown"),
        "source_version": meta.get("source_version"),
        "factor_set": key,
        "factor_count": len(factors),
        "num_factors": len(factors),
        "frequency": str(meta.get("frequency", "daily")),
        "default_universe": meta.get("default_universe"),
        "expression_language": bundle_expression_language,
        "source_expression_language": _expression_language(meta),
        "source_profile": (
            bundle_source_profile.declaration().to_dict()
            if hasattr(bundle_source_profile, "declaration")
            else bundle_source_profile
        ),
        "operator_registry_version": OPERATOR_REGISTRY_VERSION,
        "field_registry_version": FIELD_REGISTRY_VERSION,
        # Content identity next to the legacy labels (internal #427): the version
        # string above never changes when an operator does.
        "operator_registry_fingerprint": operator_registry_fingerprint(),
        "field_registry_fingerprint": field_registry_fingerprint(),
        "semantic_version": BUNDLE_SCHEMA_VERSION,
        "license": meta.get("license", "unknown"),
        "citation": _citation_from_meta(meta),
        "source_url": _source_url_from_meta(meta),
        "formula_status": _bundle_formula_status(
            factors,
            source_profile=bundle_source_profile,
            expression_language=bundle_expression_language,
        ),
        "panel_status": "not_built",
        "validation_status": "schema_valid" if validation["valid"] else "invalid",
        **meta,
        "feature_cols": feature_cols,
        "artifacts": {
            "factors_path": str(paths["factors_path"]),
            "operator_coverage_path": str(paths["operator_coverage_path"]),
            "field_coverage_path": str(paths["field_coverage_path"]),
            "panels_dir": str(paths["panels_dir"]),
        },
        "validation": validation,
        "created_at": synced_at,
        "updated_at": synced_at,
        "synced_at": synced_at,
        "notes": [
            "Definitions are persisted separately from factor-value panels.",
            "raw_expression is preserved; canonical_expression is the executable formula boundary.",
        ],
    }
    validate_instance(BUNDLE_SCHEMA, bundle_meta, label=f"{bundle_id}.bundle")
    save_json(bundle_meta, str(paths["bundle_meta_path"]))

    registry = build_global_registry(library_root)
    save_json(registry, str(library_root / "registry.json"))

    return {
        "bundle_id": bundle_id,
        "library_root": str(library_root),
        "factors_path": str(paths["factors_path"]),
        "bundle_meta_path": str(paths["bundle_meta_path"]),
        "operator_coverage_path": str(paths["operator_coverage_path"]),
        "field_coverage_path": str(paths["field_coverage_path"]),
        "registry_path": str(library_root / "registry.json"),
        "num_factors": len(factors),
        "validation_status": bundle_meta["validation_status"],
        "operator_coverage": _coverage_summary(operator_coverage),
        "field_coverage": _coverage_summary(field_coverage),
        "feature_cols_preview": feature_cols[:3]
        + (["..."] if len(feature_cols) > 5 else [])
        + feature_cols[-2:],
    }


def run_factor_library_sync(
    config_path: str,
    *,
    factor_sets: list[str] | None = None,
) -> dict[str, Any]:
    """Sync configured public factor sets (formulas only) into the factor library."""
    config = load_config(config_path)
    lib_cfg = config.setdefault("factor_library", {})
    selected_sets = factor_sets or _configured_factor_sets(lib_cfg)
    if not selected_sets:
        raise ValueError(
            "No factor sets selected. Configure factor_library.public_sets or pass --factor-set."
        )

    results: list[dict[str, Any]] = []
    for factor_set in selected_sets:
        key = str(factor_set).strip().lower()
        if key not in PUBLIC_FACTOR_SETS:
            raise ValueError(
                f"Unsupported factor_set={factor_set!r}. Supported: {sorted(PUBLIC_FACTOR_SETS)}"
            )
        results.append(sync_public_factor_bundle(factor_set=key, config=config))

    library_root = resolve_library_root(config)
    registry = build_global_registry(library_root)
    save_json(registry, str(library_root / "registry.json"))
    save_json(
        {"registry_version": registry["registry_version"]},
        str(library_root / "registry_version.json"),
    )

    report = {
        "config_path": config_path,
        "library_root": str(library_root),
        "factor_sets": selected_sets,
        "bundles": results,
        "registry_path": str(library_root / "registry.json"),
        "completed_at": _utc_now(),
    }
    report_dir = library_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = (
        report_dir / f"sync_public_factors_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    save_json(report, str(report_path))
    report["report_path"] = str(report_path)
    return report


def normalize_factor_definitions(
    factors: list[dict[str, Any]],
    *,
    bundle_id: str,
    factor_set: str,
    source: str,
    source_version: str | None = None,
    frequency: str = "daily",
) -> list[dict[str, Any]]:
    """Convert extractor output to the common definition schema without computing values."""
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(factors, start=1):
        factor_id = str(item.get("factor_id") or f"{factor_set}_{idx:03d}")
        raw_expression = _raw_expression(item)
        expression_lang = _expression_language(item)
        needs_translation = _needs_translation_before_operator_analysis(expression_lang)
        canonicalize_source = factor_set in {WQ101_FACTOR_SET, GTJA191_FACTOR_SET}
        canonicalization_issues: list[str] = []
        canonicalization_status = "not_required"
        source_formula = _translation_source_formula(item, raw_expression)
        if canonicalize_source and needs_translation and source_formula:
            canonical = normalize_factor_formula(
                item,
                factor_set=factor_set,
                source_formula=source_formula,
            )
            canonical_expression = canonical.expression or None
            canonicalization_issues = list(canonical.issues)
            canonicalization_status = canonical.status
        elif canonicalize_source and needs_translation:
            canonical_expression = None
            canonicalization_status = "missing_source_formula"
        elif raw_expression and not needs_translation:
            canonical_expression = canonicalize_expression(raw_expression)
        elif needs_translation:
            canonical_expression = None
            canonicalization_status = "pending_translation"
        else:
            canonical_expression = None

        if canonical_expression:
            analysis = analyze_operator_usage(canonical_expression)
            fields, unsupported_fields = extract_required_fields(canonical_expression)
            parser_status = _parser_status(analysis.support_status, unsupported_fields)
            if "source_unimplemented" in canonicalization_issues:
                parser_status = "parse_error"
        else:
            analysis = analyze_operator_usage("")
            if needs_translation:
                fields = []
                unsupported_fields = []
                parser_status = "pending_translation"
            else:
                fields, unsupported_fields = extract_required_fields(raw_expression or "")
                parser_status = _parser_status(analysis.support_status, unsupported_fields)
        expression_hash = _expression_hash(canonical_expression)
        normalized.append(
            {
                "factor_id": factor_id,
                "factor_name": str(
                    item.get("gtja_name")
                    or item.get("wq_name")
                    or item.get("factor_name")
                    or item.get("qlib_name")
                    or item.get("name")
                    or factor_id
                ),
                "bundle_id": bundle_id,
                "source": source,
                "source_version": source_version,
                "source_expression_language": expression_lang,
                "raw_expression": raw_expression,
                "canonical_expression": canonical_expression,
                "canonical_formula_language": (
                    CANONICAL_FORMULA_LANGUAGE if canonical_expression else None
                ),
                "canonicalization_status": canonicalization_status,
                "canonicalization_issues": canonicalization_issues,
                "description": item.get("description") or item.get("paper_formula"),
                "category": item.get("category"),
                "frequency": frequency,
                "required_fields": fields,
                "required_operators": analysis.operators,
                "citation": item.get("citation"),
                "license": item.get("license", "unknown"),
                "url": item.get("url"),
                "parser_status": parser_status,
                "compute_status": "not_built",
                "validation_status": "pending",
                "unsupported_reason": (
                    _translation_reason(canonicalization_issues, expression_lang)
                    if needs_translation and canonicalization_issues
                    else (
                        _unsupported_reason(analysis, unsupported_fields)
                        if needs_translation and canonical_expression
                        else (
                            f"pending_translation:{expression_lang}"
                            if needs_translation
                            else _unsupported_reason(analysis, unsupported_fields)
                        )
                    )
                ),
                "expression_hash": expression_hash,
                "semantic_version": FACTOR_SCHEMA_VERSION,
                "metadata": _metadata_without_schema_fields(item),
            }
        )
    return normalized


def canonicalize_expression(expression: str | None) -> str | None:
    """Return deterministic static expression text while preserving semantics."""
    if expression is None:
        return None
    text = str(expression).strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*([(),+\-*/<>={}])\s*", r"\1", text)
    return text


def extract_required_fields(expression: str) -> tuple[list[str], list[str]]:
    """Extract canonical field usage from known aliases; report unsupported data fields."""
    fields: set[str] = set()
    unsupported: set[str] = set()
    for token in _FIELD_PATTERN.findall(str(expression)):
        key = token.lower()
        canonical = _FIELD_ALIASES.get(key)
        if canonical:
            fields.add(canonical)
            if canonical not in _SUPPORTED_FIELDS:
                unsupported.add(canonical)
        elif token.startswith("$"):
            unsupported.add(token[1:].lower())
    return sorted(fields), sorted(unsupported)


def build_operator_coverage(*, bundle_id: str, factors: list[dict[str, Any]]) -> dict[str, Any]:
    """Build bundle-level static operator coverage report."""
    operator_frequency: Counter[str] = Counter()
    unknown: Counter[str] = Counter()
    planned: Counter[str] = Counter()
    unsupported: Counter[str] = Counter()
    supported_factor_ids: list[str] = []
    ambiguous_factor_ids: list[str] = []
    has_execution_status = any("execution_status" in factor for factor in factors)

    for factor in factors:
        factor_ops = list(factor.get("required_operators", []))
        operator_frequency.update(factor_ops)
        for op in factor_ops:
            spec = DEFAULT_OPERATOR_REGISTRY.get(str(op))
            if spec is None:
                unknown[str(op)] += 1
            elif spec.support_level == "planned":
                planned[str(op)] += 1
            elif not spec.is_runnable:
                unsupported[str(op)] += 1
            elif spec.support_level == "ambiguous":
                ambiguous_factor_ids.append(str(factor["factor_id"]))
        if (
            factor.get("execution_status") == "ready"
            if has_execution_status
            else factor.get("parser_status") == "supported"
        ):
            supported_factor_ids.append(str(factor["factor_id"]))

    total = len(factors)
    ambiguous_count = len(set(ambiguous_factor_ids))
    unsupported_factor_count = (
        sum(1 for factor in factors if factor.get("execution_status") == "blocked")
        if has_execution_status
        else sum(
            1
            for factor in factors
            if factor.get("parser_status")
            in {"unsupported_operator", "unsupported_field", "parse_error"}
        )
    )
    pending_translation_count = sum(
        1 for factor in factors if factor.get("parser_status") == "pending_translation"
    )
    partially_supported = (
        sum(
            1
            for factor in factors
            if factor.get("execution_status") == "ready"
            and factor.get("parser_status") == "partially_supported"
        )
        if has_execution_status
        else sum(1 for factor in factors if factor.get("parser_status") == "partially_supported")
    )
    return {
        "bundle_id": bundle_id,
        "total_factors": total,
        "supported_factors": len(supported_factor_ids),
        "partially_supported_factors": partially_supported,
        "unsupported_factors": unsupported_factor_count,
        "pending_translation_factors": pending_translation_count,
        "ambiguous_factors": ambiguous_count,
        "operator_frequency": dict(sorted(operator_frequency.items())),
        "unknown_operators": dict(sorted(unknown.items())),
        "planned_operators": dict(sorted(planned.items())),
        "unsupported_operators": dict(sorted(unsupported.items())),
        "supported_factor_ids": supported_factor_ids,
        "execution_status_counts": dict(
            sorted(
                Counter(
                    str(factor.get("execution_status"))
                    for factor in factors
                    if factor.get("execution_status")
                ).items()
            )
        ),
        "execution_reason_counts": dict(
            sorted(
                Counter(
                    str(factor.get("execution_reason_code"))
                    for factor in factors
                    if factor.get("execution_reason_code")
                ).items()
            )
        ),
    }


def build_field_coverage(*, bundle_id: str, factors: list[dict[str, Any]]) -> dict[str, Any]:
    """Build bundle-level canonical field coverage report."""
    field_frequency: Counter[str] = Counter()
    unsupported: set[str] = set()
    for factor in factors:
        fields = [str(field) for field in factor.get("required_fields", [])]
        field_frequency.update(fields)
        raw_reason = str(factor.get("unsupported_reason") or "")
        if raw_reason.startswith("unsupported_fields:"):
            unsupported.update(
                part.strip() for part in raw_reason.split(":", 1)[1].split(",") if part.strip()
            )
    return {
        "bundle_id": bundle_id,
        "total_factors": len(factors),
        "field_frequency": dict(sorted(field_frequency.items())),
        "supported_fields": sorted(set(field_frequency) & _SUPPORTED_FIELDS),
        "unsupported_fields": sorted(unsupported),
        "ambiguous_fields": [],
    }


def validate_factor_bundle(
    factors: list[dict[str, Any]], *, expected_count: int | None = None
) -> dict[str, Any]:
    """Validate schema, consistency, and duplicate definition identifiers."""
    issues: list[dict[str, Any]] = []
    ids = [str(item.get("factor_id", "")) for item in factors]
    duplicate_ids = sorted(item for item, count in Counter(ids).items() if count > 1)
    hashes = [
        str(item.get("expression_hash", "")) for item in factors if item.get("expression_hash")
    ]
    duplicate_hashes = sorted(item for item, count in Counter(hashes).items() if count > 1)
    expressions = [
        str(item.get("canonical_expression", ""))
        for item in factors
        if item.get("canonical_expression")
    ]
    duplicate_expressions = sorted(
        item for item, count in Counter(expressions).items() if count > 1
    )

    if expected_count is not None and len(factors) != int(expected_count):
        issues.append(
            {
                "type": "factor_count_mismatch",
                "expected": int(expected_count),
                "actual": len(factors),
            }
        )
    for factor in factors:
        factor_issues: list[dict[str, Any]] = []
        for required in ["factor_id", "factor_name", "bundle_id", "source", "frequency"]:
            if not factor.get(required):
                factor_issues.append(
                    {
                        "type": "missing_required",
                        "factor_id": factor.get("factor_id"),
                        "field": required,
                    }
                )
        if not isinstance(factor.get("required_fields"), list):
            factor_issues.append(
                {
                    "type": "invalid_list",
                    "factor_id": factor.get("factor_id"),
                    "field": "required_fields",
                }
            )
        if not isinstance(factor.get("required_operators"), list):
            factor_issues.append(
                {
                    "type": "invalid_list",
                    "factor_id": factor.get("factor_id"),
                    "field": "required_operators",
                }
            )
        canonical = factor.get("canonical_expression")
        expression_hash = factor.get("expression_hash")
        if canonical and expression_hash != _expression_hash(str(canonical)):
            factor_issues.append(
                {"type": "expression_hash_mismatch", "factor_id": factor.get("factor_id")}
            )
        issues.extend(factor_issues)
        factor["validation_status"] = "invalid" if factor_issues else "schema_valid"

    for duplicate_id in duplicate_ids:
        issues.append({"type": "duplicate_factor_id", "factor_id": duplicate_id})
    for duplicate_hash in duplicate_hashes:
        issues.append({"type": "duplicate_expression_hash", "expression_hash": duplicate_hash})
    for duplicate_expression in duplicate_expressions:
        issues.append(
            {"type": "duplicate_canonical_expression", "canonical_expression": duplicate_expression}
        )
    return {
        "valid": not any(
            issue["type"]
            in {
                "missing_required",
                "invalid_list",
                "expression_hash_mismatch",
                "factor_count_mismatch",
            }
            for issue in issues
        ),
        "issues": issues,
        "duplicate_factor_ids": duplicate_ids,
        "duplicate_expression_hashes": duplicate_hashes,
        "duplicate_canonical_expressions": duplicate_expressions,
    }


def build_global_registry(library_root: Path) -> dict[str, Any]:
    """Generate registry.json from bundle metadata files."""
    bundles: list[dict[str, Any]] = []
    public_root = library_root / "public"
    if public_root.exists():
        for meta_path in sorted(public_root.glob("*/bundle.json")):
            meta = load_json(str(meta_path))
            bundles.append(
                {
                    "bundle_id": meta["bundle_id"],
                    "path": meta_path.parent.relative_to(library_root).as_posix(),
                    "factor_count": int(meta.get("factor_count", meta.get("num_factors", 0))),
                    "formula_status": meta.get("formula_status", "ready"),
                    "panel_status": meta.get("panel_status", "not_built"),
                    "validation_status": meta.get("validation_status", "pending"),
                    "frequency": meta.get("frequency", "daily"),
                    "source": meta.get("source", "unknown"),
                    "updated_at": meta.get("updated_at"),
                }
            )
    return {
        "registry_version": "1.0.0",
        "version": 3,
        "description": "AlphaEnd factor library registry generated from bundle metadata.",
        "storage": "formulas",
        "library_root": str(library_root),
        "generated_at": _utc_now(),
        "bundles": bundles,
        "updated_at": _utc_now(),
    }


def _configured_factor_sets(lib_cfg: dict[str, Any]) -> list[str]:
    public_sets = lib_cfg.get("public_sets")
    if isinstance(public_sets, list) and public_sets:
        out: list[str] = []
        for item in public_sets:
            if isinstance(item, str):
                out.append(item.strip().lower())
            elif isinstance(item, dict) and item.get("factor_set"):
                out.append(str(item["factor_set"]).strip().lower())
        return out
    return ["alpha158", "alpha360", WQ101_FACTOR_SET, GTJA191_FACTOR_SET, TALIB_FACTOR_SET]


def _extract_factor_definitions(
    factor_set: str,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Route factor-set sync to the appropriate public definition extractor."""
    key = str(factor_set).strip().lower()
    if key == WQ101_FACTOR_SET:
        lib_cfg = config.get("factor_library", {})
        source_path = lib_cfg.get("wq101_source_path")
        return extract_wq101_factor_definitions(source_path=source_path)
    if key == GTJA191_FACTOR_SET:
        lib_cfg = config.get("factor_library", {})
        return extract_gtja191_factor_definitions(
            source_path=lib_cfg.get("gtja191_source_path"),
            prepare_path=lib_cfg.get("gtja191_prepare_path"),
        )
    if key == TALIB_FACTOR_SET:
        lib_cfg = config.get("factor_library", {})
        return extract_talib_factor_definitions(
            manifest_path=lib_cfg.get("talib_manifest_path"),
            prefer_live_metadata=bool(lib_cfg.get("talib_prefer_live_metadata", True)),
        )
    return extract_public_factor_definitions(key)


def _bundle_id_for_factor_set(factor_set: str, meta: dict[str, Any]) -> str:
    source = str(meta.get("source", "unknown")).strip().lower()
    if source == "worldquant":
        return f"worldquant.{factor_set}"
    if source == "qlib":
        return f"qlib.{factor_set}"
    return f"{source}.{factor_set}"


def _raw_expression(item: dict[str, Any]) -> str | None:
    for key in ["raw_expression", "expression", "formula", "paper_formula", "dolphindb_body"]:
        value = item.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return None


def _translation_source_formula(item: dict[str, Any], raw_expression: str | None) -> str:
    """Select the audited normalization input before source provenance fallbacks."""
    for key in ("normalization_formula", "paper_formula", "dolphindb_body"):
        source_formula = item.get(key)
        if source_formula is not None and str(source_formula).strip():
            return str(source_formula)
    return str(raw_expression or "")


def _translation_reason(issues: list[str], expression_lang: str) -> str:
    if issues:
        return "canonicalization_issues:" + ",".join(sorted(set(issues)))
    return f"pending_translation:{expression_lang}"


def _bundle_expression_language(
    factor_set: str,
    meta: dict[str, Any],
    factors: list[dict[str, Any]],
) -> str:
    """Persist the language consumers should execute, while retaining source provenance."""
    source_language = _expression_language(meta)
    if factor_set in {WQ101_FACTOR_SET, GTJA191_FACTOR_SET} and any(
        item.get("canonical_expression") for item in factors
    ):
        return CANONICAL_FORMULA_LANGUAGE
    return source_language


def _execution_source_profile(source_profile: Any | None) -> Any | None:
    """Return a source-profile reference accepted by the execution planner."""
    if source_profile is None or hasattr(source_profile, "declaration"):
        return source_profile
    return source_profile_declaration_from_value(source_profile)


def _attach_execution_readiness(
    factors: list[dict[str, Any]],
    *,
    source_profile: Any | None,
    expression_language: str,
) -> None:
    """Persist the execution planner's readiness and reason for every factor."""
    profile_ref = _execution_source_profile(source_profile)
    for factor in factors:
        expression = str(factor.get("canonical_expression") or "").strip()
        issues = {str(item) for item in factor.get("canonicalization_issues") or []}
        reason_code: str | None = None
        reason_detail: str | None = None
        status = "blocked"

        if "source_unimplemented" in issues:
            reason_code = "source_unimplemented"
            reason_detail = "The source definition has no implemented canonical adapter."
        elif not expression:
            reason_code = (
                "pending_translation:"
                + str(factor.get("source_expression_language") or _expression_language(factor))
                if factor.get("parser_status") == "pending_translation"
                else "missing_canonical_expression"
            )
            reason_detail = "Factor has no canonical expression available for planning."
        else:
            _, unsupported_fields = extract_required_fields(expression)
            if unsupported_fields:
                reason_code = "unsupported_field"
                reason_detail = "Unregistered canonical fields: " + ", ".join(unsupported_fields)
            else:
                try:
                    plan = build_execution_plan(
                        expression,
                        expression_language=expression_language,
                        source_profile=profile_ref,
                    )
                except (TypeError, ValueError) as exc:
                    reason_code = "parse_error"
                    reason_detail = str(exc)
                else:
                    status = str(plan.evaluation_status)
                    reason_code = plan.evaluation_reason_code
                    reason_detail = plan.evaluation_reason_detail
                    if status != "ready" and reason_code is None:
                        reason_code = "execution_blocked"
                    if status != "ready" and reason_detail is None:
                        reason_detail = "Execution plan is not ready."

        factor["execution_status"] = status
        factor["execution_reason_code"] = reason_code
        factor["execution_reason_detail"] = reason_detail


def _bundle_formula_status(
    factors: list[dict[str, Any]],
    *,
    source_profile: Any | None = None,
    expression_language: str = CANONICAL_FORMULA_LANGUAGE,
) -> str:
    """Summarize the execution planner's persisted readiness for every factor.

    Bundles owned by a non-canonical backend (TA-Lib sets run through the Python
    TA-Lib path and never reach the canonical evaluator) report
    ``not_applicable``: canonical readiness is the wrong lens for them.
    """
    if str(expression_language).strip().lower() == "talib":
        return "not_applicable"
    if not factors:
        return "failed"

    if any("execution_status" not in factor for factor in factors):
        _attach_execution_readiness(
            factors,
            source_profile=source_profile,
            expression_language=expression_language,
        )

    ready_count = sum(1 for factor in factors if factor.get("execution_status") == "ready")

    if ready_count == 0:
        return "failed"
    if ready_count < len(factors):
        return "partial"
    return "ready"


def _metadata_without_schema_fields(item: dict[str, Any]) -> dict[str, Any]:
    schema_keys = {
        "factor_id",
        "factor_name",
        "raw_expression",
        "expression",
        "formula",
        "description",
        "category",
        "citation",
        "license",
        "url",
    }
    return {key: value for key, value in item.items() if key not in schema_keys}


def _parser_status(operator_status: str, unsupported_fields: list[str]) -> str:
    if unsupported_fields:
        return "unsupported_field"
    return _STATUS_BY_OPERATOR_STATUS.get(operator_status, "parse_error")


def _needs_translation_before_operator_analysis(expression_lang: str) -> bool:
    return expression_lang.strip().lower() in {"dolphindb", "talib"}


def _unsupported_reason(analysis: Any, unsupported_fields: list[str]) -> str | None:
    if unsupported_fields:
        return "unsupported_fields:" + ",".join(unsupported_fields)
    if analysis.unknown_operators:
        return "unknown_operators:" + ",".join(analysis.unknown_operators)
    if analysis.unsupported_operators:
        return "unsupported_operators:" + ",".join(analysis.unsupported_operators)
    if analysis.planned_operators:
        return "planned_operators:" + ",".join(analysis.planned_operators)
    return None


def _expression_hash(expression: str | None) -> str | None:
    if not expression:
        return None
    return hashlib.sha256(str(expression).encode("utf-8")).hexdigest()


def _expression_language(meta: dict[str, Any]) -> str:
    return str(meta.get("expression_language") or meta.get("expression_lang") or "qlib")


def _source_url_from_meta(meta: dict[str, Any]) -> str | None:
    upstream = meta.get("upstream")
    if isinstance(upstream, dict):
        for key in ["source_url", "dolphindb_module_url", "dolphindb_tutorial_url", "paper"]:
            if upstream.get(key):
                return str(upstream[key])
    return meta.get("source_url") or meta.get("url")


def _citation_from_meta(meta: dict[str, Any]) -> str | None:
    upstream = meta.get("upstream")
    if isinstance(upstream, dict) and upstream.get("paper"):
        return str(upstream["paper"])
    return meta.get("citation")


def _coverage_summary(report: dict[str, Any]) -> dict[str, Any]:
    return {
        key: report.get(key)
        for key in [
            "total_factors",
            "supported_factors",
            "unsupported_factors",
            "partially_supported_factors",
            "pending_translation_factors",
            "unsupported_fields",
            "unknown_operators",
            "unsupported_operators",
            "planned_operators",
            "execution_status_counts",
            "execution_reason_counts",
        ]
        if key in report
    }


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sync public factor sets (Alpha158/Alpha360/WQ101/GTJA191/TA-Lib) into the factor library.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        # No default: library configs extend the consumer's config tree and
        # live with it, not in this package (internal #435).
        help="Factor library config YAML path.",
    )
    parser.add_argument(
        "--factor-set",
        action="append",
        dest="factor_sets",
        help="Factor set to sync (repeatable): alpha158, alpha360, wq101, gtja191, talib.",
    )
    return parser


def main() -> None:
    """CLI entrypoint for ``python scripts/build_factor_library.py``."""
    args = _build_arg_parser().parse_args()
    summary = run_factor_library_sync(
        args.config,
        factor_sets=args.factor_sets,
    )

    print("Factor library sync completed (formulas + metadata).")
    print(f"Library root: {summary['library_root']}")
    for bundle in summary["bundles"]:
        print(
            f"- {bundle['bundle_id']}: {bundle['num_factors']} factors -> {bundle['factors_path']}"
        )
    print(f"Registry: {summary['registry_path']}")
    print(f"Report: {summary['report_path']}")


__all__ = [
    "build_field_coverage",
    "build_global_registry",
    "build_operator_coverage",
    "bundle_dir",
    "bundle_paths",
    "canonicalize_expression",
    "default_library_root",
    "extract_required_fields",
    "load_factor_definitions",
    "normalize_factor_definitions",
    "resolve_library_root",
    "run_factor_library_sync",
    "sync_public_factor_bundle",
    "validate_factor_bundle",
]
