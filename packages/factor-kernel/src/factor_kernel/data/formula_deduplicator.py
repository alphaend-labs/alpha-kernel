"""Deterministic formula-level deduplication for the unified public catalog."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from typing import Any

from factor_kernel.formula_language import CANONICAL_FORMULA_LANGUAGE

DEDUPLICATION_METHOD = "exact_canonical_formula_hash"
PRIMARY_SOURCE_PRIORITY = ("alpha158", "alpha360", "wq101", "gtja191", "talib")
_SOURCE_PRIORITY = {source: index for index, source in enumerate(PRIMARY_SOURCE_PRIORITY)}


def deduplicate_factors(
    factors: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep one primary record per canonical expression and retain every alias.

    Source records are never mutated.  The canonical expression hash is safe to use
    because normalization has already removed source names and formatting variance;
    an explicit expression equality check guards against an accidental hash collision.
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for factor in factors:
        expression_hash = str(factor.get("canonical_formula_hash") or "")
        expression = str(factor.get("canonical_formula") or "")
        if not expression_hash or not expression:
            raise ValueError(f"Factor {factor.get('factor_id')!r} has no canonical formula/hash.")
        groups[expression_hash].append(factor)

    primary_factors: list[dict[str, Any]] = []
    duplicate_groups: list[dict[str, Any]] = []
    for expression_hash, records in groups.items():
        expressions = {str(record["canonical_formula"]) for record in records}
        if len(expressions) != 1:
            raise ValueError(
                f"Canonical formula hash collision for {expression_hash}: {len(expressions)} values."
            )
        ordered = sorted(records, key=_primary_sort_key)
        primary_source = ordered[0]
        mappings = [_source_mapping(record, primary=record is primary_source) for record in ordered]
        primary = deepcopy(primary_source)
        primary["formula_deduplication"] = {
            "method": DEDUPLICATION_METHOD,
            "group_hash": expression_hash,
            "primary_factor_id": primary["factor_id"],
            "source_record_count": len(ordered),
            "is_duplicate_group": len(ordered) > 1,
            "source_mappings": mappings,
        }
        primary_factors.append(primary)
        if len(ordered) > 1:
            duplicate_groups.append(
                {
                    "group_hash": expression_hash,
                    "canonical_formula": primary["canonical_formula"],
                    "primary_factor_id": primary["factor_id"],
                    "merged_factor_ids": [record["factor_id"] for record in ordered[1:]],
                    "source_mappings": mappings,
                }
            )

    primary_factors.sort(key=lambda factor: _source_order_key(factor, include_index=True))
    duplicate_groups.sort(key=lambda group: str(group["primary_factor_id"]))
    removed_count = len(factors) - len(primary_factors)
    summary = {
        "method": DEDUPLICATION_METHOD,
        "comparison_basis": f"{CANONICAL_FORMULA_LANGUAGE} exact normalized expression",
        "primary_source_priority": list(PRIMARY_SOURCE_PRIORITY),
        "source_record_count": len(factors),
        "unique_formula_count": len(primary_factors),
        "duplicate_group_count": len(duplicate_groups),
        "removed_duplicate_count": removed_count,
        "duplicate_groups": duplicate_groups,
    }
    return primary_factors, summary


def validate_deduplication(
    factors: list[dict[str, Any]], summary: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return catalog-level deduplication invariant failures."""
    issues: list[dict[str, Any]] = []
    hashes = [str(factor.get("canonical_formula_hash") or "") for factor in factors]
    if len(hashes) != len(set(hashes)):
        issues.append({"type": "duplicate_canonical_formula_hash"})
    if summary.get("unique_formula_count") != len(factors):
        issues.append({"type": "dedup_unique_count_mismatch"})
    if summary.get("source_record_count") != len(factors) + summary.get(
        "removed_duplicate_count", -1
    ):
        issues.append({"type": "dedup_source_count_mismatch"})
    if summary.get("duplicate_group_count") != len(summary.get("duplicate_groups", [])):
        issues.append({"type": "dedup_group_count_mismatch"})
    mapped_factor_ids: list[str] = []
    for factor in factors:
        metadata = factor.get("formula_deduplication")
        if not isinstance(metadata, dict):
            issues.append(
                {"type": "missing_formula_deduplication", "factor_id": factor.get("factor_id")}
            )
            continue
        mappings = metadata.get("source_mappings") or []
        mapped_factor_ids.extend(str(mapping.get("factor_id") or "") for mapping in mappings)
        primary_ids = [
            mapping.get("factor_id") for mapping in mappings if mapping.get("is_primary")
        ]
        if primary_ids != [factor.get("factor_id")]:
            issues.append({"type": "invalid_dedup_primary", "factor_id": factor.get("factor_id")})
        if metadata.get("source_record_count") != len(mappings):
            issues.append(
                {"type": "dedup_mapping_count_mismatch", "factor_id": factor.get("factor_id")}
            )
        if metadata.get("group_hash") != factor.get("canonical_formula_hash"):
            issues.append(
                {"type": "dedup_group_hash_mismatch", "factor_id": factor.get("factor_id")}
            )
        if bool(metadata.get("is_duplicate_group")) != (len(mappings) > 1):
            issues.append(
                {"type": "dedup_group_flag_mismatch", "factor_id": factor.get("factor_id")}
            )
    if len(mapped_factor_ids) != summary.get("source_record_count"):
        issues.append({"type": "dedup_global_mapping_count_mismatch"})
    if len(mapped_factor_ids) != len(set(mapped_factor_ids)) or "" in mapped_factor_ids:
        issues.append({"type": "dedup_source_factor_mapping_not_unique"})
    return issues


def _primary_sort_key(factor: dict[str, Any]) -> tuple[int, int, str]:
    source_index = factor.get("source_index")
    numeric_index = source_index if isinstance(source_index, int) else 2**31 - 1
    return (
        _SOURCE_PRIORITY.get(str(factor.get("source_key")), len(_SOURCE_PRIORITY)),
        numeric_index,
        str(factor.get("factor_id") or ""),
    )


def _source_order_key(factor: dict[str, Any], *, include_index: bool) -> tuple[int, int, str]:
    index = factor.get("source_index") if include_index else None
    numeric_index = index if isinstance(index, int) else 2**31 - 1
    return (
        _SOURCE_PRIORITY.get(str(factor.get("source_key")), len(_SOURCE_PRIORITY)),
        numeric_index,
        str(factor.get("factor_id") or ""),
    )


def _source_mapping(factor: dict[str, Any], *, primary: bool) -> dict[str, Any]:
    output = factor.get("output") or {}
    return {
        "factor_id": factor.get("factor_id"),
        "factor_name": factor.get("factor_name"),
        "source": factor.get("source"),
        "source_key": factor.get("source_key"),
        "source_factor_name": factor.get("source_factor_name"),
        "source_index": factor.get("source_index"),
        "bundle_id": factor.get("bundle_id"),
        "output_column": output.get("column"),
        "source_column": output.get("source_column"),
        "selector": output.get("selector"),
        "is_primary": primary,
    }


__all__ = [
    "DEDUPLICATION_METHOD",
    "PRIMARY_SOURCE_PRIORITY",
    "deduplicate_factors",
    "validate_deduplication",
]
