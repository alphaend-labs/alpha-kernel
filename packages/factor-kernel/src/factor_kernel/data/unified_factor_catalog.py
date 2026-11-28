"""Build a non-destructive, source-neutral catalog of public factor definitions."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..artifact_schemas import UNIFIED_CATALOG_SCHEMA, validate_instance
from .factor_library import default_library_root
from .formula_deduplicator import deduplicate_factors, validate_deduplication
from .formula_normalizer import (
    CANONICAL_FORMULA_LANGUAGE,
    CANONICAL_PARAMETER_ORDER,
    MISSING_VALUE_POLICY,
    MISSING_VALUE_POLICY_ID,
    normalize_factor_formula,
)
from .io import load_json, save_json
from .static_executability import (
    CLASSIFICATION_LABELS,
    check_factor_executability,
    summarize_executability,
)

CATALOG_SCHEMA_VERSION = "2.0.0"
CATALOG_ID = "alphaend.public_factors"
DEFAULT_CATALOG_NAME = "unified_factor_catalog.json"
PUBLIC_FACTOR_SETS = ("alpha158", "alpha360", "wq101", "gtja191", "talib")

_SOURCE_LABELS = {
    "alpha158": "Alpha158",
    "alpha360": "Alpha360",
    "wq101": "WorldQuant Alpha101",
    "gtja191": "国泰君安 Alpha191",
    "talib": "TA-Lib",
}
_FIELD_ALIASES = {
    "vol": "volume",
    "volume": "volume",
    "cap": "market_cap",
    "indclass": "industry",
    "index_open": "benchmark_open",
    "index_close": "benchmark_close",
    "mkt": "market_return",
    "smb": "smb",
    "hml": "hml",
}
_FIELD_PATTERN = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)\b")
_INTEGER_PATTERN = re.compile(r"^[+]?(\d+)(?:\.0+)?$")
_NUMBER_PATTERN = re.compile(r"^[+]?(\d+(?:\.\d+)?)$")

# Zero-based argument positions that carry a trading-day window or lag.
_WINDOW_ARGUMENTS: dict[str, tuple[int, ...]] = {
    "ref": (1,),
    "delay": (1,),
    "delta": (1,),
    "mean": (1,),
    "std": (1,),
    "stddev": (1,),
    "var": (1,),
    "sum": (1,),
    "count": (1,),
    "max": (1,),
    "min": (1,),
    "rank": (1,),
    "tsrank": (1,),
    "ts_rank": (1,),
    "tsmax": (1,),
    "ts_max": (1,),
    "tsmin": (1,),
    "ts_min": (1,),
    "ts_argmax": (1,),
    "ts_argmin": (1,),
    "argmax": (1,),
    "argmin": (1,),
    "quantile": (1,),
    "mad": (1,),
    "skew": (1,),
    "slope": (1,),
    "rsquare": (1,),
    "resi": (1,),
    "ema": (1,),
    "wma": (1,),
    "ma": (1,),
    "smean": (1,),
    "decaylinear": (1,),
    "decay_linear": (1,),
    "highday": (1,),
    "lowday": (1,),
    "corr": (2,),
    "correlation": (2,),
    "cov": (2,),
    "covariance": (2,),
    "sumif": (1,),
    "sma": (1,),
    "product": (1,),
    "prod": (1,),
    "sequence": (0,),
    "regbeta": (2,),
    "regresi": (4,),
}


def build_unified_factor_catalog(
    library_root: str | Path | None = None,
    *,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Normalize the five public bundles without modifying their source files."""
    root = Path(library_root) if library_root is not None else default_library_root()
    factors: list[dict[str, Any]] = []
    bundle_summaries: list[dict[str, Any]] = []
    for factor_set in PUBLIC_FACTOR_SETS:
        bundle_dir = root / "public" / factor_set
        payload = load_json(str(bundle_dir / "factors.json"))
        bundle = load_json(str(bundle_dir / "bundle.json"))
        source_factors = payload.get("factors")
        if not isinstance(source_factors, list) or not source_factors:
            raise ValueError(f"Invalid public factor bundle {factor_set!r}: no factors list.")
        source_factors = [source_factor_record(item) for item in source_factors]

        talib_outputs = _talib_output_groups(source_factors) if factor_set == "talib" else {}
        normalized = [
            normalize_public_factor(
                item,
                factor_set=factor_set,
                bundle_id=str(payload.get("bundle_id") or bundle.get("bundle_id") or factor_set),
                talib_outputs=talib_outputs,
            )
            for item in source_factors
        ]
        factors.extend(normalized)
        bundle_summaries.append(
            {
                "factor_set": factor_set,
                "source": _SOURCE_LABELS[factor_set],
                "bundle_id": normalized[0]["bundle_id"],
                "factor_count": len(normalized),
                "source_factors_path": str(bundle_dir / "factors.json"),
                "source_bundle_path": str(bundle_dir / "bundle.json"),
            }
        )

    source_record_counts = Counter(factor["source_key"] for factor in factors)
    source_record_count = len(factors)
    factors, deduplication = deduplicate_factors(factors)
    validation = validate_unified_factor_catalog(
        factors,
        source_record_counts=source_record_counts,
        deduplication=deduplication,
    )
    if not validation["valid"]:
        raise ValueError(f"Unified factor catalog validation failed: {validation['issues'][:5]}")

    catalog = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "catalog_id": CATALOG_ID,
        "description": "Unified definitions and metadata for all public factor families.",
        "library_root": str(root),
        "canonical_formula_language": CANONICAL_FORMULA_LANGUAGE,
        "canonical_parameter_order": CANONICAL_PARAMETER_ORDER,
        "missing_value_policies": {MISSING_VALUE_POLICY_ID: MISSING_VALUE_POLICY},
        "factor_count": len(factors),
        "source_record_count": source_record_count,
        "sources": bundle_summaries,
        "validation": validation,
        "formula_deduplication_summary": deduplication,
        "static_executability_summary": summarize_executability(factors),
        "factors": factors,
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }
    if output_path is not None:
        # Validate before writing: see factor_library for the same reasoning.
        validate_instance(UNIFIED_CATALOG_SCHEMA, catalog, label="unified_factor_catalog")
        save_json(catalog, str(output_path))
    return catalog


def source_factor_record(item: dict[str, Any]) -> dict[str, Any]:
    """Return the source-shaped view of a bundle record.

    ``run_factor_library_sync`` writes the source formula as ``raw_expression`` and
    moves the remaining source fields (``qlib_name``, ``paper_formula``,
    ``parameters``, ``output_name`` ...) under ``metadata``. Older bundles keep
    them at the top level under ``expression``. Both are accepted; top-level keys
    win over ``metadata``. ``canonical_expression`` is deliberately not used: this
    catalog normalizes and hashes the source text itself, and TA-Lib records carry
    no canonical expression.

    ``raw_expression`` is not always an implementation: for a source factor with
    no implementation (``implemented: false``) sync falls back
    to the paper formula.  Such records keep ``expression`` empty, exactly like
    their legacy bundles, so the paper text never becomes an implementation.
    """
    metadata = item.get("metadata")
    if not isinstance(metadata, dict) and "raw_expression" not in item:
        return item
    record = {**(metadata if isinstance(metadata, dict) else {})}
    record.update({key: value for key, value in item.items() if key != "metadata"})
    if not _optional_text(record.get("expression")) and record.get("implemented") is not False:
        record["expression"] = record.get("raw_expression")
    return record


def normalize_public_factor(
    item: dict[str, Any],
    *,
    factor_set: str,
    bundle_id: str,
    talib_outputs: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Normalize one source record into the unified one-output-column contract."""
    if factor_set not in _SOURCE_LABELS:
        raise ValueError(f"Unsupported public factor set: {factor_set!r}")
    item = source_factor_record(item)
    factor_id = str(item.get("factor_id") or "").strip()
    if not factor_id:
        raise ValueError(f"Factor in {factor_set!r} is missing factor_id.")

    source_name = _source_factor_name(item, factor_set)
    source_output = str(item.get("output_name") or source_name)
    sibling_outputs = list((talib_outputs or {}).get(source_name, [source_output]))
    is_multi_output = len(sibling_outputs) > 1
    selector = f"{source_name}.{source_output}" if factor_set == "talib" else source_name
    formula, implementation, language = _formula_fields(item, factor_set)
    canonical = normalize_factor_formula(
        item,
        factor_set=factor_set,
        source_formula=formula,
    )
    input_fields = _input_fields(item, factor_set, formula, implementation)
    time_windows = _time_windows(item, factor_set, formula)
    canonical_name = f"{_SOURCE_LABELS[factor_set]}.{selector}"

    factor = {
        "factor_id": factor_id,
        "factor_name": canonical_name,
        "source": _SOURCE_LABELS[factor_set],
        "source_key": factor_set,
        "source_factor_name": source_name,
        "source_index": item.get("index"),
        "bundle_id": bundle_id,
        "formula": formula,
        "formula_language": language,
        "implementation_expression": implementation,
        "input_fields": input_fields,
        "time_windows": time_windows,
        "frequency": "daily",
        "output": {
            "column": factor_id,
            "source_column": source_output,
            "selector": selector,
            "is_multi_output": is_multi_output,
            "sibling_outputs": sibling_outputs,
        },
        "availability": {
            "definition": "available",
            "implementation": _implementation_status(item, factor_set),
        },
        "formula_hash": _hash_text(formula),
        **canonical.to_dict(),
        "source_metadata": _source_metadata(item, factor_set),
    }
    factor["static_executability"] = check_factor_executability(factor)
    return factor


def validate_unified_factor_catalog(
    factors: list[dict[str, Any]],
    *,
    source_record_counts: Counter[str] | None = None,
    deduplication: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check completeness and uniqueness of a normalized public catalog."""
    issues: list[dict[str, Any]] = []
    required = {
        "factor_id",
        "factor_name",
        "source",
        "source_key",
        "formula",
        "formula_language",
        "canonical_formula",
        "canonical_formula_language",
        "canonical_operators",
        "canonical_fields",
        "canonicalization_status",
        "canonicalization_issues",
        "canonical_formula_hash",
        "missing_value_policy",
        "input_fields",
        "time_windows",
        "output",
        "static_executability",
        "formula_deduplication",
    }
    for factor in factors:
        missing = sorted(key for key in required if key not in factor)
        if missing:
            issues.append(
                {"type": "missing_fields", "factor_id": factor.get("factor_id"), "fields": missing}
            )
        output = factor.get("output")
        if (
            not isinstance(output, dict)
            or not output.get("column")
            or not output.get("source_column")
        ):
            issues.append({"type": "invalid_output", "factor_id": factor.get("factor_id")})
        elif output.get("column") != factor.get("factor_id"):
            issues.append(
                {"type": "output_factor_id_mismatch", "factor_id": factor.get("factor_id")}
            )
        elif output.get("source_column") not in output.get("sibling_outputs", []):
            issues.append(
                {"type": "source_output_not_in_siblings", "factor_id": factor.get("factor_id")}
            )
        elif bool(output.get("is_multi_output")) != (len(output.get("sibling_outputs", [])) > 1):
            issues.append(
                {"type": "multi_output_flag_mismatch", "factor_id": factor.get("factor_id")}
            )
        if not str(factor.get("formula") or "").strip():
            issues.append({"type": "empty_formula", "factor_id": factor.get("factor_id")})
        elif factor.get("formula_hash") != _hash_text(str(factor["formula"])):
            issues.append({"type": "formula_hash_mismatch", "factor_id": factor.get("factor_id")})
        if not str(factor.get("canonical_formula") or "").strip():
            issues.append({"type": "empty_canonical_formula", "factor_id": factor.get("factor_id")})
        elif factor.get("canonical_formula_hash") != _hash_text(str(factor["canonical_formula"])):
            issues.append(
                {"type": "canonical_formula_hash_mismatch", "factor_id": factor.get("factor_id")}
            )
        if factor.get("canonical_formula_language") != CANONICAL_FORMULA_LANGUAGE:
            issues.append(
                {"type": "invalid_canonical_language", "factor_id": factor.get("factor_id")}
            )
        if factor.get("missing_value_policy") != MISSING_VALUE_POLICY_ID:
            issues.append(
                {"type": "invalid_missing_value_policy", "factor_id": factor.get("factor_id")}
            )
        if not isinstance(factor.get("input_fields"), list) or not factor.get("input_fields"):
            issues.append({"type": "invalid_input_fields", "factor_id": factor.get("factor_id")})
        if not isinstance(factor.get("time_windows"), list):
            issues.append({"type": "invalid_time_windows", "factor_id": factor.get("factor_id")})
        executability = factor.get("static_executability")
        if (
            not isinstance(executability, dict)
            or executability.get("classification") not in CLASSIFICATION_LABELS
            or executability.get("classification_label")
            != CLASSIFICATION_LABELS.get(executability.get("classification"))
        ):
            issues.append(
                {"type": "invalid_static_executability", "factor_id": factor.get("factor_id")}
            )
        formula_deduplication = factor.get("formula_deduplication")
        if not isinstance(formula_deduplication, dict):
            issues.append(
                {"type": "invalid_formula_deduplication", "factor_id": factor.get("factor_id")}
            )

    ids = [str(factor.get("factor_id")) for factor in factors]
    names = [str(factor.get("factor_name")) for factor in factors]
    output_columns = [str(factor.get("output", {}).get("column")) for factor in factors]
    for field, values in (
        ("factor_id", ids),
        ("factor_name", names),
        ("output.column", output_columns),
    ):
        duplicates = sorted(value for value, count in Counter(values).items() if count > 1)
        if duplicates:
            issues.append({"type": "duplicates", "field": field, "values": duplicates})

    primary_counts = Counter(factor.get("source_key") for factor in factors)
    coverage_counts = source_record_counts or primary_counts
    if deduplication is not None:
        issues.extend(validate_deduplication(factors, deduplication))
    return {
        "valid": not issues,
        "issues": issues,
        "source_counts": {key: coverage_counts.get(key, 0) for key in PUBLIC_FACTOR_SETS},
        "primary_source_counts": {key: primary_counts.get(key, 0) for key in PUBLIC_FACTOR_SETS},
        "unique_factor_ids": len(set(ids)),
        "unique_factor_names": len(set(names)),
        "unique_output_columns": len(set(output_columns)),
    }


def _source_factor_name(item: dict[str, Any], factor_set: str) -> str:
    keys = {
        "alpha158": ("qlib_name", "factor_name"),
        "alpha360": ("qlib_name", "factor_name"),
        "wq101": ("wq_name", "factor_name"),
        "gtja191": ("gtja_name", "factor_name"),
        "talib": ("talib_name", "factor_name"),
    }[factor_set]
    for key in keys:
        if item.get(key):
            return str(item[key]).strip()
    return str(item["factor_id"])


def _formula_fields(item: dict[str, Any], factor_set: str) -> tuple[str, str | None, str]:
    expression = _optional_text(item.get("expression"))
    paper_formula = _optional_text(item.get("paper_formula"))
    if factor_set in {"alpha158", "alpha360"}:
        return expression or "", None, "qlib_expression"
    if factor_set == "wq101":
        return paper_formula or expression or "", expression, "worldquant_formula"
    if factor_set == "gtja191":
        return paper_formula or expression or "", expression, "gtja_formula"
    return expression or "", expression, "talib_call"


def _input_fields(
    item: dict[str, Any], factor_set: str, formula: str, implementation: str | None
) -> list[str]:
    if factor_set in {"alpha158", "alpha360"}:
        raw_fields = _FIELD_PATTERN.findall(formula)
    elif factor_set in {"wq101", "gtja191"}:
        raw_fields = [str(value) for value in item.get("parameters", [])]
    else:
        raw_fields = []
        for value in (item.get("input_names") or {}).values():
            raw_fields.extend(str(part) for part in (value if isinstance(value, list) else [value]))
    return sorted({_canonical_field(field) for field in raw_fields if str(field).strip()})


def _canonical_field(field: str) -> str:
    key = str(field).strip().removeprefix("$").lower()
    return _FIELD_ALIASES.get(key, key)


def _time_windows(item: dict[str, Any], factor_set: str, formula: str) -> list[dict[str, Any]]:
    if factor_set == "talib":
        windows = []
        for name, value in (item.get("parameters") or {}).items():
            normalized = str(name).lower()
            if not _is_talib_window_parameter(normalized) or not _is_positive_integer(value):
                continue
            windows.append(
                {"parameter": str(name), "value": int(float(value)), "unit": "trading_days"}
            )
        return windows

    windows: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int | float]] = set()
    for function, args in _iter_function_calls(formula):
        positions = _WINDOW_ARGUMENTS.get(function.lower(), ())
        for position in positions:
            if position >= len(args) or not _is_positive_number(args[position]):
                continue
            numeric = float(str(args[position]).strip())
            value: int | float = int(numeric) if numeric.is_integer() else numeric
            key = (function.lower(), position + 1, value)
            if key in seen:
                continue
            seen.add(key)
            windows.append(
                {
                    "parameter": f"{function}.arg{position + 1}",
                    "value": value,
                    "unit": "trading_days",
                }
            )
    for match in re.finditer(r"\badv(\d+)\b", formula, flags=re.IGNORECASE):
        value = int(match.group(1))
        key = ("adv", 0, value)
        if key in seen:
            continue
        seen.add(key)
        windows.append({"parameter": "ADV.window", "value": value, "unit": "trading_days"})
    return windows


def _iter_function_calls(expression: str) -> list[tuple[str, list[str]]]:
    calls: list[tuple[str, list[str]]] = []
    index = 0
    while index < len(expression):
        match = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression[index:])
        if match is None:
            break
        name = match.group(1)
        open_index = index + match.end() - 1
        close_index = _matching_paren(expression, open_index)
        if close_index is None:
            index = open_index + 1
            continue
        inner = expression[open_index + 1 : close_index]
        calls.append((name, _split_args(inner)))
        calls.extend(_iter_function_calls(inner))
        index = close_index + 1
    return calls


def _matching_paren(expression: str, open_index: int) -> int | None:
    depth = 0
    for index in range(open_index, len(expression)):
        if expression[index] == "(":
            depth += 1
        elif expression[index] == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _split_args(inner: str) -> list[str]:
    if not inner.strip():
        return []
    args: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(inner):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            args.append(inner[start:index].strip())
            start = index + 1
    args.append(inner[start:].strip())
    return args


def _is_positive_integer(value: Any) -> bool:
    match = _INTEGER_PATTERN.fullmatch(str(value).strip())
    return bool(match and int(match.group(1)) > 0)


def _is_positive_number(value: Any) -> bool:
    match = _NUMBER_PATTERN.fullmatch(str(value).strip())
    return bool(match and float(match.group(1)) > 0.0)


def _is_talib_window_parameter(name: str) -> bool:
    return (
        "timeperiod" in name or name.endswith("period") or name in {"minperiod", "maxperiod"}
    ) and not name.endswith("matype")


def _talib_output_groups(factors: list[dict[str, Any]]) -> dict[str, list[str]]:
    outputs: dict[str, list[str]] = defaultdict(list)
    for factor in factors:
        name = str(factor.get("talib_name") or factor.get("factor_id"))
        output = str(factor.get("output_name") or "real")
        if output not in outputs[name]:
            outputs[name].append(output)
    return dict(outputs)


def _implementation_status(item: dict[str, Any], factor_set: str) -> str:
    if factor_set in {"alpha158", "alpha360"}:
        return "qlib_ready"
    if factor_set == "talib":
        return "talib_adapter_required"
    if item.get("implemented") is False or not item.get("expression"):
        return "source_unimplemented"
    return "translation_required"


def _source_metadata(item: dict[str, Any], factor_set: str) -> dict[str, Any]:
    if factor_set == "talib":
        return {
            "display_name": item.get("display_name"),
            "group": item.get("group"),
            "parameters": item.get("parameters") or {},
            "function_flags": item.get("function_flags") or [],
            "documentation_url": item.get("paper_formula_url"),
        }
    metadata = {
        "paper_formula": item.get("paper_formula"),
        "parameters": item.get("parameters") or [],
    }
    for key in ("requires_industry", "requires_cap", "requires_index", "implemented"):
        if key in item:
            metadata[key] = item[key]
    return metadata


def _optional_text(value: Any) -> str | None:
    if value is None or not str(value).strip():
        return None
    return str(value).strip()


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_unified_factor_catalog(
    library_root: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build and write the catalog to an explicit or conventional root-level path."""
    root = Path(library_root) if library_root is not None else default_library_root()
    destination = Path(output_path) if output_path is not None else root / DEFAULT_CATALOG_NAME
    return build_unified_factor_catalog(root, output_path=destination)


__all__ = [
    "CATALOG_SCHEMA_VERSION",
    "DEFAULT_CATALOG_NAME",
    "PUBLIC_FACTOR_SETS",
    "build_unified_factor_catalog",
    "normalize_public_factor",
    "source_factor_record",
    "validate_unified_factor_catalog",
    "write_unified_factor_catalog",
]
