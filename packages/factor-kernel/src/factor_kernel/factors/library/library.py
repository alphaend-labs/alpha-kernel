"""Load and normalize factor libraries for the formal factor engine."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, cast

import pandas as pd

from ...config_tree import environment_root_path
from ..specs import FactorLibraryReport, FactorSpec


def default_factor_root() -> Path:
    """``$ALPHA_KERNEL_DATA_ROOT/factors``: where factor runs and caches go when no path is given.

    Its ``libraries/``, ``cache/`` and ``runs/`` subdirectories replace the former
    ``DEFAULT_FACTOR_*`` server-path constants (internal #419); the root is read when a default is needed,
    and an unset root is an error rather than a fallback to a server path.
    """
    return environment_root_path("factors", what="the factor output path")


REQUIRED_FACTOR_COLUMNS = ("factor_name", "factor_expression")
EXPRESSION_POLICIES = {"error", "dedup", "keep"}
NAME_POLICIES = {"error", "suffix", "keep"}


def load_factor_library(
    csv_path: str | Path,
    *,
    id_prefix: str = "factor_",
    duplicate_expression_policy: str = "dedup",
    duplicate_name_policy: str = "suffix",
    validate_expression_shape: bool = True,
) -> tuple[list[FactorSpec], FactorLibraryReport]:
    """Load a CSV factor library into normalized ``FactorSpec`` objects.

    The loader is intentionally independent of the old Agent20 naming/panel pipeline.
    Duplicate expressions can be deduplicated for efficient batch evaluation while
    preserving aliases in metadata.
    """
    if duplicate_expression_policy not in EXPRESSION_POLICIES:
        raise ValueError(
            f"Invalid duplicate_expression_policy={duplicate_expression_policy!r}. "
            f"Expected one of {sorted(EXPRESSION_POLICIES)}."
        )
    if duplicate_name_policy not in NAME_POLICIES:
        raise ValueError(
            f"Invalid duplicate_name_policy={duplicate_name_policy!r}. "
            f"Expected one of {sorted(NAME_POLICIES)}."
        )

    path = Path(csv_path)
    if not path.is_file():
        raise ValueError(f"Factor CSV does not exist: {path}")

    factors = pd.read_csv(path, encoding="utf-8-sig")
    factors = factors.rename(columns={col: str(col).strip() for col in factors.columns})
    missing = [col for col in REQUIRED_FACTOR_COLUMNS if col not in factors.columns]
    if missing:
        raise ValueError(
            f"Factor CSV missing required columns {missing}. "
            f"Expected at least: {list(REQUIRED_FACTOR_COLUMNS)}"
        )
    if factors.empty:
        raise ValueError(f"Factor CSV is empty: {path}")

    optional_columns = [col for col in factors.columns if col not in REQUIRED_FACTOR_COLUMNS]
    rows = _normalize_rows(
        factors,
        path=path,
        optional_columns=optional_columns,
        validate_expression_shape=validate_expression_shape,
    )
    duplicate_expression_groups = _duplicate_groups(rows, key="expression")
    duplicate_name_groups = _duplicate_groups(rows, key="raw_factor_name")

    if duplicate_expression_policy == "error" and duplicate_expression_groups:
        group = duplicate_expression_groups[0]
        raise ValueError(
            f"Duplicate factor_expression at rows {group['rows']}: {group['expression']!r}"
        )
    if duplicate_name_policy == "error" and duplicate_name_groups:
        group = duplicate_name_groups[0]
        raise ValueError(f"Duplicate factor_name at rows {group['rows']}: {group['factor_name']!r}")

    display_names = _resolve_factor_names(rows, duplicate_name_policy=duplicate_name_policy)
    specs, deduplicated_rows = _build_specs(
        rows,
        display_names=display_names,
        source_file=str(path.resolve()),
        id_prefix=id_prefix,
        duplicate_expression_policy=duplicate_expression_policy,
    )
    report = FactorLibraryReport(
        source_file=str(path.resolve()),
        required_columns=list(REQUIRED_FACTOR_COLUMNS),
        optional_columns=optional_columns,
        duplicate_expression_policy=duplicate_expression_policy,
        duplicate_name_policy=duplicate_name_policy,
        num_input_rows=int(len(rows)),
        num_specs=int(len(specs)),
        duplicate_expression_groups=duplicate_expression_groups,
        duplicate_name_groups=duplicate_name_groups,
        deduplicated_rows=deduplicated_rows,
    )
    return specs, report


def _normalize_rows(
    factors: pd.DataFrame,
    *,
    path: Path,
    optional_columns: list[str],
    validate_expression_shape: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, row in factors.reset_index(drop=True).iterrows():
        # reset_index(drop=True) gives an integer RangeIndex, but iterrows() stub-types
        # the label as Hashable; row_idx is an int here.
        row_idx = cast(int, idx)
        factor_name = _clean_required_string(
            row["factor_name"], column="factor_name", row_idx=row_idx
        )
        expression = _clean_required_string(
            row["factor_expression"],
            column="factor_expression",
            row_idx=row_idx,
        )
        if validate_expression_shape and not _looks_like_factor_expression(expression):
            raise ValueError(
                f"Row {row_idx} factor_expression does not look like a supported factor DSL: "
                f"{expression!r}. If the expression contains commas, ensure the CSV field is quoted."
            )

        rows.append(
            {
                "source_row": row_idx,
                "source_file": str(path.resolve()),
                "raw_factor_name": factor_name,
                "expression": expression,
                "metadata": _clean_metadata(row, optional_columns),
            }
        )
    return rows


def _clean_required_string(value: Any, *, column: str, row_idx: int) -> str:
    if pd.isna(value):
        raise ValueError(f"Row {row_idx} has empty {column}.")
    text = str(value).strip()
    if not text:
        raise ValueError(f"Row {row_idx} has empty {column}.")
    return text


def _clean_metadata(row: pd.Series, optional_columns: list[str]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for col in optional_columns:
        value = row[col]
        if pd.isna(value):
            metadata[col] = None
        elif hasattr(value, "item"):
            metadata[col] = value.item()
        else:
            metadata[col] = value
    return metadata


def _duplicate_groups(rows: list[dict[str, Any]], *, key: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(row)

    out: list[dict[str, Any]] = []
    for value, items in grouped.items():
        if len(items) <= 1:
            continue
        record: dict[str, Any] = {
            "rows": [int(item["source_row"]) for item in items],
            "factor_names": [str(item["raw_factor_name"]) for item in items],
            "expressions": [str(item["expression"]) for item in items],
        }
        if key == "expression":
            record["expression"] = value
        if key == "raw_factor_name":
            record["factor_name"] = value
        out.append(record)
    return out


def _resolve_factor_names(
    rows: list[dict[str, Any]],
    *,
    duplicate_name_policy: str,
) -> list[str]:
    raw_names = [str(row["raw_factor_name"]) for row in rows]
    if duplicate_name_policy == "keep":
        return raw_names

    counts = Counter(raw_names)
    seen: Counter[str] = Counter()
    used: set[str] = set()
    display_names: list[str] = []
    for name in raw_names:
        seen[name] += 1
        if counts[name] == 1 or seen[name] == 1:
            candidate = name
        else:
            candidate = f"{name}__{seen[name]}"
        while candidate in used:
            seen[name] += 1
            candidate = f"{name}__{seen[name]}"
        used.add(candidate)
        display_names.append(candidate)
    return display_names


def _build_specs(
    rows: list[dict[str, Any]],
    *,
    display_names: list[str],
    source_file: str,
    id_prefix: str,
    duplicate_expression_policy: str,
) -> tuple[list[FactorSpec], list[int]]:
    candidates: list[dict[str, Any]] = []
    expression_to_candidate: dict[str, int] = {}
    deduplicated_rows: list[int] = []

    for row, factor_name in zip(rows, display_names, strict=True):
        alias = {
            "factor_name": factor_name,
            "original_factor_name": row["raw_factor_name"],
            "source_row": int(row["source_row"]),
        }
        expression = str(row["expression"])

        if duplicate_expression_policy == "dedup" and expression in expression_to_candidate:
            candidate = candidates[expression_to_candidate[expression]]
            candidate["aliases"].append(alias)
            deduplicated_rows.append(int(row["source_row"]))
            continue

        candidate = {
            "factor_name": factor_name,
            "expression": expression,
            "source_row": int(row["source_row"]),
            "metadata": {
                **row["metadata"],
                "original_factor_name": row["raw_factor_name"],
            },
            "aliases": [alias],
        }
        expression_to_candidate[expression] = len(candidates)
        candidates.append(candidate)

    width = max(3, len(str(max(len(candidates), 1))))
    specs: list[FactorSpec] = []
    for idx, candidate in enumerate(candidates, start=1):
        metadata: dict[str, Any] = dict(candidate["metadata"])
        if len(candidate["aliases"]) > 1:
            metadata["aliases"] = candidate["aliases"]
        specs.append(
            FactorSpec(
                factor_id=f"{id_prefix}{idx:0{width}d}",
                factor_name=str(candidate["factor_name"]),
                expression=str(candidate["expression"]),
                source_row=int(candidate["source_row"]),
                source_file=source_file,
                metadata=metadata,
            )
        )
    return specs, deduplicated_rows


def _looks_like_factor_expression(expression: str) -> bool:
    tokens = (
        "$",
        "TS_",
        "RANK",
        "DELAY",
        "ZSCORE",
        "SIGN",
        "MAX",
        "MIN",
        "ABS",
        "POW",
        "EMA",
        "WMA",
        "SUMIF",
    )
    return any(token in expression for token in tokens)


__all__ = [
    "REQUIRED_FACTOR_COLUMNS",
    "default_factor_root",
    "load_factor_library",
]
