"""Shape every connector's output into the canonical frame the catalog declares.

A connector returns rows named after catalog columns; this module is the one
place that turns them into the frame a consumer may rely on: catalog column
order, declared dtypes, qlib symbols, naive exchange-local timestamps, and a
hard refusal when a non-null column carries NULLs. Both connectors run through
it, and the materializer runs it again before writing, so a frame that violates
the contract never reaches a consumer or the disk.

The frame also carries its provenance in ``DataFrame.attrs`` (dataset, version,
source locator, query digest, fetch time), which is what the issue called the
missing input-side ``artifact_spec``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from .catalog import CatalogConventions, DatasetSpec
from .symbols import convert_symbol_series

PROVENANCE_ATTR = "provenance"
ARTIFACT_SPEC_KEY = "artifact_spec"
INSTRUMENT_COLUMN = "instrument"
# Set on a connector's raw frame when its rows already come ordered by the row key.
SORTED_BY_KEY_ATTR = "sorted_by_key"


@dataclass(frozen=True)
class Provenance:
    """Where a canonical frame came from and what was asked for."""

    dataset: str
    version: int
    source: str
    query_digest: str
    fetched_at: str
    rows: int
    request: dict[str, Any]
    coverage_gap: dict[str, str] | None = None

    @property
    def spec_id(self) -> str:
        return f"{self.dataset}/v{self.version}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Provenance:
        return cls(
            dataset=str(payload["dataset"]),
            version=int(payload["version"]),
            source=str(payload["source"]),
            query_digest=str(payload["query_digest"]),
            fetched_at=str(payload["fetched_at"]),
            rows=int(payload["rows"]),
            request=dict(payload.get("request") or {}),
            coverage_gap=(
                dict(payload["coverage_gap"]) if payload.get("coverage_gap") is not None else None
            ),
        )


def query_digest(spec_id: str, request: Mapping[str, Any]) -> str:
    """Stable identity of one (dataset, request) pair; the materialized store keys on it."""
    payload = json.dumps(
        {"dataset": spec_id, "request": dict(request)}, sort_keys=True, default=str
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def attach_provenance(frame: pd.DataFrame, provenance: Provenance) -> pd.DataFrame:
    frame.attrs[PROVENANCE_ATTR] = provenance.to_dict()
    return frame


def read_provenance(frame: pd.DataFrame) -> Provenance | None:
    payload = frame.attrs.get(PROVENANCE_ATTR)
    return Provenance.from_dict(payload) if payload else None


def output_columns(spec: DatasetSpec, fields: Sequence[str] | None) -> tuple[str, ...]:
    """Columns a request yields, in catalog order: ``fields`` (or everything) plus the
    row key and, for snapshot / event datasets, the catalog index (``datetime``,
    ``instrument``) — a consumer always gets the columns that identify a row."""
    if fields is None:
        return spec.column_names
    unknown = sorted(set(fields) - set(spec.column_names))
    if unknown:
        raise ValueError(
            f"{spec.spec_id} has no column(s) {unknown}; available: {list(spec.column_names)}"
        )
    keep = set(spec.key_columns) | set(fields)
    if spec.temporal_semantics != "interval":
        keep |= {name for name in ("datetime", INSTRUMENT_COLUMN) if name in spec.column_names}
    return tuple(name for name in spec.column_names if name in keep)


def coerce_canonical_frame(
    frame: pd.DataFrame,
    spec: DatasetSpec,
    conventions: CatalogConventions,
    *,
    fields: Sequence[str] | None = None,
    presorted: bool = False,
) -> pd.DataFrame:
    """Return ``frame`` as the canonical frame for ``spec``.

    - unknown columns are a connector bug and raise;
    - an absent nullable column is padded with NULL, an absent non-null one raises;
    - dtypes follow the catalog (``datetime``/``date`` → naive ``datetime64[ns]``,
      ``bool`` → ``boolean`` when nullable, ``category`` → ``str``);
    - ``instrument`` is normalized to the catalog's symbol format (qlib);
    - rows are sorted by the row key so equal requests yield equal frames
      (skipped when the connector already delivered them in key order,
      ``presorted=True``).
    """
    wanted = output_columns(spec, fields)
    unknown = sorted(set(frame.columns) - set(spec.column_names))
    if unknown:
        raise ValueError(
            f"{spec.spec_id}: connector returned undeclared column(s) {unknown}; "
            "bindings must only produce catalog columns"
        )
    missing_required = [
        name for name in wanted if name not in frame.columns and not spec.column(name).nullable
    ]
    if missing_required:
        raise ValueError(
            f"{spec.spec_id}: source did not provide non-null column(s) {missing_required}; "
            "refusing to pad them with NULL"
        )

    out = pd.DataFrame(index=frame.index)
    for name in wanted:
        column = spec.column(name)
        series = (
            frame[name]
            if name in frame.columns
            else pd.Series(pd.NA, index=frame.index, dtype="object")
        )
        out[name] = _coerce_column(series, column.dtype, column.nullable, conventions.timezone)
        if name == INSTRUMENT_COLUMN and conventions.symbol_format == "qlib":
            out[name] = _convert_instruments(out[name])

    for name in wanted:
        column = spec.column(name)
        if not column.nullable and bool(out[name].isna().any()):
            count = int(out[name].isna().sum())
            raise ValueError(
                f"{spec.spec_id}: column {name!r} is declared non-null but {count} row(s) "
                "are NULL; the source violates the catalog contract"
            )

    key = [name for name in spec.key_columns if name in out.columns]
    if key and len(out) and not presorted:
        out = out.sort_values(key, kind="mergesort", na_position="last")
    return out.reset_index(drop=True)


def validate_canonical_frame(
    frame: pd.DataFrame, spec: DatasetSpec, conventions: CatalogConventions
) -> None:
    """Raise unless ``frame`` already is a canonical frame (used before writing)."""
    coerced = coerce_canonical_frame(frame, spec, conventions, fields=list(frame.columns))
    if list(coerced.columns) != list(frame.columns):
        raise ValueError(
            f"{spec.spec_id}: columns {list(frame.columns)} are not in catalog order "
            f"{list(coerced.columns)}"
        )


def _convert_instruments(series: pd.Series) -> pd.Series:
    """qlib symbols via a unique-value map: a one-day minute-bar frame is ~1.5e6 rows
    over ~7.5e3 names, so per-row conversion would redo the same work 200x."""
    unique = series.dropna().unique()
    mapping = dict(
        zip(
            unique,
            convert_symbol_series(pd.Series(unique), target="qlib", errors="raise"),
            strict=True,
        )
    )
    return series.map(mapping).astype("object")


def _coerce_column(series: pd.Series, dtype: str, nullable: bool, timezone: str) -> pd.Series:
    if dtype in {"datetime", "date"}:
        values = pd.to_datetime(series, errors="raise")
        if getattr(values.dt, "tz", None) is not None:
            values = values.dt.tz_convert(timezone).dt.tz_localize(None)
        if dtype == "date":
            values = values.dt.normalize()
        return values.astype("datetime64[ns]")
    if dtype in {"string", "category"}:
        return series.where(series.isna(), series.astype(str)).astype("object")
    if dtype == "float64":
        return pd.to_numeric(series.where(series.notna(), None), errors="raise").astype("float64")
    if dtype == "int64":
        values = pd.Series(pd.array(series, dtype="Int64"), index=series.index)
        # A non-null column keeps the plain dtype; NULLs are reported by the caller.
        return values if nullable or bool(values.isna().any()) else values.astype("int64")
    if dtype == "bool":
        values = pd.Series(
            pd.array(series.where(series.notna(), None), dtype="boolean"), index=series.index
        )
        return values if nullable or bool(values.isna().any()) else values.astype(bool)
    raise ValueError(f"Unsupported catalog dtype {dtype!r}")


__all__ = [
    "ARTIFACT_SPEC_KEY",
    "INSTRUMENT_COLUMN",
    "PROVENANCE_ATTR",
    "SORTED_BY_KEY_ATTR",
    "Provenance",
    "attach_provenance",
    "coerce_canonical_frame",
    "output_columns",
    "query_digest",
    "read_provenance",
    "validate_canonical_frame",
]
