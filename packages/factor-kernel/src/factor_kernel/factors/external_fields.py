"""Caller-supplied field values that the Qlib provider cannot serve.

Every ``$field`` leaf of a canonical expression is normally read through the
Qlib provider.  Fields whose registry entry declares ``provider: external``
(industry classifications, a benchmark index level) have no Qlib source, so
the caller resolves them and passes them in.  The kernel never reaches back
into a data layer for them: that keeps ``factor_kernel`` free of upward
dependencies and lets the caller change the source (a different taxonomy, a
different index, a new table) without a kernel change.

The evaluator places an external field on the observation domain of the
Qlib ``$close`` boundary.  An external value therefore never adds a key the
market data does not have, and a key with market data but no external value
is an observed missing value (NaN), never a silent zero.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ..registry import registry_path
from .panel import PanelDomain

EXTERNAL_FIELD_SCOPES = ("instrument", "date")
EXTERNAL_FIELD_DTYPES = ("category", "float")
# The Qlib field whose observation domain hosts every external value.
EXTERNAL_FIELD_TEMPLATE_EXPRESSION = "$close"
EXTERNAL_FIELD_DIGEST_ALGORITHM = "pandas_hash_v1"


@dataclass(frozen=True)
class FieldRegistryEntry:
    """The evaluator-relevant part of one ``field_registry.yaml`` entry."""

    name: str
    dtype: str
    provider: str
    scope: str | None


@lru_cache(maxsize=1)
def field_registry_entries() -> dict[str, FieldRegistryEntry]:
    """Load canonical field metadata keyed by bare lowercase name."""
    payload = yaml.safe_load(registry_path("field_registry.yaml").read_text(encoding="utf-8"))
    entries: dict[str, FieldRegistryEntry] = {}
    for item in payload.get("fields", []):
        if not isinstance(item, dict) or not item.get("name"):
            continue
        name = str(item["name"]).strip().lower()
        provider = str(item.get("provider") or "qlib").strip().lower()
        scope = item.get("scope")
        if provider not in {"qlib", "external"}:
            raise ValueError(f"Field {name!r} declares unknown provider {provider!r}.")
        if provider == "external":
            if scope not in EXTERNAL_FIELD_SCOPES:
                raise ValueError(
                    f"External field {name!r} must declare scope in {EXTERNAL_FIELD_SCOPES}."
                )
            if str(item.get("dtype")) not in EXTERNAL_FIELD_DTYPES:
                raise ValueError(
                    f"External field {name!r} must declare dtype in {EXTERNAL_FIELD_DTYPES}."
                )
        elif scope is not None:
            raise ValueError(f"Only external fields may declare a scope, got {name!r}.")
        entries[name] = FieldRegistryEntry(
            name=name,
            dtype=str(item.get("dtype") or ""),
            provider=provider,
            scope=str(scope) if scope is not None else None,
        )
    return entries


def _bare_field_name(field_reference: str) -> str:
    return str(field_reference).strip().lstrip("$").lower()


def external_field_entry(field_reference: str) -> FieldRegistryEntry | None:
    """Return the registry entry when ``$name`` / ``name`` is an external field."""
    entry = field_registry_entries().get(_bare_field_name(field_reference))
    return entry if entry is not None and entry.provider == "external" else None


def is_external_field(field_reference: str) -> bool:
    return external_field_entry(field_reference) is not None


def is_category_field(field_reference: str) -> bool:
    entry = field_registry_entries().get(_bare_field_name(field_reference))
    return entry is not None and entry.dtype == "category"


@dataclass(frozen=True)
class ExternalFieldCoverage:
    """How much of the market observation domain one external field covers."""

    observed_cells: int
    covered_cells: int

    @property
    def coverage_ratio(self) -> float:
        return float(self.covered_cells / self.observed_cells) if self.observed_cells else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_cells": self.observed_cells,
            "covered_cells": self.covered_cells,
            "coverage_ratio": self.coverage_ratio,
        }


@dataclass(frozen=True, eq=False)
class ExternalField:
    """One validated external field frame plus its content identity.

    ``scope`` and ``dtype`` are never caller input: they come from the field's
    ``field_registry.yaml`` entry, and ``frame`` is validated and normalized to
    ``datetime, [instrument,] value`` sorted by key on every construction path,
    so an object that disagrees with the registry cannot exist.  Category
    values are kept as strings; the evaluator turns them into group codes and
    they never take part in arithmetic.
    """

    name: str
    frame: pd.DataFrame
    source: Mapping[str, Any] = field(default_factory=dict)
    scope: str = field(init=False)
    dtype: str = field(init=False)
    content_sha256: str = field(init=False)
    categories: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        entry = external_field_entry(self.name)
        if entry is None:
            raise ValueError(
                f"{self.name!r} is not an external field in field_registry.yaml; "
                "only provider=external fields may be supplied."
            )
        assert entry.scope is not None
        object.__setattr__(self, "name", entry.name)
        object.__setattr__(self, "scope", entry.scope)
        object.__setattr__(self, "dtype", entry.dtype)
        object.__setattr__(self, "frame", _normalize_frame(entry, self.frame))
        object.__setattr__(self, "source", dict(self.source or {}))
        object.__setattr__(self, "content_sha256", _frame_digest(self.frame))
        if self.dtype == "category":
            labels = self.frame["value"].dropna().unique().tolist()
            object.__setattr__(self, "categories", tuple(sorted(str(label) for label in labels)))
        else:
            object.__setattr__(self, "categories", ())

    @classmethod
    def from_frame(
        cls,
        name: str,
        frame: pd.DataFrame,
        *,
        source: Mapping[str, Any] | None = None,
    ) -> ExternalField:
        return cls(name=name, frame=frame, source=dict(source or {}))

    def values_on(
        self,
        domain: PanelDomain,
        *,
        coverage_window: tuple[str, str] | None = None,
    ) -> tuple[np.ndarray, ExternalFieldCoverage]:
        """Return fp64 values (category: group codes) shaped like ``domain``.

        Coverage is counted only on ``coverage_window`` dates (the run's public
        output window).  Extra provider history fetched for a rolling lookback
        depends on which factor reads the field first, so counting it would make
        the reported coverage depend on evaluation order.
        """
        values = np.full(domain.shape, np.nan, dtype=np.float64)
        raw = self.frame["value"]
        if self.dtype == "category":
            codes = pd.Categorical(raw, categories=list(self.categories)).codes
            numeric = np.where(codes >= 0, codes, np.nan).astype(np.float64)
        else:
            numeric = raw.to_numpy(dtype=np.float64)
        date_positions = domain.dates.get_indexer(pd.DatetimeIndex(self.frame["datetime"]))
        if self.scope == "instrument":
            instrument_positions = domain.instruments.get_indexer(
                pd.Index(self.frame["instrument"])
            )
            keep = (date_positions >= 0) & (instrument_positions >= 0)
            values[instrument_positions[keep], date_positions[keep]] = numeric[keep]
        else:
            keep = date_positions >= 0
            by_date = np.full(len(domain.dates), np.nan, dtype=np.float64)
            by_date[date_positions[keep]] = numeric[keep]
            values[:, :] = by_date[None, :]
        mask = domain.observation_mask
        values[~mask] = np.nan
        counted = mask
        if coverage_window is not None:
            start, end = (pd.Timestamp(bound) for bound in coverage_window)
            in_window = (domain.dates >= start) & (domain.dates <= end)
            counted = mask & np.asarray(in_window)[None, :]
        coverage = ExternalFieldCoverage(
            observed_cells=int(counted.sum()),
            covered_cells=int((counted & ~np.isnan(values)).sum()),
        )
        return values, coverage

    def to_manifest(self) -> dict[str, Any]:
        dates = pd.DatetimeIndex(self.frame["datetime"])
        return {
            "name": self.name,
            "scope": self.scope,
            "dtype": self.dtype,
            "rows": int(len(self.frame)),
            "start": str(dates.min().date()) if len(dates) else None,
            "end": str(dates.max().date()) if len(dates) else None,
            "num_categories": len(self.categories) if self.dtype == "category" else None,
            "content_sha256": self.content_sha256,
            "digest_algorithm": EXTERNAL_FIELD_DIGEST_ALGORITHM,
            "source": dict(self.source),
        }


@dataclass(frozen=True)
class ExternalFieldRequest:
    """What a factor-panel build needs a caller to load.

    ``market`` is the evaluation universe whose ``$close`` keys host the values;
    ``start_time`` already includes the provider history the evaluator reads
    for rolling lookbacks, so a caller covering ``[start_time, end_time]``
    covers every key the evaluator will ask for.
    """

    fields: tuple[str, ...]
    market: str
    start_time: str
    end_time: str
    provider_uri: str
    region: str
    freq: str


class ExternalFieldSet:
    """The external inputs of one evaluation run, keyed by canonical name."""

    def __init__(self, fields: Iterable[ExternalField] = ()) -> None:
        self._fields: dict[str, ExternalField] = {}
        for item in fields:
            if item.name in self._fields:
                raise ValueError(f"External field {item.name!r} was supplied twice.")
            self._fields[item.name] = item

    @classmethod
    def coerce(
        cls,
        value: ExternalFieldSet | Mapping[str, pd.DataFrame | ExternalField] | None,
    ) -> ExternalFieldSet | None:
        if value is None or isinstance(value, ExternalFieldSet):
            return value
        fields = [
            item if isinstance(item, ExternalField) else ExternalField.from_frame(name, item)
            for name, item in value.items()
        ]
        return cls(fields)

    def get(self, field_reference: str) -> ExternalField | None:
        return self._fields.get(_bare_field_name(field_reference))

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._fields))

    def to_manifest(self) -> dict[str, dict[str, Any]]:
        return {name: self._fields[name].to_manifest() for name in self.names()}

    def __len__(self) -> int:
        return len(self._fields)


def _normalize_frame(entry: FieldRegistryEntry, frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"External field {entry.name!r} must be a pandas DataFrame.")
    key = ["datetime", "instrument"] if entry.scope == "instrument" else ["datetime"]
    missing = [column for column in (*key, "value") if column not in frame.columns]
    if missing:
        raise ValueError(
            f"External field {entry.name!r} (scope={entry.scope}) is missing columns {missing}."
        )
    work = frame[[*key, "value"]].copy()
    work["datetime"] = pd.to_datetime(work["datetime"])
    if work["datetime"].isna().any():
        raise ValueError(f"External field {entry.name!r} has missing datetime keys.")
    if "instrument" in work:
        work["instrument"] = work["instrument"].astype(str).str.strip()
        if (work["instrument"] == "").any():
            raise ValueError(f"External field {entry.name!r} has empty instrument keys.")
    if work.duplicated(key).any():
        raise ValueError(f"External field {entry.name!r} has duplicate {key} keys.")
    if entry.dtype == "category":
        labels = work["value"]
        work["value"] = labels.where(labels.isna(), labels.astype(str).str.strip())
        work.loc[work["value"] == "", "value"] = None
        work["value"] = work["value"].astype(object)
    else:
        numeric = pd.to_numeric(work["value"], errors="coerce")
        if (numeric.isna() & work["value"].notna()).any():
            raise ValueError(f"External field {entry.name!r} has non-numeric values.")
        work["value"] = numeric.astype(np.float64).where(np.isfinite(numeric), np.nan)
    return work.sort_values(key).reset_index(drop=True)


def _frame_digest(frame: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    digest = hashlib.sha256(hashed.tobytes())
    digest.update(",".join(frame.columns).encode("utf-8"))
    return digest.hexdigest()


__all__ = [
    "EXTERNAL_FIELD_DIGEST_ALGORITHM",
    "EXTERNAL_FIELD_TEMPLATE_EXPRESSION",
    "ExternalField",
    "ExternalFieldCoverage",
    "ExternalFieldRequest",
    "ExternalFieldSet",
    "FieldRegistryEntry",
    "external_field_entry",
    "field_registry_entries",
    "is_category_field",
    "is_external_field",
]
