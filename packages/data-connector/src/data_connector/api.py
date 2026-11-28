"""``get_dataset``: the one shape every consumer uses to read a canonical dataset.

    frame = get_dataset("industry_membership", connector=conn, start=..., end=...,
                        filters={"taxonomy": "sw_l1"})

The consumer names a dataset and a window; the catalog says what comes back;
the connector makes its source satisfy that. The frame's ``attrs["provenance"]``
records dataset, version, source locator, query digest and fetch time.

Time semantics follow the catalog:

- ``snapshot`` datasets take ``start`` / ``end`` as dates on their ``datetime`` column;
- ``event`` datasets (tick-level rows) take ``start`` / ``end`` as timestamps —
  a date alone means the whole day — so an intraday window is expressed on the
  same two arguments; connectors still hit the day partition first;
- ``interval`` datasets take either ``start`` / ``end`` (intervals *overlapping*
  the window, half-open per the catalog's ``end_inclusive``) or ``as_of`` (the
  intervals holding on that date). Expansion to a daily frame is the consumer's
  as-of join; nothing here back-fills a snapshot into history.

``filters`` are equality / IN predicates on catalog columns; ``ranges`` are
comparison predicates (``{"price": (">", 0)}``) on numeric (float64 / int64) columns.
Both are applied in the source, before ordering and before ``limit``, so a
capped read never returns fewer valid rows than the source holds.
``limit`` caps the row count after ordering by the row key (smoke tests, probes).
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any, Protocol

import pandas as pd

from .catalog import DatasetCatalog, DatasetSpec, load_catalog
from .frame import (
    SORTED_BY_KEY_ATTR,
    Provenance,
    attach_provenance,
    coerce_canonical_frame,
    query_digest,
)
from .symbols import normalize_symbol_text, to_qlib_symbol

EXCHANGE_TIMEZONE = "Asia/Shanghai"
RANGE_OPERATORS = frozenset({">", ">=", "<", "<=", "!="})


class DatasetUnavailableError(LookupError):
    """The catalog declares the dataset but no source can serve it yet."""


class CoverageWarning(RuntimeWarning):
    """The request starts before the dataset's known coverage; rows before it are absent."""


@dataclass(frozen=True)
class DatasetRequest:
    """A validated, normalized read request (what the query digest is computed over)."""

    dataset: str
    instruments: tuple[str, ...] | None = None
    start: str | None = None
    end: str | None = None
    as_of: str | None = None
    fields: tuple[str, ...] | None = None
    filters: tuple[tuple[str, tuple[str, ...]], ...] = field(default=())
    ranges: tuple[tuple[str, str, float], ...] = field(default=())  # (column, op, value)
    limit: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "dataset": self.dataset,
            "instruments": list(self.instruments) if self.instruments is not None else None,
            "start": self.start,
            "end": self.end,
            "as_of": self.as_of,
            "fields": list(self.fields) if self.fields is not None else None,
            "filters": {name: list(values) for name, values in self.filters},
        }
        # Only present when set, so digests of pre-existing requests do not move.
        if self.ranges:
            payload["ranges"] = [list(item) for item in self.ranges]
        if self.limit is not None:
            payload["limit"] = self.limit
        return payload

    @property
    def start_date(self) -> str | None:
        """Calendar date of ``start`` (the partition a connector should open first)."""
        return self.start[:10] if self.start is not None else None

    @property
    def end_date(self) -> str | None:
        return self.end[:10] if self.end is not None else None

    @property
    def has_intraday_bounds(self) -> bool:
        """True when ``start`` or ``end`` carries a time of day (event datasets only)."""
        return any(value is not None and len(value) > 10 for value in (self.start, self.end))

    @classmethod
    def build(
        cls,
        spec: DatasetSpec,
        *,
        instruments: Iterable[str] | None = None,
        start: Any = None,
        end: Any = None,
        as_of: Any = None,
        fields: Sequence[str] | None = None,
        filters: Mapping[str, Any] | None = None,
        ranges: Mapping[str, Any] | None = None,
        limit: int | None = None,
    ) -> DatasetRequest:
        if as_of is not None and spec.temporal_semantics != "interval":
            raise ValueError(
                f"{spec.spec_id} is a {spec.temporal_semantics} dataset; as_of only applies to "
                "interval datasets — use start/end"
            )
        if as_of is not None and (start is not None or end is not None):
            raise ValueError("Pass either as_of or a start/end window, not both")
        intraday = spec.temporal_semantics == "event"
        start_text = _time_text(start, "start", intraday=intraday)
        end_text = _time_text(end, "end", intraday=intraday, end_of_day=True)
        if start_text and end_text and start_text > end_text:
            raise ValueError(f"start {start_text} is after end {end_text}")
        if limit is not None and (isinstance(limit, bool) or int(limit) < 1):
            raise ValueError(f"limit must be a positive integer, got {limit!r}")

        normalized_instruments: tuple[str, ...] | None = None
        if instruments is not None:
            cleaned = {
                to_qlib_symbol(text)
                for text in (normalize_symbol_text(item) for item in instruments)
                if text
            }
            normalized_instruments = tuple(sorted(cleaned))

        normalized_fields: tuple[str, ...] | None = None
        if fields is not None:
            unknown = sorted(set(fields) - set(spec.column_names))
            if unknown:
                raise ValueError(
                    f"{spec.spec_id} has no column(s) {unknown}; "
                    f"available: {list(spec.column_names)}"
                )
            normalized_fields = tuple(name for name in spec.column_names if name in set(fields))

        normalized_filters: list[tuple[str, tuple[str, ...]]] = []
        for name, raw in sorted((filters or {}).items()):
            if name not in spec.column_names:
                raise ValueError(
                    f"{spec.spec_id} has no column {name!r} to filter on; "
                    f"available: {list(spec.column_names)}"
                )
            values = (raw,) if isinstance(raw, str) else tuple(raw)
            if not values:
                raise ValueError(f"filter {name!r} needs at least one value")
            normalized_filters.append((name, tuple(sorted({str(item) for item in values}))))

        normalized_ranges: list[tuple[str, str, float]] = []
        for name, raw in sorted((ranges or {}).items()):
            if name not in spec.column_names:
                raise ValueError(
                    f"{spec.spec_id} has no column {name!r} to range-filter on; "
                    f"available: {list(spec.column_names)}"
                )
            if spec.column(name).dtype not in {"float64", "int64"}:
                raise ValueError(
                    f"{spec.spec_id}: ranges apply to numeric columns; {name!r} is "
                    f"{spec.column(name).dtype}"
                )
            predicates = (
                [raw]
                if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], str)
                else list(raw)
            )
            for predicate in predicates:
                op, value = predicate
                if op not in RANGE_OPERATORS:
                    raise ValueError(
                        f"range operator must be one of {sorted(RANGE_OPERATORS)}, got {op!r}"
                    )
                normalized_ranges.append((name, str(op), float(value)))

        return cls(
            dataset=spec.name,
            instruments=normalized_instruments,
            start=start_text,
            end=end_text,
            as_of=_time_text(as_of, "as_of", intraday=False),
            fields=normalized_fields,
            filters=tuple(normalized_filters),
            ranges=tuple(normalized_ranges),
            limit=int(limit) if limit is not None else None,
        )


class SourceConnector(Protocol):
    """What a source must offer: rows named after catalog columns, plus where they came from."""

    name: str

    def fetch(self, spec: DatasetSpec, request: DatasetRequest) -> tuple[pd.DataFrame, str]:
        """Return ``(rows, locator)``; rows need not be coerced, ``get_dataset`` does that."""
        ...

    def list_dates(
        self,
        spec: DatasetSpec,
        start: str | None,
        end: str | None,
        *,
        limit: int | None = None,
        descending: bool = False,
    ) -> list[str]:
        """Distinct ``YYYY-MM-DD`` dates the source holds for ``spec`` in ``[start, end]``,
        ascending unless ``descending``, at most ``limit`` of them (applied in the source)."""
        ...


@lru_cache(maxsize=1)
def cached_catalog() -> DatasetCatalog:
    return load_catalog()


def get_dataset(
    name: str,
    *,
    connector: SourceConnector,
    instruments: Iterable[str] | None = None,
    start: Any = None,
    end: Any = None,
    as_of: Any = None,
    fields: Sequence[str] | None = None,
    filters: Mapping[str, Any] | None = None,
    ranges: Mapping[str, Any] | None = None,
    limit: int | None = None,
    catalog: DatasetCatalog | None = None,
) -> pd.DataFrame:
    """Read one canonical dataset through ``connector``; see the module docstring."""
    resolved_catalog = catalog if catalog is not None else cached_catalog()
    spec = resolved_catalog.dataset(name)
    if not spec.is_available:
        raise DatasetUnavailableError(
            f"{spec.spec_id} is declared but not ingested yet "
            f"({[f'{item.connector}:{item.status}' for item in spec.sources]})"
        )
    request = DatasetRequest.build(
        spec,
        instruments=instruments,
        start=start,
        end=end,
        as_of=as_of,
        fields=fields,
        filters=filters,
        ranges=ranges,
        limit=limit,
    )
    rows, locator = connector.fetch(spec, request)
    frame = coerce_canonical_frame(
        rows,
        spec,
        resolved_catalog.conventions,
        fields=request.fields,
        # A connector that already ordered by the row key says so; re-sorting a
        # 1e8-row event-stream day in pandas would dwarf the query itself.
        presorted=bool(rows.attrs.get(SORTED_BY_KEY_ATTR, False)),
    )
    gap = coverage_gap(spec, request)
    if gap is not None:
        warnings.warn(
            f"{spec.spec_id}: requested from {gap['requested_start']} but known coverage "
            f"starts {gap['known_start']}; rows before that are absent, not suspended "
            f"({spec.known_coverage.note.strip()})",
            CoverageWarning,
            stacklevel=2,
        )
    provenance = Provenance(
        dataset=spec.name,
        version=spec.version,
        source=locator,
        query_digest=query_digest(spec.spec_id, request.to_dict()),
        fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
        rows=int(len(frame)),
        request=request.to_dict(),
        coverage_gap=gap,
    )
    return attach_provenance(frame, provenance)


def list_dataset_dates(
    name: str,
    *,
    connector: SourceConnector,
    start: Any = None,
    end: Any = None,
    limit: int | None = None,
    descending: bool = False,
    catalog: DatasetCatalog | None = None,
) -> list[str]:
    """Trading dates a dataset actually holds in ``[start, end]`` — a calendar read that
    touches partitions, not rows (sub-daily datasets are far too large to scan for it).
    ``limit`` with ``descending=True`` is "the latest N days", pushed into the source."""
    resolved_catalog = catalog if catalog is not None else cached_catalog()
    spec = resolved_catalog.dataset(name)
    if not spec.is_available:
        raise DatasetUnavailableError(f"{spec.spec_id} is declared but not ingested yet")
    if limit is not None and (isinstance(limit, bool) or int(limit) < 1):
        raise ValueError(f"limit must be a positive integer, got {limit!r}")
    return connector.list_dates(
        spec,
        _time_text(start, "start", intraday=False),
        _time_text(end, "end", intraday=False),
        limit=int(limit) if limit is not None else None,
        descending=bool(descending),
    )


def coverage_gap(spec: DatasetSpec, request: DatasetRequest) -> dict[str, str] | None:
    """Report a request that reaches before the dataset's known coverage start."""
    known_start = spec.known_coverage.start
    requested = request.as_of or request.start_date
    if known_start is None or requested is None or requested >= known_start:
        return None
    return {"requested_start": requested, "known_start": known_start}


def _time_text(value: Any, label: str, *, intraday: bool, end_of_day: bool = False) -> str | None:
    """Normalize a bound: ``YYYY-MM-DD`` for daily datasets; for event datasets a full
    ``YYYY-MM-DD HH:MM:SS.fff`` when a time of day was given (a bare date stays a
    date and means the whole day). tz-aware inputs are expressed in exchange-local
    naive time, the catalog's storage convention."""
    if value is None:
        return None
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not a date: {value!r}") from exc
    if pd.isna(stamp):
        raise ValueError(f"{label} is not a date: {value!r}")
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(EXCHANGE_TIMEZONE).tz_localize(None)
    has_time = (
        isinstance(value, str)
        and len(value.strip()) > 10
        or (not isinstance(value, str) and stamp != stamp.normalize())
    )
    if intraday and has_time:
        return stamp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    if not intraday and has_time:
        raise ValueError(
            f"{label} {value!r} carries a time of day, but this dataset is read by date"
        )
    del end_of_day  # a bare date already means the whole day for both bounds
    return stamp.strftime("%Y-%m-%d")


__all__ = [
    "RANGE_OPERATORS",
    "CoverageWarning",
    "DatasetRequest",
    "DatasetUnavailableError",
    "SourceConnector",
    "cached_catalog",
    "coverage_gap",
    "get_dataset",
    "list_dataset_dates",
]
