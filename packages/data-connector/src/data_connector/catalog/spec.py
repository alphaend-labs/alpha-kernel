"""Structural model for the canonical dataset catalog.

The catalog is a contract shared with the producing side (the upstream warehouse), so the
parser is deliberately strict: unknown keys are rejected rather than ignored,
because a typo that parses is a contract both sides silently disagree about.

Validation here is structural only — which keys exist, what types and enums
they take, and self-consistency between fields (an ``interval`` dataset must
declare its bound columns and those columns must exist). Whether the underlying
table actually holds the declared rows is a source-side question that belongs to
the connectors, not to this module, which must stay filesystem-free so it can
run in any CI job.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

DTYPES = frozenset({"datetime", "date", "string", "category", "float64", "int64", "bool"})
TEMPORAL_SEMANTICS = frozenset({"snapshot", "interval", "event"})
CONNECTORS = frozenset({"clickhouse", "parquet", "qlib"})
SOURCE_STATUS = frozenset({"available", "planned"})
MATERIALIZATION = frozenset({"required", "direct_ok"})
SYMBOL_FORMATS = frozenset({"qlib"})
TIMEZONE_STORAGE = frozenset({"naive"})


def _require_keys(
    payload: Mapping[str, Any], *, allowed: frozenset[str], required: frozenset[str], where: str
) -> None:
    keys = set(payload)
    unknown = sorted(keys - allowed)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown}; allowed are {sorted(allowed)}")
    missing = sorted(required - keys)
    if missing:
        raise ValueError(f"{where}: missing required key(s) {missing}")


def _as_str(value: Any, *, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: expected a non-empty string, got {value!r}")
    return value.strip()


def _in_enum(value: str, options: frozenset[str], *, where: str) -> str:
    if value not in options:
        raise ValueError(f"{where}: {value!r} is not one of {sorted(options)}")
    return value


@dataclass(frozen=True)
class ColumnSpec:
    """One column of a canonical frame."""

    name: str
    dtype: str
    nullable: bool
    description: str
    unit: str | None = None

    _ALLOWED = frozenset({"name", "dtype", "nullable", "description", "unit"})
    _REQUIRED = frozenset({"name", "dtype", "nullable", "description"})

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any], *, where: str) -> ColumnSpec:
        _require_keys(payload, allowed=cls._ALLOWED, required=cls._REQUIRED, where=where)
        name = _as_str(payload["name"], where=f"{where}.name")
        dtype = _in_enum(
            _as_str(payload["dtype"], where=f"{where}.dtype"), DTYPES, where=f"{where}.dtype"
        )
        nullable = payload["nullable"]
        if not isinstance(nullable, bool):
            raise ValueError(f"{where}.nullable: expected a boolean, got {nullable!r}")
        unit = payload.get("unit")
        if unit is not None:
            unit = _as_str(unit, where=f"{where}.unit")
        return cls(
            name=name,
            dtype=dtype,
            nullable=nullable,
            description=_as_str(payload["description"], where=f"{where}.description"),
            unit=unit,
        )


@dataclass(frozen=True)
class SourceSpec:
    """One source that can serve a dataset, and how ready it is."""

    connector: str
    locator: str
    priority: int
    status: str

    _ALLOWED = frozenset({"connector", "locator", "priority", "status"})

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any], *, where: str) -> SourceSpec:
        _require_keys(payload, allowed=cls._ALLOWED, required=cls._ALLOWED, where=where)
        priority = payload["priority"]
        if not isinstance(priority, int) or isinstance(priority, bool) or priority < 1:
            raise ValueError(f"{where}.priority: expected an integer >= 1, got {priority!r}")
        return cls(
            connector=_in_enum(
                _as_str(payload["connector"], where=f"{where}.connector"),
                CONNECTORS,
                where=f"{where}.connector",
            ),
            locator=_as_str(payload["locator"], where=f"{where}.locator"),
            priority=priority,
            status=_in_enum(
                _as_str(payload["status"], where=f"{where}.status"),
                SOURCE_STATUS,
                where=f"{where}.status",
            ),
        )


@dataclass(frozen=True)
class IntervalSpec:
    """Which columns carry the validity bounds of an ``interval`` dataset."""

    start_column: str
    end_column: str
    end_inclusive: bool

    _ALLOWED = frozenset({"start_column", "end_column", "end_inclusive"})

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any], *, where: str) -> IntervalSpec:
        _require_keys(payload, allowed=cls._ALLOWED, required=cls._ALLOWED, where=where)
        end_inclusive = payload["end_inclusive"]
        if not isinstance(end_inclusive, bool):
            raise ValueError(f"{where}.end_inclusive: expected a boolean, got {end_inclusive!r}")
        return cls(
            start_column=_as_str(payload["start_column"], where=f"{where}.start_column"),
            end_column=_as_str(payload["end_column"], where=f"{where}.end_column"),
            end_inclusive=end_inclusive,
        )


@dataclass(frozen=True)
class CoverageSpec:
    """What the catalog knows about a dataset's real date coverage."""

    start: str | None
    note: str

    _ALLOWED = frozenset({"start", "note"})

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any], *, where: str) -> CoverageSpec:
        _require_keys(payload, allowed=cls._ALLOWED, required=cls._ALLOWED, where=where)
        start = payload["start"]
        if start is not None:
            start = _as_str(str(start), where=f"{where}.start")
        return cls(start=start, note=_as_str(payload["note"], where=f"{where}.note"))


@dataclass(frozen=True)
class DatasetSpec:
    """The consumption contract for one canonical dataset."""

    name: str
    version: int
    title: str
    temporal_semantics: str
    point_in_time: bool
    materialization: str
    description: str
    columns: tuple[ColumnSpec, ...]
    sources: tuple[SourceSpec, ...]
    known_coverage: CoverageSpec
    producer: str
    consumers: tuple[str, ...]
    interval: IntervalSpec | None = None
    # Row identity. Snapshot/event datasets default to the catalog index; interval
    # datasets must declare theirs (the index gains a datetime only after as-of
    # expansion). Materialization merges and reads de-duplicate on it.
    key: tuple[str, ...] | None = None

    _ALLOWED = frozenset(
        {
            "name",
            "version",
            "title",
            "temporal_semantics",
            "point_in_time",
            "materialization",
            "description",
            "columns",
            "sources",
            "known_coverage",
            "producer",
            "consumers",
            "interval",
            "key",
        }
    )
    _REQUIRED = _ALLOWED - {"interval", "key"}

    @property
    def spec_id(self) -> str:
        """Stamp form used by artifacts, e.g. ``industry_membership/v1``."""
        return f"{self.name}/v{self.version}"

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    def column(self, name: str) -> ColumnSpec:
        for item in self.columns:
            if item.name == name:
                return item
        raise KeyError(f"{self.spec_id} has no column {name!r}")

    @property
    def is_available(self) -> bool:
        """True once at least one source can actually serve the dataset."""
        return any(source.status == "available" for source in self.sources)

    @property
    def key_columns(self) -> tuple[str, ...]:
        """Columns identifying one row; resolved by the catalog, never empty there."""
        if self.key is None:
            raise ValueError(f"{self.spec_id}: key is unresolved; load it through the catalog")
        return self.key

    def source(self, connector: str) -> SourceSpec:
        """The highest-priority *available* source served by ``connector``."""
        candidates = sorted(
            (item for item in self.sources if item.connector == connector),
            key=lambda item: item.priority,
        )
        for item in candidates:
            if item.status == "available":
                return item
        raise LookupError(
            f"{self.spec_id} has no available {connector!r} source; declared: "
            f"{[f'{item.connector}:{item.status}' for item in self.sources]}"
        )

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any], *, where: str) -> DatasetSpec:
        _require_keys(payload, allowed=cls._ALLOWED, required=cls._REQUIRED, where=where)
        name = _as_str(payload["name"], where=f"{where}.name")
        version = payload["version"]
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise ValueError(f"{where}.version: expected an integer >= 1, got {version!r}")
        for flag in ("point_in_time",):
            if not isinstance(payload[flag], bool):
                raise ValueError(f"{where}.{flag}: expected a boolean, got {payload[flag]!r}")

        columns = tuple(
            ColumnSpec.from_mapping(item, where=f"{where}.columns[{index}]")
            for index, item in enumerate(_as_sequence(payload["columns"], where=f"{where}.columns"))
        )
        if not columns:
            raise ValueError(f"{where}.columns: a dataset must declare at least one column")
        duplicates = sorted(
            {item.name for item in columns if [c.name for c in columns].count(item.name) > 1}
        )
        if duplicates:
            raise ValueError(f"{where}.columns: duplicate column name(s) {duplicates}")

        sources = tuple(
            SourceSpec.from_mapping(item, where=f"{where}.sources[{index}]")
            for index, item in enumerate(_as_sequence(payload["sources"], where=f"{where}.sources"))
        )
        if not sources:
            raise ValueError(f"{where}.sources: a dataset must declare at least one source")
        priorities = [item.priority for item in sources]
        if len(set(priorities)) != len(priorities):
            raise ValueError(f"{where}.sources: priorities must be unique, got {priorities}")

        temporal_semantics = _in_enum(
            _as_str(payload["temporal_semantics"], where=f"{where}.temporal_semantics"),
            TEMPORAL_SEMANTICS,
            where=f"{where}.temporal_semantics",
        )
        interval_payload = payload.get("interval")
        interval = (
            IntervalSpec.from_mapping(interval_payload, where=f"{where}.interval")
            if interval_payload is not None
            else None
        )
        # An interval dataset without bounds is unusable, and bounds on a
        # snapshot dataset mean the author picked the wrong semantics: both are
        # contract errors worth failing on rather than ignoring.
        if temporal_semantics == "interval" and interval is None:
            raise ValueError(f"{where}: temporal_semantics 'interval' requires an 'interval' block")
        if temporal_semantics != "interval" and interval is not None:
            raise ValueError(
                f"{where}: 'interval' block is only valid when temporal_semantics is 'interval'"
            )
        if interval is not None:
            declared = {item.name for item in columns}
            missing = sorted({interval.start_column, interval.end_column} - declared)
            if missing:
                raise ValueError(f"{where}.interval: bound column(s) {missing} are not declared")

        key_payload = payload.get("key")
        key: tuple[str, ...] | None = None
        if key_payload is not None:
            key = tuple(
                _as_str(item, where=f"{where}.key[{index}]")
                for index, item in enumerate(_as_sequence(key_payload, where=f"{where}.key"))
            )
            if not key:
                raise ValueError(f"{where}.key: must name at least one column")
            declared = {item.name for item in columns}
            unknown = sorted(set(key) - declared)
            if unknown:
                raise ValueError(f"{where}.key: column(s) {unknown} are not declared")
            if len(set(key)) != len(key):
                raise ValueError(f"{where}.key: duplicate column(s) in {list(key)}")

        return cls(
            name=name,
            version=version,
            title=_as_str(payload["title"], where=f"{where}.title"),
            temporal_semantics=temporal_semantics,
            point_in_time=payload["point_in_time"],
            materialization=_in_enum(
                _as_str(payload["materialization"], where=f"{where}.materialization"),
                MATERIALIZATION,
                where=f"{where}.materialization",
            ),
            description=_as_str(payload["description"], where=f"{where}.description"),
            columns=columns,
            sources=sources,
            known_coverage=CoverageSpec.from_mapping(
                payload["known_coverage"], where=f"{where}.known_coverage"
            ),
            producer=_as_str(payload["producer"], where=f"{where}.producer"),
            consumers=tuple(
                _as_str(item, where=f"{where}.consumers[{index}]")
                for index, item in enumerate(
                    _as_sequence(payload["consumers"], where=f"{where}.consumers")
                )
            ),
            interval=interval,
            key=key,
        )


@dataclass(frozen=True)
class CatalogConventions:
    """Cross-dataset conventions every canonical frame obeys."""

    index: tuple[str, ...]
    symbol_format: str
    timezone: str
    timezone_storage: str

    _ALLOWED = frozenset({"index", "symbol_format", "timezone", "timezone_storage"})

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any], *, where: str) -> CatalogConventions:
        _require_keys(payload, allowed=cls._ALLOWED, required=cls._ALLOWED, where=where)
        index = tuple(
            _as_str(item, where=f"{where}.index[{position}]")
            for position, item in enumerate(_as_sequence(payload["index"], where=f"{where}.index"))
        )
        if not index:
            raise ValueError(f"{where}.index: must declare at least one index column")
        return cls(
            index=index,
            symbol_format=_in_enum(
                _as_str(payload["symbol_format"], where=f"{where}.symbol_format"),
                SYMBOL_FORMATS,
                where=f"{where}.symbol_format",
            ),
            timezone=_as_str(payload["timezone"], where=f"{where}.timezone"),
            timezone_storage=_in_enum(
                _as_str(payload["timezone_storage"], where=f"{where}.timezone_storage"),
                TIMEZONE_STORAGE,
                where=f"{where}.timezone_storage",
            ),
        )


@dataclass(frozen=True)
class DatasetCatalog:
    """The parsed catalog: conventions plus the datasets that obey them."""

    catalog_version: str
    conventions: CatalogConventions
    datasets: tuple[DatasetSpec, ...] = field(default=())

    _ALLOWED = frozenset({"catalog_version", "conventions", "datasets"})

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.datasets)

    def dataset(self, name: str) -> DatasetSpec:
        for item in self.datasets:
            if item.name == name:
                return item
        raise KeyError(f"Unknown dataset {name!r}; catalog holds {list(self.names)}")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any], *, where: str = "catalog") -> DatasetCatalog:
        _require_keys(payload, allowed=cls._ALLOWED, required=cls._ALLOWED, where=where)
        datasets = tuple(
            DatasetSpec.from_mapping(item, where=f"{where}.datasets[{index}]")
            for index, item in enumerate(
                _as_sequence(payload["datasets"], where=f"{where}.datasets")
            )
        )
        names = [item.name for item in datasets]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"{where}.datasets: duplicate dataset name(s) {duplicates}")

        conventions = CatalogConventions.from_mapping(
            payload["conventions"], where=f"{where}.conventions"
        )
        # Snapshot/event frames are keyed by the shared index, so they must
        # carry it and it is their default row key. Interval frames are keyed
        # by instrument plus their bounds (and a discriminator such as the
        # taxonomy), gain a datetime only once a connector expands them as-of,
        # and therefore must spell their key out.
        resolved: list[DatasetSpec] = []
        for dataset in datasets:
            if dataset.temporal_semantics == "interval":
                if dataset.key is None:
                    raise ValueError(
                        f"{where}: interval dataset {dataset.name!r} must declare its 'key'"
                    )
                resolved.append(dataset)
                continue
            missing = sorted(set(conventions.index) - set(dataset.column_names))
            if missing:
                raise ValueError(
                    f"{where}: dataset {dataset.name!r} is missing index column(s) {missing}"
                )
            resolved.append(
                dataset if dataset.key is not None else replace(dataset, key=conventions.index)
            )
        return cls(
            catalog_version=_as_str(payload["catalog_version"], where=f"{where}.catalog_version"),
            conventions=conventions,
            datasets=tuple(resolved),
        )


def _as_sequence(value: Any, *, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{where}: expected a list, got {type(value).__name__}")
    for index, item in enumerate(value):
        if isinstance(item, Mapping) or isinstance(item, str):
            continue
        raise ValueError(f"{where}[{index}]: expected a mapping or string, got {item!r}")
    return value
