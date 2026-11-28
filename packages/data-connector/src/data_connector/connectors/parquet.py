"""Parquet source connector and the materializer that fills its store.

Storage policy (internal issue #232): upstream source → materialized parquet on the
shared disk → consumers read only. Backtest reproducibility needs frozen
inputs; a ``*_current`` ClickHouse view is updated daily, so reading it
directly means the same config can yield different results on different days.
Direct reads stay available for exploration and for the materializer itself.

Store layout::

    <root>/<dataset>/v<version>/data.parquet

One file per dataset version. ``materialize_dataset`` merges new rows into it
(upsert on the catalog row key, so re-materializing a window is idempotent),
validates the merged frame against the catalog and stamps the parquet schema
metadata with ``artifact_spec = "<dataset>/v<version>"`` plus the provenance
of every materialization that contributed rows. The reader refuses a file
whose stamp or catalog version does not match the catalog it was asked for.

Writes are file-atomic (temporary file + ``os.replace``), but the upsert is not
a transaction: run materializations of one dataset sequentially. Concurrent
upserts are last-writer-wins.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from ..api import DatasetRequest, SourceConnector, cached_catalog, get_dataset
from ..catalog import DatasetCatalog, DatasetSpec
from ..frame import ARTIFACT_SPEC_KEY, coerce_canonical_frame, read_provenance
from ..symbols import to_qlib_symbol

STORE_FILENAME = "data.parquet"
_RANGE_OPS = {
    ">": lambda column, value: column > value,
    ">=": lambda column, value: column >= value,
    "<": lambda column, value: column < value,
    "<=": lambda column, value: column <= value,
    "!=": lambda column, value: column != value,
}
PROVENANCE_METADATA_KEY = "data_connector_provenance"
CATALOG_VERSION_METADATA_KEY = "data_connector_catalog_version"
MATERIALIZE_COMMAND = "model-bench dataset materialize"


class DatasetNotMaterializedError(FileNotFoundError):
    """The store has no file for this dataset version."""


def store_path(root: str | Path, spec: DatasetSpec) -> Path:
    return Path(root) / spec.name / f"v{spec.version}" / STORE_FILENAME


def read_store_metadata(path: str | Path) -> dict[str, Any]:
    """Return the stamp and provenance history recorded on a store file."""
    import pyarrow.parquet as pq

    metadata = pq.read_schema(Path(path)).metadata or {}
    stamp = metadata.get(ARTIFACT_SPEC_KEY.encode())
    history_raw = metadata.get(PROVENANCE_METADATA_KEY.encode())
    catalog_version = metadata.get(CATALOG_VERSION_METADATA_KEY.encode())
    return {
        ARTIFACT_SPEC_KEY: stamp.decode("utf-8") if stamp is not None else None,
        "provenance": json.loads(history_raw.decode("utf-8")) if history_raw else [],
        "catalog_version": catalog_version.decode("utf-8") if catalog_version else None,
    }


def read_store(path: str | Path, spec: DatasetSpec, *, catalog_version: str) -> pd.DataFrame:
    """Load a store file, refusing one stamped for another dataset, version or catalog.

    The catalog version is checked as well as the dataset stamp: the catalog may
    add a nullable column without bumping a dataset's version, and a file written
    under the older catalog would then lack that column while still carrying the
    right ``artifact_spec``.
    """
    metadata = read_store_metadata(path)
    stamp = metadata[ARTIFACT_SPEC_KEY]
    if stamp != spec.spec_id:
        raise ValueError(
            f"{path} is stamped {stamp!r}, not {spec.spec_id!r}; re-materialize it with "
            f"`{MATERIALIZE_COMMAND} --dataset {spec.name}`"
        )
    stored_catalog = metadata["catalog_version"]
    if stored_catalog != catalog_version:
        raise ValueError(
            f"{path} was materialized under catalog {stored_catalog!r} but the current "
            f"catalog is {catalog_version!r}; re-materialize it with "
            f"`{MATERIALIZE_COMMAND} --dataset {spec.name} --replace`"
        )
    return pd.read_parquet(path)


def write_store(
    path: str | Path,
    frame: pd.DataFrame,
    spec: DatasetSpec,
    *,
    provenance: Sequence[Mapping[str, Any]],
    catalog_version: str,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[ARTIFACT_SPEC_KEY.encode()] = spec.spec_id.encode()
    metadata[PROVENANCE_METADATA_KEY.encode()] = json.dumps(
        list(provenance), ensure_ascii=False, default=str
    ).encode()
    metadata[CATALOG_VERSION_METADATA_KEY.encode()] = catalog_version.encode()
    # Write to a per-call temporary file in the same directory and swap it in:
    # readers never see a partial file and temporary names cannot collide. This
    # makes the *file* atomic, not the materialization: the default upsert is
    # read -> merge -> write without a lock, so two concurrent upserts of one
    # dataset are last-writer-wins (the later writer's merge is based on the
    # pre-race file and drops the other's rows). Concurrent upserts need a
    # cross-process lock around the whole read_store -> merge -> write_store
    # critical section; they are not supported today.
    handle = tempfile.NamedTemporaryFile(
        dir=out_path.parent, prefix=f".{out_path.name}.", suffix=".tmp", delete=False
    )
    tmp_path = Path(handle.name)
    handle.close()
    try:
        pq.write_table(table.replace_schema_metadata(metadata), tmp_path)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)


class ParquetConnector:
    """Serve catalog datasets from a materialized store; never reaches upstream."""

    name = "parquet"

    def __init__(self, root: str | Path, *, catalog_version: str | None = None) -> None:
        self.root = Path(root)
        self._catalog_version = catalog_version

    @property
    def catalog_version(self) -> str:
        """Catalog the store must have been written under (the packaged one by default)."""
        if self._catalog_version is None:
            self._catalog_version = cached_catalog().catalog_version
        return self._catalog_version

    @property
    def identity(self) -> str:
        return f"parquet:{self.root}"

    def path(self, spec: DatasetSpec) -> Path:
        return store_path(self.root, spec)

    def list_dates(
        self,
        spec: DatasetSpec,
        start: str | None,
        end: str | None,
        *,
        limit: int | None = None,
        descending: bool = False,
    ) -> list[str]:
        """Distinct dates present in the store for ``spec`` within ``[start, end]``."""
        path = self.path(spec)
        if not path.is_file():
            raise DatasetNotMaterializedError(
                f"{spec.spec_id} is not materialized under {self.root} (expected {path})."
            )
        frame = read_store(path, spec, catalog_version=self.catalog_version)
        # Interval datasets are dated by their validity start; the others by the index.
        column = spec.interval.start_column if spec.interval is not None else "datetime"
        days = pd.to_datetime(frame[column]).dt.normalize()
        if start is not None:
            days = days[days >= pd.Timestamp(start)]
        if end is not None:
            days = days[days <= pd.Timestamp(end)]
        ordered = sorted({str(day.date()) for day in days}, reverse=descending)
        return ordered[:limit] if limit is not None else ordered

    def fetch(self, spec: DatasetSpec, request: DatasetRequest) -> tuple[pd.DataFrame, str]:
        path = self.path(spec)
        if not path.is_file():
            raise DatasetNotMaterializedError(
                f"{spec.spec_id} is not materialized under {self.root} (expected {path}). "
                f"Run `{MATERIALIZE_COMMAND} --dataset {spec.name} --root {self.root} ...` "
                "or point reference.dataset_store elsewhere; the parquet connector never "
                "falls back to the upstream source."
            )
        frame = read_store(path, spec, catalog_version=self.catalog_version)
        return filter_frame(frame, spec, request), f"parquet:{path}"


def filter_frame(frame: pd.DataFrame, spec: DatasetSpec, request: DatasetRequest) -> pd.DataFrame:
    """Apply a request's window / as-of / instrument / filter clauses to a canonical frame."""
    mask = pd.Series(True, index=frame.index)
    if spec.temporal_semantics == "interval":
        assert spec.interval is not None
        start_col = pd.to_datetime(frame[spec.interval.start_column])
        end_col = pd.to_datetime(frame[spec.interval.end_column])

        def _end_after(stamp: pd.Timestamp) -> pd.Series:
            open_ended = end_col.isna()
            return open_ended | (
                end_col >= stamp if spec.interval.end_inclusive else end_col > stamp
            )

        if request.as_of is not None:
            stamp = pd.Timestamp(request.as_of)
            mask &= start_col.isna() | (start_col <= stamp)
            mask &= _end_after(stamp)
        else:
            if request.end is not None:
                mask &= start_col.isna() | (start_col <= pd.Timestamp(request.end))
            if request.start is not None:
                mask &= _end_after(pd.Timestamp(request.start))
    else:
        dates = pd.to_datetime(frame["datetime"])
        if request.start is not None:
            mask &= dates >= pd.Timestamp(request.start)
        if request.end is not None:
            end = pd.Timestamp(request.end)
            # A bare date means the whole day for sub-daily (event) datasets.
            if spec.temporal_semantics == "event" and len(request.end) == 10:
                end = end + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
            mask &= dates <= end

    if request.instruments is not None:
        wanted = {to_qlib_symbol(item) for item in request.instruments}
        mask &= frame["instrument"].astype(str).map(to_qlib_symbol).isin(wanted)

    for name, values in request.filters:
        mask &= frame[name].astype(str).isin(set(values))

    for name, op, value in request.ranges:
        column = pd.to_numeric(frame[name], errors="coerce")
        mask &= _RANGE_OPS[op](column, value).fillna(False).astype(bool)

    out = frame.loc[mask]
    if request.limit is not None:
        out = out.sort_values(list(spec.key_columns), kind="mergesort").head(request.limit)
    return out.reset_index(drop=True)


def materialize_dataset(
    name: str,
    *,
    source: SourceConnector,
    root: str | Path,
    instruments: Iterable[str] | None = None,
    start: Any = None,
    end: Any = None,
    as_of: Any = None,
    filters: Mapping[str, Any] | None = None,
    replace: bool = False,
    catalog: DatasetCatalog | None = None,
) -> dict[str, Any]:
    """Pull one dataset through ``source`` and upsert it into the parquet store.

    Returns a summary with the store path, row counts and the provenance of
    this pull. With ``replace=True`` the existing file is overwritten instead
    of merged (use it when upstream rewrote history).
    """
    resolved_catalog = catalog if catalog is not None else cached_catalog()
    spec = resolved_catalog.dataset(name)
    fresh = get_dataset(
        name,
        connector=source,
        instruments=instruments,
        start=start,
        end=end,
        as_of=as_of,
        filters=filters,
        catalog=resolved_catalog,
    )
    provenance = read_provenance(fresh)
    assert provenance is not None
    path = store_path(root, spec)

    history: list[dict[str, Any]] = []
    merged = fresh
    if path.is_file() and not replace:
        existing = read_store(path, spec, catalog_version=resolved_catalog.catalog_version)
        history = list(read_store_metadata(path)["provenance"])
        merged = pd.concat([existing, fresh], ignore_index=True)
        merged = merged.drop_duplicates(subset=list(spec.key_columns), keep="last")
    merged = coerce_canonical_frame(merged, spec, resolved_catalog.conventions)
    history.append(provenance.to_dict())
    write_store(
        path,
        merged,
        spec,
        provenance=history,
        catalog_version=resolved_catalog.catalog_version,
    )
    return {
        "dataset": spec.spec_id,
        "path": str(path),
        "rows_fetched": int(len(fresh)),
        "rows_total": int(len(merged)),
        "replaced": bool(replace),
        "provenance": provenance.to_dict(),
    }


__all__ = [
    "DatasetNotMaterializedError",
    "MATERIALIZE_COMMAND",
    "ParquetConnector",
    "STORE_FILENAME",
    "filter_frame",
    "materialize_dataset",
    "read_store",
    "read_store_metadata",
    "store_path",
    "write_store",
]
