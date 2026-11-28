"""Source connectors: each makes one kind of source satisfy the catalog contract."""

from __future__ import annotations

from .clickhouse import BINDINGS, ClickHouseConnector, ClickHouseSettings, TableBinding
from .parquet import (
    DatasetNotMaterializedError,
    ParquetConnector,
    materialize_dataset,
    read_store_metadata,
    store_path,
)

__all__ = [
    "BINDINGS",
    "ClickHouseConnector",
    "ClickHouseSettings",
    "DatasetNotMaterializedError",
    "ParquetConnector",
    "TableBinding",
    "materialize_dataset",
    "read_store_metadata",
    "store_path",
]
