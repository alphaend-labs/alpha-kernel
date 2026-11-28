"""Unified data access boundary: canonical datasets over pluggable sources.

Consumers ask for a *dataset* (``industry_membership``), never for a *source*
(a ClickHouse table, a parquet path). The catalog declares what a dataset is —
columns, symbol convention, time semantics — and connectors make each source
satisfy that declaration::

    from data_connector import get_dataset
    from data_connector.connectors import ClickHouseConnector, ParquetConnector

``data_connector.catalog`` stays importable with PyYAML alone (a producer can read
the contract without a pipeline stack); ``get_dataset`` and the connectors need
the ``connectors`` extra (pandas + pyarrow) and are therefore loaded lazily.
See SPEC-0008 for the contract and what deliberately stays out of it.
"""

from __future__ import annotations

from typing import Any

from .catalog import DatasetCatalog, DatasetSpec, get_dataset_spec, list_datasets, load_catalog

__all__ = [
    "CoverageWarning",
    "DatasetCatalog",
    "DatasetRequest",
    "DatasetSpec",
    "DatasetUnavailableError",
    "Provenance",
    "SourceConnector",
    "get_dataset",
    "get_dataset_spec",
    "list_datasets",
    "load_catalog",
    "read_provenance",
]

_LAZY = {
    "CoverageWarning": ("data_connector.api", "CoverageWarning"),
    "DatasetRequest": ("data_connector.api", "DatasetRequest"),
    "DatasetUnavailableError": ("data_connector.api", "DatasetUnavailableError"),
    "SourceConnector": ("data_connector.api", "SourceConnector"),
    "get_dataset": ("data_connector.api", "get_dataset"),
    "Provenance": ("data_connector.frame", "Provenance"),
    "read_provenance": ("data_connector.frame", "read_provenance"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module 'data_connector' has no attribute {name!r}")
    import importlib

    module = importlib.import_module(target[0])
    return getattr(module, target[1])
