"""Packaged canonical dataset catalog, shared by producers and consumers.

``catalog_path()`` mirrors ``factor_kernel.registry.registry_path()``: the YAML
ships inside the package so both sides of the contract resolve the same file
without agreeing on a repository layout. A producer can read it to validate what it
builds; the pipelines read it to know what they may consume.
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import yaml

from .spec import (
    CatalogConventions,
    ColumnSpec,
    CoverageSpec,
    DatasetCatalog,
    DatasetSpec,
    IntervalSpec,
    SourceSpec,
)

CATALOG_FILENAME = "datasets.yaml"

__all__ = [
    "CATALOG_FILENAME",
    "CatalogConventions",
    "ColumnSpec",
    "CoverageSpec",
    "DatasetCatalog",
    "DatasetSpec",
    "IntervalSpec",
    "SourceSpec",
    "catalog_path",
    "get_dataset_spec",
    "list_datasets",
    "load_catalog",
]


def catalog_path(name: str = CATALOG_FILENAME) -> Path:
    """Return the filesystem path of a packaged catalog asset."""
    path = Path(str(files("data_connector.catalog").joinpath(name)))
    if not path.is_file():
        raise FileNotFoundError(f"Unknown catalog asset: {name}")
    return path


def load_catalog(path: str | Path | None = None) -> DatasetCatalog:
    """Parse and structurally validate the catalog (packaged copy by default)."""
    resolved = Path(path) if path is not None else catalog_path()
    payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Catalog must be a mapping at the top level: {resolved}")
    return DatasetCatalog.from_mapping(payload)


def get_dataset_spec(name: str) -> DatasetSpec:
    """Return one dataset's consumption contract by name."""
    return load_catalog().dataset(name)


def list_datasets() -> tuple[str, ...]:
    """Return every dataset name declared in the catalog."""
    return load_catalog().names
