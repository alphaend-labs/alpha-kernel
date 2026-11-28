"""Packaged operator/field registry assets shared across consumers."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path


def registry_path(name: str) -> Path:
    """Return the filesystem path of a packaged registry asset, e.g. ``operator_registry.yaml``."""
    path = Path(str(files("factor_kernel.registry").joinpath(name)))
    if not path.is_file():
        raise FileNotFoundError(f"Unknown registry asset: {name}")
    return path
