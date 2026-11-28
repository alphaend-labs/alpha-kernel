"""Backward-compatible re-exports; implementation lives in factor_kernel.data.io."""

from factor_kernel.data.io import (
    ensure_dir,
    load_json,
    load_npz,
    load_parquet,
    save_json,
    save_npz,
    save_parquet,
)

__all__ = [
    "ensure_dir",
    "load_json",
    "load_npz",
    "load_parquet",
    "save_json",
    "save_npz",
    "save_parquet",
]
