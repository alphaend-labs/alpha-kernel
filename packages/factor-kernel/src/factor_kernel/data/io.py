"""File I/O helpers for dataframe, dataset, and report artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def ensure_dir(path: str) -> None:
    """Create directory if it does not exist."""
    Path(path).mkdir(parents=True, exist_ok=True)


def save_parquet(df: pd.DataFrame, path: str) -> None:
    """Save DataFrame to parquet and create parent directory if needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)


def load_parquet(path: str) -> pd.DataFrame:
    """Load DataFrame from parquet path."""
    in_path = Path(path)
    if not in_path.exists():
        raise ValueError(f"Parquet file does not exist: {path}")
    return pd.read_parquet(in_path)


def save_npz(dataset: dict[str, Any], path: str) -> None:
    """Save dataset dictionary to compressed npz."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **dataset)


def load_npz(path: str) -> dict[str, Any]:
    """Load compressed npz dataset as a dictionary."""
    in_path = Path(path)
    if not in_path.exists():
        raise ValueError(f"NPZ file does not exist: {path}")

    loaded = np.load(in_path, allow_pickle=True)
    return {key: loaded[key] for key in loaded.files}


def save_json(obj: dict[str, Any], path: str) -> None:
    """Save dictionary to JSON file with UTF-8 encoding."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as file:
        json.dump(obj, file, ensure_ascii=False, indent=2, default=str)


def load_json(path: str) -> dict[str, Any]:
    """Load a JSON file into a dictionary."""
    in_path = Path(path)
    if not in_path.exists():
        raise ValueError(f"JSON file does not exist: {path}")
    with in_path.open("r", encoding="utf-8") as file:
        loaded = json.load(file)
    if not isinstance(loaded, dict):
        raise ValueError(f"JSON file must contain an object mapping: {path}")
    return loaded
