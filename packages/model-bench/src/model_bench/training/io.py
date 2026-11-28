"""Training artifact I/O helpers."""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.lib import format as npy_format


def load_dataset_npz(path: str, *, lazy: bool = False) -> dict[str, Any]:
    """Load the dataset artifact from NPZ."""
    in_path = Path(path)
    if not in_path.exists():
        raise ValueError(f"Dataset NPZ does not exist: {path}")
    if lazy:
        return _load_dataset_npz_lazy(in_path)

    with np.load(in_path, allow_pickle=True) as loaded:
        return {key: loaded[key] for key in loaded.files}


def _load_dataset_npz_lazy(path: Path) -> dict[str, Any]:
    """Load large numeric NPZ members as memmaps when the NPZ is uncompressed."""
    dataset: dict[str, Any] = {}
    with np.load(path, allow_pickle=True) as loaded:
        for key in loaded.files:
            try:
                dataset[key] = _memmap_npz_member(path, f"{key}.npy")
            except ValueError:
                dataset[key] = loaded[key]
    dataset["_lazy_load_dataset"] = np.array(True)
    return dataset


def _memmap_npz_member(path: Path, member_name: str) -> np.memmap:
    """Return a memmap view into an uncompressed numeric ``.npy`` member."""
    with zipfile.ZipFile(path) as archive:
        try:
            info = archive.getinfo(member_name)
        except KeyError as exc:
            raise ValueError(f"NPZ member not found: {member_name}") from exc
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"NPZ member is compressed and cannot be memmapped: {member_name}")
        local_header_offset = info.header_offset

    with path.open("rb") as fh:
        fh.seek(local_header_offset)
        local_header = fh.read(30)
        if len(local_header) != 30:
            raise ValueError(f"Invalid ZIP local header for member: {member_name}")
        (
            signature,
            _version,
            _flags,
            _compression,
            _mod_time,
            _mod_date,
            _crc,
            _compressed_size,
            _uncompressed_size,
            filename_len,
            extra_len,
        ) = struct.unpack("<IHHHHHIIIHH", local_header)
        if signature != 0x04034B50:
            raise ValueError(f"Invalid ZIP local header signature for member: {member_name}")

        member_start = local_header_offset + 30 + filename_len + extra_len
        fh.seek(member_start)
        version = npy_format.read_magic(fh)
        header_reader = (
            npy_format.read_array_header_1_0
            if version == (1, 0)
            else npy_format.read_array_header_2_0
        )
        shape, fortran_order, dtype = header_reader(fh)
        if dtype.hasobject:
            raise ValueError(f"Object dtype cannot be memmapped safely: {member_name}")
        data_offset = fh.tell()

    return np.memmap(
        path,
        dtype=dtype,
        mode="r",
        shape=shape,
        offset=data_offset,
        order="F" if fortran_order else "C",
    )


def save_checkpoint(obj: dict[str, Any], path: str) -> None:
    """Save a checkpoint dict via torch.save."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, out_path)


def load_checkpoint(path: str, map_location: str | None = None) -> dict[str, Any]:
    """Load a checkpoint dict via torch.load."""
    in_path = Path(path)
    if not in_path.exists():
        raise ValueError(f"Checkpoint does not exist: {path}")
    return torch.load(in_path, map_location=map_location)


def save_metrics(obj: dict[str, Any], path: str) -> None:
    """Save JSON serializable metrics."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=str)


def save_prediction_frame(df: pd.DataFrame, path: str) -> None:
    """Persist a prediction DataFrame to parquet, stamped with its artifact spec."""
    from model_bench.core.artifact_spec import PREDICTION_FRAME_SPEC, write_parquet_with_spec

    write_parquet_with_spec(df, path, PREDICTION_FRAME_SPEC)
