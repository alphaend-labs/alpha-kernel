"""Qlib session initialization and dataframe normalization helpers."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

DEFAULT_QLIB_KERNEL_CAP = 32


def resolve_qlib_kernels(kernels: int | None = None) -> int:
    """Return the requested worker count or the bounded host default."""
    if kernels is not None:
        if isinstance(kernels, bool) or not isinstance(kernels, int) or kernels < 1:
            raise ValueError("kernels must be a positive integer when provided.")
        return kernels
    # Match Qlib's NUM_USABLE_CPU convention, then apply our shared cap.
    return min(max((os.cpu_count() or 1) - 2, 1), DEFAULT_QLIB_KERNEL_CAP)


def init_qlib(
    provider_uri: str,
    region: str = "cn",
    *,
    kernels: int | None = None,
) -> None:
    """Initialize Qlib with a bounded default worker count."""
    if not Path(provider_uri).exists():
        raise ValueError(
            f"Qlib provider_uri does not exist: {provider_uri}. Please check configs/config.yaml."
        )

    try:
        import qlib
        from qlib.constant import REG_CN, REG_US
    except ImportError as exc:
        raise ImportError(
            "Qlib is not installed. Please install qlib before running pipeline."
        ) from exc

    region_map = {"cn": REG_CN, "us": REG_US}
    qlib_region = region_map.get(region.lower())
    if qlib_region is None:
        raise ValueError(
            f"Unsupported qlib region: {region}. Supported regions: {list(region_map)}."
        )

    qlib.init(
        provider_uri=provider_uri,
        region=qlib_region,
        kernels=resolve_qlib_kernels(kernels),
    )


def load_qlib_features(
    *,
    provider_uri: str,
    region: str,
    market: str,
    fields: list[str],
    start_time: str,
    end_time: str,
    freq: str,
) -> pd.DataFrame:
    """Load one or more Qlib expressions into a normalized wide frame."""

    requested_fields = [str(field).strip() for field in fields]
    if not requested_fields or any(not field for field in requested_fields):
        raise ValueError("fields must contain at least one non-empty Qlib expression.")

    init_qlib(provider_uri=provider_uri, region=region)
    from qlib.data import D

    try:
        instruments = D.instruments(market=market)
    except TypeError:
        instruments = D.instruments(market)

    frame = D.features(
        instruments=instruments,
        fields=requested_fields,
        start_time=start_time,
        end_time=end_time,
        freq=freq,
    )
    if frame is None or frame.empty:
        raise ValueError(f"Qlib returned empty result for expressions: {requested_fields!r}")
    return _flatten_columns(_normalize_index(frame))


def _normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    """Reset index and ensure datetime/instrument are normal columns."""
    normalized = df.reset_index()
    for required in ["datetime", "instrument"]:
        if required not in normalized.columns:
            raise ValueError(f"Expected column '{required}' after reset_index.")
    normalized["datetime"] = pd.to_datetime(normalized["datetime"])
    normalized["instrument"] = normalized["instrument"].astype(str)
    return normalized


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns to single string names."""
    flat = df.copy()
    if isinstance(flat.columns, pd.MultiIndex):
        flat.columns = [
            "__".join([str(level) for level in col if str(level) != ""]).strip("_")
            for col in flat.columns
        ]
    else:
        flat.columns = [str(col) for col in flat.columns]
    return flat
