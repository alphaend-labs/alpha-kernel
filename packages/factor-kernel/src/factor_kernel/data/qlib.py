"""Qlib session initialization and dataframe normalization helpers."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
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


@dataclass(frozen=True)
class QlibMarketUniverse:
    """A market's members over one time range, as the provider declares them.

    ``spans`` holds each instrument's membership spans clipped to the range;
    ``calendar`` is the provider's trading calendar over the same range.
    ``instruments`` lists every instrument that was a member at any time in the
    range, which is the set whose full histories an evaluation reads.
    """

    market: str
    start_time: str
    end_time: str
    calendar: pd.DatetimeIndex
    spans: dict[str, tuple[tuple[pd.Timestamp, pd.Timestamp], ...]]

    @property
    def instruments(self) -> tuple[str, ...]:
        return tuple(sorted(self.spans))


def load_qlib_universe(
    *,
    provider_uri: str,
    region: str,
    market: str,
    start_time: str,
    end_time: str,
    freq: str,
) -> QlibMarketUniverse:
    """Resolve the market's membership spans and trading calendar over a range."""
    init_qlib(provider_uri=provider_uri, region=region)
    from qlib.data import D

    raw_spans = D.list_instruments(
        _market_config(D, market),
        start_time=start_time,
        end_time=end_time,
        freq=freq,
        as_list=False,
    )
    spans = {
        str(instrument): tuple(
            (pd.Timestamp(start), pd.Timestamp(end)) for start, end in instrument_spans
        )
        for instrument, instrument_spans in raw_spans.items()
        if instrument_spans
    }
    if not spans:
        raise ValueError(f"Qlib market {market!r} has no members in {start_time}..{end_time}.")
    calendar = pd.DatetimeIndex(
        pd.to_datetime(D.calendar(start_time=start_time, end_time=end_time, freq=freq)),
        name="datetime",
    )
    return QlibMarketUniverse(market, str(start_time), str(end_time), calendar, spans)


def load_qlib_features(
    *,
    provider_uri: str,
    region: str,
    market: str,
    fields: list[str],
    start_time: str,
    end_time: str,
    freq: str,
    instruments: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load one or more Qlib expressions into a normalized wide frame.

    With ``instruments`` the provider reads exactly those instruments over the
    whole range; Qlib then returns each one's full history.  Without it the
    market config is passed, and Qlib crops every instrument to its membership
    spans.
    """

    requested_fields = [str(field).strip() for field in fields]
    if not requested_fields or any(not field for field in requested_fields):
        raise ValueError("fields must contain at least one non-empty Qlib expression.")

    init_qlib(provider_uri=provider_uri, region=region)
    from qlib.data import D

    selected = list(instruments) if instruments is not None else _market_config(D, market)

    frame = D.features(
        instruments=selected,
        fields=requested_fields,
        start_time=start_time,
        end_time=end_time,
        freq=freq,
    )
    if frame is None or frame.empty:
        raise ValueError(f"Qlib returned empty result for expressions: {requested_fields!r}")
    return _flatten_columns(_normalize_index(frame))


def _market_config(D, market: str):  # noqa: N803 - Qlib's data facade is named D
    try:
        return D.instruments(market=market)
    except TypeError:
        return D.instruments(market)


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
