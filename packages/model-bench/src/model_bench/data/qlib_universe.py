"""Guard Qlib instrument-list freshness against the provider calendar."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pandas as pd

STRICT_WAREHOUSE_MARKETS = frozenset({"csi300", "csi500", "sz50"})
WARN_ONLY_MARKETS = frozenset(
    {"all", "full", "universe", "market", "csi_all", "csiall", "csi800", "csi1000"}
)
REEXPORT_HINT = (
    "re-export the csi300 / csi500 / sz50 instrument lists from the upstream data warehouse "
    "into <provider_uri>/instruments"
)


def inspect_qlib_instrument_coverage(
    provider_uri: str,
    market: str,
    end_time: str,
) -> dict[str, Any]:
    """Check a Qlib instrument file against the provider calendar tail.

    The helper is intentionally non-invasive when either file is unavailable:
    custom providers may materialize instruments through another mechanism, and
    Qlib will report that provider error at the actual load site.  For known
    warehouse-managed lists, an expired static file is a hard error when the
    requested data window extends beyond the file's maximum end date.
    """

    normalized_market = str(market).strip().lower()
    provider_path = Path(provider_uri).expanduser()
    instruments_path = provider_path / "instruments" / f"{normalized_market}.txt"
    calendar_path = provider_path / "calendars" / "day.txt"
    result: dict[str, Any] = {
        "market": normalized_market,
        "instruments_file": str(instruments_path),
        "calendar_file": str(calendar_path),
        "instruments_file_max_end": None,
        "calendar_last_day": None,
        "requested_end_time": str(end_time),
        "status": "not_checked",
    }

    if not instruments_path.is_file() or not calendar_path.is_file():
        result["reason"] = "instrument_or_calendar_file_missing"
        return result

    max_end = _max_instrument_end(instruments_path)
    calendar_last_day = _last_calendar_day(calendar_path)
    result["instruments_file_max_end"] = _format_date(max_end)
    result["calendar_last_day"] = _format_date(calendar_last_day)

    if max_end is None or calendar_last_day is None:
        result["status"] = "unparseable"
        result["reason"] = "instrument_or_calendar_file_has_no_parseable_dates"
        return result

    requested_end = _parse_date(end_time)
    expired = max_end < calendar_last_day and requested_end > max_end
    result["status"] = "expired" if expired else "ok"
    result["expired"] = expired

    if not expired:
        return result

    message = (
        f"Qlib instrument list for market={normalized_market!r} expires at "
        f"{_format_date(max_end)}, before calendar last day {_format_date(calendar_last_day)}, "
        f"but data.end_time={_format_date(requested_end)} is later: "
        f"{REEXPORT_HINT.replace('<provider_uri>', str(provider_uri))}."
    )
    if normalized_market in STRICT_WAREHOUSE_MARKETS:
        raise ValueError(message)
    warning_scope = (
        "known non-warehouse market"
        if normalized_market in WARN_ONLY_MARKETS
        else "unrecognized market"
    )
    warnings.warn(
        f"{message} Continuing with warning only for {warning_scope}.",
        RuntimeWarning,
        stacklevel=2,
    )
    result["warning"] = message
    return result


def _max_instrument_end(path: Path) -> pd.Timestamp | None:
    ends: list[pd.Timestamp] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.strip().split()
        if len(fields) < 3:
            continue
        parsed = _try_parse_date(fields[2])
        if parsed is not None:
            ends.append(parsed)
    return max(ends) if ends else None


def _last_calendar_day(path: Path) -> pd.Timestamp | None:
    days: list[pd.Timestamp] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.strip().split()
        if not fields:
            continue
        parsed = _try_parse_date(fields[0])
        if parsed is not None:
            days.append(parsed)
    return max(days) if days else None


def _parse_date(value: str) -> pd.Timestamp:
    parsed = _try_parse_date(value)
    if parsed is None:
        raise ValueError(f"Invalid date value: {value!r}")
    return parsed


def _try_parse_date(value: str) -> pd.Timestamp | None:
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(parsed):
        return None
    return parsed.normalize()


def _format_date(value: pd.Timestamp | None) -> str | None:
    return value.strftime("%Y-%m-%d") if value is not None else None


__all__ = [
    "REEXPORT_HINT",
    "STRICT_WAREHOUSE_MARKETS",
    "WARN_ONLY_MARKETS",
    "inspect_qlib_instrument_coverage",
]
