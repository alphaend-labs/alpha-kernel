"""Vendor-code → warehouse instrument mapping, outside format conversion in ``symbols``.

BSE 920 remapping cannot be inferred from the last three digits (26 of 248 codes
also changed the fourth digit). Lookups come from the upstream warehouse
``instrument_code_map`` rows and are **not** as-of by trade date: the qlib CN
mirror **splits** history across the old and new codes (e.g. ``BJ430047`` ends
and ``BJ920047`` starts as a separate series). Split dates are not unique and
the gap is not fixed (most BSE names cut around 2025-09-30 → 2025-10-09; a few
pilots and at least one longer gap exist). Both spellings must therefore resolve
to the same warehouse instrument for the whole history. Native 920 listings are
not rewritten.

This module never rewrites a panel's qlib ``instrument`` column. Callers use
``resolve`` only as a join key, then keep the mirror code on the way out.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from .symbols import (
    convert_symbol,
    detect_symbol_format,
    normalize_symbol_text,
    to_joinquant_symbol,
    to_qlib_symbol,
)

REQUIRED_MAP_COLUMNS = ("vendor_code", "instrument")
LEGACY_BSE_PREFIXES = ("43", "83", "87")


def symbol_aliases(symbol: str) -> tuple[str, ...]:
    """Return Wind / JoinQuant / Qlib spellings of one symbol, plus the raw text."""
    text = normalize_symbol_text(symbol)
    if not text:
        return ()
    aliases = {text}
    if detect_symbol_format(text) is None:
        return (text,)
    for target in ("wind", "joinquant", "qlib"):
        try:
            aliases.add(convert_symbol(text, target=target))
        except ValueError:
            continue
    return tuple(sorted(aliases))


def is_legacy_bse_symbol(symbol: str) -> bool:
    """True for pre-920 BSE codes (43/83/87), in Wind / JoinQuant / Qlib form."""
    text = normalize_symbol_text(symbol)
    if not text:
        return False
    fmt = detect_symbol_format(text)
    if fmt == "qlib":
        return len(text) == 8 and text.startswith("BJ") and text[2:4] in LEGACY_BSE_PREFIXES
    if fmt in {"wind", "joinquant"}:
        code = text.split(".", 1)[0]
        return len(code) == 6 and code[:2] in LEGACY_BSE_PREFIXES
    return text.isdigit() and len(text) == 6 and text[:2] in LEGACY_BSE_PREFIXES


def _report_symbol(symbol: str) -> str:
    text = normalize_symbol_text(symbol)
    try:
        return convert_symbol(text, target="qlib")
    except ValueError:
        return text


def _as_warehouse_instrument(symbol: str) -> str:
    text = normalize_symbol_text(symbol)
    if not text:
        raise ValueError("Empty warehouse instrument.")
    try:
        return to_joinquant_symbol(text)
    except ValueError:
        return text


class VendorCodeResolver:
    """Bidirectional alias table: any historical vendor code → warehouse instrument."""

    def __init__(self, alias_to_instrument: Mapping[str, str] | None = None) -> None:
        self._alias_to_instrument = {
            normalize_symbol_text(alias): _as_warehouse_instrument(instrument)
            for alias, instrument in dict(alias_to_instrument or {}).items()
            if normalize_symbol_text(alias)
        }

    @classmethod
    def from_records(cls, rows: pd.DataFrame | Iterable[Mapping[str, Any]]) -> VendorCodeResolver:
        """Build from ``vendor_code`` / ``instrument`` rows; date columns are ignored."""
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
        missing = [col for col in REQUIRED_MAP_COLUMNS if col not in frame.columns]
        if missing:
            raise ValueError(
                f"instrument code map is missing column(s) {missing}; "
                f"expected at least {list(REQUIRED_MAP_COLUMNS)}."
            )
        alias_to_instrument: dict[str, str] = {}
        for vendor_code, instrument in zip(
            frame["vendor_code"].tolist(), frame["instrument"].tolist(), strict=True
        ):
            if pd.isna(vendor_code) or pd.isna(instrument):
                continue
            canonical = _as_warehouse_instrument(str(instrument))
            for alias in (*symbol_aliases(str(vendor_code)), *symbol_aliases(canonical)):
                existing = alias_to_instrument.get(alias)
                if existing is None:
                    alias_to_instrument[alias] = canonical
                elif existing != canonical:
                    raise ValueError(
                        f"instrument code map alias {alias!r} maps to both "
                        f"{existing!r} and {canonical!r}."
                    )
        return cls(alias_to_instrument)

    @property
    def size(self) -> int:
        return len(self._alias_to_instrument)

    def resolve(self, symbol: str) -> str:
        """Return the warehouse instrument for ``symbol``, or its JoinQuant form if unmapped."""
        text = normalize_symbol_text(symbol)
        if not text:
            raise ValueError("Empty symbol cannot be resolved.")
        for alias in symbol_aliases(text):
            mapped = self._alias_to_instrument.get(alias)
            if mapped is not None:
                return mapped
        return _as_warehouse_instrument(text)

    def resolve_series(self, values) -> pd.Series:
        """Resolve a pandas-like symbol series; nulls stay null.

        Unique codes are resolved once and mapped back. A CSI500 × 10y panel is
        ~1e6 rows / ~500 names; per-row ``symbol_aliases`` would redo the same
        convert_symbol work about 2000×.
        """
        series = pd.Series(values)
        unique = series.dropna().unique()
        resolved = {value: self.resolve(str(value)) for value in unique}
        return series.map(resolved)

    def wind_spellings(self, symbol: str) -> tuple[str, ...]:
        """Every Wind-form code that resolves to the same instrument as ``symbol``.

        Feeds keyed by the vendor's code of the day (minute bars, L2 events) spell a BSE
        name ``430017.BJ`` before its 920 remap and ``920017.BJ`` after; a reader that asks
        by one spelling misses the other half. Unmapped symbols yield their own Wind form.
        """
        instrument = self.resolve(symbol)
        spellings = {
            alias
            for alias, mapped in self._alias_to_instrument.items()
            if mapped == instrument and detect_symbol_format(alias) == "wind"
        }
        for alias in symbol_aliases(symbol):
            if detect_symbol_format(alias) == "wind":
                spellings.add(alias)
        return tuple(sorted(spellings))

    def mapped_aliases(self, symbol: str) -> bool:
        """True when ``symbol`` (any format) is present as a map alias."""
        return any(alias in self._alias_to_instrument for alias in symbol_aliases(symbol))

    def unresolved_legacy_bse(self, symbols: Iterable[Any]) -> list[str]:
        """Legacy BSE codes in ``symbols`` that are not present in the map."""
        unresolved: set[str] = set()
        for value in symbols:
            if pd.isna(value):
                continue
            text = str(value)
            if is_legacy_bse_symbol(text) and not self.mapped_aliases(text):
                unresolved.add(_report_symbol(text))
        return sorted(unresolved)


def preferred_mirror_instrument(vendor_join: str, instruments: Iterable[Any]) -> str:
    """Prefer the qlib spelling of the warehouse instrument when it is in the collision set."""
    codes = sorted({normalize_symbol_text(str(item)) for item in instruments if not pd.isna(item)})
    if not codes:
        raise ValueError("preferred_mirror_instrument requires at least one instrument.")
    try:
        current = to_qlib_symbol(str(vendor_join))
    except ValueError:
        current = None
    if current in codes:
        return current
    return codes[0]


def _overlap_join_subset(
    frame: pd.DataFrame,
    *,
    date_col: str,
    instrument_col: str,
    join_col: str,
) -> pd.DataFrame | None:
    """Return the colliding ``(date, join key)`` rows, or None when there are none."""
    if frame.empty or join_col not in frame.columns:
        return None
    slim = pd.DataFrame(
        {
            date_col: pd.to_datetime(frame[date_col]),
            instrument_col: frame[instrument_col].to_numpy(),
            join_col: frame[join_col].to_numpy(),
        },
        index=frame.index,
    )
    overlap = (
        slim.groupby([date_col, join_col], sort=False)[instrument_col].transform("nunique") > 1
    )
    if not bool(overlap.any()):
        return None
    sub = slim.loc[overlap].copy()
    sub["_norm"] = sub[instrument_col].astype(str).map(normalize_symbol_text)
    return sub


def _collisions_from_overlap(
    sub: pd.DataFrame, *, date_col: str, join_col: str
) -> list[dict[str, Any]]:
    collisions: list[dict[str, Any]] = []
    for vendor_join, group in sub.groupby(join_col, sort=False):
        instruments = sorted(group["_norm"].unique())
        kept = preferred_mirror_instrument(str(vendor_join), instruments)
        collisions.append(
            {
                "vendor_join": str(vendor_join),
                "instruments": instruments,
                "kept_instrument": kept,
                "dropped_instruments": [code for code in instruments if code != kept],
                "overlap_dates": int(group[date_col].nunique()),
            }
        )
    collisions.sort(key=lambda item: (-int(item["overlap_dates"]), str(item["vendor_join"])))
    return collisions


def describe_vendor_join_collisions(
    frame: pd.DataFrame,
    *,
    date_col: str,
    instrument_col: str,
    join_col: str = "_vendor_join",
) -> list[dict[str, Any]]:
    """List same-day mirror codes that resolve to one warehouse instrument, without dropping."""
    sub = _overlap_join_subset(
        frame, date_col=date_col, instrument_col=instrument_col, join_col=join_col
    )
    if sub is None:
        return []
    return _collisions_from_overlap(sub, date_col=date_col, join_col=join_col)


def collapse_vendor_join_collisions(
    frame: pd.DataFrame,
    *,
    date_col: str,
    instrument_col: str,
    join_col: str = "_vendor_join",
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Keep one row per ``(date, warehouse join key)`` and describe dropped mirror codes.

    Same-day SH601313 + SH601360 (both → 601360.XSHG) is a qlib-mirror overlap, not a
    BSE 920 cut. Call this once on the built panel; joins must not drop rows or
    ``apply_trading_filters`` will left-merge the dropped code back as tradable.

    Rank and drop run only on the overlap subset (a few thousand rows for the
    three A-share rename pairs). A ``market: all`` panel always hits that subset,
    so a full-table Python loop / sort would dominate the data-stage join.
    """
    sub = _overlap_join_subset(
        frame, date_col=date_col, instrument_col=instrument_col, join_col=join_col
    )
    if sub is None:
        return frame, []

    collisions = _collisions_from_overlap(sub, date_col=date_col, join_col=join_col)
    pref_by_key = {
        key: preferred_mirror_instrument(str(key[1]), group["_norm"].unique())
        for key, group in sub.groupby([date_col, join_col], sort=False)
    }
    pref = np.array(
        [
            pref_by_key[(date, join_key)]
            for date, join_key in zip(sub[date_col], sub[join_col], strict=True)
        ],
        dtype=object,
    )
    drop_index = sub.index[sub["_norm"].to_numpy() != pref]
    collapsed = frame.drop(index=drop_index).reset_index(drop=True)
    return collapsed, collisions


__all__ = [
    "LEGACY_BSE_PREFIXES",
    "REQUIRED_MAP_COLUMNS",
    "VendorCodeResolver",
    "collapse_vendor_join_collisions",
    "describe_vendor_join_collisions",
    "is_legacy_bse_symbol",
    "preferred_mirror_instrument",
    "symbol_aliases",
]
