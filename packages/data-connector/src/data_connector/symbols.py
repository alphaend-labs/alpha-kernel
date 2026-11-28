"""Helpers for converting Chinese security symbols across vendor formats."""

from __future__ import annotations

import re
from typing import Literal

SymbolFormat = Literal["wind", "joinquant", "qlib"]

_WIND_TO_JOINQUANT_SUFFIX = {
    "SH": "XSHG",
    "SZ": "XSHE",
    "BJ": "BJSE",  # 北交所后缀；920 换码不在这里换算，见 model_bench.core.vendor_codes
}
_JOINQUANT_TO_WIND_SUFFIX = {value: key for key, value in _WIND_TO_JOINQUANT_SUFFIX.items()}
_QLIB_PATTERN = re.compile(r"^(SH|SZ|BJ)(\d{6})$")


def normalize_symbol_text(symbol: str) -> str:
    """Normalize raw symbol text from config, CSV, or ClickHouse FixedString fields."""
    return str(symbol).replace("\x00", "").strip().upper()


def detect_symbol_format(symbol: str) -> SymbolFormat | None:
    """
    Detect whether a symbol uses Wind or JoinQuant format.

    Supported formats:
    - Wind: ``000001.SZ`` / ``600000.SH`` / ``430047.BJ``
    - JoinQuant (also the warehouse's canonical ``<local_code>.<MIC>``): ``000001.XSHE`` / ``600000.XSHG`` / ``430047.BJSE``
    - Qlib CN: ``SZ000001`` / ``SH600000`` / ``BJ430047``
    """
    text = normalize_symbol_text(symbol)
    if _QLIB_PATTERN.fullmatch(text):
        return "qlib"
    if "." not in text:
        return None

    _, suffix = text.rsplit(".", 1)
    if suffix in _WIND_TO_JOINQUANT_SUFFIX:
        return "wind"
    if suffix in _JOINQUANT_TO_WIND_SUFFIX:
        return "joinquant"
    return None


def to_wind_symbol(symbol: str) -> str:
    """Convert a Wind, JoinQuant, or Qlib symbol into normalized Wind format."""
    text = normalize_symbol_text(symbol)
    fmt = detect_symbol_format(text)
    if fmt is None:
        raise ValueError(f"Unsupported symbol format for Wind conversion: {symbol!r}")
    if fmt == "wind":
        return text
    if fmt == "qlib":
        return f"{text[2:]}.{text[:2]}"

    code, suffix = text.rsplit(".", 1)
    return f"{code}.{_JOINQUANT_TO_WIND_SUFFIX[suffix]}"


def to_joinquant_symbol(symbol: str) -> str:
    """Convert a Wind, JoinQuant, or Qlib symbol into normalized JoinQuant format."""
    text = normalize_symbol_text(symbol)
    fmt = detect_symbol_format(text)
    if fmt is None:
        raise ValueError(f"Unsupported symbol format for JoinQuant conversion: {symbol!r}")
    if fmt == "joinquant":
        return text
    if fmt == "qlib":
        return to_joinquant_symbol(to_wind_symbol(text))

    code, suffix = text.rsplit(".", 1)
    return f"{code}.{_WIND_TO_JOINQUANT_SUFFIX[suffix]}"


def to_qlib_symbol(symbol: str) -> str:
    """Convert a Wind, JoinQuant, or Qlib symbol into normalized Qlib CN format."""
    text = normalize_symbol_text(symbol)
    fmt = detect_symbol_format(text)
    if fmt is None:
        raise ValueError(f"Unsupported symbol format for Qlib conversion: {symbol!r}")
    if fmt == "qlib":
        return text
    if fmt == "joinquant":
        return to_qlib_symbol(to_wind_symbol(text))

    code, suffix = text.rsplit(".", 1)
    return f"{suffix}{code}"


def convert_symbol(symbol: str, target: SymbolFormat) -> str:
    """Convert a symbol to the requested vendor format."""
    if target == "wind":
        return to_wind_symbol(symbol)
    if target == "joinquant":
        return to_joinquant_symbol(symbol)
    if target == "qlib":
        return to_qlib_symbol(symbol)
    raise ValueError(f"Unsupported target symbol format: {target!r}")


def convert_symbol_series(
    values,
    target: SymbolFormat,
    *,
    errors: Literal["raise", "ignore", "null"] = "raise",
):
    """Convert a pandas-like symbol series to the requested target format."""
    import pandas as pd

    series = pd.Series(values).copy()

    def _convert(value):
        if pd.isna(value):
            return None
        try:
            return convert_symbol(str(value), target=target)
        except ValueError:
            if errors == "raise":
                raise
            if errors == "ignore":
                return normalize_symbol_text(str(value))
            return None

    return series.map(_convert)


def add_converted_symbol_column(
    df,
    *,
    source_col: str,
    target_col: str,
    target: SymbolFormat,
    errors: Literal["raise", "ignore", "null"] = "raise",
):
    """Return a copy with an additional converted symbol column."""
    out = df.copy()
    out[target_col] = convert_symbol_series(out[source_col], target=target, errors=errors)
    return out


__all__ = [
    "SymbolFormat",
    "add_converted_symbol_column",
    "convert_symbol",
    "convert_symbol_series",
    "detect_symbol_format",
    "normalize_symbol_text",
    "to_joinquant_symbol",
    "to_qlib_symbol",
    "to_wind_symbol",
]
