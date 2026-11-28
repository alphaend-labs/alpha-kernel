"""Compatibility shim: symbol conversion now lives in ``data_connector.symbols``.

The symbol convention (qlib form at every connector exit, Wind / JoinQuant as
source-side spellings) is part of the dataset catalog contract, so the
conversion helpers moved next to the catalog. Everything that imported them
from here keeps working; new code should import from ``data_connector.symbols``.
"""

from __future__ import annotations

from data_connector.symbols import (
    SymbolFormat,
    add_converted_symbol_column,
    convert_symbol,
    convert_symbol_series,
    detect_symbol_format,
    normalize_symbol_text,
    to_joinquant_symbol,
    to_qlib_symbol,
    to_wind_symbol,
)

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
