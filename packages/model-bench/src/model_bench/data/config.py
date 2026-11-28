"""Backward-compatible re-exports; implementation lives in factor_kernel.data.config."""

from factor_kernel.data.config import (
    MARKET_ALIASES,
    REQUIRED_DATA_KEYS,
    REQUIRED_PATH_KEYS,
    REQUIRED_TOP_LEVEL_KEYS,
    SUPPORTED_QLIB_MARKETS,
    apply_market_output_paths,
    load_config,
    normalize_market,
    validate_data_config,
)

__all__ = [
    "MARKET_ALIASES",
    "REQUIRED_DATA_KEYS",
    "REQUIRED_PATH_KEYS",
    "REQUIRED_TOP_LEVEL_KEYS",
    "SUPPORTED_QLIB_MARKETS",
    "apply_market_output_paths",
    "load_config",
    "normalize_market",
    "validate_data_config",
]
