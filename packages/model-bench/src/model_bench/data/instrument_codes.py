"""Load ``instrument_code_map`` rows and build a ``VendorCodeResolver``.

The resolver itself lives in ``core.vendor_codes`` (no I/O). This module is the
data-stage loader: local path, injected records, or the canonical dataset
``instrument_code_map`` (``source='code_change'``) through the run's connector.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from data_connector.api import get_dataset
from data_connector.connectors.clickhouse import configured_host
from model_bench.core.vendor_codes import VendorCodeResolver, collapse_vendor_join_collisions
from model_bench.data.connector import (
    DATASET_STORE_KEY,
    load_dotenv_file,
    resolve_clickhouse_config,
    resolve_dataset_connector,
    resolve_dataset_store,
    resolve_relative_path,
)

CODE_MAP_DATASET = "instrument_code_map"
CODE_MAP_VENDORS = ("tushare", "joinquant", "wind", "myquant")
CODE_MAP_SOURCE = "code_change"
CODE_MAP_COLUMNS = ["vendor", "vendor_code", "instrument", "valid_from", "valid_to", "source"]
_CODE_MAP_CACHE: dict[str, pd.DataFrame] = {}


def resolve_vendor_code_resolver(config: dict[str, Any]) -> VendorCodeResolver:
    """Return the resolver for this run: injected, file, ClickHouse, or identity."""
    reference_cfg = dict(config.get("reference") or {})
    injected = reference_cfg.get("vendor_code_resolver")
    if isinstance(injected, VendorCodeResolver):
        return injected
    rows = reference_cfg.get("instrument_code_map")
    if rows is not None:
        return VendorCodeResolver.from_records(rows)
    path = reference_cfg.get("instrument_code_map_path")
    if path:
        return _resolver_from_path(str(path), config)
    if reference_cfg.get("load_instrument_code_map", True) is False:
        return VendorCodeResolver()
    store = resolve_dataset_store(config)
    # A frozen store also supplies the mapping; do not open an unused connection
    # config (or require its identity) just to decide how to read that store.
    clickhouse_cfg = {} if store is not None else resolve_clickhouse_config(config)
    if store is None and clickhouse_cfg:
        load_dotenv_file()
    # The address may come from CH_HOST, but only for a config that declares a ClickHouse
    # source: a machine-wide CH_HOST must not turn on live reads for one that does not.
    if store is not None or (clickhouse_cfg and configured_host(clickhouse_cfg)):
        source_config: dict[str, Any] = {"clickhouse": clickhouse_cfg}
        if store is not None:
            source_config["reference"] = {DATASET_STORE_KEY: str(store)}
        frame = fetch_instrument_code_map(source_config)
        if frame.empty:
            raise ValueError(
                f"dataset {CODE_MAP_DATASET!r} returned no rows with "
                f"source={CODE_MAP_SOURCE!r}; legacy BSE 43/83/87 codes cannot be resolved."
            )
        return VendorCodeResolver.from_records(frame)
    return VendorCodeResolver()


def require_legacy_bse_resolved(
    resolver: VendorCodeResolver,
    symbols: Iterable[Any],
    *,
    config: Mapping[str, Any] | None = None,
    enabled: bool | None = None,
) -> list[str]:
    """Fail closed when a loaded map still leaves legacy BSE codes unmapped.

    ``enabled`` defaults to ``reference.require_legacy_bse_resolved`` (true) when
    ``config`` is passed; an explicit ``enabled=`` still wins for tests.

    Returns the unmapped qlib codes (empty when the check is skipped or clean).
    """
    if enabled is None:
        reference_cfg = dict((config or {}).get("reference") or {})
        enabled = bool(reference_cfg.get("require_legacy_bse_resolved", True))
    if not enabled or resolver.size == 0:
        return []
    unresolved = resolver.unresolved_legacy_bse(symbols)
    if unresolved:
        raise ValueError(
            f"Vendor-code resolve left {len(unresolved)} legacy BSE code(s) unmapped "
            "(expected 0 after instrument_code_map). "
            f"Unmapped: {unresolved}."
        )
    return unresolved


def collapse_panel_vendor_collisions(
    panel: pd.DataFrame,
    config: dict[str, Any],
    *,
    date_col: str = "datetime",
    instrument_col: str = "instrument",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop same-day qlib-mirror aliases of one warehouse instrument from a built panel.

    Joins must not do this themselves: ``apply_trading_filters`` left-merges flags
    onto the original panel, and a dropped code would come back as tradable.
    """
    rows_before = int(len(panel))
    empty_stats = {
        "resolve_collisions": [],
        "rows_before": rows_before,
        "rows_after": rows_before,
    }
    if panel.empty or date_col not in panel.columns or instrument_col not in panel.columns:
        return panel, empty_stats
    resolver = resolve_vendor_code_resolver(config)
    work = panel.copy()
    work[date_col] = pd.to_datetime(work[date_col])
    work["_vendor_join"] = resolver.resolve_series(work[instrument_col])
    collapsed, collisions = collapse_vendor_join_collisions(
        work, date_col=date_col, instrument_col=instrument_col
    )
    collapsed = collapsed.drop(columns=["_vendor_join"])
    return collapsed, {
        "resolve_collisions": collisions,
        "rows_before": rows_before,
        "rows_after": int(len(collapsed)),
    }


def fetch_instrument_code_map(config: dict[str, Any]) -> pd.DataFrame:
    """Fetch code-change rows; dates are returned but not used for as-of lookup.

    Results are cached per connector identity (store path or ClickHouse
    host/port/database) so reference / industry / market_cap joins in one data
    stage do not re-pull the same few hundred rows.
    """
    connector = resolve_dataset_connector(config)
    cache_key = connector.identity
    cached = _CODE_MAP_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()

    frame = get_dataset(
        CODE_MAP_DATASET,
        connector=connector,
        filters={"source": CODE_MAP_SOURCE, "vendor": CODE_MAP_VENDORS},
    )[CODE_MAP_COLUMNS]
    _CODE_MAP_CACHE[cache_key] = frame
    return frame.copy()


def clear_instrument_code_map_cache() -> None:
    """Drop the ClickHouse code-map cache (tests / credential rotation)."""
    _CODE_MAP_CACHE.clear()


def _resolver_from_path(path_str: str, config: dict[str, Any]) -> VendorCodeResolver:
    path = Path(resolve_relative_path(path_str, config))
    if not path.is_file():
        raise ValueError(f"instrument_code_map_path does not exist: {path}")
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        frame = pd.read_parquet(path)
    return VendorCodeResolver.from_records(frame)


__all__ = [
    "CODE_MAP_COLUMNS",
    "CODE_MAP_DATASET",
    "CODE_MAP_SOURCE",
    "CODE_MAP_VENDORS",
    "clear_instrument_code_map_cache",
    "collapse_panel_vendor_collisions",
    "fetch_instrument_code_map",
    "require_legacy_bse_resolved",
    "resolve_clickhouse_config",  # re-exported from model_bench.data.connector
    "resolve_vendor_code_resolver",
]
