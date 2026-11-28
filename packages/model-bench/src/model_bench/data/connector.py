"""Which connector a run reads canonical datasets through, and how it is configured.

Every reader in the data stage (reference bundle, industry, market cap, index
membership, instrument code map) goes through ``load_dataset`` here instead of
opening ClickHouse itself. The choice of source is one config key:

- ``reference.dataset_store: null`` (default) — read the warehouse's ClickHouse tables
  directly, with the connection resolved exactly as before
  (``reference.highfreq_config_path`` > ``reference.clickhouse`` > top-level
  ``clickhouse``; credentials from ``.env`` / ``CH_USERNAME`` / ``CH_PASSWORD``);
- ``reference.dataset_store: <dir>`` — read only the parquet store materialized
  with ``model-bench dataset materialize``. Frozen inputs make a backtest
  reproducible; a missing dataset is an explicit error, never a silent fallback
  to the live tables.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from data_connector.api import SourceConnector, get_dataset
from data_connector.connectors import ClickHouseConnector, ClickHouseSettings, ParquetConnector
from factor_kernel.config_tree import load_config_tree_with_roots
from model_bench.core.config import deep_merge
from model_bench.data.clickhouse_env import (
    load_dotenv_file,
    resolve_clickhouse_password,
    resolve_clickhouse_user,
)

DATASET_STORE_KEY = "dataset_store"


def highfreq_connection_sha256(clickhouse: dict[str, Any]) -> str:
    """Hash resolved source settings, excluding authentication.

    The schema is independent of YAML layout and includes connector defaults. The
    host is the resolved address (``clickhouse.host`` or ``CH_HOST``), so moving the
    address out of YAML into the environment keeps the same pin.
    Credentials may rotate without changing source identity; this does not pin
    table contents or a user's permissions.
    """
    load_dotenv_file()
    settings = ClickHouseSettings.from_mapping(clickhouse)
    payload = {
        "schema": "clickhouse-source/v1",
        "host": settings.host,
        "port": settings.port,
        "database": settings.database,
        "settings": dict(settings.settings),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def resolve_clickhouse_config(config: dict[str, Any]) -> dict[str, Any]:
    """ClickHouse section for reference-style reads, including the highfreq overlay."""
    reference_cfg = dict(config.get("reference") or {})
    source_config: dict[str, Any] = {}
    highfreq_config_path = reference_cfg.get("highfreq_config_path")
    if highfreq_config_path:
        loaded = load_connection_config(resolve_relative_path(str(highfreq_config_path), config))
        source_config = {"clickhouse": dict(loaded.get("clickhouse") or {})}
    elif isinstance(config.get("clickhouse"), dict):
        source_config = {"clickhouse": dict(config["clickhouse"])}
    nested = reference_cfg.get("clickhouse")
    if isinstance(nested, dict) and nested:
        source_config = deep_merge(source_config, {"clickhouse": dict(nested)})
    clickhouse = source_config.get("clickhouse")
    resolved = dict(clickhouse) if isinstance(clickhouse, dict) else {}
    expected = reference_cfg.get("highfreq_connection_sha256")
    if highfreq_config_path and expected is not None:
        # Check the same parsed/merged object that the connector will consume.
        # Parent YAML changes are covered; no file is reopened after verification.
        if highfreq_connection_sha256(resolved) != str(expected).lower():
            raise ValueError("Reference highfreq connection SHA-256 mismatch.")
    return resolved


def resolve_clickhouse_settings(config: dict[str, Any]) -> ClickHouseSettings:
    """Connection settings for the live tables; credentials come from ``.env`` / env."""
    clickhouse_cfg = resolve_clickhouse_config(config)
    if not clickhouse_cfg:
        raise ValueError(
            "Reading warehouse datasets requires ClickHouse settings. Provide one of: "
            "reference.highfreq_config_path, reference.clickhouse, or top-level clickhouse "
            "(or point reference.dataset_store at a materialized parquet store)."
        )
    load_dotenv_file()
    return ClickHouseSettings.from_mapping(clickhouse_cfg)


def resolve_dataset_store(config: dict[str, Any]) -> Path | None:
    """The materialized parquet store a run reads from, if configured."""
    reference_cfg = dict(config.get("reference") or {})
    raw = reference_cfg.get(DATASET_STORE_KEY)
    if raw in (None, ""):
        return None
    return Path(resolve_relative_path(str(raw), config))


def resolve_dataset_connector(config: dict[str, Any]) -> SourceConnector:
    """The connector this run reads canonical datasets through (parquet store or ClickHouse)."""
    store = resolve_dataset_store(config)
    if store is not None:
        return ParquetConnector(store)
    return ClickHouseConnector(resolve_clickhouse_settings(config))


def load_dataset(config: dict[str, Any], name: str, **request: Any) -> pd.DataFrame:
    """``get_dataset`` through the run's connector; ``request`` is forwarded verbatim."""
    return get_dataset(name, connector=resolve_dataset_connector(config), **request)


def get_clickhouse_client(config: dict[str, Any]):
    """Create a clickhouse-connect client from a highfreq ``clickhouse:`` section.

    Connection management lives in ``data_connector.connectors.clickhouse``; this
    keeps the highfreq readers' entry point and their credential resolution
    (``.env`` → ``CH_USERNAME`` / ``CH_PASSWORD``) unchanged.
    """
    from data_connector.connectors.clickhouse import create_client

    settings = ClickHouseSettings.from_mapping(
        config["clickhouse"],
        username=resolve_clickhouse_user(config),
        password=resolve_clickhouse_password(config),
    )
    return create_client(settings)


def load_connection_config(config_path: str | Path) -> dict[str, Any]:
    """Load the YAML file ``reference.highfreq_config_path`` names (``extends`` and roots)."""
    path = Path(config_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Highfreq config does not exist: {path}")
    return load_config_tree_with_roots(path)


def resolve_relative_path(path_str: str, config: dict[str, Any]) -> str:
    """Resolve a config path relative to the config file that declared it."""
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return str(path)
    runtime_cfg = config.get("runtime") or {}
    runtime_path = runtime_cfg.get("config_path") if isinstance(runtime_cfg, dict) else None
    if runtime_path:
        return str((Path(str(runtime_path)).resolve().parent / path).resolve())
    return str(path.resolve())


__all__ = [
    "DATASET_STORE_KEY",
    "load_dataset",
    "highfreq_connection_sha256",
    "resolve_clickhouse_config",
    "resolve_clickhouse_settings",
    "resolve_dataset_connector",
    "resolve_dataset_store",
    "resolve_relative_path",
]
