"""ClickHouse credentials and the workspace ``.env`` (CH_HOST / CH_USERNAME / CH_PASSWORD).

Shared by every reader that talks to the warehouse's ClickHouse: the daily reference readers,
the data connector and the verification scripts. Moved here from ``data_highfreq.config``
so that nothing daily depends on the minute pipeline (internal #466).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from model_bench.core.project import workspace_root

# 与上游数据仓库的 .env 同一套键名（CH_HOST / CH_PORT / CH_USERNAME / CH_PASSWORD），两个仓库可共用一份 .env
DEFAULT_CLICKHOUSE_USER_ENV = "CH_USERNAME"
DEFAULT_CLICKHOUSE_PASSWORD_ENV = "CH_PASSWORD"
LEGACY_CLICKHOUSE_ENV = {"CH_USERNAME": "CLICKHOUSE_USER", "CH_PASSWORD": "CLICKHOUSE_PASSWORD"}


def _env_with_legacy(env_name: str) -> str | None:
    value = os.environ.get(env_name)
    if not value and env_name in LEGACY_CLICKHOUSE_ENV:
        value = os.environ.get(LEGACY_CLICKHOUSE_ENV[env_name])
    return value


def load_dotenv_file(path: str | Path | None = None) -> dict[str, str]:
    """Load ``KEY=value`` lines from the workspace-root ``.env`` (or ``path``) into ``os.environ``.

    Existing environment variables win, so a shell export always overrides the file.
    Credentials (ClickHouse user / password) live here, never in the YAML configs.
    The default file sits at the uv workspace root (``core.project.workspace_root``),
    wherever the model-bench project lives inside it (internal #435).
    """
    if path:
        env_path: Path | None = Path(path)
    else:
        root = workspace_root()
        env_path = root / ".env" if root is not None else None
    loaded: dict[str, str] = {}
    if env_path is None or not env_path.is_file():
        return loaded
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def resolve_clickhouse_user(config: dict[str, Any]) -> str:
    """Resolve the ClickHouse user: env ``clickhouse.user_env`` (default CH_USERNAME) first.

    A literal ``clickhouse.user`` in YAML is still honoured as a fallback for test fixtures,
    but committed configs must not carry it — credentials belong in ``.env``.
    """
    load_dotenv_file()
    ch_cfg = config["clickhouse"]
    env_name = str(ch_cfg.get("user_env", DEFAULT_CLICKHOUSE_USER_ENV))
    user = _env_with_legacy(env_name) or ch_cfg.get("user")
    if not user:
        raise ValueError(f"ClickHouse user not set. Provide env {env_name} (see .env.example).")
    return str(user)


def resolve_clickhouse_password(config: dict[str, Any]) -> str:
    """Resolve the ClickHouse password: env ``clickhouse.password_env`` (default CH_PASSWORD)."""
    load_dotenv_file()
    ch_cfg = config["clickhouse"]
    env_name = str(ch_cfg.get("password_env", DEFAULT_CLICKHOUSE_PASSWORD_ENV))
    password = _env_with_legacy(env_name) or ch_cfg.get("password")
    if not password:
        raise ValueError(f"ClickHouse password not set. Provide env {env_name} (see .env.example).")
    return str(password)
