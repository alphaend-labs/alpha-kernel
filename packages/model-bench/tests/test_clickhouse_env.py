"""ClickHouse credentials come from the environment or the workspace ``.env``, never YAML."""

from __future__ import annotations

import pytest


def test_clickhouse_credentials_come_from_env_or_dotenv(monkeypatch, tmp_path):
    from model_bench.data.clickhouse_env import (
        load_dotenv_file,
        resolve_clickhouse_password,
        resolve_clickhouse_user,
    )

    for name in ("CH_USERNAME", "CH_PASSWORD", "CLICKHOUSE_USER", "CLICKHOUSE_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    # The resolvers reload the repo-root .env on every call; a developer's real .env
    # must not leak into this test, so the implicit load is a no-op here.
    monkeypatch.setattr(
        "model_bench.data.clickhouse_env.load_dotenv_file",
        lambda path=None: {} if path is None else load_dotenv_file(path),
    )
    config = {"clickhouse": {"host": "h", "database": "quant_ods"}}  # YAML 不带凭据
    with pytest.raises(ValueError, match="CH_USERNAME"):
        resolve_clickhouse_user(config)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nexport CH_USERNAME='deli'\nCH_PASSWORD=\"s3cret\"\n",
        encoding="utf-8",
    )
    loaded = load_dotenv_file(env_file)
    assert loaded == {"CH_USERNAME": "deli", "CH_PASSWORD": "s3cret"}
    assert resolve_clickhouse_user(config) == "deli"
    assert resolve_clickhouse_password(config) == "s3cret"

    monkeypatch.setenv("CH_USERNAME", "shell-wins")
    assert load_dotenv_file(env_file) == {}  # 已有环境变量不被文件覆盖
    assert resolve_clickhouse_user(config) == "shell-wins"

    monkeypatch.delenv("CH_USERNAME", raising=False)
    monkeypatch.setenv("CLICKHOUSE_USER", "legacy")  # 旧键名兜底
    assert resolve_clickhouse_user(config) == "legacy"

    custom = {"clickhouse": {"host": "h", "database": "q", "user_env": "MY_CH_USER"}}
    monkeypatch.setenv("MY_CH_USER", "alt")
    assert resolve_clickhouse_user(custom) == "alt"
