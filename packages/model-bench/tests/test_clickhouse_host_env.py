"""The ClickHouse server address comes from CH_HOST and is not contract semantics (internal #466)."""

from __future__ import annotations

import pytest
import yaml

from model_bench.core.config import resolve_config
from model_bench.data import connector
from repo_env import CONFIG_ROOT, config_file

# Configs left out of the public repository (the internal overlay, personal local
# overlays) may carry an address; every other checked-in config must not.
_SKIPPED = ("internal", "local")


def _clickhouse_sections(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            child = f"{path}.{key}" if path else str(key)
            if key == "clickhouse" and isinstance(value, dict):
                yield child, value
            yield from _clickhouse_sections(value, child)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _clickhouse_sections(value, f"{path}[{index}]")


def test_checked_in_configs_carry_no_clickhouse_address():
    offenders = []
    for path in sorted(CONFIG_ROOT.rglob("*.yaml")):
        if path.relative_to(CONFIG_ROOT).parts[0] in _SKIPPED:
            continue
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        for where, section in _clickhouse_sections(loaded):
            if "host" in section:
                offenders.append(f"{path.relative_to(CONFIG_ROOT)}:{where}.host")
    assert not offenders, f"set the address through CH_HOST instead: {offenders}"


@pytest.mark.spec("SPEC-0001")
@pytest.mark.parametrize(
    "key",
    ["reference.clickhouse.host", "eval.backtest.reference.clickhouse.host", "clickhouse.host"],
)
def test_address_written_into_the_config_changes_config_digest_but_not_contract(key):
    experiment = config_file("experiment/daily_alpha158_patchtst_1d.yaml")
    overrides = ["eval.backtest.reference.clickhouse={}"]
    first = resolve_config(experiment, overrides=[*overrides, f"{key}=first"])
    second = resolve_config(experiment, overrides=[*overrides, f"{key}=second"])
    assert first["runtime"]["contract_digest"] == second["runtime"]["contract_digest"]
    assert first["runtime"]["config_digest"] != second["runtime"]["config_digest"]


@pytest.mark.spec("SPEC-0001")
def test_address_from_ch_host_enters_neither_digest(monkeypatch):
    # CH_HOST is deployment state, like the credentials: it is read when connecting and
    # never lands in the resolved config, so moving machines changes no digest.
    experiment = config_file("experiment/daily_alpha158_patchtst_1d.yaml")
    monkeypatch.setenv("CH_HOST", "first")
    first = resolve_config(experiment)
    monkeypatch.setenv("CH_HOST", "second")
    second = resolve_config(experiment)
    assert first["runtime"]["contract_digest"] == second["runtime"]["contract_digest"]
    assert first["runtime"]["config_digest"] == second["runtime"]["config_digest"]
    assert "second" not in yaml.safe_dump(second)


@pytest.mark.spec("SPEC-0001")
def test_enforced_profile_accepts_a_machine_specific_address():
    experiment = config_file("experiment/daily_alpha158_profile_informer_h123.yaml")
    base = resolve_config(experiment)
    assert base["contract"]["enforce"] is True
    moved = resolve_config(experiment, overrides=["reference.clickhouse.host=elsewhere"])
    assert moved["runtime"]["contract_digest"] == base["runtime"]["contract_digest"]


@pytest.mark.spec("SPEC-0008")
def test_connection_pin_is_the_same_from_yaml_or_env(monkeypatch):
    in_yaml = connector.highfreq_connection_sha256({"host": "source", "database": "prices"})
    monkeypatch.setenv("CH_HOST", "source")
    from_env = connector.highfreq_connection_sha256({"database": "prices"})
    assert from_env == in_yaml


def test_missing_address_fails_instead_of_skipping_reference_reads(monkeypatch):
    monkeypatch.delenv("CH_HOST", raising=False)
    monkeypatch.setattr(connector, "load_dotenv_file", lambda *a, **k: {})
    config = {"reference": {"clickhouse": {"database": "quant_ods"}}}
    with pytest.raises(ValueError, match="CH_HOST"):
        connector.resolve_clickhouse_settings(config)
