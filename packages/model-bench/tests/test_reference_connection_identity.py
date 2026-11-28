"""Pins cover resolved highfreq sources, including parents, without credentials."""

from copy import deepcopy

import pytest

from model_bench.core.config_contract import compute_contract_digest, validate_contract
from model_bench.core.execution_reference_config import resolve_execution_reference_config
from model_bench.data import connector


def _configuration(path, identity=None):
    ref = {"highfreq_config_path": str(path)}
    if identity is not None:
        ref["highfreq_connection_sha256"] = identity
    return {
        "contract": {"name": "connection-pin", "enforce": True},
        "eval": {"backtest": {"reference": ref}},
    }


def test_highfreq_pin_requires_identity_only_for_consumed_connection(tmp_path):
    config = _configuration(tmp_path / "unused.yaml")
    with pytest.raises(ValueError, match="highfreq_connection_sha256 is required"):
        validate_contract(config)
    # Both source settings may be inherited; the store consumes neither YAML nor network.
    config["reference"] = config["eval"]["backtest"]["reference"]
    config["reference"]["dataset_store"] = "/frozen-store"
    config["eval"]["backtest"]["reference"] = {}
    validate_contract(config)


def test_connection_identity_covers_parents_and_final_overlay(tmp_path):
    parent = tmp_path / "parent.yaml"
    child = tmp_path / "child.yaml"
    parent.write_text("clickhouse: {host: source-a, database: prices}\n")
    child.write_text("extends: parent.yaml\nclickhouse: {port: 8123}\n")
    direct = {"reference": {"highfreq_config_path": str(child)}}
    expected = connector.highfreq_connection_sha256(connector.resolve_clickhouse_config(direct))
    config = _configuration(child, expected)
    validate_contract(config)
    effective = resolve_execution_reference_config(config)
    reader = {**config, "reference": effective}
    assert connector.resolve_clickhouse_config(reader)["host"] == "source-a"
    parent.write_text("clickhouse: {host: source-b, database: prices}\n")
    with pytest.raises(ValueError, match="highfreq connection SHA-256 mismatch"):
        connector.resolve_clickhouse_config(reader)
    # Re-pinning is a semantic change even with an unchanged YAML entry path.
    changed = deepcopy(config)
    changed["eval"]["backtest"]["reference"]["highfreq_connection_sha256"] = (
        connector.highfreq_connection_sha256(connector.resolve_clickhouse_config(direct))
    )
    assert compute_contract_digest(config) != compute_contract_digest(changed)
    parent.write_text("clickhouse: {host: source-a, database: prices}\n")
    effective["clickhouse"] = {"database": "other"}
    with pytest.raises(ValueError, match="highfreq connection SHA-256 mismatch"):
        connector.resolve_clickhouse_config(reader)


def test_connection_hash_normalizes_defaults_and_excludes_authentication():
    first = {"host": "source", "database": "prices", "password": "synthetic-one", "user": "a"}
    second = {
        **first,
        "password": "synthetic-two",
        "user": "b",
        "port": 8123,
        "user_env": "SYNTHETIC_USER",
        "password_env": "SYNTHETIC_PASSWORD",
    }
    assert connector.highfreq_connection_sha256(first) == connector.highfreq_connection_sha256(
        second
    )
    for field, value in [
        ("host", "other"),
        ("database", "other"),
        ("port", 9000),
        ("settings", {"readonly": 1}),
    ]:
        assert connector.highfreq_connection_sha256(first) != connector.highfreq_connection_sha256(
            {**first, field: value}
        )


def test_connection_pin_uses_verified_object_without_reopening_yaml(tmp_path, monkeypatch):
    path = tmp_path / "source.yaml"
    path.write_text("clickhouse: {host: original, database: prices}\n")
    fingerprint = connector.highfreq_connection_sha256
    expected = fingerprint({"host": "original", "database": "prices"})

    def mutate_after_parse(settings):
        path.write_text("clickhouse: {host: changed, database: prices}\n")
        return fingerprint(settings)

    monkeypatch.setattr(connector, "highfreq_connection_sha256", mutate_after_parse)
    config = {
        "reference": {
            "highfreq_config_path": str(path),
            "highfreq_connection_sha256": expected.upper(),
        }
    }
    assert connector.resolve_clickhouse_config(config)["host"] == "original"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        connector.resolve_clickhouse_config(config)


def test_relocated_highfreq_config_with_same_resolved_connection_keeps_contract(tmp_path):
    expected = connector.highfreq_connection_sha256({"host": "source", "database": "prices"})
    first = _configuration(tmp_path / "first.yaml", expected)
    second = _configuration(tmp_path / "second.yaml", expected.upper())
    assert compute_contract_digest(first) == compute_contract_digest(second)


@pytest.mark.parametrize("source", ["path", "dataset_store", "clickhouse"])
def test_source_switch_discards_inherited_connection_pin(source):
    config = _configuration("/old.yaml", "a" * 64)
    config["reference"] = config["eval"]["backtest"]["reference"]
    config["eval"]["backtest"]["reference"] = {
        source: {"host": "other"} if source == "clickhouse" else "/new"
    }
    assert "highfreq_connection_sha256" not in resolve_execution_reference_config(config)


def test_null_highfreq_path_clears_inherited_connection_pin():
    config = _configuration("/old.yaml", "a" * 64)
    config["reference"] = config["eval"]["backtest"]["reference"]
    config["eval"]["backtest"]["reference"] = {"highfreq_config_path": None}
    assert "highfreq_connection_sha256" not in resolve_execution_reference_config(config)


@pytest.mark.parametrize("invalid", ["", False, 0, "not-a-sha"])
def test_connector_never_ignores_an_explicit_invalid_connection_pin(tmp_path, invalid):
    path = tmp_path / "source.yaml"
    path.write_text("clickhouse: {host: source, database: prices}\n")
    with pytest.raises(ValueError, match="highfreq connection SHA-256 mismatch"):
        connector.resolve_clickhouse_config(
            {
                "reference": {
                    "highfreq_config_path": str(path),
                    "highfreq_connection_sha256": invalid,
                }
            }
        )


@pytest.mark.parametrize("pin", [None, "a" * 64])
def test_data_stage_store_also_skips_unused_highfreq_file(tmp_path, pin):
    from model_bench.data.reference import _build_reference_source_config

    store = tmp_path / "frozen-store"
    store.mkdir()
    config = {
        "reference": {
            "dataset_store": str(store),
            "highfreq_config_path": str(tmp_path / "absent.yaml"),
            "highfreq_connection_sha256": pin,
        }
    }
    selected = _build_reference_source_config(config)
    assert selected["reference"]["dataset_store"] == str(store)
    assert not selected["clickhouse"]
