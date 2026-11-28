"""Reference inheritance and explicit source switching remain opt-in and pure."""

from copy import deepcopy

import pytest

from model_bench.core.execution_reference_config import resolve_execution_reference_config


def _config(local):
    return {
        "reference": {
            "enabled": True,
            "columns": ["paused"],
            "join_daily_bar": True,
            "dataset_store": "/frozen",
            "clickhouse": {"host": "inherited-host", "database": "old"},
            "require_legacy_bse_resolved": False,
            "load_instrument_code_map": True,
        },
        "eval": {"backtest": {"reference": local}},
    }


def test_empty_mapping_inherits_reader_fields_without_mutation():
    config = _config({})
    before = deepcopy(config)
    effective = resolve_execution_reference_config(config)
    assert effective["dataset_store"] == "/frozen"
    assert effective["require_legacy_bse_resolved"] is False
    assert not {"enabled", "columns", "join_daily_bar"} & effective.keys()
    assert config == before


@pytest.mark.parametrize("local", [None])
def test_null_reference_does_not_activate_global_reader(local):
    assert resolve_execution_reference_config(_config(local)) is None
    assert resolve_execution_reference_config({"reference": {"dataset_store": "/frozen"}}) is None


@pytest.mark.parametrize(
    ("local", "source", "absent"),
    [
        (
            {"path": "bundle.parquet"},
            "path",
            {"dataset_store", "clickhouse", "highfreq_config_path"},
        ),
        (
            {"clickhouse": {"database": "new"}},
            "clickhouse",
            {"dataset_store", "path", "highfreq_config_path"},
        ),
        (
            {"highfreq_config_path": "hf.yaml"},
            "highfreq_config_path",
            {"dataset_store", "path", "clickhouse"},
        ),
        (
            {"dataset_store": "/new"},
            "dataset_store",
            {"path", "clickhouse", "highfreq_config_path"},
        ),
    ],
)
def test_explicit_source_replaces_conflicting_inherited_sources(local, source, absent):
    effective = resolve_execution_reference_config(_config(local))
    assert effective[source]
    assert not any(effective.get(key) for key in absent)
    if source == "path":
        assert effective["load_instrument_code_map"] is False
    if source == "clickhouse":
        assert effective["clickhouse"] == {"host": "inherited-host", "database": "new"}


def test_null_store_clears_store_and_preserves_clickhouse_fallback():
    effective = resolve_execution_reference_config(_config({"dataset_store": None}))
    assert effective["dataset_store"] is None
    assert effective["clickhouse"]["host"] == "inherited-host"


@pytest.mark.parametrize("value", [False, True])
def test_explicit_boolean_is_not_replaced_by_inherited_default(value):
    effective = resolve_execution_reference_config(
        _config({"path": "bundle.csv", "load_instrument_code_map": value})
    )
    assert effective["load_instrument_code_map"] is value


def test_local_inline_mapping_replaces_inherited_file_mapping_and_pin():
    config = _config({"instrument_code_map": []})
    config["reference"].update(
        {"instrument_code_map_path": "/old/map.csv", "instrument_code_map_sha256": "a" * 64}
    )
    effective = resolve_execution_reference_config(config)
    assert effective["instrument_code_map"] == []
    assert "instrument_code_map_path" not in effective
    assert "instrument_code_map_sha256" not in effective


def test_local_mapping_file_replaces_inherited_inline_records():
    config = _config({"instrument_code_map_path": "/new/map.csv"})
    config["reference"]["instrument_code_map"] = []
    assert "instrument_code_map" not in resolve_execution_reference_config(config)


def test_null_mapping_path_clears_inherited_content_pin():
    config = _config({"instrument_code_map_path": None})
    config["reference"].update(
        {"instrument_code_map_path": "/old/map.csv", "instrument_code_map_sha256": "a" * 64}
    )
    effective = resolve_execution_reference_config(config)
    assert effective["instrument_code_map_path"] is None
    assert "instrument_code_map_sha256" not in effective


@pytest.mark.parametrize(
    "local",
    [{"join_daily_bar": False}, {"typo": 1}, {"load_instrument_code_map": None}],
)
def test_invalid_local_fields_are_rejected_instead_of_filtered(local):
    with pytest.raises(ValueError):
        resolve_execution_reference_config(_config(local))


@pytest.mark.parametrize(
    ("location", "digest"),
    [("path", "sha256"), ("instrument_code_map_path", "instrument_code_map_sha256")],
)
def test_local_hash_can_pin_an_inherited_file_path(location, digest):
    config = _config({digest: "a" * 64})
    config["reference"] = {location: "/inherited/file.parquet"}
    effective = resolve_execution_reference_config(config)
    assert effective[location] == "/inherited/file.parquet"
    assert effective[digest] == "a" * 64


def test_local_hash_without_any_effective_path_is_rejected():
    with pytest.raises(ValueError, match="sha256 requires path"):
        resolve_execution_reference_config(_config({"sha256": "a" * 64}))


def test_empty_clickhouse_overlay_explicitly_switches_from_inherited_store():
    effective = resolve_execution_reference_config(_config({"clickhouse": {}}))
    assert "dataset_store" not in effective
    assert effective["clickhouse"] == {"host": "inherited-host", "database": "old"}


@pytest.mark.parametrize(
    "local",
    [
        {},
        {"dataset_store": None},
        {"path": "bundle.csv"},
        {"clickhouse": {}},
        {"highfreq_config_path": "source.yaml"},
    ],
)
def test_effective_reference_can_be_resolved_again_by_pipeline(local):
    config = _config(local)
    effective = resolve_execution_reference_config(config)
    config["eval"]["backtest"]["reference"] = effective
    assert resolve_execution_reference_config(config) == effective
