"""Feature-panel cache sources pinned by content instead of by path (internal #420)."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest
import yaml

from model_bench.core.config import resolve_config
from model_bench.core.config_contract import (
    ConfigLockError,
    compute_contract_digest,
    validate_contract,
)
from model_bench.data.dataset import build_feature_panel

# Verifies SPEC-0001; see specs/SPEC-0001-experiment-config.md
pytestmark = pytest.mark.spec("SPEC-0001")

ROOT = Path(__file__).parents[1]
PROFILE = ROOT / "configs/templates/profiles/alphaloop_compatible_flat_csi300_1d.yaml"
EXPERIMENT = ROOT / "configs/templates/experiment/alphaloop_compatible_flat_csi300_1d.yaml"
PANEL_SHA = "a" * 64
MAPPING_SHA = "b" * 64


def _contract(**data) -> dict:
    return {
        "contract": {"name": "pin", "enforce": True},
        "data": {"rebuild_from_feature_panel_cache": True, **data},
    }


def _pinned(**overrides) -> dict:
    data = {
        "source_feature_panel_path": "/srv/a/panel.parquet",
        "source_feature_mapping_path": "/srv/a/mapping.json",
        "source_feature_panel_sha256": PANEL_SHA,
        "source_feature_mapping_sha256": MAPPING_SHA,
    }
    data.update(overrides)
    return _contract(**data)


# --- contract digest ----------------------------------------------------------------------------


def test_pinned_sources_digest_by_content_not_by_location() -> None:
    here = compute_contract_digest(_pinned())
    moved = _pinned(
        source_feature_panel_path="/mnt/b/panel.parquet",
        source_feature_mapping_path="/mnt/b/mapping.json",
    )
    assert compute_contract_digest(moved) == here
    # Hex case is not content.
    assert compute_contract_digest(_pinned(source_feature_panel_sha256=PANEL_SHA.upper())) == here
    # Different bytes are a different input.
    assert compute_contract_digest(_pinned(source_feature_panel_sha256="c" * 64)) != here


def test_unpinned_sources_keep_their_path_sensitive_digest() -> None:
    legacy = _contract(
        source_feature_panel_path="/srv/a/panel.parquet",
        source_feature_mapping_path="/srv/a/mapping.json",
    )
    moved = deepcopy(legacy)
    moved["data"]["source_feature_panel_path"] = "/mnt/b/panel.parquet"
    assert compute_contract_digest(moved) != compute_contract_digest(legacy)
    # An explicit null pin digests like no pin, so configs written before internal #420 keep their digest.
    nulls = deepcopy(legacy)
    nulls["data"].update(source_feature_panel_sha256=None, source_feature_mapping_sha256=None)
    assert compute_contract_digest(nulls) == compute_contract_digest(legacy)


def test_each_source_is_pinned_independently() -> None:
    only_panel = _pinned(source_feature_mapping_sha256=None)
    moved_mapping = _pinned(
        source_feature_mapping_sha256=None, source_feature_mapping_path="/mnt/b/mapping.json"
    )
    moved_panel = _pinned(
        source_feature_mapping_sha256=None, source_feature_panel_path="/mnt/b/panel.parquet"
    )
    assert compute_contract_digest(moved_panel) == compute_contract_digest(only_panel)
    assert compute_contract_digest(moved_mapping) != compute_contract_digest(only_panel)


# --- enforced contracts -------------------------------------------------------------------------


def test_enforced_contract_requires_a_pin_for_every_explicit_source() -> None:
    validate_contract(_pinned())
    with pytest.raises(ValueError, match=r"data\.source_feature_panel_sha256 is required"):
        validate_contract(_pinned(source_feature_panel_sha256=None))
    with pytest.raises(ValueError, match=r"data\.source_feature_mapping_sha256 is required"):
        validate_contract(_pinned(source_feature_mapping_sha256="not-a-sha"))


def test_enforced_contract_without_explicit_sources_needs_no_pin() -> None:
    # Rebuilding from the run's own outputs.feature_panel_path (the h123 profiles) is unaffected.
    validate_contract(_contract())
    off = _pinned(source_feature_panel_sha256=None)
    off["data"]["rebuild_from_feature_panel_cache"] = False
    validate_contract(off)


def test_checked_in_alphaloop_profile_is_pinned() -> None:
    data = resolve_config(PROFILE)["data"]
    for key in ("source_feature_panel_sha256", "source_feature_mapping_sha256"):
        assert len(data[key]) == 64


# --- profile lock -------------------------------------------------------------------------------


def test_a_pinned_source_may_move_but_its_pin_stays_locked(tmp_path: Path) -> None:
    baseline = resolve_config(EXPERIMENT)["runtime"]["contract_digest"]
    moved = resolve_config(
        EXPERIMENT,
        overrides=[
            "data.source_feature_panel_path=/mnt/elsewhere/panel.parquet",
            "data.source_feature_mapping_path=/mnt/elsewhere/mapping.json",
        ],
    )
    assert moved["data"]["source_feature_panel_path"] == "/mnt/elsewhere/panel.parquet"
    assert moved["runtime"]["contract_digest"] == baseline

    child = tmp_path / "child.yaml"
    child.write_text(
        yaml.safe_dump(
            {
                "extends": [str(EXPERIMENT)],
                "data": {"source_feature_panel_path": "/mnt/elsewhere/panel.parquet"},
            }
        ),
        encoding="utf-8",
    )
    assert resolve_config(child)["runtime"]["contract_digest"] == baseline

    with pytest.raises(ConfigLockError, match="source_feature_panel_sha256"):
        resolve_config(EXPERIMENT, overrides=[f"data.source_feature_panel_sha256={'c' * 64}"])

    # In a child config the pin compares like a hash: upper case is the same pin.
    pin = resolve_config(EXPERIMENT)["data"]["source_feature_panel_sha256"]
    for digest, accepted in ((pin.upper(), True), ("c" * 64, False)):
        child.write_text(
            yaml.safe_dump(
                {"extends": [str(EXPERIMENT)], "data": {"source_feature_panel_sha256": digest}}
            ),
            encoding="utf-8",
        )
        if accepted:
            assert resolve_config(child)["runtime"]["contract_digest"] == baseline
        else:
            with pytest.raises(ConfigLockError, match="source_feature_panel_sha256"):
                resolve_config(child)


# --- data stage ---------------------------------------------------------------------------------


def _write_sources(tmp_path: Path) -> tuple[Path, Path]:
    dates = pd.bdate_range("2021-12-27", "2022-01-14")
    rows = [
        {"datetime": day, "instrument": code, "close": 10.0 + k + j, "factor_001": float(k * j)}
        for k, day in enumerate(dates)
        for j, code in enumerate(["A", "B", "C"])
    ]
    panel = tmp_path / "src" / "panel.parquet"
    panel.parent.mkdir()
    pd.DataFrame(rows).to_parquet(panel)
    mapping = tmp_path / "src" / "mapping.json"
    mapping.write_text(json.dumps({"factor_001": "f1"}), encoding="utf-8")
    return panel, mapping


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cache_config(tmp_path: Path, panel: Path, mapping: Path, **pins) -> dict:
    """The alphaloop profile, rebuilt from a tiny local cache with close-based labels."""
    config = resolve_config(EXPERIMENT)
    config["data"].update(
        {
            "source_feature_panel_path": str(panel),
            "source_feature_mapping_path": str(mapping),
            "source_feature_panel_sha256": None,
            "source_feature_mapping_sha256": None,
            **pins,
        }
    )
    for key, value in config["outputs"].items():
        if key.endswith("_path"):
            config["outputs"][key] = str(tmp_path / "out" / Path(value).name)
    # The alphaloop label reads qlib; the default profile labels from the panel's close.
    config["dataset"]["profile"] = "default"
    config["labels"].pop("alphaloop_expression")
    config["split"].update(
        train_start="2021-12-01",
        train_end="2021-12-31",
        valid_start="2022-01-01",
        valid_end="2022-01-05",
        test_start="2022-01-06",
        test_end="2022-01-14",
    )
    return config


def test_data_stage_records_the_observed_hashes_of_unpinned_sources(tmp_path: Path) -> None:
    panel, mapping = _write_sources(tmp_path)
    _, _, stats = build_feature_panel(_cache_config(tmp_path, panel, mapping))
    assert stats["source_artifacts"] == {
        "feature_panel": {"path": str(panel), "sha256": _sha(panel), "pinned": False},
        "feature_mapping": {"path": str(mapping), "sha256": _sha(mapping), "pinned": False},
    }


def test_data_stage_accepts_matching_pins(tmp_path: Path) -> None:
    panel, mapping = _write_sources(tmp_path)
    config = _cache_config(
        tmp_path,
        panel,
        mapping,
        source_feature_panel_sha256=_sha(panel).upper(),
        source_feature_mapping_sha256=_sha(mapping),
    )
    config["trading_filter"] = {"enabled": True, "drop_new_listing": True}
    _, _, stats = build_feature_panel(config)
    assert stats["trading_filter"]["enabled"] is False
    assert stats["source_artifacts"]["feature_panel"]["pinned"] is True
    assert stats["source_artifacts"]["feature_mapping"]["pinned"] is True


def test_data_stage_fails_when_pinned_content_changed(tmp_path: Path) -> None:
    panel, mapping = _write_sources(tmp_path)
    pins = {
        "source_feature_panel_sha256": _sha(panel),
        "source_feature_mapping_sha256": _sha(mapping),
    }
    mapping.write_text(json.dumps({"factor_001": "changed"}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"does not match data\.source_feature_mapping_sha256"):
        build_feature_panel(_cache_config(tmp_path, panel, mapping, **pins))

    pd.read_parquet(panel).head(3).to_parquet(panel)
    with pytest.raises(ValueError, match=r"does not match data\.source_feature_panel_sha256"):
        build_feature_panel(_cache_config(tmp_path, panel, mapping, **pins))


def test_data_stage_fails_when_a_pinned_file_is_missing_or_the_pin_is_malformed(
    tmp_path: Path,
) -> None:
    panel, mapping = _write_sources(tmp_path)
    pins = {"source_feature_mapping_sha256": _sha(mapping)}
    mapping.unlink()
    # Unpinned, a missing mapping falls back to identity names; pinned, it must exist.
    with pytest.raises(ValueError, match="pinned but the file it pins does not exist"):
        build_feature_panel(_cache_config(tmp_path, panel, mapping, **pins))
    with pytest.raises(ValueError, match="must be 64 hex characters"):
        build_feature_panel(
            _cache_config(tmp_path, panel, mapping, source_feature_panel_sha256="sha256:abc")
        )
