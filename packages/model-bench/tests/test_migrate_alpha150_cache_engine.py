"""The alpha150 cache engine migration is strict and all-or-nothing (internal #449)."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from repo_env import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "migrate_alpha150_cache_engine.py"
RUNNER = REPO_ROOT / "scripts" / "run_alpha150_equal_weight_portfolio.py"

_spec = importlib.util.spec_from_file_location("migrate_alpha150_cache_engine", SCRIPT)
migrate = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = migrate  # dataclasses resolve the module by name
_spec.loader.exec_module(migrate)

CONTRACT = {
    "schema_version": "alphaloop_market_index_v3",
    "calculation_engine": migrate.OLD_ENGINE,
    "provider_uri": "/data/qlib_data/cn_data",
    "market": "csi300",
    "start_time": "2016-01-01",
    "end_time": "2025-12-31",
}
STATUS = {
    **CONTRACT,
    "factor_count": 154,
    "completed": 154,
    "failed": [],
    "updated_at": "2026-09-03T12:45:01+00:00",
}


def _write(directory: Path, name: str, record: dict, *, newline: bool = False) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps(record, indent=2) + ("\n" if newline else ""), encoding="utf-8")
    return path


def test_new_engine_is_what_the_runner_writes() -> None:
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    values = {
        node.targets[0].id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }
    assert values["CALCULATION_ENGINE"] == migrate.NEW_ENGINE
    assert values["CACHE_SCHEMA_VERSION"] == migrate.SCHEMA_VERSION
    assert migrate.OLD_ENGINE != migrate.NEW_ENGINE


def test_migrates_manifest_and_status_and_keeps_everything_else(tmp_path: Path) -> None:
    manifest = _write(tmp_path, "cache_manifest.json", CONTRACT)
    status = _write(tmp_path, "cache_status.json", STATUS, newline=True)
    pickle = tmp_path / "factor_001.pkl"
    pickle.write_bytes(b"values")

    assert migrate.main([str(tmp_path), "--apply"]) == 0

    new_manifest = json.loads(manifest.read_text(encoding="utf-8"))
    new_status = json.loads(status.read_text(encoding="utf-8"))
    assert new_manifest == {**CONTRACT, "calculation_engine": migrate.NEW_ENGINE}
    assert new_status == {**STATUS, "calculation_engine": migrate.NEW_ENGINE}
    assert list(new_manifest) == list(CONTRACT)
    assert not manifest.read_text(encoding="utf-8").endswith("\n")
    assert status.read_text(encoding="utf-8").endswith("\n")
    assert pickle.read_bytes() == b"values"

    # A second run finds nothing left to do.
    assert migrate.main([str(tmp_path), "--apply"]) == 0
    assert json.loads(manifest.read_text(encoding="utf-8")) == new_manifest


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    manifest = _write(tmp_path, "cache_manifest.json", CONTRACT)
    before = manifest.read_text(encoding="utf-8")
    assert migrate.main([str(tmp_path)]) == 0
    assert manifest.read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": "alphaloop_market_index_v2"},
        {"calculation_engine": "some_other_engine"},
        {"market_snapshot": "extra"},
    ],
    ids=["old_schema", "other_engine", "extra_key"],
)
def test_any_unexpected_record_refuses_the_whole_run(tmp_path: Path, change: dict) -> None:
    good = _write(tmp_path / "good", "cache_manifest.json", CONTRACT)
    bad = _write(tmp_path / "bad", "cache_manifest.json", {**CONTRACT, **change})
    before = {path: path.read_text(encoding="utf-8") for path in (good, bad)}

    assert migrate.main([str(tmp_path / "good"), str(tmp_path / "bad"), "--apply"]) == 1
    assert {path: path.read_text(encoding="utf-8") for path in (good, bad)} == before


def test_status_extras_are_not_allowed_in_a_manifest(tmp_path: Path) -> None:
    _write(tmp_path, "cache_manifest.json", STATUS)
    assert migrate.main([str(tmp_path), "--apply"]) == 1


def test_sign_aligned_manifest_keeps_its_provenance(tmp_path: Path) -> None:
    derived = {
        **CONTRACT,
        "factor_count": 154,
        "sign_alignment": {
            "source": "training_rankic_mean",
            "period": ["2018-01-01", "2024-12-31"],
        },
    }
    manifest = _write(tmp_path, "cache_manifest.json", derived)
    assert migrate.main([str(tmp_path), "--apply"]) == 0
    assert json.loads(manifest.read_text(encoding="utf-8")) == {
        **derived,
        "calculation_engine": migrate.NEW_ENGINE,
    }


def test_a_directory_without_cache_records_is_refused(tmp_path: Path) -> None:
    (tmp_path / "factor_001.pkl").write_bytes(b"values")
    assert migrate.main([str(tmp_path)]) == 1
    assert migrate.main([str(tmp_path / "missing")]) == 1


def test_a_file_changed_after_the_check_is_not_written(tmp_path: Path, monkeypatch) -> None:
    first = _write(tmp_path / "a", "cache_manifest.json", CONTRACT)
    second = _write(tmp_path / "b", "cache_manifest.json", CONTRACT)
    real_plan_directory = migrate.plan_directory

    def plan_then_someone_writes(directory: Path):
        plans = real_plan_directory(directory)
        if directory == tmp_path / "b":
            _write(directory, "cache_manifest.json", {**CONTRACT, "market": "csi500"})
        return plans

    monkeypatch.setattr(migrate, "plan_directory", plan_then_someone_writes)
    assert migrate.main([str(tmp_path / "a"), str(tmp_path / "b"), "--apply"]) == 1

    # The first file was migrated before the run stopped; the changed one was left alone.
    assert json.loads(first.read_text(encoding="utf-8"))["calculation_engine"] == migrate.NEW_ENGINE
    assert json.loads(second.read_text(encoding="utf-8")) == {**CONTRACT, "market": "csi500"}

    # Rerunning after the writer has stopped is safe: done files are skipped.
    monkeypatch.setattr(migrate, "plan_directory", real_plan_directory)
    assert migrate.main([str(tmp_path / "a"), str(tmp_path / "b"), "--apply"]) == 0
    assert (
        json.loads(second.read_text(encoding="utf-8"))["calculation_engine"] == migrate.NEW_ENGINE
    )
