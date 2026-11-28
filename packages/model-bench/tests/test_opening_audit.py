"""Opening evidence is a value cross-check, never a historical availability certificate."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from model_bench.data.opening_audit import audit_wind_opening_snapshots

pytestmark = pytest.mark.spec("SPEC-0009")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from repo_env import REPO_ROOT  # noqa: E402
from repo_env import repo_env as _repo_env  # noqa: E402


def inputs():
    keys = pd.DataFrame({"datetime": pd.to_datetime(["2025-05-06"]), "instrument": ["SZ000001"]})
    reference = keys.assign(open_raw=10.92, pre_close=10.91, paused=False, has_bar=True)
    observations = pd.DataFrame(
        [
            {
                "wind_code": "000001.SZ",
                "trade_date": pd.Timestamp("2025-05-06"),
                "first_raw_time": 92500000,
                "last_raw_time": 92957000,
                "open_prices": [109200],
                "pre_closes": [109100],
                "observations": 4,
                "source_batches": ["batch-2026"],
                "source_files": ["20250506.7z"],
                "first_ingested_at": pd.Timestamp("2026-09-10", tz="Asia/Shanghai"),
                "last_ingested_at": pd.Timestamp("2026-09-10", tz="Asia/Shanghai"),
            }
        ]
    )
    return keys, reference, observations


def test_match_locks_event_time_and_keeps_availability_unverified():
    keys, reference, observations = inputs()
    before = reference.copy(deep=True)
    rows, summary = audit_wind_opening_snapshots(keys, reference, observations)
    assert_frame_equal(reference, before)
    assert rows.opening_crosscheck.tolist() == ["matched"]
    assert rows.opening_event_time.iloc[0] == pd.Timestamp("2025-05-06 09:25:00+08:00")
    assert rows.observed_open_raw.iloc[0] == 10.92
    assert rows.pre_close_matches.iloc[0]
    assert rows.observations.iloc[0] == 4
    assert summary["matched_keys"] == summary["execution_keys"] == 1
    for field in [
        "market_open_verified",
        "status_and_limits_verified",
        "system_reception_verified",
    ]:
        assert summary[field] is False


def test_sparse_scope_keeps_missing_and_suspended_keys_in_denominator():
    keys, reference, observations = inputs()
    missing = keys.assign(instrument="SH600000")
    keys = pd.concat([keys, missing], ignore_index=True)
    reference = pd.concat(
        [reference, missing.assign(open_raw=np.nan, pre_close=8.0, paused=True, has_bar=False)],
        ignore_index=True,
    )
    rows, summary = audit_wind_opening_snapshots(keys, reference, observations)
    assert summary["execution_keys"] == 2
    assert summary["reference_open_valid_keys"] == 1
    assert summary["matched_keys"] == 1
    assert rows.loc[rows.instrument.eq("SH600000"), "opening_crosscheck"].item() == (
        "missing_observation"
    )
    assert rows.loc[rows.instrument.eq("SH600000"), "paused"].item()


@pytest.mark.parametrize(
    "field,value,expected",
    [
        ("first_raw_time", 92457000, "invalid_observation"),
        ("first_raw_time", 93000000, "invalid_observation"),
        ("first_raw_time", 93000001, "invalid_observation"),
        ("last_raw_time", 93000000, "invalid_observation"),
        ("last_raw_time", 93000001, "invalid_observation"),
        ("last_raw_time", 92459000, "invalid_observation"),
        ("last_raw_time", 92960000, "invalid_observation"),
        ("last_raw_time", 92959999, "matched"),
        ("first_raw_time", 92560000, "invalid_observation"),
        ("first_raw_time", 92500000.5, "invalid_observation"),
        ("open_prices", [109200, 109300], "conflicting_observation"),
        ("open_prices", [109300], "price_mismatch"),
        ("open_prices", [109200, 109200], "matched"),
        ("open_prices", [0], "invalid_observation"),
        ("open_prices", [True], "invalid_observation"),
        ("open_prices", [109200.5], "invalid_observation"),
        ("open_prices", [], "invalid_observation"),
        ("source_batches", [], "invalid_observation"),
        ("source_files", [""], "invalid_observation"),
        ("observations", 0, "invalid_observation"),
    ],
)
def test_invalid_conflicting_or_late_evidence_never_matches(field, value, expected):
    keys, reference, observations = inputs()
    observations.at[0, field] = value
    rows, _ = audit_wind_opening_snapshots(keys, reference, observations)
    assert rows.opening_crosscheck.tolist() == [expected]


def test_missing_reference_is_not_covered_by_observation():
    keys, reference, observations = inputs()
    rows, summary = audit_wind_opening_snapshots(keys, reference.iloc[:0], observations)
    assert rows.opening_crosscheck.tolist() == ["missing_reference"]
    assert summary["execution_keys"] == 1
    assert summary["matched_keys"] == 0


@pytest.mark.parametrize("price", [np.nan, np.inf, 0.0, -1.0])
def test_observation_with_missing_daily_open_is_not_a_match(price):
    keys, reference, observations = inputs()
    reference["open_raw"] = price
    rows, _ = audit_wind_opening_snapshots(keys, reference, observations)
    assert rows.opening_crosscheck.tolist() == ["reference_open_missing"]


@pytest.mark.parametrize("frame_index", [0, 1, 2])
def test_duplicate_keys_raise(frame_index):
    frames = list(inputs())
    frames[frame_index] = pd.concat([frames[frame_index]] * 2, ignore_index=True)
    with pytest.raises(ValueError, match="duplicate keys"):
        audit_wind_opening_snapshots(*frames)


@pytest.mark.parametrize(
    "date",
    [pd.NaT, pd.Timestamp("2025-05-06 01:00"), pd.Timestamp("2025-05-06", tz="Asia/Shanghai")],
)
def test_invalid_execution_session_labels_raise(date):
    keys, reference, observations = inputs()
    keys["datetime"] = date
    with pytest.raises(ValueError, match="session dates"):
        audit_wind_opening_snapshots(keys, reference, observations)


def test_absent_observations_do_not_infer_suspension():
    keys, reference, observations = inputs()
    rows, summary = audit_wind_opening_snapshots(keys, reference, observations.iloc[:0])
    assert rows.opening_crosscheck.tolist() == ["missing_observation"]
    assert not rows.paused.iloc[0]
    assert summary["matched_keys"] == 0


def test_cli_freezes_hashes_and_refuses_output_overwrite(tmp_path):
    keys, reference, observations = inputs()
    paths = [tmp_path / (name + ".parquet") for name in ["keys", "reference", "observations"]]
    for frame, path in zip([keys, reference, observations], paths, strict=True):
        frame.attrs["execution_reference"] = {"availability": {"market_open_verified": True}}
        frame.to_parquet(path, index=False)
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts/audit_wind_opening_snapshots.py"),
        "--execution-panel",
        str(paths[0]),
        "--reference-panel",
        str(paths[1]),
        "--observations",
        str(paths[2]),
        "--output-dir",
        str(tmp_path / "audit"),
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=_repo_env())
    assert result.returncode == 0, result.stderr
    summary = json.loads((tmp_path / "audit/summary.json").read_text())
    assert summary["matched_keys"] == 1
    assert summary["market_open_verified"] is False
    assert pd.read_parquet(tmp_path / "audit/opening_crosscheck.parquet").attrs == {}
    assert (
        summary["inputs"]["observations"]["sha256"]
        == hashlib.sha256(paths[2].read_bytes()).hexdigest()
    )
    assert (
        summary["output_sha256"]
        == hashlib.sha256((tmp_path / "audit/opening_crosscheck.parquet").read_bytes()).hexdigest()
    )
    result = subprocess.run(command, capture_output=True, text=True, env=_repo_env())
    assert result.returncode != 0
    assert "FileExistsError" in result.stderr


def test_source_superset_and_self_declared_availability_do_not_expand_claim():
    keys, reference, observations = inputs()
    extra = observations.copy()
    extra["wind_code"] = "600000.SH"
    observations = pd.concat([observations, extra], ignore_index=True)
    for frame in (keys, reference, observations):
        frame.attrs["execution_reference"] = {"availability": {"market_open_verified": True}}
    rows, summary = audit_wind_opening_snapshots(keys, reference, observations)
    assert len(rows) == summary["execution_keys"] == 1
    assert rows.attrs == {}
    assert all(
        frame.attrs["execution_reference"]["availability"]["market_open_verified"]
        for frame in (keys, reference, observations)
    )
    assert summary["matched_keys"] == 1
    assert summary["market_open_verified"] is False


def test_pre_close_disagreement_is_separate_from_open_price_match():
    keys, reference, observations = inputs()
    reference["pre_close"] = 10.90
    rows, summary = audit_wind_opening_snapshots(keys, reference, observations)
    assert rows.opening_crosscheck.tolist() == ["matched"]
    assert not rows.pre_close_matches.iloc[0]
    assert summary["status_and_limits_verified"] is False


@pytest.mark.parametrize("field", ["open_raw", "first_raw_time", "last_raw_time", "observations"])
def test_nullable_numeric_missing_values_are_classified(field):
    keys, reference, observations = inputs()
    if field == "open_raw":
        reference[field] = pd.Series([pd.NA], dtype="Float64")
        expected = "reference_open_missing"
    else:
        observations[field] = pd.Series([pd.NA], dtype="Int64")
        expected = "invalid_observation"
    rows, summary = audit_wind_opening_snapshots(keys, reference, observations)
    assert rows.opening_crosscheck.tolist() == [expected]
    assert summary["matched_keys"] == 0


def test_old_aggregate_without_latest_clock_is_refused():
    keys, reference, observations = inputs()
    with pytest.raises(ValueError, match="missing required aggregate fields"):
        audit_wind_opening_snapshots(keys, reference, observations.drop(columns=["last_raw_time"]))


def test_cutoff_contract_is_recorded():
    rows, summary = audit_wind_opening_snapshots(*inputs())
    assert summary["artifact_spec"] == "wind_opening_crosscheck/v2"
    assert summary["observation_cutoff"] == "strictly before 09:30:00 Asia/Shanghai"
    assert rows.last_raw_time.item() < 93000000


def test_aggregate_repetition_does_not_claim_completeness():
    execution, reference, observations = inputs()
    observations.loc[0, "observations"] = 4
    result, summary = audit_wind_opening_snapshots(execution, reference, observations)
    assert summary["aggregate_completeness_verified"] is False
    assert result.iloc[0].opening_crosscheck == "matched"
