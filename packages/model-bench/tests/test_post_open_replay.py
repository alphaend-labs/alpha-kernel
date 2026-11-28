"""Exercise the pinned-bundle CLI in a real subprocess of this checkout."""

import hashlib
import json
import subprocess
import sys

import pandas as pd
import pytest

from repo_env import REPO_ROOT, repo_env

ROOT = REPO_ROOT  # scripts/ and the subprocess cwd live at the workspace root


def make_bundle(tmp_path, *, missing=False):
    def save(name, data):
        path = tmp_path / name
        pd.DataFrame(data).to_csv(path, index=False)
        return {"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    day = "2024-01-03"
    facts = []
    for field, value in {
        "paused": False,
        "is_st": False,
        "limit_exempt": False,
        "high_limit": 11,
        "low_limit": 9,
        "decision_price": 10,
        "price_factor": 1,
    }.items():
        facts.append(
            {
                "datetime": day,
                "instrument": "AAA",
                "field": field,
                "value": value,
                "effective_at": day + "T09:00:00+08:00",
                "expires_at": day + "T15:01:00+08:00",
                "available_at": day + "T09:00:00+08:00",
                "version": "v1",
                "evidence_id": field,
            }
        )
    status = save("status.csv", [row for row in facts if row["field"] != "decision_price"])
    price = save("price.csv", [row for row in facts if row["field"] == "decision_price"])
    trades = save(
        "trades.csv",
        [
            {
                "datetime": day,
                "instrument": "AAA",
                "event_at": day + "T09:30:01+08:00",
                "available_at": day + "T09:30:01+08:00",
                "sequence": 1,
                "price_raw": 10,
                "volume_raw": 1000,
            }
        ],
    )
    bundle = {
        "request": {
            "start_time": day,
            "end_time": day,
            "account": 1000,
            "trade_unit": 1,
            "max_participation": 1,
            "buy_cost_rate": 0,
            "sell_cost_rate": 0,
            "min_cost": 0,
            "slippage_bps": 0,
            "strategy": {"topk": 1, "n_drop": 1, "risk_degree": 1},
        },
        "execution_keys": save("keys.csv", [{"datetime": day, "instrument": "AAA"}]),
        "reference_sources": []
        if missing
        else [{**status, "kind": "versioned_reference"}, {**price, "kind": "market_event"}],
        "trade_sources": [{**trades, "kind": "market_trades"}],
        "calendar": save("calendar.csv", [{"datetime": "2024-01-02"}, {"datetime": day}]),
        "signal": save("scores.csv", [{"datetime": "2024-01-02", "instrument": "AAA", "score": 1}]),
        "closing_prices": save("closes.csv", [{"datetime": day, "instrument": "AAA", "close": 11}]),
    }
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(bundle))
    return path


def cli(bundle, out, *extra):
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/replay_post_open.py"),
            "--bundle",
            str(bundle),
            "--out",
            str(out),
            *extra,
        ],
        cwd=ROOT,
        env=repo_env(),
        capture_output=True,
        text=True,
    )


def test_cli_replays_pinned_inputs_and_refuses_to_overwrite(tmp_path):
    bundle = make_bundle(tmp_path)
    out = tmp_path / "result"
    result = cli(bundle, out)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["strict_replay_completed"] is True
    assert manifest["evidence_class"] == "unspecified"
    status = json.loads((out / "status.json").read_text())
    assert status == {
        "phase": "execution_completed",
        "audit_only": False,
        "strict_replay_completed": True,
    }
    preflight = json.loads((out / "preflight.json").read_text())
    assert preflight["phase"] == "preflight"
    assert preflight["strict_replay_completed"] is False
    assert not manifest["system_reception_verified"]
    assert pd.read_parquet(out / "fills.parquet").quantity.sum() == 100
    assert pd.read_parquet(out / "account.parquet").nav_end.iloc[0] == 1100
    previous = (out / "manifest.json").read_bytes()
    assert cli(bundle, out).returncode != 0
    assert (out / "manifest.json").read_bytes() == previous


def test_historical_bundle_requires_producer_provenance(tmp_path):
    bundle = make_bundle(tmp_path)
    data = json.loads(bundle.read_text())
    data["evidence_class"] = "historical"
    bundle.write_text(json.dumps(data))
    result = cli(bundle, tmp_path / "historical-rejected")
    assert result.returncode != 0
    assert "historical bundles require producer_provenance" in result.stderr


def test_cli_keeps_all_missing_evidence_keys_and_never_claims_replay(tmp_path):
    bundle = make_bundle(tmp_path, missing=True)
    out = tmp_path / "rejected"
    result = cli(bundle, out)
    assert result.returncode != 0
    assert not (out / "manifest.json").exists()
    assert not (out / "orders.parquet").exists()
    summary = json.loads((out / "preflight.json").read_text())
    assert summary["strict_replay_completed"] is False
    assert summary["reference"]["execution_key_count"] == 1
    issues = pd.read_parquet(out / "pit_issues.parquet")
    assert set(issues.instrument) == {"AAA"}
    assert set(issues.field) == {"paused", "is_st", "limit_exempt"}


def test_cli_audit_only_and_content_tampering(tmp_path):
    bundle = make_bundle(tmp_path)
    out = tmp_path / "audit"
    assert cli(bundle, out, "--audit-only").returncode == 0
    assert not (out / "manifest.json").exists()
    assert json.loads((out / "status.json").read_text()) == {
        "phase": "audit_completed",
        "audit_only": True,
        "strict_replay_completed": False,
    }
    (tmp_path / "status.csv").write_text("tampered")
    failed = cli(bundle, tmp_path / "bad-pin")
    assert failed.returncode != 0
    assert "SHA-256" in failed.stderr
    failure = json.loads((tmp_path / "bad-pin" / "failure.json").read_text())
    assert failure["strict_replay_completed"] is False
    assert failure["error_type"] == "ValueError"
    assert json.loads((tmp_path / "bad-pin" / "status.json").read_text())["phase"] == "failed"
    assert not (tmp_path / "bad-pin" / "preflight.json").exists()


@pytest.mark.parametrize("problem", ["expired_limit", "changed_factor"])
def test_cli_preserves_matching_failures_separately_from_preflight(tmp_path, problem):
    bundle_path = make_bundle(tmp_path)
    bundle = json.loads(bundle_path.read_text())
    path = tmp_path / "status.csv"
    frame = pd.read_csv(path)
    if problem == "expired_limit":
        frame.loc[frame.field.eq("high_limit"), "expires_at"] = "2024-01-03T09:30:00.500+08:00"
    else:
        update = frame.loc[frame.field.eq("price_factor")].copy()
        update["value"] = "2"
        update["effective_at"] = "2024-01-03T09:30:00.500+08:00"
        update["available_at"] = "2024-01-03T09:30:00.500+08:00"
        update["version"] = "v2"
        update["evidence_id"] = "factor-change"
        frame = pd.concat([frame, update], ignore_index=True)
    frame.to_csv(path, index=False)
    bundle["reference_sources"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    bundle_path.write_text(json.dumps(bundle))
    out = tmp_path / "matching-failed"
    result = cli(bundle_path, out)
    assert result.returncode != 0
    assert not (out / "manifest.json").exists()
    assert not (out / "orders.parquet").exists()
    preflight = json.loads((out / "preflight.json").read_text())
    assert preflight["pit_issue_count"] == 0
    assert not preflight["strict_replay_completed"]
    assert pd.read_parquet(out / "pit_issues.parquet").empty
    failure = json.loads((out / "failure.json").read_text())
    assert failure["strict_replay_completed"] is False
    assert failure["bundle_sha256"] == hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    assert json.loads((out / "status.json").read_text()) == {
        "phase": "failed",
        "audit_only": False,
        "strict_replay_completed": False,
    }
    if problem == "expired_limit":
        issues = pd.read_parquet(out / "failure_pit_issues.parquet")
        assert failure["pit_issue_count"] == 1
        assert issues.field.tolist() == ["high_limit"]
        assert issues.instrument.tolist() == ["AAA"]
        assert pd.Timestamp(issues.consumed_at.iloc[0]) == pd.Timestamp("2024-01-03T09:30:01+08:00")
    else:
        assert failure["error_type"] == "ValueError"
        assert "price_factor changed" in failure["message"]


def test_cli_bundle_loading_failure_has_distinct_terminal_status(tmp_path):
    out = tmp_path / "missing-bundle-result"
    assert cli(tmp_path / "absent.json", out).returncode != 0
    assert json.loads((out / "status.json").read_text())["phase"] == "failed"
    assert json.loads((out / "failure.json").read_text())["bundle_sha256"] is None
    assert not (out / "preflight.json").exists()


@pytest.mark.parametrize("version", ["post_open_bundle/v999", None])
def test_cli_rejects_unknown_declared_bundle_version(tmp_path, version):
    path = make_bundle(tmp_path)
    bundle = json.loads(path.read_text())
    bundle["artifact_spec"] = version
    path.write_text(json.dumps(bundle))
    out = tmp_path / "unknown-version"
    result = cli(path, out)
    assert result.returncode != 0
    failure = json.loads((out / "failure.json").read_text())
    assert "artifact_spec" in failure["message"]
    assert not failure["strict_replay_completed"]
    assert not (out / "orders.parquet").exists()


def test_cli_accepts_versioned_manual_bundle_without_producer(tmp_path):
    path = make_bundle(tmp_path)
    bundle = json.loads(path.read_text())
    bundle["artifact_spec"] = "post_open_bundle/v1"
    bundle["evidence_class"] = "synthetic"
    path.write_text(json.dumps(bundle))
    out = tmp_path / "manual-v1"
    result = cli(path, out)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["evidence_class"] == "synthetic"
    assert "input_producer" not in manifest
