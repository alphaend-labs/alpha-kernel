#!/usr/bin/env python3
"""Replay a pinned post-open bundle; never load daily fallback or a live database."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import pandas as pd

from factor_kernel.backtest_api import (
    PostOpenBacktestRequest,
    TopkDropoutStrategySpec,
    run_post_open_backtest,
)
from factor_kernel.portfolio.pit_reference import (
    EvidenceSource,
    PointInTimeReference,
    PointInTimeValidationError,
)


def _read_pinned(base: Path, spec: dict) -> pd.DataFrame:
    path = (base / spec["path"]).resolve()
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != spec["sha256"]:
        raise ValueError(f"bundle input SHA-256 mismatch: {path.name}")
    if path.suffix == ".csv":
        return pd.read_csv(io.BytesIO(content))
    if path.suffix == ".parquet":
        return pd.read_parquet(io.BytesIO(content))
    raise ValueError("bundle inputs must be CSV or Parquet")


def _write_status(out: Path, *, phase: str, audit_only: bool, completed: bool) -> None:
    status = {
        "phase": phase,
        "audit_only": audit_only,
        "strict_replay_completed": completed,
    }
    pending = out / "status.json.tmp"
    pending.write_text(json.dumps(status, ensure_ascii=False, indent=2))
    pending.replace(out / "status.json")


def _replay(args: argparse.Namespace, raw: bytes) -> int:
    bundle = json.loads(raw)
    # Unversioned hand-authored bundles remain supported; declared versions must match.
    if bundle.get("artifact_spec", "post_open_bundle/v1") != "post_open_bundle/v1":
        raise ValueError("unknown bundle artifact_spec")
    evidence_class = bundle.get("evidence_class", "unspecified")
    if evidence_class not in ("synthetic", "historical", "unspecified"):
        raise ValueError("unknown evidence_class")
    if evidence_class == "historical" and "producer_provenance" not in bundle:
        raise ValueError("historical bundles require producer_provenance")
    base = args.bundle.resolve().parent

    def sources(name: str) -> tuple[EvidenceSource, ...]:
        return tuple(
            EvidenceSource(
                path=str((base / row["path"]).resolve()), sha256=row["sha256"], kind=row["kind"]
            )
            for row in bundle[name]
        )

    config = dict(bundle["request"])
    config["strategy"] = TopkDropoutStrategySpec(**config["strategy"])
    request = PostOpenBacktestRequest(**config)
    reference = PointInTimeReference(
        _read_pinned(base, bundle["execution_keys"]), sources("reference_sources")
    )
    provenance = {
        "bundle_sha256": hashlib.sha256(raw).hexdigest(),
        "reference": reference.manifest,
        "evidence_class": evidence_class,
    }
    producer = None
    if "producer_provenance" in bundle:
        pin = bundle["producer_provenance"]
        payload = (base / pin["path"]).resolve().read_bytes()
        if hashlib.sha256(payload).hexdigest() != pin["sha256"]:
            raise ValueError("bundle producer provenance SHA-256 mismatch")
        producer = json.loads(payload)
        if producer.get("artifact_spec") != "post_open_input_provenance/v1":
            raise ValueError("unknown producer provenance artifact_spec")
        if producer.get("evidence_class", "unspecified") != evidence_class:
            raise ValueError("bundle evidence_class disagrees with producer provenance")
        provenance["input_producer"] = {"sha256": pin["sha256"], "provenance": producer}
    issues = reference.audit(request.observation_time)
    issues.to_parquet(args.out / "pit_issues.parquet", index=False)
    provenance["pit_issue_count"] = len(issues)
    provenance["strict_replay_completed"] = False
    provenance["phase"] = "preflight"
    provenance["audit_only"] = args.audit_only
    (args.out / "preflight.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2))
    if not issues.empty:
        raise PointInTimeValidationError(issues)
    if args.audit_only:
        _write_status(args.out, phase="audit_completed", audit_only=True, completed=False)
        return 0
    _write_status(args.out, phase="executing", audit_only=False, completed=False)
    calendar = _read_pinned(base, bundle["calendar"])["datetime"].tolist()
    result = run_post_open_backtest(
        request,
        _read_pinned(base, bundle["signal"]),
        calendar=calendar,
        reference=reference,
        trade_sources=sources("trade_sources"),
        closing_prices=_read_pinned(base, bundle["closing_prices"]),
    )
    for name in ("orders", "fills", "account", "holdings"):
        frame = getattr(result, name).copy()
        # Serialize evidence-id maps deterministically rather than relying on
        # Parquet's inferred struct field names.
        for column in ("decision_evidence_ids", "state_evidence_ids"):
            if column in frame:
                frame[column] = frame[column].map(lambda x: json.dumps(x, sort_keys=True))
        frame.to_parquet(args.out / f"{name}.parquet", index=False)
    result.manifest["bundle_sha256"] = provenance["bundle_sha256"]
    result.manifest["evidence_class"] = evidence_class
    if producer is not None:
        result.manifest["input_producer"] = provenance["input_producer"]
    result.manifest["strict_replay_completed"] = True
    (args.out / "manifest.json").write_text(
        json.dumps(result.manifest, ensure_ascii=False, indent=2, default=str)
    )
    _write_status(args.out, phase="execution_completed", audit_only=False, completed=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    # Never overwrite earlier evidence or outputs, including on failed runs.
    args.out.mkdir(parents=True, exist_ok=False)
    raw = None
    try:
        _write_status(args.out, phase="loading", audit_only=args.audit_only, completed=False)
        raw = args.bundle.read_bytes()
        return _replay(args, raw)
    except Exception as exc:
        # Preserve observation preflight separately from a later matching error.
        failure = {
            "strict_replay_completed": False,
            "error_type": type(exc).__name__,
            "message": str(exc),
            "bundle_sha256": hashlib.sha256(raw).hexdigest() if raw is not None else None,
        }
        if isinstance(exc, PointInTimeValidationError):
            exc.issues.to_parquet(args.out / "failure_pit_issues.parquet", index=False)
            failure["pit_issue_count"] = len(exc.issues)
        (args.out / "failure.json").write_text(json.dumps(failure, ensure_ascii=False, indent=2))
        _write_status(args.out, phase="failed", audit_only=args.audit_only, completed=False)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
