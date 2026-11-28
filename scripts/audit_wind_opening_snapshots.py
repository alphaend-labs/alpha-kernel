"""Audit frozen Wind opening aggregates without changing production availability."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from model_bench.data.opening_audit import audit_wind_opening_snapshots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-panel", type=Path, required=True)
    parser.add_argument("--reference-panel", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    sources = {
        "execution_panel": args.execution_panel,
        "reference_panel": args.reference_panel,
        "observations": args.observations,
    }
    # Read once so hashes identify exactly the bytes used by this audit.
    import io

    payloads = {name: path.read_bytes() for name, path in sources.items()}
    frames = {name: pd.read_parquet(io.BytesIO(data)) for name, data in payloads.items()}
    rows, summary = audit_wind_opening_snapshots(
        frames["execution_panel"], frames["reference_panel"], frames["observations"]
    )
    summary["inputs"] = {
        name: {"path": str(sources[name]), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in payloads.items()
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir / "opening_crosscheck.parquet"
    rows.to_parquet(output, index=False)
    summary["output_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ["execution_keys", "matched_keys", "status_counts", "market_open_verified"]
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
