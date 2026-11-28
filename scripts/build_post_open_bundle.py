#!/usr/bin/env python3
"""Snapshot and preflight approved post-open inputs; never invent availability."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from model_bench.data.post_open_bundle import build_post_open_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_post_open_bundle(args.plan, args.out)
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in (
                    "phase",
                    "execution_key_count",
                    "pit_issue_count",
                    "trade_issue_count",
                    "strict_replay_completed",
                )
            },
            ensure_ascii=False,
        )
    )
    return 0 if manifest["phase"] == "bundle_ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
