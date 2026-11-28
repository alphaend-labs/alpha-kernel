"""Subprocess entrypoint for one materialized ablation run."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
from pathlib import Path

from .ablation import AblationManifest


def _configure_parent_death_signal() -> None:
    """Ask Linux to terminate the worker when its scheduler parent exits."""
    if os.name != "posix":
        return
    try:
        libc = ctypes.CDLL(None)
        libc.prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except (AttributeError, OSError):
        return


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one materialized ablation worker.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--device")
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_parent_death_signal()
    args = _build_parser().parse_args(argv)
    result_path = Path(args.result)
    try:
        manifest = AblationManifest.from_json(args.manifest)
        run = next(run for run in manifest.runs if run.run_id == args.run_id)
        from .ablation_runner import _run_one

        result = dict(_run_one(run, runtime_device=args.device))
    except Exception as error:  # noqa: BLE001 - persist worker failure for the parent
        result = {
            "status": "failed",
            "error": {"type": type(error).__name__, "message": str(error)},
        }

    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return 0 if result.get("status") != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
