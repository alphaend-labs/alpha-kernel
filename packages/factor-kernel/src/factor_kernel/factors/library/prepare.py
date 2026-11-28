"""CLI facade for preparing public factor-library definitions.

This module intentionally delegates to factor_kernel.data.factor_library so the
existing factor-library pipeline remains the single implementation path.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence, Sized
from typing import cast

from factor_kernel.data.factor_library import run_factor_library_sync

_STAGE_CHOICES = ("load", "normalize", "analyze", "validate", "export", "all")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare standardized public factor-library definitions and metadata.",
    )
    parser.add_argument(
        "--config",
        required=True,
        # No default: the preparation configs live with the consumer (the
        # benchmark's configs/factors/), not in this package (internal #435).
        help="Factor-library preparation config YAML path.",
    )
    parser.add_argument(
        "--stage",
        choices=_STAGE_CHOICES,
        default="all",
        help="Preparation stage to run. Current stages share the existing definition-only sync path.",
    )
    parser.add_argument(
        "--bundle",
        action="append",
        dest="bundles",
        help="Bundle/factor set to prepare, e.g. wq101 or alpha158. Repeat for multiple bundles.",
    )
    return parser


def run_prepare_cli(argv: Sequence[str] | None = None) -> dict[str, object]:
    args = build_arg_parser().parse_args(argv)
    summary = run_factor_library_sync(
        args.config,
        factor_sets=args.bundles,
    )
    summary["stage"] = args.stage
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    summary = run_prepare_cli(argv)
    print("Factor library preparation completed.")
    print(f"Stage: {summary['stage']}")
    print(f"Library root: {summary['library_root']}")
    print(f"Bundles: {len(cast(Sized, summary['bundles']))}")
    print(f"Registry: {summary['registry_path']}")
    print(f"Report: {summary['report_path']}")


if __name__ == "__main__":
    main()


__all__ = ["build_arg_parser", "main", "run_prepare_cli"]
