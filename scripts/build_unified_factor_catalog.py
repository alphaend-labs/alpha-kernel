#!/usr/bin/env python3
"""Build the non-destructive unified public-factor definition catalog."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from factor_kernel.config_tree import apply_root_defaults, root_default_help
from factor_kernel.data.unified_factor_catalog import (
    DEFAULT_CATALOG_NAME,
    write_unified_factor_catalog,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library-root", type=Path, default=None, help=root_default_help("factor_library")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Defaults to <library-root>/{DEFAULT_CATALOG_NAME}.",
    )
    args = apply_root_defaults(parser, parser.parse_args(), {"--library-root": ("factor_library",)})
    args.library_root = Path(args.library_root)
    return args


def main() -> None:
    args = parse_args()
    catalog = write_unified_factor_catalog(args.library_root, args.output)
    destination = args.output or args.library_root / DEFAULT_CATALOG_NAME
    print(
        json.dumps(
            {
                "output": str(destination),
                "factor_count": catalog["factor_count"],
                "source_record_count": catalog["source_record_count"],
                "source_counts": catalog["validation"]["source_counts"],
                "deduplication": {
                    key: catalog["formula_deduplication_summary"][key]
                    for key in (
                        "unique_formula_count",
                        "duplicate_group_count",
                        "removed_duplicate_count",
                    )
                },
                "executability_counts": catalog["static_executability_summary"]["counts"],
                "valid": catalog["validation"]["valid"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
