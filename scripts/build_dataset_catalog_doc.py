#!/usr/bin/env python3
"""Regenerate docs/generated/dataset_catalog.md from the packaged dataset catalog."""

from __future__ import annotations

import argparse
from pathlib import Path

from data_connector.catalog.catalog_doc import render_dataset_catalog_markdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs" / "generated" / "dataset_catalog.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_dataset_catalog_markdown(), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
