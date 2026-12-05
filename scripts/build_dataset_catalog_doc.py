#!/usr/bin/env python3
"""Regenerate docs/generated/dataset_catalog{,.zh-CN}.md from the packaged dataset catalog."""

from __future__ import annotations

import argparse
from pathlib import Path

from data_connector.catalog.catalog_doc import LANGUAGES, render_dataset_catalog_markdown

GENERATED_DIR = Path(__file__).resolve().parents[1] / "docs" / "generated"
FILE_NAMES = {"en": "dataset_catalog.md", "zh-CN": "dataset_catalog.zh-CN.md"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--language",
        choices=LANGUAGES,
        action="append",
        help="Write only this language (repeatable). Default: every language.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=GENERATED_DIR,
        help="Directory to write into. Default: docs/generated/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for language in args.language or LANGUAGES:
        output = args.output_dir / FILE_NAMES[language]
        output.write_text(render_dataset_catalog_markdown(language=language), encoding="utf-8")
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
