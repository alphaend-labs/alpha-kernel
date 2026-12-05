#!/usr/bin/env python3
"""Regenerate docs/generated/operator_registry{,.zh-CN}.md from the Python operator registry."""

from __future__ import annotations

import argparse
from pathlib import Path

from factor_kernel.factors.expr.registry_doc import LANGUAGES, render_operator_registry_markdown

GENERATED_DIR = Path(__file__).resolve().parents[1] / "docs" / "generated"
FILE_NAMES = {"en": "operator_registry.md", "zh-CN": "operator_registry.zh-CN.md"}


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
        output.write_text(render_operator_registry_markdown(language), encoding="utf-8")
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
