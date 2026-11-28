#!/usr/bin/env python3
"""Regenerate docs/generated/operator_registry.md from the Python operator registry."""

from __future__ import annotations

import argparse
from pathlib import Path

from factor_kernel.factors.expr.registry_doc import render_operator_registry_markdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs" / "generated" / "operator_registry.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_operator_registry_markdown(), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
