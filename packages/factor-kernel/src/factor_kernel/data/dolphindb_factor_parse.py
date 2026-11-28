"""Shared helpers for parsing DolphinDB public alpha modules."""

from __future__ import annotations

import re
from typing import Any


def extract_braced_block(text: str, open_brace_index: int) -> str:
    """Return inner text for a balanced `{...}` block starting at open_brace_index."""
    if text[open_brace_index] != "{":
        raise ValueError("Expected opening brace for DolphinDB function body.")

    depth = 0
    for idx in range(open_brace_index, len(text)):
        char = text[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_index + 1 : idx]
    raise ValueError("Unbalanced braces while parsing DolphinDB function body.")


def parse_alpha_comment_blocks(
    text: str,
    *,
    function_name_pattern: str,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Parse `//alpha N` blocks with optional paper formula comments and `def` bodies."""
    chunks = re.split(r"(?=//alpha\s+\d+\b)", text)
    parsed: list[dict[str, Any]] = []
    missing_implementations: list[int] = []

    implemented_pattern = re.compile(
        rf"//alpha\s+(?P<index>\d+)(?:\s+\w+)?\s*\n"
        rf"//(?P<paper>.*?)\n\s*def\s+(?P<func_name>{function_name_pattern})\((?P<params>[^)]*)\)\{{",
        re.DOTALL,
    )
    stub_pattern = re.compile(
        r"//alpha\s+(?P<index>\d+)(?:\s+\w+)?\s*\n//(?P<paper>.*?)(?:\n\s*\}|\n\s*//alpha|\Z)",
        re.DOTALL,
    )

    for chunk in chunks:
        header = implemented_pattern.match(chunk)
        if header is not None:
            body_start = chunk.index("{", header.end() - 1)
            body = extract_braced_block(chunk, body_start)
            params = [part.strip() for part in header.group("params").split(",") if part.strip()]
            parsed.append(
                {
                    "index": int(header.group("index")),
                    "paper_formula": header.group("paper").strip(),
                    "func_name": header.group("func_name"),
                    "parameters": params,
                    "dolphindb_body": body.strip(),
                    "implemented": True,
                }
            )
            continue

        stub = stub_pattern.match(chunk)
        if stub is None:
            continue
        index = int(stub.group("index"))
        if any(item["index"] == index for item in parsed):
            continue
        missing_implementations.append(index)
        parsed.append(
            {
                "index": index,
                "paper_formula": stub.group("paper").strip(),
                "func_name": None,
                "parameters": [],
                "dolphindb_body": None,
                "implemented": False,
            }
        )

    return parsed, missing_implementations
