"""The README's runnable examples run, and only through the public facade.

A fenced ``python`` block preceded by ``<!-- readme-example -->`` is executed as
written, in both the English README and its Chinese version. Examples that drift from the API fail here instead of in a reader's
terminal; examples that reach past ``factor_kernel.api`` fail the import check.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
READMES = (PACKAGE_ROOT / "README.md", PACKAGE_ROOT / "README.zh-CN.md")
MARKER = "<!-- readme-example -->"
ALLOWED_IMPORTS = {"factor_kernel.api", "numpy", "pandas"}

_BLOCK = re.compile(re.escape(MARKER) + r"\s*\n```python\n(.*?)\n```", re.DOTALL)


def readme_examples(text: str) -> list[str]:
    return _BLOCK.findall(text)


def imported_modules(source: str) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module or "")
    return modules


EXAMPLES = [
    pytest.param(readme, source, id=f"{readme.name}:{source.splitlines()[0][:40]}")
    for readme in READMES
    for source in readme_examples(readme.read_text(encoding="utf-8"))
]


@pytest.mark.parametrize("readme", READMES, ids=lambda p: p.name)
def test_readme_marks_runnable_examples(readme: Path) -> None:
    text = readme.read_text(encoding="utf-8")
    assert len(readme_examples(text)) == text.count(MARKER) >= 2


@pytest.mark.parametrize(("readme", "source"), EXAMPLES)
def test_readme_example_uses_only_the_facade(readme: Path, source: str) -> None:
    assert imported_modules(source) <= ALLOWED_IMPORTS


@pytest.mark.parametrize(("readme", "source"), EXAMPLES)
def test_readme_example_runs(readme: Path, source: str) -> None:
    exec(compile(source, str(readme), "exec"), {"__name__": "readme_example"})


def test_example_extraction_and_import_check() -> None:
    text = (
        f"{MARKER}\n```python\nfrom factor_kernel.factors import x\n```\n\n```python\nskip\n```\n"
    )
    (only,) = readme_examples(text)
    assert imported_modules(only) == {"factor_kernel.factors"}
    assert not imported_modules(only) <= ALLOWED_IMPORTS
