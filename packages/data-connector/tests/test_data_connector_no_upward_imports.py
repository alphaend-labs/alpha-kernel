"""Guard the dependency direction: data_connector sits below both other members.

The catalog is the shared contract with the upstream warehouse and the connectors are the data
boundary; neither may reach up into the kernel or the benchmark (internal #410, internal #435).
This is checked on the source, so it also holds for the installed wheel.
"""

from __future__ import annotations

import ast
from pathlib import Path

import data_connector

PACKAGE_ROOT = Path(data_connector.__file__).resolve().parent
FORBIDDEN = ("factor_kernel", "model_bench")


def _forbidden(name: str) -> bool:
    return any(name == top or name.startswith(f"{top}.") for top in FORBIDDEN)


def upward_references(source: str) -> list[tuple[int, str]]:
    """``import`` statements, and module-name strings (``importlib``), naming a forbidden package."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name) for alias in node.names if _forbidden(alias.name)]
        elif isinstance(node, ast.ImportFrom) and node.module and _forbidden(node.module):
            found.append((node.lineno, node.module))
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _forbidden(node.value)
        ):
            found.append((node.lineno, node.value))
    return found


def test_data_connector_has_no_upward_imports() -> None:
    offenders = [
        f"{path.relative_to(PACKAGE_ROOT)}:{lineno}: {name}"
        for path in sorted(PACKAGE_ROOT.rglob("*.py"))
        for lineno, name in upward_references(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, (
        "data_connector must not import factor_kernel or model_bench:\n" + "\n".join(offenders)
    )


def test_guard_sees_every_import_form() -> None:
    source = (
        "import factor_kernel\n"
        "from model_bench.core import config\n"
        "import importlib\n"
        "importlib.import_module('factor_kernel.api')\n"
        "import factor_kernel_like\n"
    )
    assert [name for _, name in upward_references(source)] == [
        "factor_kernel",
        "model_bench.core",
        "factor_kernel.api",
    ]
