"""Where this package's source checkout and its workspace live (internal #435).

Two roots, kept apart on purpose:

* ``PROJECT_ROOT`` is the model-bench project: the directory holding its
  ``pyproject.toml``, ``src/``, ``tests/`` and ``configs/``. It is derived from
  this file's location inside the src layout, so it follows the package when
  the project moves inside the workspace.
* ``workspace_root()`` is the uv workspace root: ``specs/``, ``docs/``,
  ``scripts/``, the other members and the machine-local ``.env``. It is found
  by walking up to the ``pyproject.toml`` that declares ``[tool.uv.workspace]``.

Today both are the repository root. Code that needs one of them asks here
instead of counting ``Path(__file__).parents[N]`` or trusting the working
directory, so the layout can change without silently breaking a lookup.

Neither exists for an installed (non-editable) wheel; ``source_checkout()``
says whether they do.
"""

from __future__ import annotations

import tomllib
from functools import cache
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE_DIR.parents[1]
CONFIG_ROOT = PROJECT_ROOT / "configs"


def source_checkout() -> bool:
    """Whether this package is imported from its src-layout checkout."""
    return PACKAGE_DIR.parent.name == "src" and (PROJECT_ROOT / "pyproject.toml").is_file()


def default_config(relative: str) -> str:
    """Absolute path of a checked-in config, independent of the working directory.

    Used for CLI ``--config`` defaults only. A ``--config`` the user passes is
    resolved against the working directory as usual.
    """
    return str(CONFIG_ROOT / relative)


@cache
def workspace_root() -> Path | None:
    """The uv workspace root above this checkout, or ``None`` outside a checkout."""
    if not source_checkout():
        return None
    return find_workspace_root(PROJECT_ROOT)


def find_workspace_root(start: Path) -> Path | None:
    """The nearest directory at or above ``start`` whose ``pyproject.toml`` declares a uv workspace."""
    for candidate in (start, *start.parents):
        pyproject = candidate / "pyproject.toml"
        if not pyproject.is_file():
            continue
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            continue
        if "workspace" in data.get("tool", {}).get("uv", {}):
            return candidate
    return None


__all__ = [
    "CONFIG_ROOT",
    "PACKAGE_DIR",
    "PROJECT_ROOT",
    "default_config",
    "find_workspace_root",
    "source_checkout",
    "workspace_root",
]
