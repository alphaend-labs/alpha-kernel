"""Environment helper for tests that spawn a subprocess of this checkout.

`pytest`'s `pythonpath` only rewrites the parent process's `sys.path`. A child
process started with `sys.executable` resolves `model_bench`,
`factor_kernel` and `data_connector` from however the active virtualenv was
installed -- which may be a different worktree. Exporting this repo's source
roots makes such a test exercise its own code.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

# The model-bench project: src/, tests/ and configs/ live here.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PROJECT_ROOT / "configs"


def _workspace_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        pyproject = candidate / "pyproject.toml"
        if pyproject.is_file() and "workspace" in tomllib.loads(
            pyproject.read_text(encoding="utf-8")
        ).get("tool", {}).get("uv", {}):
            return candidate
    raise RuntimeError(f"no uv workspace root above {start}")


# The uv workspace root: specs/, docs/, scripts/ and the other members. Today it
# is PROJECT_ROOT; tests that read those directories must not assume so (internal #435).
REPO_ROOT = _workspace_root(PROJECT_ROOT)

SOURCE_ROOTS = (
    REPO_ROOT / "packages/factor-kernel/src",
    REPO_ROOT / "packages/data-connector/src",
    PROJECT_ROOT / "src",
)


# Path roots the tests run under (``conftest.py`` exports them for every test). The checked-in
# configs carry no default root (internal #410), so a test that resolves them needs one; these are
# deliberately not a real machine's paths.
TEST_ROOTS = {
    "ALPHA_KERNEL_DATA_ROOT": "/data/alpha-kernel",
    "ALPHA_KERNEL_FACTOR_ROOT": "/data/alpha-kernel-factors",
}
TEST_DATA_ROOT = TEST_ROOTS["ALPHA_KERNEL_DATA_ROOT"]


def config_file(relative: str) -> str:
    """A checked-in config, by its path under ``configs/``; independent of the cwd."""
    return str(CONFIG_ROOT / relative)


def repo_env() -> dict[str, str]:
    """A copy of ``os.environ`` whose PYTHONPATH starts with this checkout."""
    env = dict(os.environ)
    prefix = os.pathsep.join(str(path) for path in SOURCE_ROOTS)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{prefix}{os.pathsep}{existing}" if existing else prefix
    return env
