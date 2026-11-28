"""`repo_env` must put this checkout first on the child's PYTHONPATH."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

import pytest  # noqa: E402

from model_bench.core import project  # noqa: E402
from repo_env import (  # noqa: E402
    CONFIG_ROOT,
    PROJECT_ROOT,
    REPO_ROOT,
    SOURCE_ROOTS,
    config_file,
    repo_env,
)


def test_source_roots_are_ordered_this_checkout_first() -> None:
    """Order matters: the first entry wins over any inherited PYTHONPATH."""
    assert SOURCE_ROOTS[0] == REPO_ROOT / "packages/factor-kernel/src"
    assert SOURCE_ROOTS[1] == REPO_ROOT / "packages/data-connector/src"
    assert SOURCE_ROOTS[2] == PROJECT_ROOT / "src"
    assert all(path.is_dir() for path in SOURCE_ROOTS)


def test_test_roots_agree_with_the_package(monkeypatch: pytest.MonkeyPatch) -> None:
    # internal #435: the tests find the project and the workspace on their own; both
    # must name what model_bench.core.project resolves at run time.
    assert PROJECT_ROOT == project.PROJECT_ROOT
    assert CONFIG_ROOT == project.CONFIG_ROOT
    assert REPO_ROOT == project.workspace_root()
    assert (REPO_ROOT / "specs").is_dir() and (CONFIG_ROOT / "config.yaml").is_file()
    monkeypatch.chdir("/")
    assert Path(config_file("config.yaml")).is_file()


def test_repo_env_prefixes_and_preserves_existing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", "/elsewhere")
    env = repo_env()
    parts = env["PYTHONPATH"].split(os.pathsep)
    assert parts[:3] == [str(path) for path in SOURCE_ROOTS]
    assert parts[3] == "/elsewhere"


def test_repo_env_without_existing_pythonpath(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTHONPATH", raising=False)
    assert repo_env()["PYTHONPATH"] == os.pathsep.join(str(path) for path in SOURCE_ROOTS)


def test_repo_env_does_not_mutate_os_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", "/elsewhere")
    repo_env()
    assert os.environ["PYTHONPATH"] == "/elsewhere"
