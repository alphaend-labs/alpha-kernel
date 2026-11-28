"""Where the package finds its configs, its workspace and ``.env`` (internal #435).

The model-bench project is about to move inside the workspace
(``packages/model-bench/``). Nothing may locate a file by counting
``Path(__file__).parents[N]`` or by trusting the working directory, except a
``--config`` the user passes, which stays relative to the working directory.
"""

from __future__ import annotations

import ast
import shutil
from pathlib import Path

import pytest

from model_bench.cli import build_parser
from model_bench.core import project
from model_bench.core.config import resolve_config
from model_bench.data import clickhouse_env
from repo_env import CONFIG_ROOT, PROJECT_ROOT, REPO_ROOT

_SOURCE_TREES = (
    PROJECT_ROOT / "src/model_bench",
    REPO_ROOT / "packages/factor-kernel/src/factor_kernel",
    REPO_ROOT / "packages/data-connector/src/data_connector",
)


def _write_pyproject(directory: Path, text: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "pyproject.toml").write_text(text, encoding="utf-8")


def test_workspace_root_is_found_from_the_root_or_from_a_member(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    _write_pyproject(workspace, '[tool.uv.workspace]\nmembers = ["packages/*"]\n')
    member = workspace / "packages/model-bench"
    _write_pyproject(member, '[project]\nname = "model-bench"\n')

    # Today's layout: the project is the workspace root.
    assert project.find_workspace_root(workspace) == workspace
    # After internal #435: the project is a member; its own pyproject is skipped.
    assert project.find_workspace_root(member) == workspace
    assert project.find_workspace_root(tmp_path / "elsewhere") is None


def test_this_checkout_resolves_both_roots() -> None:
    assert project.source_checkout()
    assert project.workspace_root() == REPO_ROOT
    assert project.CONFIG_ROOT == CONFIG_ROOT
    assert (project.workspace_root() / "specs").is_dir()


def _config_defaults() -> list[tuple[Path, str]]:
    """Every ``default_config("...")`` call in the package, with its argument."""
    found = []
    for path in sorted((PROJECT_ROOT / "src/model_bench").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "default_config"
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                found.append((path, node.args[0].value))
    return found


def test_cli_config_defaults_name_existing_configs() -> None:
    defaults = _config_defaults()
    assert len(defaults) >= 6
    for path, relative in defaults:
        assert (CONFIG_ROOT / relative).is_file(), f"{path}: default config {relative} missing"


def test_no_cwd_relative_config_default_is_left() -> None:
    # An argparse default "configs/..." resolves against the working directory
    # and breaks as soon as the configs move; use default_config() instead.
    offenders = []
    for tree in _SOURCE_TREES:
        for path in sorted(tree.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if (
                    isinstance(node, ast.keyword)
                    and node.arg == "default"
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                    and node.value.value.startswith("configs/")
                ):
                    offenders.append(f"{path}:{node.value.lineno}")
    assert not offenders, offenders


def test_default_config_does_not_depend_on_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    config = Path(build_parser().parse_args([]).config)
    assert config.is_absolute() and config.is_file()
    assert config.parent.parent == CONFIG_ROOT


def test_explicit_config_stays_relative_to_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutil.copytree(CONFIG_ROOT, tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    assert build_parser().parse_args(["--config", "configs/config.yaml"]).config == (
        "configs/config.yaml"
    )
    resolved = resolve_config("configs/config.yaml")
    assert Path(resolved["runtime"]["config_path"]) == (tmp_path / "configs/config.yaml").resolve()


@pytest.mark.parametrize(
    "parser",
    [
        "factor_kernel.factors.library.prepare:build_arg_parser",
        "factor_kernel.data.factor_library:_build_arg_parser",
    ],
)
def test_kernel_factor_library_clis_require_an_explicit_config(
    parser: str, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib

    module, name = parser.split(":")
    build = getattr(importlib.import_module(module), name)
    with pytest.raises(SystemExit) as excinfo:
        build().parse_args([])
    assert excinfo.value.code == 2
    assert "--config" in capsys.readouterr().err


def test_dotenv_is_read_from_the_workspace_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("SB_TEST_PROJECT_PATHS=from-workspace\n", encoding="utf-8")
    # setenv first so monkeypatch restores "unset" after load_dotenv_file wrote it.
    monkeypatch.setenv("SB_TEST_PROJECT_PATHS", "placeholder")
    monkeypatch.delenv("SB_TEST_PROJECT_PATHS")
    monkeypatch.setattr(clickhouse_env, "workspace_root", lambda: tmp_path)
    assert clickhouse_env.load_dotenv_file() == {"SB_TEST_PROJECT_PATHS": "from-workspace"}

    monkeypatch.delenv("SB_TEST_PROJECT_PATHS", raising=False)
    monkeypatch.setattr(clickhouse_env, "workspace_root", lambda: None)
    assert clickhouse_env.load_dotenv_file() == {}


_TOP_LEVEL_DIRS = (
    "configs/",
    "data/",
    "docs/",
    "packages/",
    "scripts/",
    "specs/",
    "src/",
    "tests/",
)


def test_no_cwd_relative_repository_path_is_opened() -> None:
    # Path("tests/fixtures/...") or Path("specs") only works when pytest runs
    # from the repository root (internal #435 PR 1 found four such fixture reads by
    # running the suite from another directory). Anchor on PROJECT_ROOT,
    # REPO_ROOT, config_file() or Path(__file__).parent instead.
    trees = (
        PROJECT_ROOT / "src/model_bench",
        PROJECT_ROOT / "tests",
        REPO_ROOT / "packages/factor-kernel/tests",
        REPO_ROOT / "packages/data-connector/tests",
    )
    offenders = []
    for tree in trees:
        for path in sorted(tree.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not (
                    isinstance(node, ast.Call)
                    and getattr(node.func, "id", None) == "Path"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    continue
                value = node.args[0].value
                if value.rstrip("/") + "/" in _TOP_LEVEL_DIRS or value.startswith(_TOP_LEVEL_DIRS):
                    offenders.append(f"{path}:{node.lineno} Path({value!r})")
    assert not offenders, offenders
