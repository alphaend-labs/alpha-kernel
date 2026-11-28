"""Root scripts find their default paths from any working directory (internal #435).

The scripts stay at the workspace root while the benchmark's configs and test
fixtures moved into packages/model-bench/. A default written as a
cwd-relative ``configs/...`` or ``tests/fixtures/...`` only worked when run from
the root, pointed at a directory that no longer exists, and nothing failed until
someone ran the script. Three checks:

* no ``add_argument`` default in ``scripts/*.py`` is a relative path literal;
* each script with a path default, started from a directory outside the
  repository, declares only absolute defaults that exist in this checkout;
* the shell scripts' defaults and ``PYTHONPATH`` entries name paths that exist.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from repo_env import REPO_ROOT, repo_env

SCRIPTS = REPO_ROOT / "scripts"

_spec = importlib.util.spec_from_file_location("public_snapshot", SCRIPTS / "public_snapshot.py")
_snapshot = importlib.util.module_from_spec(_spec)
sys.modules.setdefault(_spec.name, _snapshot)  # dataclasses look the module up
_spec.loader.exec_module(_snapshot)
_IN_REPO_DEFAULT = re.compile(
    r'(__file__|ROOT)[^\n]*\n?[^\n]*(?:"configs"|"tests"|"docs"|configs/)'
)


def has_in_repo_default(path: Path) -> bool:
    """Whether a script looks like it declares a default inside the checkout."""
    text = path.read_text(encoding="utf-8")
    return "add_argument" in text and (
        "DEFAULT_CONFIG" in text or bool(_IN_REPO_DEFAULT.search(text.split("def ", 1)[-1]))
    )


# Scripts left out of the public repository are probed only where they exist, all of them
# (with or without a default inside the checkout); the list below names public scripts
# only, so the public copy names no file it does not have.
INTERNAL_SCRIPTS = tuple(
    sorted(
        entry.removeprefix("scripts/")
        for entry in _snapshot.EXCLUDED
        if entry.startswith("scripts/") and entry.endswith(".py") and (REPO_ROOT / entry).is_file()
    )
)

# Records every path-like argparse default the script declares, then lets
# ``--help`` exit. Runs the file the way ``python scripts/<name>.py`` does: its
# directory first on sys.path, so sibling imports resolve.
PROBE = r"""
import argparse, json, runpy, sys
from pathlib import Path, PurePath

script = sys.argv[1]
defaults = []
original = argparse.ArgumentParser.add_argument


def add_argument(self, *names, **kwargs):
    value = kwargs.get("default")
    if isinstance(value, PurePath) or (isinstance(value, str) and "/" in value):
        defaults.append([names[0], str(value)])
    return original(self, *names, **kwargs)


argparse.ArgumentParser.add_argument = add_argument
sys.path.insert(0, str(Path(script).parent))
sys.argv = [script, "--help"]
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit:
    pass
print("PATH_DEFAULTS=" + json.dumps(defaults))
"""

SCRIPTS_WITH_PATH_DEFAULTS = (
    "build_dataset_catalog_doc.py",
    "build_neutralization_exposure_panel.py",
    "build_operator_registry_doc.py",
    "run_alpha150_equal_weight_portfolio.py",
    "run_alpha150_ic_weighted_portfolio.py",
    "run_alpha150_itransformer_portfolio.py",
    "run_alpha150_lasso_portfolio.py",
    "run_alpha150_rankic_weighted_portfolio.py",
    "run_alpha150_xgboost_portfolio.py",
    "verify_bse_920_code_map.py",
)


def relative_path_defaults(source: str) -> list[tuple[int, str]]:
    """``add_argument(..., default=<relative path literal>)`` calls in one script."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument"):
            continue
        for keyword in node.keywords:
            if keyword.arg != "default":
                continue
            value = keyword.value
            if isinstance(value, ast.Call) and getattr(value.func, "id", "") == "Path":
                value = value.args[0] if value.args else value
            if (
                isinstance(value, ast.Constant)
                and isinstance(value.value, str)
                and "/" in value.value
                and not value.value.startswith(("/", "$", "~"))
                and "://" not in value.value
            ):
                found.append((node.lineno, value.value))
    return found


def test_relative_path_default_detector() -> None:
    source = (
        "p.add_argument('--a', default='configs/config.yaml')\n"
        "p.add_argument('--b', default=Path('tests/fixtures/x'))\n"
        "p.add_argument('--c', default=ROOT / 'configs')\n"
        "p.add_argument('--d', default='${data_root}/x')\n"
        "p.add_argument('--e', default='2024-01-01')\n"
    )
    assert [text for _, text in relative_path_defaults(source)] == [
        "configs/config.yaml",
        "tests/fixtures/x",
    ]


def test_no_script_default_is_relative_to_the_working_directory() -> None:
    offenders = [
        f"{path.name}:{lineno}: {text}"
        for path in sorted(SCRIPTS.glob("*.py"))
        for lineno, text in relative_path_defaults(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, "cwd-relative path defaults:\n" + "\n".join(offenders)


def path_defaults(script: Path, cwd: Path) -> list[tuple[str, str]]:
    result = subprocess.run(
        [sys.executable, "-c", PROBE, str(script)],
        cwd=cwd,
        env=repo_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    marker = [line for line in result.stdout.splitlines() if line.startswith("PATH_DEFAULTS=")]
    assert marker, f"{script.name} did not reach argument parsing:\n{result.stderr}"
    return [tuple(item) for item in json.loads(marker[-1].removeprefix("PATH_DEFAULTS="))]


@pytest.mark.parametrize("name", [*SCRIPTS_WITH_PATH_DEFAULTS, *INTERNAL_SCRIPTS])
def test_script_path_defaults_resolve_outside_the_repository(name: str, tmp_path: Path) -> None:
    # ``$``/``~`` defaults are machine locations, expanded later; absolute paths
    # outside the checkout (a data root) are not the repository's to check.
    defaults = [
        (option, Path(value))
        for option, value in path_defaults(SCRIPTS / name, cwd=tmp_path)
        if not value.startswith(("$", "~"))
    ]
    in_repo = [(option, path) for option, path in defaults if path.is_relative_to(REPO_ROOT)]

    if name in SCRIPTS_WITH_PATH_DEFAULTS:
        assert in_repo, f"{name} declares no default inside the checkout"
    for option, path in defaults:
        assert path.is_absolute(), f"{name} {option}: {str(path)!r} depends on the cwd"
    for option, path in in_repo:
        assert path.exists(), f"{name} {option}: {str(path)!r} does not exist"


def test_every_script_with_a_path_default_is_probed() -> None:
    """A new script with an in-repo default must join the probe above."""
    declared = {path.name for path in SCRIPTS.glob("*.py") if has_in_repo_default(path)}
    probed = {*SCRIPTS_WITH_PATH_DEFAULTS, *INTERNAL_SCRIPTS}
    assert declared <= probed, sorted(declared - probed)


SHELL_OLD_LAYOUT = re.compile(r"(?<![\w/.-])(configs|tests|src)/|:-(configs|tests|src)/")
SHELL_CONFIG = re.compile(r"packages/model-bench/configs/[^\s\"'}]+\.yaml")
SHELL_PYTHONPATH = re.compile(r"\$\{(?:REPO_)?ROOT\}/([^:\"$]+)")


@pytest.mark.parametrize("script", sorted(SCRIPTS.glob("*.sh")), ids=lambda path: path.name)
def test_shell_script_paths_exist(script: Path) -> None:
    text = script.read_text(encoding="utf-8")

    old = [match.group(0) for match in SHELL_OLD_LAYOUT.finditer(text)]
    assert not old, f"{script.name} still names the pre-internal-#435 layout: {old}"
    for match in SHELL_CONFIG.finditer(text):
        relative = match.group(0).replace("${MARKET}", "csi300")
        if "<" in relative:  # a placeholder in a usage comment
            continue
        assert (REPO_ROOT / relative).is_file(), f"{script.name}: {relative} does not exist"
    for entry in SHELL_PYTHONPATH.findall(text):
        if "PYTHONPATH" in text and entry.endswith("src"):
            assert (REPO_ROOT / entry).is_dir(), f"{script.name}: PYTHONPATH entry {entry} missing"
