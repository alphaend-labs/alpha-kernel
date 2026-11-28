"""Enforcement for the specs/ registry itself (internal issue #132, batch 2).

A spec that nothing checks is documentation with extra steps. These tests keep
`specs/` honest: frontmatter is well-formed, the paths it points at exist, and
every `status: active` spec is claimed by at least one `@pytest.mark.spec` test.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from repo_env import PROJECT_ROOT, REPO_ROOT

# Paths written in spec frontmatter are relative to the workspace root (internal #435).
SPECS_DIR = REPO_ROOT / "specs"
TEST_ROOTS = (
    PROJECT_ROOT / "tests",
    REPO_ROOT / "packages/factor-kernel/tests",
    REPO_ROOT / "packages/data-connector/tests",
)

REQUIRED_FRONTMATTER = (
    "id",
    "title",
    "status",
    "version",
    "owner",
    "implementation",
    "verification",
)
VALID_STATUS = {"draft", "active", "superseded"}
SPEC_ID_PATTERN = re.compile(r"^SPEC-\d{4}$")
FRONTMATTER_PATTERN = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
MARKER_PATTERN = re.compile(r"""pytest\.mark\.spec\(\s*["'](SPEC-\d{4})["']""")


def spec_files() -> list[Path]:
    return sorted(SPECS_DIR.glob("SPEC-*.md"))


def load_frontmatter(path: Path) -> dict[str, Any]:
    match = FRONTMATTER_PATTERN.match(path.read_text(encoding="utf-8"))
    if match is None:
        raise AssertionError(f"{path} has no YAML frontmatter block.")
    return yaml.safe_load(match.group(1))


def claimed_spec_ids() -> set[str]:
    """Spec ids claimed by a @pytest.mark.spec marker anywhere in the test tree."""
    claimed: set[str] = set()
    for root in TEST_ROOTS:
        for test_file in root.rglob("test_*.py"):
            claimed.update(MARKER_PATTERN.findall(test_file.read_text(encoding="utf-8")))
    return claimed


@pytest.mark.parametrize("spec_path", spec_files(), ids=lambda p: p.stem)
def test_frontmatter_is_well_formed(spec_path: Path) -> None:
    meta = load_frontmatter(spec_path)

    missing = [key for key in REQUIRED_FRONTMATTER if key not in meta]
    assert not missing, f"{spec_path} missing frontmatter keys: {missing}"

    assert SPEC_ID_PATTERN.match(str(meta["id"])), f"{spec_path}: bad id {meta['id']!r}"
    assert spec_path.name.startswith(f"{meta['id']}-"), (
        f"{spec_path.name} does not match its declared id {meta['id']!r}"
    )
    assert meta["status"] in VALID_STATUS, f"{spec_path}: bad status {meta['status']!r}"

    for key in ("implementation", "verification"):
        assert isinstance(meta[key], list), f"{spec_path}: {key} must be a list"


@pytest.mark.parametrize("spec_path", spec_files(), ids=lambda p: p.stem)
def test_referenced_paths_exist(spec_path: Path) -> None:
    # A spec pointing at a moved or deleted file is worse than no spec: it
    # sends the next reader to the wrong source of truth.
    meta = load_frontmatter(spec_path)

    for key in ("implementation", "verification"):
        for reference in meta[key] or []:
            assert (REPO_ROOT / reference).exists(), (
                f"{spec_path}: {key} path does not exist: {reference}"
            )


def workspace_members() -> set[str]:
    """Distribution names of the uv workspace members, from their own pyproject.toml."""
    return {
        tomllib.loads(path.read_text(encoding="utf-8"))["project"]["name"]
        for path in (REPO_ROOT / "packages").glob("*/pyproject.toml")
    }


def test_workspace_members_are_found() -> None:
    assert {"model-bench", "factor-kernel", "data-connector"} <= workspace_members()


@pytest.mark.parametrize("spec_path", spec_files(), ids=lambda p: p.stem)
def test_owner_is_a_workspace_member(spec_path: Path) -> None:
    # The owner is the package that answers for the contract: its maintainers
    # review changes to it, and when the members are published separately the
    # spec travels with that package. A free-form value cannot be routed.
    owner = load_frontmatter(spec_path)["owner"]
    members = workspace_members()

    assert owner in members, (
        f"{spec_path}: owner {owner!r} is not a workspace member {sorted(members)}"
    )


def test_spec_ids_are_unique() -> None:
    ids = [str(load_frontmatter(path)["id"]) for path in spec_files()]

    assert len(ids) == len(set(ids)), f"duplicate spec ids: {ids}"


def test_active_specs_declare_verification() -> None:
    offenders = [
        path.name
        for path in spec_files()
        if load_frontmatter(path)["status"] == "active"
        and not load_frontmatter(path)["verification"]
    ]

    assert not offenders, (
        f"active specs with an empty verification list: {offenders}. "
        "Add the test file, or drop the spec back to status: draft."
    )


def test_active_specs_are_claimed_by_a_marked_test() -> None:
    claimed = claimed_spec_ids()
    unclaimed = [
        str(load_frontmatter(path)["id"])
        for path in spec_files()
        if load_frontmatter(path)["status"] == "active"
    ]
    missing = sorted(set(unclaimed) - claimed)

    assert not missing, (
        f"active specs with no @pytest.mark.spec test: {missing}. "
        "Mark the verifying test, or drop the spec back to status: draft."
    )


def test_markers_reference_existing_specs() -> None:
    known = {str(load_frontmatter(path)["id"]) for path in spec_files()}
    unknown = sorted(claimed_spec_ids() - known)

    assert not unknown, f"@pytest.mark.spec references unknown spec ids: {unknown}"


@pytest.mark.parametrize("readme_name", ["README.md", "README.zh-CN.md"])
def test_readme_index_lists_every_spec(readme_name: str) -> None:
    readme = (SPECS_DIR / readme_name).read_text(encoding="utf-8")
    missing = [path.name for path in spec_files() if path.name not in readme]

    assert not missing, f"specs/{readme_name} index is missing: {missing}"


@pytest.mark.parametrize("spec_path", spec_files(), ids=lambda p: p.stem)
def test_specs_contain_no_invisible_control_characters(spec_path: Path) -> None:
    data = spec_path.read_bytes()
    bad_bytes = [
        (idx, byte) for idx, byte in enumerate(data) if byte < 32 and byte not in (9, 10, 13)
    ]
    assert not bad_bytes, (
        f"{spec_path} contains {len(bad_bytes)} invisible ASCII control bytes: "
        f"{[(idx, f'0x{b:02x}') for idx, b in bad_bytes[:5]]}"
    )


@pytest.mark.parametrize("spec_path", spec_files(), ids=lambda p: p.stem)
def test_declared_reconciliation_paths_exist_and_non_empty(spec_path: Path) -> None:
    meta = load_frontmatter(spec_path)
    reconciliation = meta.get("reconciliation", [])
    if reconciliation:
        assert isinstance(reconciliation, list), f"{spec_path}: reconciliation must be a list"
        for ref in reconciliation:
            ref_path = REPO_ROOT / ref
            assert ref_path.exists(), f"{spec_path}: reconciliation path does not exist: {ref}"
            assert ref_path.stat().st_size > 0, f"{spec_path}: reconciliation file is empty: {ref}"
