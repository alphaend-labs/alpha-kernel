"""Every workspace member is Apache-2.0 and ships the repository LICENSE (D9).

setuptools only packages license files inside the member's own directory, so each
member keeps a copy of the root ``LICENSE``; the copies must not drift. The wheel
CI job (``scripts/ci/check_package_wheel.sh``) checks the built wheels as well.
"""

from __future__ import annotations

import tomllib

import pytest

from repo_env import REPO_ROOT

MEMBERS = sorted(path.parent for path in (REPO_ROOT / "packages").glob("*/pyproject.toml"))


def test_root_license_is_apache_2() -> None:
    text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.lstrip().startswith("Apache License")
    assert "Version 2.0, January 2004" in text


@pytest.mark.parametrize("member", MEMBERS, ids=lambda path: path.name)
def test_member_declares_apache_and_ships_the_root_license(member) -> None:
    project = tomllib.loads((member / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["license"] == "Apache-2.0"
    assert "LICENSE" in project["license-files"]
    for pattern in project["license-files"]:
        assert list(member.glob(pattern)), f"{member.name}: {pattern} matches nothing"
    assert (member / "LICENSE").read_bytes() == (REPO_ROOT / "LICENSE").read_bytes()


def test_every_member_is_covered() -> None:
    assert {path.name for path in MEMBERS} >= {"factor-kernel", "data-connector", "model-bench"}
