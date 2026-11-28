"""Links between documents keep resolving, in this repository and in the public one (internal #461).

* every relative link in a tracked Markdown file points at a file or directory that exists;
* nothing outside ``docs/internal/`` names a file inside it: that directory is left out
  of the public repository, so such a link would be dead there;
* a package ``README.md`` is also its PyPI page, where relative links do not resolve, so
  it links only by absolute URL.
"""

from __future__ import annotations

import re
import subprocess

from repo_env import REPO_ROOT

_LINK = re.compile(r"\]\(([^)\s]+)\)")
_FENCE = re.compile(r"^(```|~~~)")
INTERNAL_DOC = re.compile(r"docs/internal/[\w.-]|\]\((?:\.\./)*internal/[\w.-]")
PACKAGE_READMES = (
    "packages/factor-kernel/README.md",
    "packages/data-connector/README.md",
    "packages/model-bench/README.md",
)
SCANNED_SUFFIXES = (".md", ".py", ".yaml", ".yml", ".toml", ".sh", ".txt", ".json")


def _tracked(*suffixes: str) -> list[str]:
    files = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return [
        f
        for f in files
        if f.endswith(suffixes) and not f.startswith("notebooks/") and (REPO_ROOT / f).is_file()
    ]


def _prose(text: str) -> str:
    lines, fence = [], ""
    for line in text.splitlines():
        match = _FENCE.match(line)
        if fence:
            if line.strip() == fence:
                fence = ""
        elif match:
            fence = match.group(1)
        else:
            lines.append(line)
    return "\n".join(lines)


def _relative_links(text: str) -> list[str]:
    targets = []
    for target in _LINK.findall(_prose(text)):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith(("#", "/")):
            continue
        targets.append(target.split("#", 1)[0])
    return [t for t in targets if t]


def test_relative_markdown_links_resolve() -> None:
    broken = {}
    for doc in _tracked(".md"):
        base = (REPO_ROOT / doc).parent
        missing = [
            t for t in _relative_links((REPO_ROOT / doc).read_text()) if not (base / t).exists()
        ]
        if missing:
            broken[doc] = missing
    assert not broken, broken


def test_nothing_public_names_an_internal_document() -> None:
    found = []
    for path in _tracked(*SCANNED_SUFFIXES):
        if path.startswith(("docs/internal/", "packages/model-bench/configs/internal/")):
            continue
        if path.endswith("tests/test_doc_links.py"):
            continue
        if INTERNAL_DOC.search((REPO_ROOT / path).read_text(encoding="utf-8", errors="replace")):
            found.append(path)
    assert not found, found


def test_package_readmes_link_by_absolute_url() -> None:
    relative = {
        readme: links
        for readme in PACKAGE_READMES
        if (links := _relative_links((REPO_ROOT / readme).read_text()))
    }
    assert not relative, relative
