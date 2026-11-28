#!/usr/bin/env python3
"""Build and check the public snapshot of this repository (internal #466).

The public repository (``alpha-kernel``) is created from one squashed commit of
this one. Two things decide what may go into that commit:

* ``EXCLUDED`` lists the trees that stay internal: the config overlay bound to
  private artifacts and the internal documents. ``build`` drops them from a
  ``git archive`` of the given ref.
* ``scan`` looks through every file that would be published for what must not
  leave: private network addresses, personal home directories, scratch paths,
  internal artifact names, and issue numbers of this repository that are not
  written as ``internal #NNN`` (in the public repository a bare ``#NNN`` links
  to an unrelated issue). The test suite runs the same scan over the checkout.

Usage::

    python scripts/public_snapshot.py scan                 # the working tree
    python scripts/public_snapshot.py build OUT [--ref REF] # archive, prune, scan
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Trees left out of the public repository. Everything else that git tracks goes in.
EXCLUDED = (
    "packages/model-bench/configs/internal/",
    "docs/internal/",
    # Real vendor rows (closes, adjustment factors, limit prices with Wind codes) exported
    # from the upstream data warehouse; vendor licences do not allow redistributing them.
    "packages/model-bench/tests/fixtures/portfolio_reference_snapshot/",  # public-snapshot: allow
    "packages/model-bench/tests/test_portfolio_reference_snapshot.py",  # public-snapshot: allow
    "scripts/build_portfolio_reference_snapshot_fixture.py",  # public-snapshot: allow
    # Tools that replay commits of this repository by hash (``git archive`` of a baseline),
    # which the public history does not have; their outputs (fixtures, reports) stay public.
    "scripts/reconcile_issue240_qlib_daily.py",  # public-snapshot: allow
    "packages/model-bench/tests/test_issue240_qlib_daily_replay.py",  # public-snapshot: allow
    "scripts/build_portfolio_forward_return_reconciliation_fixture.py",  # public-snapshot: allow
    "packages/model-bench/tests/test_portfolio_forward_return_fixture_generator.py",  # public-snapshot: allow
)

# What a public file may not name: each excluded file or fixture tree by its stem
# (``x/name.py`` and ``x/name/`` give ``name``), so no public test, doc or script points at
# something the public copy does not have. The ``internal/`` trees are left out: that
# they exist is public (CLAUDE.md describes them).
EXCLUDED_NAMES = tuple(
    Path(entry.rstrip("/")).stem for entry in EXCLUDED if Path(entry.rstrip("/")).name != "internal"
)

# A frozen fixture records which tool wrote it; that provenance may name an excluded tool.
# Allowed per JSON file as exact top-level field values: the name may appear in those fields
# with exactly these values and nowhere else in the file (no other field, no duplicate key).
_FORWARD_RETURN_GENERATOR = (
    "scripts/build_portfolio_forward_return_reconciliation_fixture.py"  # public-snapshot: allow
)
EXCLUDED_NAME_ALLOWED: dict[str, dict[str, str]] = {
    "packages/model-bench/tests/fixtures/portfolio_forward_return_reconciliation/manifest.json": {
        "generator": _FORWARD_RETURN_GENERATOR,
        "generation_command": f"uv run python {_FORWARD_RETURN_GENERATOR}",
    },
}

# Trees that must not exist at all any more: the minute pipeline left with
# internal #466 (its last version is the internal tag ``highfreq-final``).
REMOVED = ("packages/model-bench/src/model_bench/data_highfreq/",)

# Private IPv4 ranges (RFC 1918). Public addresses in docs are not a leak.
# A package version (``version = "10.4.0.35"``, ``nvidia_curand-10.4.0.35-py3...whl``
# in uv.lock) looks the same, so a dotted quad right after ``version = "`` or after a
# ``name-`` is not taken for an address. A ``host: "10.x.x.x"`` still is.
_PRIVATE_IP = (
    r"(?<![\d.])(?<!version = \")(?<![A-Za-z_]-)(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?!\.?\d)"
)
# A home directory with a real name in it, POSIX or Windows (either slash, and doubled
# backslashes as they appear inside string literals). Placeholders (``/Users/CHANGE_ME``,
# ``/Users/<you>``) and bare prefixes in patterns (``/Users/|``) are fine.
_HOME = (
    r"(?:/(?:Users|home)/|[A-Za-z]:(?:\\{1,2}|/)(?i:users)(?:\\{1,2}|/))"
    r"(?!CHANGE_ME\b)[A-Za-z][\w.-]*"
)
# Internal names (scratch paths, internal artifact sets, the upstream data warehouse's own
# name) as sha256 of the lower-case name, keyed by the name's length, so this public file
# does not spell them out. ``scan`` lower-cases what it reads and, inside every run of ASCII
# letters, digits and hyphens, hashes each substring of a listed length: a name is caught
# wherever it sits, also glued to letters (``namebackup``, ``x_name_factors.csv``). A name
# ending in a digit must not be followed by another digit, so ``name20`` does not catch
# ``name201``. A hash only keeps a name out of plain sight: a guess of a common word can
# still be checked against it.
INTERNAL_NAME_HASHES: dict[int, frozenset[str]] = {
    7: frozenset({"9149a4a2c2c78eacd782a5735821aa0a19708bb305c49530c474b37dd9aa6a46"}),
    11: frozenset({"e11916042ee5c7b22e12b6d524bae08e5c56309eb31252c4e602fd058ec440d8"}),
    12: frozenset(
        {
            "58be720b87dab638ff341ef5dcad3bfa853ed69feab4776ef3301d07582dfd88",
            "c548c5918c10b8646d9dc6d6b66430208f60209dddf6fedf6883585a0b6bb599",
        }
    ),
    14: frozenset({"22b74061ab99e07a7a6f70c83b3749aa3d73ca6cbde2207b0875841c5b1767c0"}),
}
_WORD_CHAIN = re.compile(rb"[a-z0-9-]+")
# Links into the organisation's repositories other than the public one, as a web URL
# (``github.com/owner/repo``) or an SCP-style remote (``git@github.com:owner/repo.git``).
# GitHub names are case-insensitive. ``alpha-kernel`` passes with or without ``.git``;
# the lookahead keeps ``alpha-kernel-extra`` and the like from passing with it.
_PRIVATE_REPO_LINK = r"github\.com[/:]alphaend-labs/(?!alpha-kernel(?:\.git)?(?![\w.-]))[\w.-]+"

# Applied to every file, text or binary (parquet metadata carries strings too).
BYTE_RULES = {
    "private network address": re.compile(_PRIVATE_IP.encode()),
    "personal home directory": re.compile(_HOME.encode()),
    "link into a private repository": re.compile(_PRIVATE_REPO_LINK.encode(), re.IGNORECASE),
}

# Every issue number except an HTML entity. Each number of a list needs its own prefix:
# in a slash- or comma-separated list only the first would otherwise carry it.
# An ASCII lookahead rather than ``\b``: in a str pattern a CJK character counts as a
# word character, so a number followed by Chinese text would not end on a boundary.
# Still not followed by an ASCII letter, so hex colours (``#17becf``) are not numbers.
_ISSUE_REF = re.compile(r"(?<![&#])#(\d{1,5})(?![0-9A-Za-z_])")
# ``#NNN`` glued to a name is a reference into that repository, unless the name only
# says what kind of reference it is. Such a reference passes only for a repository
# listed in ``PUBLIC_REPOS``: the organisation's other repositories are private, so
# their issues would neither open for readers nor stay unnamed.
# Repository names are ASCII; a number glued to Chinese text is not a cross-repo reference.
_GLUED_NAME = re.compile(r"[\w.-]+(?:/[\w.-]+)?$", re.ASCII)
_ASCII_WORD_END = re.compile(r"[A-Za-z0-9_]$")
_COMPACT_KINDS = {"pr", "prs", "issue", "issues", "internal", "pull", "gh"}
# Public repositories whose issues may be cited as ``owner/name#N`` (lower case; the
# comparison ignores case, as GitHub does).
PUBLIC_REPOS = {"pypa/pipenv"}
# What may stand right before an internal reference.
_INTERNAL_PREFIX = re.compile(r"(?:internal(?: issue| PR)? |internal-)$", re.IGNORECASE)
# GTJA191 numbers its factors 1 to 191 with the same sign; those are not issues.
_GTJA_FACTOR = re.compile(r"GTJA191 $|gtja191_?$", re.IGNORECASE)
GTJA_FACTOR_COUNT = 191
# A text line carrying this mark is not scanned. Only the guard's own pattern definitions
# and its test's counterexamples use it, line by line, so the rest of those files is
# still scanned (the test pins where the mark may appear).
ALLOW_MARK = "public-snapshot: allow"
# Individual places where a bare number is not an issue of this repository.
ALLOWED_REFS = {
    # A GTJA191 factor test's docstring opens with the factor number.
    "packages/factor-kernel/tests/test_gtja191_factors.py": {"#182"},  # public-snapshot: allow
}


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    text: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.rule}: {self.text}"


def is_public(path: str) -> bool:
    return not path.startswith(EXCLUDED)


def tracked_files(root: Path = REPO_ROOT) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True
    ).stdout
    return [name for name in out.decode().split("\0") if name]


def _line_of(data: bytes, offset: int) -> int:
    return data.count(b"\n", 0, offset) + 1


def _is_text(data: bytes) -> bool:
    return b"\0" not in data[:8192]


def _allowed_lines(data: bytes) -> set[int]:
    return {
        number
        for number, line in enumerate(data.split(b"\n"), start=1)
        if ALLOW_MARK.encode() in line
    }


_INTERNAL_NAME_RULE = "internal path or artifact name"


def _internal_names(data: bytes) -> Iterator[tuple[int, str]]:
    """``(offset, name)`` for every substring of ``data`` whose hash is an internal name."""
    lengths = INTERNAL_NAME_HASHES
    sha256 = hashlib.sha256
    for match in _WORD_CHAIN.finditer(data.lower()):
        chain, base = match.group(), match.start()
        for length, hashes in lengths.items():
            for start in range(len(chain) - length + 1):
                end = start + length
                if chain[end - 1 : end].isdigit() and chain[end : end + 1].isdigit():
                    continue
                if sha256(chain[start:end]).hexdigest() in hashes:
                    yield base + start, chain[start:end].decode()


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """``object_pairs_hook`` that rejects a key repeated in one object, at any depth."""
    keys = [key for key, _ in pairs]
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        raise ValueError(f"duplicate keys {repeated}")
    return dict(pairs)


def _excluded_names_outside_allowed_fields(path: str, text: str) -> Iterator[Finding]:
    """Excluded names in a JSON file other than in its allowed top-level field values."""
    rule = "names a file left out of the snapshot"
    allowed = EXCLUDED_NAME_ALLOWED[path]
    try:
        document = json.loads(text, object_pairs_hook=_unique_keys)
    except ValueError as error:
        yield Finding(path, 0, rule, f"allowed provenance file does not parse: {error}")
        return
    if not isinstance(document, dict):
        yield Finding(path, 0, rule, "allowed provenance file is not a JSON object")
        return
    for key, value in allowed.items():
        if document.get(key) != value:
            yield Finding(path, 0, rule, f"{key} is not the allowed value")
    # Decoded, so a ``\\u`` escape does not hide a name in another field.
    rest = json.dumps({k: v for k, v in document.items() if k not in allowed}, ensure_ascii=False)
    for name in EXCLUDED_NAMES:
        # The raw text must also spell the name only as often as the allowed values do: an
        # escaped allowed value makes room for no extra mention.
        expected = sum(value.count(name) for value in allowed.values())
        if name in rest or text.count(name) != expected:
            line = next((n for n, t in enumerate(text.splitlines(), start=1) if name in t), 0)
            yield Finding(path, line, rule, name)
            return


def scan_bytes(path: str, data: bytes) -> Iterator[Finding]:
    """Every finding in one file's content."""
    text_file = _is_text(data)
    allowed_lines = _allowed_lines(data) if text_file else set()
    for rule, pattern in BYTE_RULES.items():
        for match in pattern.finditer(data):
            line = _line_of(data, match.start())
            if line not in allowed_lines:
                text = match.group().decode("utf-8", "replace")
                yield Finding(path, line, rule, text)
    for offset, word in _internal_names(data):
        line = _line_of(data, offset)
        if line not in allowed_lines:
            yield Finding(path, line, _INTERNAL_NAME_RULE, word)
    if not text_file:
        return
    allowed = ALLOWED_REFS.get(path, set())
    text = data.decode("utf-8", "replace")
    if path in EXCLUDED_NAME_ALLOWED:
        yield from _excluded_names_outside_allowed_fields(path, text)
    for number, line in enumerate(text.splitlines(), start=1):
        if ALLOW_MARK in line:
            continue
        if path not in EXCLUDED_NAME_ALLOWED:
            for name in EXCLUDED_NAMES:
                if name in line:
                    yield Finding(path, number, "names a file left out of the snapshot", name)
                    break
        for match in _ISSUE_REF.finditer(line):
            before = line[: match.start()]
            if _GTJA_FACTOR.search(before):
                # Only inside the factor range; a larger number after GTJA191 is still an issue.
                if 1 <= int(match.group(1)) <= GTJA_FACTOR_COUNT:
                    continue
            elif _ASCII_WORD_END.search(before):
                repo = _GLUED_NAME.search(before).group()
                if repo.rsplit("/", 1)[-1].lower() not in _COMPACT_KINDS:
                    if repo.lower() in PUBLIC_REPOS:
                        continue
                    yield Finding(
                        path,
                        number,
                        "issue of a repository not in PUBLIC_REPOS",
                        line.strip()[:160],
                    )
                    continue
            elif _INTERNAL_PREFIX.search(before):
                continue
            if match.group() in allowed:
                continue
            yield Finding(path, number, "issue number without 'internal'", line.strip()[:160])


def scan_paths(paths: Iterable[str]) -> Iterator[Finding]:
    """Findings about which files are there at all, and about their names."""
    for path in paths:
        for rule, pattern in BYTE_RULES.items():
            for match in pattern.finditer(path.encode()):
                yield Finding(path, 0, f"{rule} in the file name", match.group().decode())
        for _, word in _internal_names(path.encode()):
            yield Finding(path, 0, f"{_INTERNAL_NAME_RULE} in the file name", word)
        if path.startswith(EXCLUDED):
            yield Finding(path, 0, "internal tree in the snapshot", path)
        if path.startswith(REMOVED):
            yield Finding(path, 0, "removed tree in the snapshot", path)


def scan_tree(root: Path, paths: Iterable[str]) -> list[Finding]:
    paths = sorted(paths)
    findings = list(scan_paths(paths))
    for path in paths:
        file = root / path
        if file.is_file() and not file.is_symlink():
            findings.extend(scan_bytes(path, file.read_bytes()))
    return findings


def scan_checkout(root: Path = REPO_ROOT) -> list[Finding]:
    """Scan what the snapshot would contain, read from the working tree."""
    return scan_tree(root, [p for p in tracked_files(root) if is_public(p)])


def build(out_dir: Path, ref: str = "HEAD", root: Path = REPO_ROOT) -> list[str]:
    """Write the public snapshot of ``ref`` into an empty ``out_dir``; return its files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty")
    archive = subprocess.run(
        ["git", "archive", "--format=tar", ref], cwd=root, check=True, capture_output=True
    ).stdout
    written = []
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        members = [m for m in tar.getmembers() if is_public(m.name + ("/" if m.isdir() else ""))]
        tar.extractall(out_dir, members=members, filter="data")
        written = sorted(m.name for m in members if m.isfile())
    return written


def _report(findings: list[Finding]) -> int:
    for finding in findings:
        print(finding)
    print(f"{len(findings)} finding(s)", file=sys.stderr)
    return 1 if findings else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scan", help="scan the files of this checkout that would be published")
    build_cmd = sub.add_parser("build", help="archive REF without the internal trees, then scan")
    build_cmd.add_argument("out_dir", type=Path)
    build_cmd.add_argument("--ref", default="HEAD")
    args = parser.parse_args(argv)

    if args.command == "scan":
        return _report(scan_checkout())
    files = build(args.out_dir, args.ref)
    code = _report(scan_tree(args.out_dir, files))
    print(f"{len(files)} files written to {args.out_dir}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
