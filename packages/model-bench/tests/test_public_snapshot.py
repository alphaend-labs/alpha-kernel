"""The public snapshot carries nothing that must stay internal (internal #466).

``scripts/public_snapshot.py`` builds the public repository's commit from this one
and scans it. The same scan runs here over the checkout, so a private address, a
home directory, an internal artifact name or a bare issue number of this
repository fails a pull request instead of reaching the public repository.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from repo_env import REPO_ROOT

_SCRIPT = REPO_ROOT / "scripts/public_snapshot.py"
_spec = importlib.util.spec_from_file_location("public_snapshot", _SCRIPT)
snapshot = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = snapshot  # dataclasses look their module up there
_spec.loader.exec_module(snapshot)


def _rules(text: str, path: str = "docs/example.md") -> list[str]:
    return [finding.rule for finding in snapshot.scan_bytes(path, text.encode())]


_needs_git = pytest.mark.skipif(
    not (REPO_ROOT / ".git").exists(), reason="reads the file list from git"
)


@_needs_git
def test_the_checkout_holds_nothing_the_public_snapshot_must_not_carry() -> None:
    findings = snapshot.scan_checkout(REPO_ROOT)
    assert not findings, "\n".join(str(f) for f in findings)


@_needs_git
def test_only_the_guard_itself_marks_lines_as_allowed() -> None:
    # The mark exempts one line from the scan; anywhere else it would hide a leak.
    guard = {
        str(_SCRIPT.relative_to(REPO_ROOT)),
        str(Path(__file__).resolve().relative_to(REPO_ROOT)),
    }
    marked = {
        path
        for path in snapshot.tracked_files(REPO_ROOT)
        if snapshot.is_public(path)
        and (REPO_ROOT / path).is_file()
        and snapshot.ALLOW_MARK.encode() in (REPO_ROOT / path).read_bytes()
    }
    assert marked <= guard, sorted(marked - guard)


# Counterexamples are published with the guard: they must not be real references.
_FICTIONAL_REPOS = {"other-repo", "private-tool", "alpha-kernel-extra", "alpha-kernel"}
_FICTIONAL_FROM = 9000


@_needs_git
def test_allowed_lines_use_only_fictional_references() -> None:
    # The mark only skips the scan; the line is still published. So every exempted line
    # may hold made-up issue numbers (from 9000 on, or GTJA191 factor numbers), made-up
    # repository names and no internal name.
    offenders = []
    for path in snapshot.tracked_files(REPO_ROOT):
        if not snapshot.is_public(path) or not (REPO_ROOT / path).is_file():
            continue
        data = (REPO_ROOT / path).read_bytes()
        if snapshot.ALLOW_MARK.encode() not in data:
            continue
        for number, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            if snapshot.ALLOW_MARK not in line or "ALLOW_MARK =" in line:
                continue
            gtja = re.search(r"GTJA191 #|gtja191#|test_gtja191_factors", line)
            numbers = [int(n) for n in re.findall(r"#(\d+)", line)]
            if not gtja and any(n < _FICTIONAL_FROM for n in numbers):
                offenders.append(f"{path}:{number}: real-looking issue number")
            for repo in re.findall(r"alphaend-labs[/:]([\w.-]+)", line, re.IGNORECASE):
                if repo.lower().removesuffix(".git").split(".")[0] not in _FICTIONAL_REPOS:
                    offenders.append(f"{path}:{number}: repository {repo}")
            if list(snapshot._internal_names(line.encode())):
                offenders.append(f"{path}:{number}: internal name")
    assert not offenders, offenders


def test_the_mark_exempts_only_its_own_line() -> None:
    text = f"fixed in #9001  # {snapshot.ALLOW_MARK}\nfixed in #9002\n"  # public-snapshot: allow
    findings = list(snapshot.scan_bytes("docs/example.md", text.encode()))
    assert [f.line for f in findings] == [2]


@pytest.mark.parametrize(
    "text",
    [
        "see internal #466",
        "Internal issue #240 reconciliation",
        "internal PR #235",
        "the pre-internal-#449 name",
        "internal #309/internal #311",
        "According to pypa/pipenv#598",
        "an entity &#123; in HTML",
        "GTJA191 #182 is the one factor",
        "factor gtja191_182 or gtja191#182",
        "## Heading",
        "color: #fff",
        'color="#17becf"',
    ],
)
def test_internal_and_foreign_references_pass(text: str) -> None:
    assert _rules(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "fixed in #9001",  # public-snapshot: allow
        "(#9003)",  # public-snapshot: allow
        "the pre-#9004 name",  # public-snapshot: allow
        "Pre-#9005 reader",  # public-snapshot: allow
        "internal #9006/#9007/#9008",  # public-snapshot: allow
        "internal #9006、#9007",  # public-snapshot: allow
        "issue #9010 and #9011",  # public-snapshot: allow
        "fixed in PR#9001",  # public-snapshot: allow
        "see issue#9001",  # public-snapshot: allow
        "internal#9001",  # public-snapshot: allow
        "pypa/PR#9001",  # public-snapshot: allow
    ],
)
def test_bare_issue_numbers_are_caught(text: str) -> None:
    assert "issue number without 'internal'" in _rules(text)


@pytest.mark.parametrize(
    ("text", "caught"),
    [
        ("GTJA191 #1 opens the set", False),  # public-snapshot: allow
        ("GTJA191 #191 closes it", False),  # public-snapshot: allow
        ("gtja191_191", False),
        ("gtja191#191", False),  # public-snapshot: allow
        ("GTJA191 #192 is not a factor", True),  # public-snapshot: allow
        ("GTJA191 #9001 tracks the fix", True),  # public-snapshot: allow
        ("gtja191#9001", True),  # public-snapshot: allow
        ("GTJA191 #0", True),  # public-snapshot: allow
    ],
)
def test_gtja191_numbers_pass_only_inside_the_factor_range(text: str, caught: bool) -> None:
    assert ("issue number without 'internal'" in _rules(text)) is caught


@pytest.mark.parametrize(
    "text",
    [
        "此样本不证明开盘可得性或#9005因果执行",  # public-snapshot: allow
        "见#9005",  # public-snapshot: allow
        "#9005号问题",  # public-snapshot: allow
        "因果#9005",  # public-snapshot: allow
    ],
)
def test_numbers_next_to_chinese_text_are_caught(text: str) -> None:
    # In a str pattern CJK characters are word characters: neither ``\b`` after the
    # number nor an "is the previous character a letter" test may treat them as such.
    assert "issue number without 'internal'" in _rules(text)


@pytest.mark.parametrize(
    "text", ["见 internal #333因果执行", "参见pypa/pipenv#598的说明", "PyPA/Pipenv#598"]
)
def test_prefixed_and_cross_repo_numbers_next_to_chinese_text_pass(text: str) -> None:
    assert _rules(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "requires private-tool#9012 first",  # public-snapshot: allow
        "参见private-tool#9012的说明",  # public-snapshot: allow
        "see alphaend-labs/other-repo#9014",  # public-snapshot: allow
        "example/project#9013 is not listed yet",  # public-snapshot: allow
    ],
)
def test_issues_of_repositories_not_listed_as_public_are_caught(text: str) -> None:
    # The organisation's other repositories are private: such links neither open for
    # readers of the public repository nor keep those repositories unnamed.
    assert "issue of a repository not in PUBLIC_REPOS" in _rules(text)


@pytest.mark.parametrize(
    ("text", "caught"),
    [
        ("https://github.com/alphaend-labs/other-repo/issues/9014", True),  # public-snapshot: allow
        ("github.com/alphaend-labs/private-tool", True),  # public-snapshot: allow
        ("github.com/alphaend-labs/alpha-kernel-extra", True),  # public-snapshot: allow
        ("https://github.com/AlphaEnd-Labs/other-repo/issues/9014", True),  # public-snapshot: allow
        ("git@github.com:alphaend-labs/other-repo.git", True),  # public-snapshot: allow
        ("git@github.com:ALPHAEND-LABS/alpha-kernel-extra.git", True),  # public-snapshot: allow
        ("https://github.com/alphaend-labs/alpha-kernel.github.io", True),  # public-snapshot: allow
        ("https://github.com/alphaend-labs/alpha-kernel/issues/1", False),
        ("https://github.com/alphaend-labs/alpha-kernel.git", False),
        ("git@github.com:AlphaEnd-Labs/alpha-kernel.git", False),
        ("github.com/alphaend-labs/alpha-kernel)", False),
    ],
)
def test_links_into_private_repositories_are_caught(text: str, caught: bool) -> None:
    assert ("link into a private repository" in _rules(text)) is caught


def test_an_allowed_number_is_allowed_only_in_its_file() -> None:
    path = next(iter(snapshot.ALLOWED_REFS))
    number = next(iter(snapshot.ALLOWED_REFS[path]))
    assert _rules(f'"""{number}: the factor."""', path) == []
    assert _rules(f'"""{number}: the factor."""') != []


@pytest.mark.parametrize(
    ("text", "rule"),
    [
        ('host: "10.20.30.40"', "private network address"),  # public-snapshot: allow
        ("url: http://192.168.1.5:8123", "private network address"),  # public-snapshot: allow
        ("172.16.0.9", "private network address"),  # public-snapshot: allow
        ("/Users/alice/data", "personal home directory"),  # public-snapshot: allow
        ("/home/bob/.qlib", "personal home directory"),  # public-snapshot: allow
        (r"C:\Users\alice\project", "personal home directory"),  # public-snapshot: allow
        ("C:/Users/alice/project", "personal home directory"),  # public-snapshot: allow
        ('"C:\\\\Users\\\\alice"', "personal home directory"),  # public-snapshot: allow
        (r"d:\users\bob", "personal home directory"),  # public-snapshot: allow
    ],
)
def test_leaks_are_caught(text: str, rule: str) -> None:
    assert rule in _rules(text)


@pytest.mark.parametrize(
    "text",
    [
        'version = "10.4.0.35"',
        "nvidia_curand-10.4.0.35-py3-none-manylinux_2_27_x86_64.whl",
        "host: 192.0.2.1",
        "8.8.8.8",
        "/Users/CHANGE_ME/alphaend/data",
        "/Users/<you>/...",
        'r"/Users/|/home/|/shared/"',
        "/shared/stockbenchmark",
    ],
)
def test_versions_placeholders_and_documentation_addresses_pass(text: str) -> None:
    assert _rules(text) == []


def test_binary_files_are_scanned_for_leaks_but_not_for_issue_numbers() -> None:
    blob = b"PAR1\0\0metadata host=10.1.2.3 note #9001\0"  # public-snapshot: allow
    rules = [f.rule for f in snapshot.scan_bytes("x.parquet", blob)]
    assert rules == ["private network address"]


# The real internal names are kept only as hashes (scripts/public_snapshot.py); the
# matching is tested with made-up names hashed the same way.
_FICTIONAL_NAMES = ("zircon", "redwood-lab", "artifact77")


def _use_fictional_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        snapshot,
        "INTERNAL_NAME_HASHES",
        {
            length: frozenset(
                hashlib.sha256(name.encode()).hexdigest()
                for name in _FICTIONAL_NAMES
                if len(name) == length
            )
            for length in {len(name) for name in _FICTIONAL_NAMES}
        },
    )


@pytest.mark.parametrize(
    ("text", "caught"),
    [
        ("reads the zircon tables", True),
        ("python -m Zircon.main", True),
        ("ZIRCON_TABLES", True),
        ("~/redwood-lab/run", True),
        ("x_artifact77_factors.csv", True),
        ("exp-artifact77", True),
        # Glued to letters on either side, as the plain-text rule caught it before hashing.
        ("zirconbackup", True),
        ("artifact77backup", True),
        ("old-zircon-dump", True),
        ("xredwood-lab", True),
        ("artifact77_1", True),
        ("redwood alone, lab alone", False),
        ("redwood lab", False),
        # A name ending in a digit does not run on into a longer number.
        ("artifact770", False),
        ("artifact7712", False),
    ],
)
def test_internal_names_are_matched_by_hash(
    monkeypatch: pytest.MonkeyPatch, text: str, caught: bool
) -> None:
    _use_fictional_names(monkeypatch)
    assert ("internal path or artifact name" in _rules(text)) is caught


def test_internal_names_are_stored_only_as_hashes() -> None:
    assert snapshot.INTERNAL_NAME_HASHES
    for length, hashes in snapshot.INTERNAL_NAME_HASHES.items():
        assert isinstance(length, int) and length > 0 and hashes
        assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes)


def test_file_names_are_scanned_like_content(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_fictional_names(monkeypatch)
    paths = [
        "data/factors/exp_artifact77_factors.csv",
        "notes/redwood-lab/run.md",
        "dumps/zirconbackup.parquet",
        "logs/10.1.2.3.txt",  # public-snapshot: allow
        "data/factors/public_library.csv",
    ]
    rules = [(f.path, f.rule) for f in snapshot.scan_paths(paths)]
    assert rules == [
        (paths[0], "internal path or artifact name in the file name"),
        (paths[1], "internal path or artifact name in the file name"),
        (paths[2], "internal path or artifact name in the file name"),
        (paths[3], "private network address in the file name"),
    ]


def test_internal_and_removed_trees_may_not_be_in_the_snapshot() -> None:
    # An entry is a tree (trailing slash) or a single file; both must stay out.
    excluded = [entry + "x.yaml" if entry.endswith("/") else entry for entry in snapshot.EXCLUDED]
    paths = [
        *excluded,
        "packages/model-bench/src/model_bench/data_highfreq/__init__.py",
        "packages/model-bench/configs/experiment/daily.yaml",
    ]
    rules = [f.rule for f in snapshot.scan_paths(paths)]
    assert rules == [
        *["internal tree in the snapshot"] * len(excluded),
        "removed tree in the snapshot",
    ]


@_needs_git
def test_build_archives_the_ref_without_the_internal_trees(tmp_path: Path) -> None:
    head = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    written = snapshot.build(tmp_path / "snap", "HEAD", REPO_ROOT)
    assert written == sorted(p for p in head if snapshot.is_public(p))
    if any(not snapshot.is_public(p) for p in head):  # the overlay is here, not in public
        assert len(written) < len(head)
    for tree in snapshot.EXCLUDED:
        assert not (tmp_path / "snap" / tree).exists()
    assert (tmp_path / "snap/packages/model-bench/configs/README.md").is_file()


def test_public_files_may_not_name_an_excluded_file() -> None:
    assert snapshot.EXCLUDED_NAMES
    assert "internal" not in snapshot.EXCLUDED_NAMES
    for name in snapshot.EXCLUDED_NAMES:
        text = f"Regenerate with scripts/{name}.py.\n"
        assert "names a file left out of the snapshot" in _rules(text)
    assert _rules("configs/internal/ and docs/internal/ are left out\n") == []


def test_excluded_name_allowances_are_fixture_provenance_only() -> None:
    for path, fields in snapshot.EXCLUDED_NAME_ALLOWED.items():
        assert path.startswith("packages/model-bench/tests/fixtures/")
        assert path.endswith("/manifest.json")
        assert set(fields) == {"generator", "generation_command"}
        assert list(snapshot.scan_bytes(path, (REPO_ROOT / path).read_bytes())) == []


def _allowed_manifest(**extra: object) -> tuple[str, dict]:
    path, fields = next(iter(snapshot.EXCLUDED_NAME_ALLOWED.items()))
    return path, {"schema_version": "1.0.0", **fields, **extra}


def test_excluded_name_allowance_covers_only_the_two_fields() -> None:
    path, document = _allowed_manifest()
    generator = document["generator"]
    rule = "names a file left out of the snapshot"

    def rules(text: str) -> list[str]:
        return [f.rule for f in snapshot.scan_bytes(path, text.encode())]

    assert rules(json.dumps(document)) == []
    assert rules(json.dumps(document, indent=2)) == []
    # A third field naming the generator, in single-line JSON and pretty-printed.
    assert rule in rules(json.dumps({**document, "notes": f"see {generator}"}))
    assert rule in rules(json.dumps({**document, "notes": f"see {generator}"}, indent=2))
    # A nested mention, a changed allowed value, a duplicate key, not JSON at all.
    assert rule in rules(json.dumps({**document, "source": {"tool": generator}}))
    assert rule in rules(json.dumps({**document, "generator": generator + " --extra"}))
    single = json.dumps(document)
    assert rule in rules(single[:-1] + f', "generator": "{generator}"}}')
    assert rule in rules(f"generator: {generator}\n")
    # Reviewer's case: one character of the allowed value escaped (decoded value unchanged,
    # raw count still 2) and the extra mention behind a repeated key that a later one hides.
    escaped = generator.replace("build_", "\\u0062uild_", 1)
    command = document["generation_command"]
    sneaky = (
        f'{{"schema_version": "1.0.0", "generator": "{escaped}", '
        f'"generation_command": "{command}", '
        f'"notes": "see {generator}", "notes": "none"}}'
    )
    assert json.loads(sneaky)["generator"] == generator
    assert rule in rules(sneaky)
    # Repeated keys are rejected at any depth, and an escaped name in another field is decoded.
    assert rule in rules(single[:-1] + ', "meta": {"a": 1, "a": 2}}')
    assert rule in rules(json.dumps({**document, "notes": escaped}).replace("\\\\", "\\"))
    # Elsewhere the name is never allowed, even in the same two fields.
    assert rule in [f.rule for f in snapshot.scan_bytes("docs/x.json", single.encode())]
