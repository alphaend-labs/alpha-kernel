"""User-facing docs come in English and Simplified Chinese, and the two stay in step.

``X.md`` is the English version (what GitHub and PyPI show by default) and
``X.zh-CN.md`` the Chinese one. For every document in ``BILINGUAL`` that is not
``PENDING``:

1. both versions exist;
2. each starts with the language switch line pointing at the other;
3. headings match level by level (a section added on one side only fails);
4. fenced code blocks are identical, so commands, configs and runnable
   examples cannot drift between the languages;
5. relative links in the Chinese version point at the Chinese version of a
   document when one exists, and the English version never links to a
   Chinese one.

``PENDING`` lists the documents not translated yet. They must not have a
Chinese file: translating one means taking it off the list in the same PR.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from repo_env import REPO_ROOT

ENTRY_DOCS = (
    "README.md",
    "CONTRIBUTING.md",
    "docs/README.md",
    "specs/README.md",
    "packages/factor-kernel/README.md",
    "packages/data-connector/README.md",
    "packages/model-bench/README.md",
    "packages/model-bench/configs/README.md",
    "packages/model-bench/configs/local/README.md",
)

GUIDES = (
    # getting started and configuration
    "usage",
    "data_usage",
    "config_ablation",
    "model_default_configs",
    # models and data contracts
    "tabular_baselines",
    "cross_section_family",
    "multi_task_family",
    "checkpoint_trajectory_audit",
    "alphaloop_compatible_profile",
    "alphaloop_preprocessing_switches",
    "strict_oos_profile",
    # factors
    "factor_library",
    "factor_performance_api_v1",
    "factor_matrix_harness",
    "factor_neutralization",
    # backtest
    "portfolio_backtest_v1",
    "daily_independent_slippage",
    "portfolio_impact_capacity",
    "post_open_execution",
    "post_open_bundle",
)
REFERENCE = (
    "portfolio_backtest_v1_config_reference",
    "operator_semantic_mappings",
    "data_root_layout",
)
REPORTS = ("null_baselines",)
# Generated documents: both languages come from one renderer, and a drift test compares
# each with the renderer output.
GENERATED = ("operator_registry", "dataset_catalog")

USER_DOCS = (
    tuple(f"docs/guides/{name}.md" for name in GUIDES)
    + tuple(f"docs/reference/{name}.md" for name in REFERENCE)
    + tuple(f"docs/reports/{name}.md" for name in REPORTS)
    + tuple(f"docs/generated/{name}.md" for name in GENERATED)
)

# docs/internal/ is left out of the public repository (internal #461); its bilingual documents
# are checked only where the directory exists.
INTERNAL_DOCS = tuple(
    f"docs/internal/{name}.md"
    for name in (
        "factor_combination",
        "alpha150_itransformer_combination",
        "alpha150_lasso_combination",
        "alpha150_xgboost_combination",
    )
    if (REPO_ROOT / "docs/internal").is_dir()
)

BILINGUAL = ENTRY_DOCS + USER_DOCS + INTERNAL_DOCS

# Not translated yet. Empty: every listed document has both versions. A new document
# may be listed here while its translation is in progress.
PENDING: frozenset[str] = frozenset()

EN_LABEL = "English"
ZH_LABEL = "简体中文"

_FENCE = re.compile(r"^(```|~~~)")
_HEADING = re.compile(r"^(#{1,6})\s")
_LINK = re.compile(r"\]\(([^)\s]+)\)")


def zh_path(en: str) -> str:
    return en[: -len(".md")] + ".zh-CN.md"


# A package README.md is also its PyPI page, where relative links do not resolve, so it
# links to the repository by absolute URL (guarded by test_doc_links.py).
PACKAGE_READMES = tuple(
    doc for doc in ENTRY_DOCS if doc.startswith("packages/") and doc.count("/") == 2
)
REPOSITORY_BLOB = "https://github.com/alphaend-labs/alpha-kernel/blob/main/"


def switch_lines(en: str) -> tuple[str, str]:
    """The first line of the English and of the Chinese version."""
    en_name = Path(en).name
    zh_name = Path(zh_path(en)).name
    zh_target = REPOSITORY_BLOB + zh_path(en) if en in PACKAGE_READMES else zh_name
    return f"{EN_LABEL} | [{ZH_LABEL}]({zh_target})", f"[{EN_LABEL}]({en_name}) | {ZH_LABEL}"


def split_markdown(text: str) -> tuple[list[str], list[str]]:
    """Return (prose lines, code blocks); code blocks keep their fences."""
    prose: list[str] = []
    blocks: list[str] = []
    current: list[str] | None = None
    fence = ""
    for line in text.splitlines():
        if current is None:
            match = _FENCE.match(line)
            if match:
                fence = match.group(1)
                current = [line]
            else:
                prose.append(line)
        else:
            current.append(line)
            if line.strip() == fence:
                blocks.append("\n".join(current))
                current = None
    if current is not None:
        raise ValueError("unterminated code block")
    return prose, blocks


def heading_levels(text: str) -> list[int]:
    prose, _ = split_markdown(text)
    return [len(m.group(1)) for line in prose if (m := _HEADING.match(line))]


def relative_doc_links(text: str) -> list[str]:
    """Relative links to markdown files, without anchors."""
    prose, _ = split_markdown(text)
    links = []
    for line in prose:
        for target in _LINK.findall(line):
            if "://" in target or target.startswith(("#", "mailto:")):
                continue
            path = target.split("#", 1)[0]
            if path.endswith(".md"):
                links.append(path)
    return links


def _read(relative: str) -> str:
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


TRANSLATED = [doc for doc in BILINGUAL if doc not in PENDING]


def test_lists_point_at_real_documents() -> None:
    assert len(set(BILINGUAL)) == len(BILINGUAL)
    assert PENDING <= set(BILINGUAL)
    missing = [doc for doc in BILINGUAL if not (REPO_ROOT / doc).is_file()]
    assert not missing


def test_pending_documents_have_no_chinese_file_yet() -> None:
    stale = [doc for doc in sorted(PENDING) if (REPO_ROOT / zh_path(doc)).exists()]
    assert not stale, f"translated: take these off PENDING: {stale}"


def test_every_chinese_file_belongs_to_a_listed_document() -> None:
    listed = {zh_path(doc) for doc in BILINGUAL}
    orphans = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in REPO_ROOT.rglob("*.zh-CN.md")
        if ".venv" not in path.parts and path.relative_to(REPO_ROOT).as_posix() not in listed
    ]
    assert not orphans, f"add these to BILINGUAL or remove them: {orphans}"


@pytest.mark.parametrize("doc", TRANSLATED)
def test_both_versions_start_with_the_language_switch(doc: str) -> None:
    en_line, zh_line = switch_lines(doc)
    assert _read(doc).splitlines()[0] == en_line
    assert _read(zh_path(doc)).splitlines()[0] == zh_line


@pytest.mark.parametrize("doc", TRANSLATED)
def test_headings_match(doc: str) -> None:
    assert heading_levels(_read(doc)) == heading_levels(_read(zh_path(doc)))


@pytest.mark.parametrize("doc", TRANSLATED)
def test_code_blocks_are_identical(doc: str) -> None:
    _, en_blocks = split_markdown(_read(doc))
    _, zh_blocks = split_markdown(_read(zh_path(doc)))
    assert en_blocks == zh_blocks


@pytest.mark.parametrize("doc", TRANSLATED)
def test_links_stay_in_their_language(doc: str) -> None:
    base = (REPO_ROOT / doc).parent
    for link in relative_doc_links(_read(doc))[1:]:  # [0] is the switch line
        assert not link.endswith(".zh-CN.md"), f"{doc} links to Chinese {link}"
        assert (base / link).exists(), f"{doc}: broken link {link}"
    for link in relative_doc_links(_read(zh_path(doc))):
        target = (base / link).resolve()
        if link == Path(doc).name:  # the switch line
            continue
        assert target.exists(), f"{zh_path(doc)}: broken link {link}"
        if link.endswith(".zh-CN.md"):
            continue
        chinese = target.with_name(target.name[: -len(".md")] + ".zh-CN.md")
        assert not chinese.exists(), f"{zh_path(doc)} should link to {chinese.name}"


def test_checks_catch_drift() -> None:
    en = "English | [简体中文](X.zh-CN.md)\n\n# T\n\n## A\n\n```bash\nrun\n```\n"
    zh = "[English](X.md) | 简体中文\n\n# T\n\n```bash\nrun --x\n```\n"
    assert heading_levels(en) == [1, 2]
    assert heading_levels(zh) == [1]
    assert split_markdown(en)[1] != split_markdown(zh)[1]
    assert heading_levels("```\n# not a heading\n```\n") == []
    assert relative_doc_links("[a](b.md#x) [c](https://e/f.md) [d](#g) [h](i.zh-CN.md)") == [
        "b.md",
        "i.zh-CN.md",
    ]
    assert switch_lines("docs/README.md") == (
        "English | [简体中文](README.zh-CN.md)",
        "[English](README.md) | 简体中文",
    )
