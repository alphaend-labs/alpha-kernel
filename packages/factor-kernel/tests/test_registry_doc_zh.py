"""The Chinese operator registry table covers exactly the registry's operators."""

from __future__ import annotations

import pytest

from factor_kernel.factors.expr import registry_doc
from factor_kernel.factors.expr.operators import DEFAULT_OPERATOR_REGISTRY
from factor_kernel.factors.expr.registry_doc import render_operator_registry_markdown
from factor_kernel.factors.expr.registry_doc_zh import OPERATOR_DESCRIPTIONS_ZH


def _registry_names() -> set[str]:
    return {name for name, _ in DEFAULT_OPERATOR_REGISTRY.items()}


def test_every_operator_has_a_chinese_description_and_no_other_names() -> None:
    names = _registry_names()
    missing = sorted(names - OPERATOR_DESCRIPTIONS_ZH.keys())
    stale = sorted(OPERATOR_DESCRIPTIONS_ZH.keys() - names)
    assert not missing, f"add Chinese descriptions to registry_doc_zh.py: {missing}"
    assert not stale, f"remove descriptions of operators no longer registered: {stale}"
    empty = sorted(name for name, text in OPERATOR_DESCRIPTIONS_ZH.items() if not text.strip())
    assert not empty


def _table_rows(rendered: str) -> list[list[str]]:
    return [
        [cell.strip() for cell in line.strip("|").split(" | ")]
        for line in rendered.splitlines()
        if line.startswith("| `")
    ]


def test_both_languages_carry_the_same_cells_except_the_description() -> None:
    en_rows = _table_rows(render_operator_registry_markdown("en"))
    zh_rows = _table_rows(render_operator_registry_markdown("zh-CN"))
    assert len(en_rows) == len(zh_rows) == len(_registry_names())
    assert [row[:-1] for row in en_rows] == [row[:-1] for row in zh_rows]
    assert [row[-1] for row in zh_rows] == [
        OPERATOR_DESCRIPTIONS_ZH[row[0].strip("`")] for row in en_rows
    ]


def test_each_language_starts_with_its_switch_line() -> None:
    assert render_operator_registry_markdown("en").startswith(
        "English | [简体中文](operator_registry.zh-CN.md)\n"
    )
    assert render_operator_registry_markdown("zh-CN").startswith(
        "[English](operator_registry.md) | 简体中文\n"
    )


def test_chinese_render_refuses_an_untranslated_operator(monkeypatch) -> None:
    partial = dict(OPERATOR_DESCRIPTIONS_ZH)
    partial.pop("ABS")
    monkeypatch.setattr(registry_doc, "OPERATOR_DESCRIPTIONS_ZH", partial)
    with pytest.raises(ValueError, match="ABS"):
        render_operator_registry_markdown("zh-CN")
    render_operator_registry_markdown("en")


def test_unknown_language_is_rejected() -> None:
    with pytest.raises(ValueError, match="language"):
        render_operator_registry_markdown("fr")
