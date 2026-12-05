"""The Chinese dataset catalog translates exactly the catalog's prose and nothing else."""

from __future__ import annotations

import re

import pytest

from data_connector.catalog import catalog_doc, load_catalog
from data_connector.catalog.catalog_doc import render_dataset_catalog_markdown
from data_connector.catalog.catalog_doc_zh import DATASET_TEXT_ZH, english_text_digest

LANGUAGES = ("en", "zh-CN")


def test_every_dataset_and_column_has_chinese_text_and_nothing_else() -> None:
    catalog = load_catalog()
    assert set(DATASET_TEXT_ZH) == set(catalog.names)
    for dataset in catalog.datasets:
        entry = DATASET_TEXT_ZH[dataset.name]
        assert set(entry["columns"]) == {column.name for column in dataset.columns}, dataset.name
        texts = [entry["title"], entry["description"], entry["coverage_note"]]
        texts.extend(entry["columns"].values())
        assert all(text.strip() for text in texts), dataset.name


def test_chinese_text_translates_the_current_english() -> None:
    """An English edit in datasets.yaml must come with a Chinese edit."""
    stale = {
        dataset.name: english_text_digest(dataset)
        for dataset in load_catalog().datasets
        if DATASET_TEXT_ZH[dataset.name]["en_digest"] != english_text_digest(dataset)
    }
    assert not stale, (
        "The English text of these datasets changed. Update their Chinese text in "
        f"catalog_doc_zh.py, then set en_digest to: {stale}"
    )


def _rows(rendered: str) -> list[list[str]]:
    return [
        [cell.strip() for cell in line.strip().strip("|").split(" | ")]
        for line in rendered.splitlines()
        if line.startswith(("| `", "| [`"))
    ]


def test_both_languages_carry_the_same_identifiers() -> None:
    """Only prose and yes/no differ; every value code reads is spelled the same."""
    yes_no = {"是": "yes", "否": "no"}
    en_rows = _rows(render_dataset_catalog_markdown(language="en"))
    zh_rows = _rows(render_dataset_catalog_markdown(language="zh-CN"))
    assert len(en_rows) == len(zh_rows)
    for en, zh in zip(en_rows, zh_rows, strict=True):
        zh = [yes_no.get(cell, cell) for cell in zh]
        if len(en) == 5:  # a column row: name, dtype, nullable, unit, description
            assert en[:4] == zh[:4]
        else:  # a dataset summary row or a source row
            assert en == zh


@pytest.mark.parametrize("language", LANGUAGES)
def test_dataset_links_point_at_their_headings(language: str) -> None:
    """GitHub keeps underscores in heading anchors, so `### daily_bar` is `#daily_bar`."""
    rendered = render_dataset_catalog_markdown(language=language)
    headings = set(re.findall(r"^### (\S+)$", rendered, flags=re.MULTILINE))
    anchors = re.findall(r"\]\(#([^)]+)\)", rendered)
    assert anchors
    assert set(anchors) <= headings


def test_each_language_starts_with_its_switch_line() -> None:
    assert render_dataset_catalog_markdown(language="en").startswith(
        "English | [简体中文](dataset_catalog.zh-CN.md)\n"
    )
    assert render_dataset_catalog_markdown(language="zh-CN").startswith(
        "[English](dataset_catalog.md) | 简体中文\n"
    )


def test_chinese_render_refuses_an_untranslated_column(monkeypatch) -> None:
    partial = {name: dict(entry) for name, entry in DATASET_TEXT_ZH.items()}
    partial["daily_bar"]["columns"] = {
        name: text
        for name, text in DATASET_TEXT_ZH["daily_bar"]["columns"].items()
        if name != "amount"
    }
    monkeypatch.setattr(catalog_doc, "DATASET_TEXT_ZH", partial)
    with pytest.raises(ValueError, match="daily_bar.amount"):
        render_dataset_catalog_markdown(language="zh-CN")
    render_dataset_catalog_markdown(language="en")


def test_unknown_language_is_rejected() -> None:
    with pytest.raises(ValueError, match="language"):
        render_dataset_catalog_markdown(language="fr")
