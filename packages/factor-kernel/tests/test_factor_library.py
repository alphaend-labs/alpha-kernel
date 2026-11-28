from __future__ import annotations

from pathlib import Path

import pytest

from factor_kernel.config_tree import ConfigRootError
from factor_kernel.factors.library import default_factor_root, load_factor_library


def test_default_factor_root_lives_under_the_data_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_KERNEL_DATA_ROOT", "/mnt/data/")
    assert default_factor_root() == Path("/mnt/data/factors")
    monkeypatch.delenv("ALPHA_KERNEL_DATA_ROOT")
    with pytest.raises(ConfigRootError, match="ALPHA_KERNEL_DATA_ROOT"):
        default_factor_root()


def test_load_factor_library_reads_specs_and_metadata(tmp_path: Path) -> None:
    csv_path = tmp_path / "factors.csv"
    csv_path.write_text(
        "factor_name,factor_expression,Rank IC,notes\n"
        'FactorA,"TS_MEAN($close, 5)",0.12,hello\n'
        "FactorB,RANK($volume),-0.03,world\n",
        encoding="utf-8",
    )

    specs, report = load_factor_library(csv_path)

    assert [spec.factor_id for spec in specs] == ["factor_001", "factor_002"]
    assert specs[0].factor_name == "FactorA"
    assert specs[0].expression == "TS_MEAN($close, 5)"
    assert specs[0].source_row == 0
    assert specs[0].metadata["Rank IC"] == pytest.approx(0.12)
    assert specs[0].metadata["notes"] == "hello"
    assert report.num_input_rows == 2
    assert report.num_specs == 2
    assert report.optional_columns == ["Rank IC", "notes"]


def test_load_factor_library_rejects_missing_required_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("factor_name,description\nFactorA,missing expression\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required columns"):
        load_factor_library(csv_path)


def test_load_factor_library_rejects_empty_expression(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("factor_name,factor_expression\nFactorA,\n", encoding="utf-8")

    with pytest.raises(ValueError, match="empty factor_expression"):
        load_factor_library(csv_path)


def test_load_factor_library_errors_on_duplicate_expression_when_requested(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "dups.csv"
    csv_path.write_text(
        "factor_name,factor_expression\n"
        'FactorA,"TS_MEAN($close, 5)"\n'
        'FactorB,"TS_MEAN($close, 5)"\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate factor_expression"):
        load_factor_library(csv_path, duplicate_expression_policy="error")


def test_load_factor_library_deduplicates_expression_and_preserves_aliases(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "dups.csv"
    csv_path.write_text(
        "factor_name,factor_expression\n"
        'FactorA,"TS_MEAN($close, 5)"\n'
        'FactorB,"TS_MEAN($close, 5)"\n'
        "FactorC,RANK($volume)\n",
        encoding="utf-8",
    )

    specs, report = load_factor_library(csv_path, duplicate_expression_policy="dedup")

    assert len(specs) == 2
    assert report.num_input_rows == 3
    assert report.num_specs == 2
    assert report.deduplicated_rows == [1]
    assert report.duplicate_expression_groups[0]["rows"] == [0, 1]
    assert specs[0].metadata["aliases"] == [
        {"factor_name": "FactorA", "original_factor_name": "FactorA", "source_row": 0},
        {"factor_name": "FactorB", "original_factor_name": "FactorB", "source_row": 1},
    ]


def test_load_factor_library_keep_duplicate_expressions(tmp_path: Path) -> None:
    csv_path = tmp_path / "dups.csv"
    csv_path.write_text(
        "factor_name,factor_expression\n"
        'FactorA,"TS_MEAN($close, 5)"\n'
        'FactorB,"TS_MEAN($close, 5)"\n',
        encoding="utf-8",
    )

    specs, report = load_factor_library(csv_path, duplicate_expression_policy="keep")

    assert [spec.factor_id for spec in specs] == ["factor_001", "factor_002"]
    assert [spec.factor_name for spec in specs] == ["FactorA", "FactorB"]
    assert report.duplicate_expression_groups[0]["rows"] == [0, 1]
    assert report.deduplicated_rows == []


def test_load_factor_library_suffixes_duplicate_names(tmp_path: Path) -> None:
    csv_path = tmp_path / "name_dups.csv"
    csv_path.write_text(
        'factor_name,factor_expression\nFactorA,"TS_MEAN($close, 5)"\nFactorA,RANK($volume)\n',
        encoding="utf-8",
    )

    specs, report = load_factor_library(csv_path)

    assert [spec.factor_name for spec in specs] == ["FactorA", "FactorA__2"]
    assert report.duplicate_name_groups[0]["rows"] == [0, 1]


def test_load_factor_library_can_disable_shape_validation(tmp_path: Path) -> None:
    csv_path = tmp_path / "loose.csv"
    csv_path.write_text(
        "factor_name,factor_expression\nFactorA,custom_language_expr\n",
        encoding="utf-8",
    )

    specs, _ = load_factor_library(csv_path, validate_expression_shape=False)

    assert specs[0].expression == "custom_language_expr"
