from __future__ import annotations

import json
from pathlib import Path

import pytest

from factor_kernel.artifact_schemas import BUNDLE_SCHEMA, FACTOR_SCHEMA, load_schema
from factor_kernel.data import factor_library as fl
from factor_kernel.factors import source_profile_declaration
from repo_env import REPO_ROOT, config_file


def _sample_raw_factors() -> list[dict[str, object]]:
    return [
        {
            "factor_id": "demo_001",
            "qlib_name": "DemoA",
            "expression": " RANK( TS_MEAN($close, 5) ) ",
        },
        {
            "factor_id": "demo_002",
            "qlib_name": "DemoB",
            "expression": "CUSTOM_OP($foo, 2)",
        },
        {
            "factor_id": "demo_003",
            "qlib_name": "DemoDup",
            "expression": "RANK(TS_MEAN($close,5))",
        },
    ]


def test_normalize_factor_definitions_preserves_raw_and_static_metadata() -> None:
    factors = fl.normalize_factor_definitions(
        _sample_raw_factors()[:2],
        bundle_id="demo.bundle",
        factor_set="demo",
        source="unit",
    )

    assert factors[0]["raw_expression"] == " RANK( TS_MEAN($close, 5) ) "
    assert factors[0]["canonical_expression"] == "RANK(TS_MEAN($close,5))"
    assert factors[0]["required_fields"] == ["close"]
    assert factors[0]["required_operators"] == ["RANK", "TS_MEAN"]
    assert factors[0]["parser_status"] == "supported"
    assert factors[0]["compute_status"] == "not_built"
    assert factors[0]["expression_hash"]
    assert factors[1]["parser_status"] == "unsupported_field"
    assert factors[1]["unsupported_reason"] == "unsupported_fields:foo"


def test_normalize_factor_definitions_preserves_gtja_source_name() -> None:
    factors = fl.normalize_factor_definitions(
        [
            {
                "factor_id": "gtja191_001",
                "factor_name": "gtja191_001",
                "gtja_name": "gtjaAlpha1",
                "expression_lang": "dolphindb",
                "expression": "SMA(CLOSE,5,2)",
            }
        ],
        bundle_id="gtja.gtja191",
        factor_set="gtja191",
        source="gtja",
    )

    assert factors[0]["factor_name"] == "gtjaAlpha1"


def test_canonicalize_expression_handles_empty_whitespace_and_operator_spacing() -> None:
    assert fl.canonicalize_expression(None) is None
    assert fl.canonicalize_expression("") == ""
    assert fl.canonicalize_expression("  RANK ( $close + $open )  ") == "RANK($close+$open)"
    assert fl.canonicalize_expression("IF($close >= $open, 1, -1)") == "IF($close>=$open,1,-1)"


def test_extract_required_fields_normalizes_aliases_and_reports_unsupported_fields() -> None:
    fields, unsupported = fl.extract_required_fields(
        "RANK($Vol) + TS_MEAN(indclass, 5) + $foo + $BAR"
    )

    assert fields == ["industry", "volume"]
    assert unsupported == ["bar", "foo"]


def test_extract_required_fields_rejects_unregistered_aliases() -> None:
    fields, unsupported = fl.extract_required_fields("$close + $hml + $smb")

    assert fields == ["close", "hml", "smb"]
    assert unsupported == ["hml", "smb"]


def test_non_canonical_sources_are_pending_translation() -> None:
    factors = fl.normalize_factor_definitions(
        [
            {
                "factor_id": "wq101_001",
                "wq_name": "WQAlpha1",
                "expression_lang": "dolphindb",
                "expression": "def WQAlpha1(close){return rowRank(mimax(close, 2))}",
            },
            {
                "factor_id": "talib_001",
                "talib_name": "SMA",
                "expression_lang": "talib",
                "expression": "talib.SMA(..., output='real')",
            },
        ],
        bundle_id="external.bundle",
        factor_set="external",
        source="unit",
    )

    assert [factor["parser_status"] for factor in factors] == [
        "pending_translation",
        "pending_translation",
    ]
    assert [factor["canonical_expression"] for factor in factors] == [None, None]
    assert [factor["required_operators"] for factor in factors] == [[], []]
    assert [factor["required_fields"] for factor in factors] == [[], []]
    assert [factor["unsupported_reason"] for factor in factors] == [
        "pending_translation:dolphindb",
        "pending_translation:talib",
    ]

    operator_report = fl.build_operator_coverage(bundle_id="external.bundle", factors=factors)

    assert operator_report["supported_factors"] == 0
    assert operator_report["pending_translation_factors"] == 2
    assert operator_report["operator_frequency"] == {}


def test_coverage_and_validation_report_duplicates() -> None:
    factors = fl.normalize_factor_definitions(
        _sample_raw_factors(),
        bundle_id="demo.bundle",
        factor_set="demo",
        source="unit",
    )

    operator_report = fl.build_operator_coverage(bundle_id="demo.bundle", factors=factors)
    field_report = fl.build_field_coverage(bundle_id="demo.bundle", factors=factors)
    validation = fl.validate_factor_bundle(factors, expected_count=3)

    assert operator_report["operator_frequency"]["RANK"] == 2
    assert operator_report["unknown_operators"] == {"CUSTOM_OP": 1}
    assert field_report["field_frequency"] == {"close": 2}
    assert field_report["unsupported_fields"] == ["foo"]
    assert validation["duplicate_canonical_expressions"] == ["RANK(TS_MEAN($close,5))"]
    assert validation["duplicate_expression_hashes"]


def test_validate_factor_bundle_marks_individual_invalid_factors() -> None:
    factors = fl.normalize_factor_definitions(
        _sample_raw_factors()[:2],
        bundle_id="demo.bundle",
        factor_set="demo",
        source="unit",
    )
    factors[0]["source"] = None
    factors[1]["required_fields"] = "close"

    validation = fl.validate_factor_bundle(factors, expected_count=2)

    assert validation["valid"] is False
    assert factors[0]["validation_status"] == "invalid"
    assert factors[1]["validation_status"] == "invalid"
    assert {issue["type"] for issue in validation["issues"]} >= {
        "missing_required",
        "invalid_list",
    }


def test_sync_public_factor_bundle_writes_bundle_contract(tmp_path: Path, monkeypatch) -> None:
    def fake_extract(factor_set: str, config: dict[str, object]):
        assert factor_set == "alpha158"
        return _sample_raw_factors()[:1], {
            "source": "qlib",
            "factor_set": "alpha158",
            "num_factors": 1,
        }

    monkeypatch.setattr(fl, "_extract_factor_definitions", fake_extract)
    result = fl.sync_public_factor_bundle(
        factor_set="alpha158",
        config={"factor_library": {"root_dir": str(tmp_path / "factor_library")}},
    )

    paths = fl.bundle_paths(tmp_path / "factor_library", "alpha158")
    assert paths["factors_path"].is_file()
    assert paths["bundle_meta_path"].is_file()
    assert paths["operator_coverage_path"].is_file()
    assert paths["field_coverage_path"].is_file()
    assert paths["panels_dir"].is_dir()
    assert Path(result["registry_path"]).is_file()

    factors, meta = fl.load_factor_definitions(tmp_path / "factor_library", "alpha158")
    assert factors[0]["bundle_id"] == "qlib.alpha158"
    assert factors[0]["raw_expression"]
    assert factors[0]["canonical_expression"]
    assert meta["panel_status"] == "not_built"
    assert result["operator_coverage"]["execution_status_counts"] == {"ready": 1}

    registry = fl.build_global_registry(tmp_path / "factor_library")
    assert registry["bundles"] == [
        {
            "bundle_id": "qlib.alpha158",
            "path": "public/alpha158",
            "factor_count": 1,
            "formula_status": "ready",
            "panel_status": "not_built",
            "validation_status": "schema_valid",
            "frequency": "daily",
            "source": "qlib",
            "updated_at": meta["updated_at"],
        }
    ]


def test_sync_talib_bundle_formula_status_not_applicable(tmp_path: Path, monkeypatch) -> None:
    """TA-Lib sets are backend-owned: canonical readiness does not apply (internal PR #293 follow-up)."""

    def fake_extract(factor_set: str, config: dict[str, object]):
        assert factor_set == "talib"
        return (
            [
                {
                    "factor_id": "talib_001",
                    "talib_name": "SMA",
                    "expression_lang": "talib",
                    "expression": "talib.SMA(..., output='real')",
                }
            ],
            {
                "source": "talib",
                "factor_set": "talib",
                "expression_lang": "talib",
                "num_factors": 1,
            },
        )

    monkeypatch.setattr(fl, "_extract_factor_definitions", fake_extract)
    result = fl.sync_public_factor_bundle(
        factor_set="talib",
        config={"factor_library": {"root_dir": str(tmp_path / "factor_library")}},
    )

    factors, meta = fl.load_factor_definitions(tmp_path / "factor_library", "talib")
    assert meta["formula_status"] == "not_applicable"
    assert [factor["execution_status"] for factor in factors] == ["blocked"]
    assert factors[0]["execution_reason_code"] == "pending_translation:talib"
    assert result["operator_coverage"]["execution_status_counts"] == {"blocked": 1}

    registry = fl.build_global_registry(tmp_path / "factor_library")
    assert registry["bundles"][0]["formula_status"] == "not_applicable"


@pytest.mark.parametrize("factor_set", ["wq101", "gtja191"])
def test_external_source_normalization_leaves_only_semantic_or_data_blockers(
    tmp_path: Path,
    factor_set: str,
) -> None:
    result = fl.sync_public_factor_bundle(
        factor_set=factor_set,
        config={"factor_library": {"root_dir": str(tmp_path / "factor_library")}},
    )

    coverage = result["operator_coverage"]
    assert set(coverage["execution_status_counts"]) <= {"ready", "blocked"}
    assert not {"parse_error", "invalid_operator_argument"} & set(
        coverage["execution_reason_counts"]
    )


def test_bundle_formula_status_uses_execution_plan_readiness() -> None:
    factors = fl.normalize_factor_definitions(
        [
            {"factor_id": "demo_001", "expression": "$close"},
            {"factor_id": "demo_002", "expression": "TS_MEAN($close, 1.5)"},
        ],
        bundle_id="demo.bundle",
        factor_set="demo",
        source="unit",
    )

    assert fl._bundle_formula_status(factors) == "partial"
    assert [factor["execution_status"] for factor in factors] == ["ready", "blocked"]
    assert fl.build_operator_coverage(bundle_id="demo.bundle", factors=factors)[
        "supported_factor_ids"
    ] == ["demo_001"]


def test_execution_readiness_blocks_unregistered_fields() -> None:
    """Unregistered data fields must never be reported ready (internal PR #293 review)."""
    factors = fl.normalize_factor_definitions(
        [
            {"factor_id": "demo_001", "expression": "$close"},
            {"factor_id": "demo_002", "expression": "$hml + $close"},
        ],
        bundle_id="demo.bundle",
        factor_set="demo",
        source="unit",
    )

    assert factors[1]["parser_status"] == "unsupported_field"
    assert fl._bundle_formula_status(factors) == "partial"
    assert [(f["execution_status"], f["execution_reason_code"]) for f in factors] == [
        ("ready", None),
        ("blocked", "unsupported_field"),
    ]

    coverage = fl.build_operator_coverage(bundle_id="demo.bundle", factors=factors)
    assert coverage["supported_factor_ids"] == ["demo_001"]
    assert coverage["execution_status_counts"] == {"blocked": 1, "ready": 1}
    assert coverage["execution_reason_counts"] == {"unsupported_field": 1}

    field_report = fl.build_field_coverage(bundle_id="demo.bundle", factors=factors)
    assert field_report["supported_fields"] == ["close"]
    assert field_report["unsupported_fields"] == ["hml"]


def test_load_factor_definitions_verifies_bundle_source_profile(tmp_path: Path) -> None:
    root = tmp_path / "factor_library"
    paths = fl.bundle_paths(root, "alphaloop")
    paths["bundle_dir"].mkdir(parents=True)
    paths["factors_path"].write_text(
        json.dumps({"factors": [{"factor_id": "demo", "raw_expression": "STD($close)"}]}),
        encoding="utf-8",
    )
    paths["bundle_meta_path"].write_text(
        json.dumps(
            {
                "bundle_id": "alphaloop.demo",
                "expression_language": "canonical",
                "source_profile": source_profile_declaration("gtja191_dolphindb_v1").to_dict(),
            }
        ),
        encoding="utf-8",
    )

    _, meta = fl.load_factor_definitions(root, "alphaloop")

    assert meta["source_profile"] == source_profile_declaration("gtja191_dolphindb_v1").to_dict()


def test_prepare_cli_delegates_to_existing_factor_library_sync(monkeypatch) -> None:
    from factor_kernel.factors.library import prepare

    calls: list[tuple[str, list[str] | None]] = []

    def fake_sync(config_path: str, *, factor_sets: list[str] | None = None):
        calls.append((config_path, factor_sets))
        return {
            "library_root": "/tmp/factor_library",
            "bundles": [],
            "registry_path": "/tmp/factor_library/registry.json",
            "report_path": "/tmp/factor_library/reports/sync.json",
        }

    monkeypatch.setattr(prepare, "run_factor_library_sync", fake_sync)
    summary = prepare.run_prepare_cli(
        [
            "--config",
            "configs/factors/factor_library_config.yaml",
            "--stage",
            "validate",
            "--bundle",
            "wq101",
        ]
    )

    assert calls == [("configs/factors/factor_library_config.yaml", ["wq101"])]
    assert summary["stage"] == "validate"


def test_factor_library_config_and_schema_assets_exist() -> None:

    import yaml

    from factor_kernel.registry import registry_path

    config = yaml.safe_load(Path(config_file("factors/factor_library_config.yaml")).read_text())
    operator_registry = yaml.safe_load(registry_path("operator_registry.yaml").read_text())
    field_registry = yaml.safe_load(registry_path("field_registry.yaml").read_text())
    factor_schema = load_schema(FACTOR_SCHEMA)
    bundle_schema = load_schema(BUNDLE_SCHEMA)

    assert "factor_library" in config
    # The registries ship inside factor-kernel (registry_path()); a config key
    # naming a source path would only be a second, cwd-relative copy (internal #435).
    assert not {"operator_registry_path", "field_registry_path"} & set(config["factor_library"])
    assert operator_registry["source_of_truth"] == (
        "factor_kernel.factors.expr.operators.DEFAULT_OPERATOR_REGISTRY"
    )
    assert operator_registry["materialization"] == "runtime_only"
    assert operator_registry["operators"] == []
    assert {item["name"] for item in field_registry["fields"]} >= {"close", "volume", "industry"}
    assert "raw_expression" in factor_schema["properties"]
    assert "canonical_expression" in factor_schema["properties"]
    assert "panel_status" in bundle_schema["properties"]
    assert (REPO_ROOT / "docs/guides/factor_library.md").is_file()
    assert (REPO_ROOT / "docs/generated/operator_registry.md").is_file()
    assert (REPO_ROOT / "docs/generated/operator_registry.zh-CN.md").is_file()


@pytest.mark.spec("SPEC-0005")
@pytest.mark.parametrize(
    ("language", "file_name", "constraints_header"),
    [
        ("en", "operator_registry.md", "| Constraints |"),
        ("zh-CN", "operator_registry.zh-CN.md", "| 约束 |"),
    ],
)
def test_generated_operator_registry_doc_is_up_to_date(
    language: str, file_name: str, constraints_header: str
) -> None:
    """Each checked-in doc must equal the renderer output (regenerate via
    scripts/build_operator_registry_doc.py), so it cannot silently drift from the
    Python registry that is now the single source of truth."""
    from factor_kernel.factors.expr.registry_doc import render_operator_registry_markdown

    doc_path = REPO_ROOT / "docs/generated" / file_name
    rendered = render_operator_registry_markdown(language)
    assert doc_path.read_text(encoding="utf-8") == rendered
    assert constraints_header in rendered
    rows = {
        line.split(" | ", 1)[0]: line for line in rendered.splitlines() if line.startswith("| `")
    }
    assert "`window >= 3`" in rows["| `TS_SKEW`"]
    assert "`window >= 4`" in rows["| `TS_KURT`"]
