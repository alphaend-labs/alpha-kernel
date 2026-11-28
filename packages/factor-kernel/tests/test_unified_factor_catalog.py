from __future__ import annotations

import json
from pathlib import Path

from factor_kernel.data import factor_library as fl
from factor_kernel.data.unified_factor_catalog import (
    PUBLIC_FACTOR_SETS,
    build_unified_factor_catalog,
    normalize_public_factor,
    source_factor_record,
)


def test_normalize_qlib_definition_extracts_fields_window_and_output() -> None:
    factor = normalize_public_factor(
        {
            "factor_id": "alpha158_014",
            "qlib_name": "ROC5",
            "expression": "Ref($close, 5)/$close",
            "index": 14,
        },
        factor_set="alpha158",
        bundle_id="qlib.alpha158",
    )

    assert factor["factor_name"] == "Alpha158.ROC5"
    assert factor["input_fields"] == ["close"]
    assert factor["time_windows"] == [{"parameter": "Ref.arg2", "value": 5, "unit": "trading_days"}]
    assert factor["output"]["column"] == "alpha158_014"
    assert factor["output"]["source_column"] == "ROC5"
    assert factor["canonical_formula"] == "DELAY($close, 5)/$close"
    assert factor["canonical_formula_language"] == "alphaend_formula/v1"
    assert factor["missing_value_policy"] == "canonical_daily_v1"
    assert factor["static_executability"]["classification"] == "direct_executable"


def test_normalize_worldquant_definition_preserves_formula_and_dependencies() -> None:
    factor = normalize_public_factor(
        {
            "factor_id": "wq101_001",
            "wq_name": "WQAlpha1",
            "paper_formula": "rank(Ts_ArgMax(close, 5))",
            "expression": "def WQAlpha1(close){ return rowRank(mimax(close, 5)); }",
            "parameters": ["close", "vol", "indclass", "cap"],
            "requires_industry": True,
            "requires_cap": True,
        },
        factor_set="wq101",
        bundle_id="worldquant.wq101",
    )

    assert factor["source"] == "WorldQuant Alpha101"
    assert factor["formula"] == "rank(Ts_ArgMax(close, 5))"
    assert factor["input_fields"] == ["close", "industry", "market_cap", "volume"]
    assert factor["availability"]["implementation"] == "translation_required"


def test_normalize_talib_multi_output_selects_one_explicit_column() -> None:
    item = {
        "factor_id": "talib_001",
        "talib_name": "BBANDS",
        "output_name": "upperband",
        "expression": "talib.BBANDS(..., output='upperband')",
        "input_names": {"price": "close"},
        "parameters": {"timeperiod": 5, "nbdevup": 2.0},
    }
    factor = normalize_public_factor(
        item,
        factor_set="talib",
        bundle_id="talib.talib",
        talib_outputs={"BBANDS": ["upperband", "middleband", "lowerband"]},
    )

    assert factor["factor_name"] == "TA-Lib.BBANDS.upperband"
    assert factor["output"] == {
        "column": "talib_001",
        "source_column": "upperband",
        "selector": "BBANDS.upperband",
        "is_multi_output": True,
        "sibling_outputs": ["upperband", "middleband", "lowerband"],
    }
    assert factor["time_windows"] == [
        {"parameter": "timeperiod", "value": 5, "unit": "trading_days"}
    ]


def test_build_catalog_reads_all_five_source_families(tmp_path: Path) -> None:
    records = {
        "alpha158": [{"factor_id": "a158", "qlib_name": "A", "expression": "$close"}],
        "alpha360": [{"factor_id": "a360", "qlib_name": "B", "expression": "$open"}],
        "wq101": [
            {
                "factor_id": "wq",
                "wq_name": "WQAlpha1",
                "paper_formula": "rank(close)",
                "expression": "def WQAlpha1(close){return rowRank(close);}",
                "parameters": ["close"],
            }
        ],
        "gtja191": [
            {
                "factor_id": "gtja",
                "gtja_name": "gtjaAlpha1",
                "paper_formula": "RANK(CLOSE)",
                "expression": "def gtjaAlpha1(close){return rowRank(close);}",
                "parameters": ["close"],
                "implemented": True,
            }
        ],
        "talib": [
            {
                "factor_id": "ta1",
                "talib_name": "BBANDS",
                "output_name": "upperband",
                "expression": "talib.BBANDS(..., output='upperband')",
                "input_names": {"price": "close"},
                "parameters": {"timeperiod": 5},
            },
            {
                "factor_id": "ta2",
                "talib_name": "BBANDS",
                "output_name": "lowerband",
                "expression": "talib.BBANDS(..., output='lowerband')",
                "input_names": {"price": "close"},
                "parameters": {"timeperiod": 5},
            },
        ],
    }
    for factor_set, factors in records.items():
        bundle_dir = tmp_path / "public" / factor_set
        bundle_dir.mkdir(parents=True)
        (bundle_dir / "factors.json").write_text(
            json.dumps(
                {"bundle_id": f"source.{factor_set}", "factor_set": factor_set, "factors": factors}
            ),
            encoding="utf-8",
        )
        (bundle_dir / "bundle.json").write_text(
            json.dumps({"bundle_id": f"source.{factor_set}"}), encoding="utf-8"
        )

    output = tmp_path / "unified.json"
    catalog = build_unified_factor_catalog(tmp_path, output_path=output)

    assert catalog["factor_count"] == 5
    assert catalog["source_record_count"] == 6
    assert catalog["canonical_formula_language"] == "alphaend_formula/v1"
    assert catalog["schema_version"] == "2.0.0"
    assert sum(catalog["static_executability_summary"]["counts"].values()) == 5
    assert catalog["formula_deduplication_summary"]["duplicate_group_count"] == 1
    assert catalog["formula_deduplication_summary"]["removed_duplicate_count"] == 1
    assert "canonical_daily_v1" in catalog["missing_value_policies"]
    assert catalog["validation"]["valid"] is True
    assert catalog["validation"]["source_counts"] == {
        "alpha158": 1,
        "alpha360": 1,
        "wq101": 1,
        "gtja191": 1,
        "talib": 2,
    }
    assert catalog["validation"]["primary_source_counts"] == {
        "alpha158": 1,
        "alpha360": 1,
        "wq101": 1,
        "gtja191": 0,
        "talib": 2,
    }
    wq_primary = next(factor for factor in catalog["factors"] if factor["factor_id"] == "wq")
    assert [
        mapping["factor_id"] for mapping in wq_primary["formula_deduplication"]["source_mappings"]
    ] == ["wq", "gtja"]
    assert output.is_file()


def test_source_factor_record_lifts_sync_metadata_and_keeps_legacy_records() -> None:
    legacy = {"factor_id": "a", "qlib_name": "A", "expression": "$close"}
    assert source_factor_record(legacy) is legacy

    synced = {
        "factor_id": "a",
        "factor_name": "A",
        "raw_expression": "$close",
        "canonical_expression": "CLOSE",
        "metadata": {"qlib_name": "A", "factor_id": "shadowed"},
    }
    record = source_factor_record(synced)
    assert record["expression"] == "$close"
    unimplemented = source_factor_record(
        {"factor_id": "g", "raw_expression": "PAPER(x)", "metadata": {"implemented": False}}
    )
    assert not unimplemented.get("expression")
    assert record["qlib_name"] == "A"
    assert record["factor_id"] == "a"
    assert "metadata" not in record
    assert "metadata" in synced


def test_build_catalog_reads_freshly_synced_public_bundles(tmp_path: Path) -> None:
    """Internal issue #394: the builder must consume what ``sync_public_factor_bundle`` writes."""
    config = {"factor_library": {"root_dir": str(tmp_path)}}
    synced = {
        factor_set: fl.sync_public_factor_bundle(factor_set=factor_set, config=config)
        for factor_set in PUBLIC_FACTOR_SETS
    }
    first = json.loads((tmp_path / "public" / "alpha158" / "factors.json").read_text())
    assert "expression" not in first["factors"][0]

    catalog = build_unified_factor_catalog(tmp_path)

    assert catalog["validation"]["valid"] is True
    assert catalog["source_record_count"] == sum(
        int(result["num_factors"]) for result in synced.values()
    )
    assert all(factor["formula"] and factor["canonical_formula"] for factor in catalog["factors"])
    by_selector = {factor["output"]["selector"]: factor for factor in catalog["factors"]}
    assert by_selector["KMID"]["formula"] == "($close-$open)/$open"
    assert by_selector["KMID"]["input_fields"] == ["close", "open"]
    bbands = by_selector["BBANDS.upperband"]["output"]
    assert bbands["is_multi_output"] is True
    assert bbands["sibling_outputs"] == ["upperband", "middleband", "lowerband"]

    # GTJA191 #182 used to be the one source-unimplemented factor (its block was
    # truncated in our copy of gtja191Alpha.dos); restored, it is an ordinary
    # DolphinDB implementation. The paper-text fallback for genuinely
    # unimplemented records is covered by the source_factor_record unit test.
    by_id = {factor["factor_id"]: factor for factor in catalog["factors"]}
    assert by_id["gtja191_182"]["availability"]["implementation"] == "translation_required"
    assert by_id["gtja191_182"]["implementation_expression"].startswith("def gtjaAlpha182(")
    assert all(
        factor["implementation_expression"] is None
        for factor in catalog["factors"]
        if factor["availability"]["implementation"] == "source_unimplemented"
    )
