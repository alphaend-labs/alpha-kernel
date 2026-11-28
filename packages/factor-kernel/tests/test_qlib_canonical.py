from __future__ import annotations

import csv
import hashlib
import json

import pytest

import factor_kernel.data.qlib_canonical as qlib_canonical
from factor_kernel.data.qlib_canonical import (
    CatalogCompilePolicy,
    compile_catalog_batch,
    write_compile_report,
)
from factor_kernel.data.static_executability import check_factor_executability
from factor_kernel.factors.specs import FactorRunSpec


def _run_spec() -> FactorRunSpec:
    return FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-31",
    )


def _record(
    factor_id: str,
    expression: str,
    *,
    fields: list[str] | None = None,
    source_key: str = "alpha158",
) -> dict[str, object]:
    input_fields = fields or ["close"]
    record: dict[str, object] = {
        "factor_id": factor_id,
        "source_key": source_key,
        "canonical_formula": expression,
        "canonical_formula_hash": hashlib.sha256(expression.encode("utf-8")).hexdigest(),
        "canonical_formula_language": "alphaend_formula/v1",
        "input_fields": input_fields,
        "canonicalization_issues": [],
        "output": {
            "column": factor_id,
            "source_column": factor_id,
            "selector": factor_id,
            "is_multi_output": False,
            "sibling_outputs": [factor_id],
        },
    }
    record["static_executability"] = check_factor_executability(record)
    return record


def _catalog(*records: dict[str, object]) -> dict[str, object]:
    return {"schema_version": "1.2.0", "catalog_id": "demo", "factors": list(records)}


def test_compile_catalog_batch_compiles_direct_and_canonical_lowered_routes() -> None:
    direct = _record("direct", "TS_MEAN($close, 20)")
    rewrite = _record("rewrite", "COUNT($close > 0, 5)")

    result = compile_catalog_batch(
        _catalog(direct, rewrite),
        run_spec=_run_spec(),
        policy=CatalogCompilePolicy(allowed_factor_ids=frozenset({"direct", "rewrite"})),
    )

    assert [item.factor_id for item in result.results] == ["direct", "rewrite"]
    assert [(item.status, item.route) for item in result.results] == [
        ("compiled", "direct"),
        ("compiled", "direct"),
    ]
    assert result.results[0].qlib_expression == "Mean($close, 20)"
    assert result.results[1].qlib_expression == "Sum((If(($close > 0), (1), (0))), 5)"
    assert result.results[1].rewrite_steps == []
    assert result.counts == {"compiled": 2, "blocked": 0, "invalid": 0}


def test_compile_catalog_batch_default_deny_and_static_failures_are_isolated() -> None:
    direct = _record("direct", "TS_MEAN($close, 20)")
    custom = _record("custom", "CUM_SUM($close)")
    broken = _record("broken", "TS_MEAN($close, 20)")
    broken["canonical_formula_hash"] = "wrong"

    result = compile_catalog_batch(
        _catalog(direct, custom, broken),
        run_spec=_run_spec(),
        policy=CatalogCompilePolicy(allowed_factor_ids=frozenset({"custom", "broken"})),
    )

    assert [(item.factor_id, item.status, item.reason_code) for item in result.results] == [
        ("direct", "blocked", "not_allowlisted"),
        ("custom", "blocked", "static_execution_not_supported"),
        ("broken", "invalid", "canonical_formula_hash_mismatch"),
    ]
    assert result.counts == {"compiled": 0, "blocked": 2, "invalid": 1}


def test_compile_catalog_batch_rejects_incomplete_canonical_contract() -> None:
    wrong_language = _record("wrong_language", "$close")
    missing_metadata = _record("missing_metadata", "$close")
    wrong_language["canonical_formula_language"] = "dolphindb"
    missing_metadata.pop("input_fields")

    result = compile_catalog_batch(
        _catalog(wrong_language, missing_metadata),
        run_spec=_run_spec(),
        policy=CatalogCompilePolicy(
            allowed_factor_ids=frozenset({"wrong_language", "missing_metadata"})
        ),
    )

    assert [(item.status, item.reason_code) for item in result.results] == [
        ("invalid", "unsupported_canonical_language"),
        ("invalid", "invalid_input_fields"),
    ]


def test_compile_catalog_batch_blocks_external_fields_before_translation() -> None:
    external = _record(
        "external",
        "TS_MEAN($industry, 20)",
        fields=["industry"],
        source_key="wq101",
    )

    result = compile_catalog_batch(
        _catalog(external),
        run_spec=_run_spec(),
        policy=CatalogCompilePolicy(allowed_factor_ids=frozenset({"external"})),
    )

    item = result.results[0]
    assert item.status == "blocked"
    assert item.reason_code == "external_field_dependency"
    assert item.qlib_expression is None


def test_compile_catalog_batch_rejects_non_qlib_operator_plan() -> None:
    rank = _record("rank", "RANK($close)")
    # A stale catalog may claim the expression is directly executable. The
    # runtime registry remains authoritative for the final Qlib route check.
    rank["static_executability"]["classification"] = "direct_executable"  # type: ignore[index]

    result = compile_catalog_batch(
        _catalog(rank),
        run_spec=_run_spec(),
        policy=CatalogCompilePolicy(allowed_factor_ids=frozenset({"rank"})),
    )

    item = result.results[0]
    assert item.status == "blocked"
    assert item.reason_code == "operator_route_not_qlib"
    assert item.reason_detail == "Operator route is outside the Qlib adapter: RANK"
    assert item.execution_status == "hybrid"
    assert item.execution_plan is not None


def test_compile_catalog_batch_returns_parse_error_instead_of_aborting_batch() -> None:
    malformed = _record("malformed", "TS_MEAN($close, 20")
    valid = _record("valid", "TS_MEAN($close, 20)")
    malformed["static_executability"]["classification"] = "direct_executable"  # type: ignore[index]

    result = compile_catalog_batch(
        _catalog(malformed, valid),
        run_spec=_run_spec(),
        policy=CatalogCompilePolicy(allowed_factor_ids=frozenset({"malformed", "valid"})),
    )

    assert [(item.factor_id, item.status, item.reason_code) for item in result.results] == [
        ("malformed", "blocked", "parse_error"),
        ("valid", "compiled", None),
    ]


def test_compile_catalog_batch_reuses_batch_invariant_digests(monkeypatch) -> None:
    original_digest = qlib_canonical._digest
    calls: list[object] = []

    def tracking_digest(value: object) -> str:
        calls.append(value)
        return original_digest(value)

    monkeypatch.setattr(qlib_canonical, "_digest", tracking_digest)

    compile_catalog_batch(
        _catalog(
            _record("first", "TS_MEAN($close, 20)"),
            _record("second", "TS_MEAN($close, 10)"),
        ),
        run_spec=_run_spec(),
        policy=CatalogCompilePolicy(allowed_factor_ids=frozenset({"first", "second"})),
    )

    # Catalog plus registry, run spec, and policy are each hashed once per batch.
    assert len(calls) == 4


def test_compile_catalog_batch_rejects_duplicate_factor_ids() -> None:
    with pytest.raises(ValueError, match="must be unique"):
        compile_catalog_batch(
            _catalog(_record("dup", "$close"), _record("dup", "$open", fields=["open"])),
            run_spec=_run_spec(),
            policy=CatalogCompilePolicy(allowed_factor_ids=frozenset({"dup"})),
        )


def test_write_compile_report_preserves_digests_and_flat_rows(tmp_path) -> None:
    result = compile_catalog_batch(
        _catalog(_record("direct", "TS_MEAN($close, 20)")),
        run_spec=_run_spec(),
        policy=CatalogCompilePolicy(allowed_factor_ids=frozenset({"direct"})),
    )

    paths = write_compile_report(result, tmp_path)

    payload = json.loads((tmp_path / "compile_report.json").read_text(encoding="utf-8"))
    with (tmp_path / "compile_report.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert paths["json_path"].endswith("compile_report.json")
    assert payload["catalog_digest"] == result.catalog_digest
    assert payload["results"][0]["qlib_expression"] == "Mean($close, 20)"
    assert rows == [
        {
            "factor_id": "direct",
            "source_key": "alpha158",
            "status": "compiled",
            "route": "direct",
            "qlib_expression": "Mean($close, 20)",
            "reason_code": "",
            "reason_detail": "",
            "canonical_formula_hash": result.results[0].canonical_formula_hash,
            "referenced_fields": '["close"]',
            "referenced_operators": '["TS_MEAN"]',
            "rewrite_steps": "[]",
            "execution_status": "supported",
            "catalog_digest": result.catalog_digest,
            "registry_digest": result.registry_digest,
            "run_spec_digest": result.run_spec_digest,
            "policy_digest": result.policy_digest,
            "compiler_version": "1.1.0",
        }
    ]
