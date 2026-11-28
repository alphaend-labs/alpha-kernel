"""The canonical formula language and catalog identity are spelled in one place (internal #449).

``factor_kernel.formula_language.CANONICAL_FORMULA_LANGUAGE`` is the only
spelling in code; the JSON Schemas cannot import it, so their ``const`` values
are pinned to it here. The pre-internal-#449 name is gone, not kept as an alias.
"""

from __future__ import annotations

import json

import pytest

from factor_kernel.artifact_schemas import load_schema
from factor_kernel.data.formula_deduplicator import deduplicate_factors
from factor_kernel.data.unified_factor_catalog import CATALOG_ID, CATALOG_SCHEMA_VERSION
from factor_kernel.factors.expr.expression_language import (
    CANONICAL_LANGUAGE_ALIASES,
    normalize_expression_language,
)
from factor_kernel.formula_language import CANONICAL_FORMULA_LANGUAGE

LEGACY_LANGUAGE = "stock" + "benchmark_formula/v1"


def test_identity_values() -> None:
    assert CANONICAL_FORMULA_LANGUAGE == "alphaend_formula/v1"
    assert CATALOG_ID == "alphaend.public_factors"
    assert CATALOG_SCHEMA_VERSION == "2.0.0"


def _consts(node: object, key: str) -> list[object]:
    found: list[object] = []
    if isinstance(node, dict):
        for name, value in node.items():
            if name == key and isinstance(value, dict) and "const" in value:
                found.append(value["const"])
            found.extend(_consts(value, key))
    elif isinstance(node, list):
        for item in node:
            found.extend(_consts(item, key))
    return found


def test_catalog_schema_consts_match_the_code() -> None:
    schema = load_schema("unified_factor_catalog.schema.json")
    assert _consts(schema, "schema_version") == [CATALOG_SCHEMA_VERSION]
    assert _consts(schema, "catalog_id") == [CATALOG_ID]
    languages = _consts(schema, "canonical_formula_language") + _consts(
        schema, "expression_language"
    )
    assert languages and set(languages) == {CANONICAL_FORMULA_LANGUAGE}
    assert _consts(schema, "comparison_basis") == [
        f"{CANONICAL_FORMULA_LANGUAGE} exact normalized expression"
    ]


@pytest.mark.parametrize("name", ["bundle", "factor", "unified_factor_catalog"])
def test_schema_ids_use_the_alphaend_domain(name: str) -> None:
    schema = load_schema(f"{name}.schema.json")
    assert schema["$id"] == f"https://alphaend-labs.github.io/schemas/{name}.schema.json"
    assert schema["title"].startswith("AlphaEnd ")


def test_language_aliases_route_to_canonical() -> None:
    assert CANONICAL_LANGUAGE_ALIASES == {"canonical", CANONICAL_FORMULA_LANGUAGE, "alphaloop"}
    for alias in CANONICAL_LANGUAGE_ALIASES:
        assert normalize_expression_language(alias) == "canonical"


def test_the_old_language_name_is_not_accepted() -> None:
    with pytest.raises(ValueError, match="Unsupported expression language"):
        normalize_expression_language(LEGACY_LANGUAGE)
    assert LEGACY_LANGUAGE not in json.dumps(load_schema("unified_factor_catalog.schema.json"))


def test_deduplication_records_the_canonical_language() -> None:
    factor = {
        "factor_id": "f1",
        "canonical_formula": "TS_MEAN($close, 5)",
        "canonical_formula_hash": "h1",
    }
    _, summary = deduplicate_factors([factor])
    assert (
        summary["comparison_basis"] == f"{CANONICAL_FORMULA_LANGUAGE} exact normalized expression"
    )
