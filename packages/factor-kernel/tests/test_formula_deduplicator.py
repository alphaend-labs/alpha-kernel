from __future__ import annotations

from copy import deepcopy

import pytest

from factor_kernel.data.formula_deduplicator import deduplicate_factors


def _factor(factor_id: str, source_key: str, expression: str, expression_hash: str) -> dict:
    return {
        "factor_id": factor_id,
        "factor_name": f"{source_key}.{factor_id}",
        "source": source_key,
        "source_key": source_key,
        "source_factor_name": factor_id,
        "source_index": 1,
        "bundle_id": f"bundle.{source_key}",
        "canonical_formula": expression,
        "canonical_formula_hash": expression_hash,
        "output": {
            "column": factor_id,
            "source_column": factor_id,
            "selector": factor_id,
        },
    }


def test_deduplicate_keeps_priority_primary_and_all_source_mappings() -> None:
    gtja = _factor("gtja191_001", "gtja191", "$close", "same")
    wq = _factor("wq101_001", "wq101", "$close", "same")
    alpha = _factor("alpha158_001", "alpha158", "$open", "unique")
    original = deepcopy([gtja, wq, alpha])

    factors, summary = deduplicate_factors([gtja, wq, alpha])

    assert [factor["factor_id"] for factor in factors] == ["alpha158_001", "wq101_001"]
    assert [gtja, wq, alpha] == original
    group = next(f for f in factors if f["factor_id"] == "wq101_001")
    assert group["formula_deduplication"]["source_record_count"] == 2
    assert [
        (mapping["factor_id"], mapping["is_primary"])
        for mapping in group["formula_deduplication"]["source_mappings"]
    ] == [("wq101_001", True), ("gtja191_001", False)]
    assert summary["source_record_count"] == 3
    assert summary["unique_formula_count"] == 2
    assert summary["duplicate_group_count"] == 1
    assert summary["removed_duplicate_count"] == 1
    assert summary["duplicate_groups"][0]["merged_factor_ids"] == ["gtja191_001"]


def test_deduplicate_rejects_hash_collision() -> None:
    first = _factor("one", "alpha158", "$close", "collision")
    second = _factor("two", "alpha360", "$open", "collision")

    with pytest.raises(ValueError, match="hash collision"):
        deduplicate_factors([first, second])
