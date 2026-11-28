from __future__ import annotations

import pytest

from factor_kernel.data import wq101_factors as wq
from factor_kernel.data.wq101_factors import (
    WQ101_EXPECTED_COUNT,
    WQ101_INDUSTRY_ALPHAS,
    extract_wq101_factor_definitions,
)


def test_extract_wq101_factor_definitions_count_and_fields() -> None:
    factors, meta = extract_wq101_factor_definitions()
    assert len(factors) == WQ101_EXPECTED_COUNT
    assert meta["factor_set"] == "wq101"
    assert meta["module_name"] == "wq101alpha"
    assert meta["panel_compute"]["supported"] is True
    assert meta["panel_compute"]["coverage"] == "per_factor"
    assert meta["panel_compute"]["engine"] == "factor_kernel_hybrid_evaluator"
    assert meta["panel_compute"]["status_field"] == "execution_status"

    first = factors[0]
    assert first["factor_id"] == "wq101_001"
    assert first["wq_name"] == "WQAlpha1"
    assert first["expression_lang"] == "dolphindb"
    assert "rank(Ts_ArgMax" in first["paper_formula"]
    assert first["parameters"] == ["close"]
    assert first["requires_industry"] is False

    last = factors[-1]
    assert last["factor_id"] == "wq101_101"
    assert last["wq_name"] == "WQAlpha101"
    assert last["parameters"] == ["close", "open", "high", "low"]


def test_wq101_industry_and_cap_flags() -> None:
    factors, _ = extract_wq101_factor_definitions()
    by_index = {int(item["index"]): item for item in factors}

    for index in WQ101_INDUSTRY_ALPHAS:
        assert by_index[index]["requires_industry"] is True

    assert by_index[56]["requires_cap"] is True
    assert by_index[1]["requires_cap"] is False


def test_wq101_parser_reuses_shared_alpha_comment_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []

    def fake_parse(text: str, *, function_name_pattern: str):
        calls.append((text, function_name_pattern))
        return (
            [
                {
                    "index": 1,
                    "paper_formula": "rank(close)",
                    "func_name": "WQAlpha1",
                    "parameters": ["close"],
                    "dolphindb_body": "return rank(close)",
                    "implemented": True,
                }
            ],
            [],
        )

    monkeypatch.setattr(wq, "parse_alpha_comment_blocks", fake_parse)

    parsed = wq._parse_wq101alpha_dos("source text")

    assert calls == [("source text", r"WQAlpha\d+")]
    assert parsed == [
        {
            "index": 1,
            "paper_formula": "rank(close)",
            "wq_name": "WQAlpha1",
            "parameters": ["close"],
            "dolphindb_body": "return rank(close)",
            "dolphindb_definition": "def WQAlpha1(close){\nreturn rank(close)\n}",
        }
    ]


def test_wq101_parser_rejects_unimplemented_alpha_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wq, "parse_alpha_comment_blocks", lambda text, **kwargs: ([], [12]))

    with pytest.raises(ValueError, match="unimplemented alpha indices"):
        wq._parse_wq101alpha_dos("source text")
