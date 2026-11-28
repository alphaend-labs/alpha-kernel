from __future__ import annotations

from factor_kernel.data.talib_factors import TALIB_FACTOR_SET, extract_talib_factor_definitions


def test_extract_talib_factor_definitions_live_metadata() -> None:
    factors, meta = extract_talib_factor_definitions(prefer_live_metadata=True)
    assert meta["factor_set"] == TALIB_FACTOR_SET
    assert meta["library_name"] == "TA-Lib"
    assert meta["num_factors"] == 180
    assert meta["num_functions"] == 161
    assert meta["panel_compute"]["supported"] is False

    first = factors[0]
    assert first["factor_id"] == "talib_001"
    assert first["expression_lang"] == "talib"
    assert first["implemented"] is True
    assert "ta-lib.org/functions/" in first["paper_formula_url"]

    rsi = next(item for item in factors if item["talib_name"] == "RSI")
    assert rsi["output_name"] == "real"
    assert rsi["parameters"]["timeperiod"] == 14
    assert rsi["input_names"]["price"] == "close"

    macd_outputs = [item for item in factors if item["talib_name"] == "MACD"]
    assert {item["output_name"] for item in macd_outputs} == {"macd", "macdsignal", "macdhist"}


def test_extract_talib_factor_definitions_from_bundled_manifest() -> None:
    factors, meta = extract_talib_factor_definitions(prefer_live_metadata=False)
    assert len(factors) == 180
    assert meta["source_file"].endswith("talib_functions.json")
