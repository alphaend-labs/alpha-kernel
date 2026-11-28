import pandas as pd

from model_bench.core.symbols import (
    add_converted_symbol_column,
    convert_symbol,
    convert_symbol_series,
    detect_symbol_format,
    normalize_symbol_text,
    to_joinquant_symbol,
    to_qlib_symbol,
    to_wind_symbol,
)


def test_normalize_symbol_text_strips_clickhouse_padding() -> None:
    assert normalize_symbol_text("000001.SZ\x00\x00 ") == "000001.SZ"


def test_detect_symbol_format() -> None:
    assert detect_symbol_format("000001.SZ") == "wind"
    assert detect_symbol_format("600000.SH") == "wind"
    assert detect_symbol_format("000001.XSHE") == "joinquant"
    assert detect_symbol_format("600000.XSHG") == "joinquant"
    assert detect_symbol_format("SZ000001") == "qlib"
    assert detect_symbol_format("SH600000") == "qlib"
    assert detect_symbol_format("000001") is None


def test_to_joinquant_symbol_from_wind() -> None:
    assert to_joinquant_symbol("000001.SZ") == "000001.XSHE"
    assert to_joinquant_symbol("600000.SH") == "600000.XSHG"


def test_to_wind_symbol_from_joinquant() -> None:
    assert to_wind_symbol("000001.XSHE") == "000001.SZ"
    assert to_wind_symbol("600000.XSHG") == "600000.SH"


def test_to_wind_symbol_from_qlib() -> None:
    assert to_wind_symbol("SZ000001") == "000001.SZ"
    assert to_wind_symbol("SH600000") == "600000.SH"


def test_conversion_is_case_and_whitespace_insensitive() -> None:
    assert to_joinquant_symbol(" 000001.sz ") == "000001.XSHE"
    assert to_wind_symbol(" 600000.xshg\x00") == "600000.SH"
    assert to_qlib_symbol(" 600000.sh ") == "SH600000"


def test_convert_symbol_dispatch() -> None:
    assert convert_symbol("000001.SZ", target="joinquant") == "000001.XSHE"
    assert convert_symbol("600000.XSHG", target="wind") == "600000.SH"
    assert convert_symbol("000001.XSHE", target="qlib") == "SZ000001"


def test_convert_symbol_series() -> None:
    series = pd.Series(["000001.SZ", "600000.SH"])
    out = convert_symbol_series(series, target="joinquant")
    assert out.tolist() == ["000001.XSHE", "600000.XSHG"]


def test_add_converted_symbol_column() -> None:
    df = pd.DataFrame({"symbol": ["000001.XSHE", "600000.XSHG"]})
    out = add_converted_symbol_column(
        df,
        source_col="symbol",
        target_col="wind_code",
        target="wind",
    )
    assert out["wind_code"].tolist() == ["000001.SZ", "600000.SH"]


def test_invalid_symbol_format_raises() -> None:
    try:
        to_wind_symbol("000001")
    except ValueError as exc:
        assert "Unsupported symbol format" in str(exc)
    else:
        raise AssertionError("Expected ValueError for unsupported symbol format")


def test_bse_symbols_convert_between_formats() -> None:
    from model_bench.core.symbols import to_qlib_symbol

    assert to_wind_symbol("430047.BJSE") == "430047.BJ"
    assert to_joinquant_symbol("430047.BJ") == "430047.BJSE"
    assert to_qlib_symbol("430047.BJSE") == "BJ430047"
    assert to_wind_symbol("BJ430047") == "430047.BJ"
