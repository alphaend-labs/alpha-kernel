from __future__ import annotations

import pytest

from model_bench.data.agent20_expr import translate_ts_expression


def test_translate_ts_operators_to_qlib() -> None:
    raw = "TS_MEAN((ABS(2*$close - $high - $low) + ABS($open - DELAY($close, 1))) / $close, 20)"
    translated = translate_ts_expression(raw)
    assert "Mean(" in translated
    assert "Abs(" in translated
    assert "Ref(" in translated
    assert "TS_MEAN" not in translated


def test_translate_elementwise_max() -> None:
    raw = "MAX($open/DELAY($close,1)-1,0)*MAX($open/$close-1,0)"
    translated = translate_ts_expression(raw)
    assert "If(Gt(" in translated


def test_translate_preserves_ts_max_window() -> None:
    raw = "TS_MAX($return, 60)"
    translated = translate_ts_expression(raw)
    assert translated == "Max(($close / Ref($close, 1) - 1), 60)"


@pytest.mark.parametrize(
    "raw,needle",
    [
        ("RANK(TS_MEAN($volume, 20))", "Mean($volume, 20)"),
        ("ZSCORE($open / DELAY($close, 1))", "Ref($close, 1)"),
        ("TS_CORR($volume, DELAY($volume, 1), 60)", "Corr($volume, Ref($volume, 1), 60)"),
    ],
)
def test_translate_common_patterns(raw: str, needle: str) -> None:
    translated = translate_ts_expression(raw)
    assert needle in translated


def test_translate_return_field() -> None:
    translated = translate_ts_expression("TS_MEAN($return, 5)")
    assert "$return" not in translated
    assert "Ref($close, 1)" in translated
