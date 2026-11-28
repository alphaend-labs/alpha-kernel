from __future__ import annotations

import pytest

from factor_kernel.data.dolphindb_factor_parse import (
    extract_braced_block,
    parse_alpha_comment_blocks,
)


def test_extract_braced_block_handles_nested_blocks() -> None:
    text = "def alpha(){ if (x) { y = 1 } return y } trailing"
    open_brace_index = text.index("{")

    assert extract_braced_block(text, open_brace_index) == " if (x) { y = 1 } return y "


def test_extract_braced_block_rejects_invalid_start_and_unbalanced_body() -> None:
    with pytest.raises(ValueError, match="Expected opening brace"):
        extract_braced_block("def alpha()", 0)

    with pytest.raises(ValueError, match="Unbalanced braces"):
        extract_braced_block("def alpha(){ if (x) { y = 1 }", len("def alpha()"))


def test_parse_alpha_comment_blocks_parses_implemented_and_stub_branches() -> None:
    text = """
//alpha 1
//RANK(CLOSE)
def WQAlpha1(close){
    if (close > 0) {
        return rank(close)
    }
    return close
}
//alpha 2
//not implemented yet
}
"""

    parsed, missing = parse_alpha_comment_blocks(text, function_name_pattern=r"WQAlpha\d+")

    assert missing == [2]
    assert [item["index"] for item in parsed] == [1, 2]
    assert parsed[0]["implemented"] is True
    assert parsed[0]["func_name"] == "WQAlpha1"
    assert parsed[0]["parameters"] == ["close"]
    assert "return rank(close)" in parsed[0]["dolphindb_body"]
    assert parsed[1]["implemented"] is False
    assert parsed[1]["dolphindb_body"] is None


def test_parse_alpha_comment_blocks_does_not_collect_stub_for_duplicate_index() -> None:
    text = """
//alpha 7
//implemented formula
def gtjaAlpha7(open, close){
    return close - open
}
//alpha 7
//duplicate stub should not overwrite implemented definition
}
"""

    parsed, missing = parse_alpha_comment_blocks(text, function_name_pattern=r"gtjaAlpha\d+")

    assert missing == []
    assert len(parsed) == 1
    assert parsed[0]["implemented"] is True
    assert parsed[0]["parameters"] == ["open", "close"]
