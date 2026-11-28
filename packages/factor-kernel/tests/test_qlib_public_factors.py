from __future__ import annotations

import pandas as pd
import pytest

from factor_kernel.data import qlib_public_factors as qpf


def test_extract_public_factor_definitions_normalizes_factor_set_and_validates_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qpf, "_EXPECTED_FACTOR_COUNTS", {"alpha158": 2, "alpha360": 360})
    monkeypatch.setattr(
        qpf,
        "_load_qlib_feature_config",
        lambda factor_set: (["$close", "$open"], ["CLOSE", "OPEN"]),
    )

    factors, meta = qpf.extract_public_factor_definitions(" Alpha158 ")

    assert [factor["factor_id"] for factor in factors] == ["alpha158_001", "alpha158_002"]
    assert [factor["qlib_name"] for factor in factors] == ["CLOSE", "OPEN"]
    assert meta["factor_set"] == "alpha158"
    assert meta["num_factors"] == 2


def test_extract_public_factor_definitions_rejects_unsupported_and_count_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="Unsupported public factor_set"):
        qpf.extract_public_factor_definitions("custom")

    monkeypatch.setattr(qpf, "_EXPECTED_FACTOR_COUNTS", {"alpha158": 3, "alpha360": 360})
    monkeypatch.setattr(
        qpf,
        "_load_qlib_feature_config",
        lambda factor_set: (["$close", "$open"], ["CLOSE", "OPEN"]),
    )

    with pytest.raises(ValueError, match="alpha158 expected 3 factors, got 2"):
        qpf.extract_public_factor_definitions("alpha158")


def test_build_expression_rename_map_accepts_matching_expression_columns() -> None:
    columns = pd.Index(["datetime", "instrument", "$close", "$open"])

    assert qpf._build_expression_rename_map(
        columns,
        ["$close", "$open"],
        ["alpha158_001", "alpha158_002"],
    ) == {"$close": "alpha158_001", "$open": "alpha158_002"}


def test_build_expression_rename_map_rejects_column_count_and_unexpected_columns() -> None:
    with pytest.raises(ValueError, match="Column count mismatch"):
        qpf._build_expression_rename_map(
            pd.Index(["datetime", "instrument", "$close"]),
            ["$close", "$open"],
            ["alpha158_001", "alpha158_002"],
        )

    with pytest.raises(ValueError, match="Unexpected qlib feature column"):
        qpf._build_expression_rename_map(
            pd.Index(["datetime", "instrument", "$close", "$bad"]),
            ["$close", "$open"],
            ["alpha158_001", "alpha158_002"],
        )


def test_build_expression_rename_map_rejects_shuffled_column_order() -> None:
    with pytest.raises(ValueError, match="at expected expression position"):
        qpf._build_expression_rename_map(
            pd.Index(["datetime", "instrument", "$open", "$close"]),
            ["$close", "$open"],
            ["alpha158_001", "alpha158_002"],
        )


def test_build_expression_rename_map_rejects_duplicate_expressions() -> None:
    with pytest.raises(ValueError, match="Duplicate qlib expressions"):
        qpf._build_expression_rename_map(
            pd.Index(["datetime", "instrument", "$close", "$close"]),
            [" $close ", "$close"],
            ["alpha158_001", "alpha158_002"],
        )
