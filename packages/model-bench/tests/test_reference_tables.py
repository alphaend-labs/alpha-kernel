from __future__ import annotations

import pandas as pd

from data_connector.frame import PROVENANCE_ATTR
from model_bench.data.reference_tables import (
    normalize_joinquant_reference_frame,
    normalize_reference_frame,
    to_reference_frame,
)


def test_normalize_joinquant_reference_frame_adds_wind_code() -> None:
    df = pd.DataFrame(
        {
            "symbol": ["000001.XSHE\x00", "600000.XSHG "],
            "trade_date": ["2025-01-20", "2025-01-21"],
            "paused": [0, 1],
        }
    )
    out = normalize_joinquant_reference_frame(df)
    assert out["symbol"].tolist() == ["000001.XSHE", "600000.XSHG"]
    assert out["wind_code"].tolist() == ["000001.SZ", "600000.SH"]
    assert [str(v) for v in out["trade_date"].tolist()] == ["2025-01-20", "2025-01-21"]


def test_normalize_joinquant_reference_frame_keeps_declared_columns_when_empty() -> None:
    """An out-of-coverage window returns no rows but must keep the join key.

    The bundle loader merges these frames on ``wind_code``; dropping the column
    for empty input turned "this table has no data for the requested window"
    into an unrelated ``KeyError: 'wind_code'`` raised at the merge.
    """
    empty = pd.DataFrame({"symbol": [], "trade_date": [], "paused": []})

    out = normalize_joinquant_reference_frame(empty)

    assert out.empty
    assert "wind_code" in out.columns
    assert "symbol" in out.columns
    assert "trade_date" in out.columns


def test_normalize_reference_frame_handles_canonical_and_bse_codes() -> None:
    df = pd.DataFrame(
        {"symbol": ["430047.BJSE", "600000.XSHG"], "trade_date": ["2025-01-20", "2025-01-20"]}
    )
    out = normalize_reference_frame(df)
    assert out["wind_code"].tolist() == ["430047.BJ", "600000.SH"]
    assert normalize_joinquant_reference_frame is normalize_reference_frame


def test_to_reference_frame_keeps_bundle_shape_and_provenance() -> None:
    """A canonical ``(datetime, instrument)`` frame becomes the bundle the join expects:
    ``symbol`` (JoinQuant form), ``trade_date`` as ``date``, data columns, ``wind_code``."""
    canonical = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2025-01-21", "2025-01-20"]),
            "instrument": ["SZ000001", "BJ920047"],
            "paused": pd.array([False, True], dtype="boolean"),
        }
    )
    canonical.attrs[PROVENANCE_ATTR] = {"dataset": "reference_status", "version": 1}

    out = to_reference_frame(canonical, data_columns=["paused", "has_bar"])

    assert list(out.columns) == ["symbol", "trade_date", "paused", "has_bar", "wind_code"]
    assert out["symbol"].tolist() == ["000001.XSHE", "920047.BJSE"]
    assert out["wind_code"].tolist() == ["000001.SZ", "920047.BJ"]
    assert [str(v) for v in out["trade_date"].tolist()] == ["2025-01-21", "2025-01-20"]
    assert out["paused"].tolist() == [False, True]
    assert out["has_bar"].isna().all()  # requested but not fetched → NULL, column still there
    assert out.attrs[PROVENANCE_ATTR]["dataset"] == "reference_status"
