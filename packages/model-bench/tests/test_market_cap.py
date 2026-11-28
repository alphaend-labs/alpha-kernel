from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from data_connector.connectors import clickhouse as clickhouse_connector
from model_bench.data import market_cap as market_cap_module
from model_bench.data.market_cap import (
    attach_market_cap,
    fetch_market_cap,
    normalize_market_cap_frame,
)


def test_fetch_market_cap_selects_column_and_normalizes(monkeypatch: pytest.MonkeyPatch) -> None:
    """``column`` picks a catalog field (free_mv → float_market_cap); only that field is
    selected, symbols are converted both ways and NULL caps stay NaN."""
    captured: dict[str, object] = {}

    class _Client:
        def query(self, query, parameters=None):
            captured["query"] = query
            captured["parameters"] = parameters
            return SimpleNamespace(
                result_rows=[
                    (pd.Timestamp("2024-06-03").date(), "600000.XSHG", 1.2e11),
                    (pd.Timestamp("2024-06-03").date(), "430047.BJSE", None),
                ]
            )

    monkeypatch.setattr(clickhouse_connector, "create_client", lambda settings: _Client())
    out = fetch_market_cap(
        {"clickhouse": {"host": "ch", "database": "quant_ods"}},
        start_date="2024-06-03",
        end_date="2024-06-03",
        symbols=["SH600000", "430047.BJ"],
        column="free_mv",
    )
    query = str(captured["query"])
    assert "quant_ods.instrument_daily_basic_current" in query
    assert "free_mv" in query and "circ_mv" not in query  # 只取请求的那一列
    assert captured["parameters"]["instruments"] == ["430047.BJSE", "600000.XSHG"]
    assert out["instrument"].tolist() == ["BJ430047", "SH600000"]
    assert out["market_cap"].tolist()[1] == 1.2e11 and pd.isna(out["market_cap"].tolist()[0])
    assert out.attrs["provenance"]["dataset"] == "float_market_cap"
    with pytest.raises(ValueError, match="market cap column"):
        fetch_market_cap(
            {"clickhouse": {"host": "ch", "database": "q"}},
            start_date="2024-06-03",
            end_date="2024-06-03",
            column="pe",
        )


@pytest.mark.parametrize("column", ["free_mv", "circ_mv", "total_mv"])
def test_fetch_market_cap_selects_only_the_requested_source_column(
    monkeypatch: pytest.MonkeyPatch, column: str
) -> None:
    """Each user-facing column reaches ClickHouse as exactly that source column."""
    captured: dict[str, object] = {}

    class _Client:
        def query(self, query, parameters=None):
            captured["query"] = query
            return SimpleNamespace(
                result_rows=[(pd.Timestamp("2024-06-03").date(), "600000.XSHG", 1.0e11)]
            )

    monkeypatch.setattr(clickhouse_connector, "create_client", lambda settings: _Client())
    out = fetch_market_cap(
        {"clickhouse": {"host": "ch", "database": "quant_ods"}},
        start_date="2024-06-03",
        end_date="2024-06-03",
        symbols=["SH600000"],
        column=column,
    )
    query = str(captured["query"])
    assert column in query
    assert not [
        other for other in ("free_mv", "circ_mv", "total_mv") if other != column and other in query
    ]
    assert out["market_cap"].tolist() == [1.0e11]


def test_attach_market_cap_reports_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    caps = normalize_market_cap_frame(
        pd.DataFrame(
            {
                "instrument": ["600000.XSHG", "000001.XSHE"],
                "datetime": ["2024-06-03", "2024-06-03"],
                "market_cap": [1.2e11, 2.3e11],
            }
        )
    )
    monkeypatch.setattr(market_cap_module, "fetch_market_cap", lambda config, **kw: caps)
    panel = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-06-03"] * 3),
            "instrument": ["600000.SH", "SZ000001", "SH688001"],
            "industry": ["801780", "801780", None],
        }
    )
    out, stats = attach_market_cap({"clickhouse": {"database": "q"}}, panel, column="free_mv")
    assert out["instrument"].tolist() == ["SH600000", "SZ000001", "SH688001"]
    assert list(out.columns) == [
        "datetime",
        "instrument",
        "industry",
        "market_cap",
    ]  # 面板其它列保留
    assert out["market_cap"].tolist()[:2] == [1.2e11, 2.3e11] and pd.isna(out["market_cap"].iloc[2])
    assert (
        stats["covered_rows"] == 2
        and stats["panel_rows"] == 3
        and stats["market_cap_column"] == "free_mv"
        and stats["resolve_collisions"] == []
    )
