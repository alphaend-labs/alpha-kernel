from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from data_connector.connectors import clickhouse as clickhouse_connector
from model_bench.data import industry as industry_module
from model_bench.data.industry import (
    build_industry_exposure_panel,
    expand_membership_as_of,
    fetch_industry_membership,
    normalize_membership_frame,
)


def _membership() -> pd.DataFrame:
    # 600000 换过一次行业；000001 至今；430047 只在 2024 年内有区间
    return normalize_membership_frame(
        pd.DataFrame(
            {
                "instrument": ["600000.XSHG", "600000.XSHG", "000001.XSHE", "430047.BJSE"],
                "taxonomy": ["sw_l1"] * 4,
                "industry_code": ["801780", "801790", "801780", "801880"],
                "industry_name": ["银行", "非银金融", "银行", "汽车"],
                "valid_from": ["2020-01-01", "2024-03-01", "1991-04-03", "2024-01-02"],
                "valid_to": [pd.Timestamp("2024-03-01"), None, None, pd.Timestamp("2024-12-31")],
                "derivation": ["interval_record"] * 4,
                "source": ["tushare"] * 4,
            }
        )
    )


def test_normalize_membership_frame_converts_symbols_and_dates() -> None:
    m = _membership()
    assert m["instrument"].tolist() == ["BJ430047", "SH600000", "SH600000", "SZ000001"]
    assert m["wind_code"].tolist() == ["430047.BJ", "600000.SH", "600000.SH", "000001.SZ"]
    assert str(m["valid_from"].dtype).startswith("datetime64")
    assert m["valid_to"].isna().sum() == 2


def test_expand_membership_as_of_is_half_open_and_never_backfills() -> None:
    panel = pd.DataFrame(
        {
            "datetime": pd.to_datetime(
                [
                    "2024-02-29",
                    "2024-03-01",
                    "2019-12-31",
                    "2024-02-29",
                    "2024-12-30",
                    "2024-12-31",
                    "2024-02-29",
                ]
            ),
            "instrument": [
                "SH600000",
                "SH600000",
                "SH600000",
                "SZ000001",
                "BJ430047",
                "BJ430047",
                "SH688001",
            ],
        }
    )
    out = expand_membership_as_of(_membership(), panel)
    got = dict(
        zip(
            zip(out["datetime"].dt.strftime("%Y-%m-%d"), out["instrument"], strict=True),
            out["industry"],
            strict=True,
        )
    )
    assert got[("2024-02-29", "SH600000")] == "801780"  # 换行业前一天仍是旧行业
    assert got[("2024-03-01", "SH600000")] == "801790"  # valid_from 当天生效
    assert pd.isna(got[("2019-12-31", "SH600000")])  # 区间之前：不用今天的分类回填
    assert got[("2024-02-29", "SZ000001")] == "801780"
    assert got[("2024-12-30", "BJ430047")] == "801880"
    assert pd.isna(got[("2024-12-31", "BJ430047")])  # valid_to 不含
    assert pd.isna(got[("2024-02-29", "SH688001")])  # 无记录
    assert out["industry_name"].iloc[0] in {"银行", "非银金融", "汽车"} or pd.isna(
        out["industry_name"].iloc[0]
    )


def test_expand_membership_accepts_wind_and_canonical_instruments() -> None:
    panel = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-06-03", "2024-06-03"]),
            "instrument": ["600000.SH", "000001.XSHE"],
        }
    )
    out = expand_membership_as_of(_membership(), panel)
    assert out["instrument"].tolist() == ["SH600000", "SZ000001"]  # 统一成 qlib 形式
    assert out["industry"].tolist() == ["801790", "801780"]


def test_fetch_industry_membership_queries_taxonomy_and_symbols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reader goes through the connector: taxonomy and instruments become query
    parameters (instruments in the warehouse's JoinQuant form), rows come back canonical."""
    captured: dict[str, object] = {}

    class _Client:
        def query(self, query, parameters=None):
            captured["query"] = query
            captured["parameters"] = parameters
            return SimpleNamespace(
                result_rows=[
                    (
                        "600000.XSHG",
                        "sw_l1",
                        "801780",
                        "银行",
                        pd.Timestamp("1999-11-10").date(),
                        None,
                        "interval_record",
                        False,
                        "tushare",
                    )
                ]
            )

    monkeypatch.setattr(clickhouse_connector, "create_client", lambda settings: _Client())
    out = fetch_industry_membership(
        {"clickhouse": {"host": "ch", "database": "quant_ods"}},
        taxonomy="sw_l1",
        start_date="2024-01-01",
        end_date="2024-12-31",
        symbols=["600000.SH", "SZ000001"],
    )
    assert "quant_ods.industry_membership_current" in captured["query"]
    assert captured["parameters"]["filter_taxonomy"] == ["sw_l1"]
    assert captured["parameters"]["instruments"] == ["600000.XSHG", "000001.XSHE"]  # 查询用规范代码
    assert captured["parameters"]["start"] == "2024-01-01"
    assert out["instrument"].tolist() == ["SH600000"] and out["wind_code"].tolist() == ["600000.SH"]
    assert out.attrs["provenance"]["source"] == "clickhouse:quant_ods.industry_membership_current"
    with pytest.raises(ValueError, match="taxonomy"):
        fetch_industry_membership(
            {"clickhouse": {"host": "ch", "database": "q"}},
            taxonomy="gics",
            start_date="2024-01-01",
            end_date="2024-01-02",
        )


def test_build_industry_exposure_panel_reports_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        industry_module, "fetch_industry_membership", lambda config, **kw: _membership()
    )
    panel = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-06-03", "2024-06-03", "2024-06-03"]),
            "instrument": ["SH600000", "SZ000001", "SH688001"],
        }
    )
    exposure, stats = build_industry_exposure_panel(
        {"clickhouse": {"database": "q"}}, panel, taxonomy="sw_l1"
    )
    assert list(exposure.columns) == ["datetime", "instrument", "industry", "industry_name"]
    assert stats["covered_rows"] == 2 and stats["panel_rows"] == 3 and stats["industries"] == 2
    assert stats["uncovered_instruments"] == ["SH688001"]
