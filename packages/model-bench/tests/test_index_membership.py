import pytest

from data_connector.connectors import clickhouse as clickhouse_connector
from model_bench.data.index_membership import fetch_index_membership

CONFIG = {"clickhouse": {"host": "ch", "database": "quant_ods"}}


def test_fetch_index_membership_filters_pit_and_converts_symbols(monkeypatch):
    class Result:
        result_rows = [
            (
                "000300.XSHG",
                "600000.XSHG",
                "2020-01-01",
                None,
                "snapshot_bisect",
                False,
                "baostock",
                "b1",
                "2026-01-01",
            )
        ]

    class Client:
        def query(self, query, parameters=None):
            assert parameters["filter_index_code"] == ["000300.XSHG"]
            assert parameters["as_of"] == "2020-01-02"
            assert "valid_to > {as_of:Date}" in query  # 半开区间：valid_to 当天已不在
            assert "quant_ods.index_membership_current" in query
            return Result()

    monkeypatch.setattr(clickhouse_connector, "create_client", lambda settings: Client())
    out = fetch_index_membership(CONFIG, market="csi300", trade_date="2020-01-02")
    assert out.loc[0, "instrument"] == "SH600000"
    assert out.loc[0, "vendor_code"] == "600000.SH"
    assert out.attrs["provenance"]["request"]["as_of"] == "2020-01-02"


def test_fetch_index_membership_empty_is_error(monkeypatch):
    class Result:
        result_rows = []

    class Client:
        def query(self, query, parameters=None):
            return Result()

    monkeypatch.setattr(clickhouse_connector, "create_client", lambda settings: Client())
    with pytest.raises(LookupError):
        fetch_index_membership(CONFIG, market="csi500", trade_date="2020-01-02")


def test_fetch_index_membership_rejects_unknown_market():
    with pytest.raises(ValueError):
        fetch_index_membership(CONFIG, market="csi1000", trade_date="2020-01-02")
