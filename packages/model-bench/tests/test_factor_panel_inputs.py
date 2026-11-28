"""Caller-side external field loading for factor panels (internal issue #396 PR 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.factors.external_fields import ExternalFieldRequest, ExternalFieldSet
from model_bench.data import factor_panel_inputs as inputs

DATES = pd.bdate_range("2024-01-02", periods=5)
KEYS = pd.MultiIndex.from_product(
    [DATES, ["SH600000", "SZ000001"]], names=["datetime", "instrument"]
)


def _request(*fields: str, market: str = "csiall") -> ExternalFieldRequest:
    return ExternalFieldRequest(
        fields=tuple(fields),
        market=market,
        start_time=str(DATES[0].date()),
        end_time=str(DATES[-1].date()),
        provider_uri="/tmp/qlib",
        region="cn",
        freq="day",
    )


@pytest.fixture
def patched(monkeypatch: pytest.MonkeyPatch) -> dict:
    calls: dict = {"keys": [], "taxonomies": [], "index": []}

    def load_features(**kwargs) -> pd.DataFrame:
        calls["keys"].append((kwargs["market"], kwargs["start_time"], kwargs["end_time"]))
        return KEYS.to_frame(index=False).assign(**{"$close": 1.0})

    def exposure(config, panel, *, taxonomy, value_col):
        calls["taxonomies"].append(taxonomy)
        frame = panel[["datetime", "instrument"]].copy()
        frame[value_col] = f"{taxonomy}-A"
        return frame, {
            "provenance": [{"batch": taxonomy}],
            "membership_rows": 2,
            "coverage_ratio": 1.0,
            "industries": 1,
        }

    def index_series(request, instrument, fields):
        calls["index"].append((instrument, tuple(fields)))
        frame = pd.DataFrame({"datetime": DATES})
        for offset, field in enumerate(fields):
            frame[field] = 3000.0 + offset + np.arange(len(DATES))
        return frame

    def caps(config, panel, *, column, value_col):
        calls.setdefault("caps", []).append(column)
        frame = panel[["datetime", "instrument"]].copy()
        frame[value_col] = 1.0e10
        return frame, {
            "provenance": [{"batch": "cap"}],
            "coverage_ratio": 1.0,
            "non_positive_rows": 0,
        }

    monkeypatch.setattr(inputs, "load_qlib_features", load_features)
    monkeypatch.setattr(inputs, "build_industry_exposure_panel", exposure)
    monkeypatch.setattr(inputs, "attach_market_cap", caps)
    monkeypatch.setattr(inputs, "_load_index_series", index_series)
    return calls


def test_default_and_overridden_taxonomies() -> None:
    assert inputs.industry_taxonomies({}) == {
        "industry_sector": "sw_l1",
        "industry": "sw_l2",
        "industry_subindustry": "sw_l3",
    }
    overridden = inputs.industry_taxonomies(
        {"factor_panel": {"industry_taxonomies": {"industry": "sw_l1"}}}
    )
    assert overridden["industry"] == "sw_l1"
    assert overridden["industry_subindustry"] == "sw_l3"
    with pytest.raises(ValueError, match="unknown fields"):
        inputs.industry_taxonomies({"factor_panel": {"industry_taxonomies": {"sector": "sw_l1"}}})


def test_benchmark_defaults_to_the_output_universe_index() -> None:
    assert inputs.benchmark_instrument({}, "csi500") == "SH000905"
    assert inputs.benchmark_instrument({}, "CSI300") == "SH000300"
    assert inputs.benchmark_instrument({}, "csiall") is None
    assert (
        inputs.benchmark_instrument(
            {"factor_panel": {"benchmark_instrument": "sh000906"}}, "csi500"
        )
        == "SH000906"
    )


def test_loader_supplies_each_requested_field_with_its_source(patched: dict) -> None:
    load = inputs.make_external_fields_loader({}, output_market="csi500")
    fields = load(_request("benchmark_close", "industry", "industry_subindustry"))

    assert isinstance(fields, ExternalFieldSet)
    assert fields.names() == ("benchmark_close", "industry", "industry_subindustry")
    # Industry keys come from the evaluation universe over the requested window.
    assert patched["keys"] == [("csiall", str(DATES[0].date()), str(DATES[-1].date()))]
    assert patched["taxonomies"] == ["sw_l2", "sw_l3"]
    assert patched["index"] == [("SH000905", ("$close",))]

    manifest = fields.to_manifest()
    assert manifest["industry"]["source"]["taxonomy"] == "sw_l2"
    assert manifest["industry"]["source"]["dataset"] == "industry_membership"
    assert manifest["industry"]["source"]["keys_market"] == "csiall"
    assert manifest["benchmark_close"]["scope"] == "date"
    assert manifest["benchmark_close"]["source"]["instrument"] == "SH000905"
    assert (
        manifest["benchmark_close"]["source"]["selected_by"] == "default for output market csi500"
    )
    assert manifest["industry"]["rows"] == len(KEYS)


def test_loader_omits_benchmark_without_an_index(patched: dict) -> None:
    load = inputs.make_external_fields_loader({}, output_market="csiall")
    fields = load(_request("benchmark_close", "benchmark_open"))

    assert fields.names() == ()
    assert patched["index"] == []
    assert patched["keys"] == []


def test_explicit_benchmark_is_recorded(patched: dict) -> None:
    config = {"factor_panel": {"benchmark_instrument": "SH000300"}}
    load = inputs.make_external_fields_loader(config, output_market="csi500")
    fields = load(_request("benchmark_open", "benchmark_close"))

    assert patched["index"] == [("SH000300", ("$open", "$close"))]
    source = fields.to_manifest()["benchmark_open"]["source"]
    assert source["selected_by"] == "factor_panel.benchmark_instrument"
    assert source["qlib_field"] == "$open"


def test_loader_propagates_data_source_errors(
    monkeypatch: pytest.MonkeyPatch, patched: dict
) -> None:
    def broken(config, panel, *, taxonomy, value_col):
        raise ConnectionError("ClickHouse unreachable")

    monkeypatch.setattr(inputs, "build_industry_exposure_panel", broken)
    load = inputs.make_external_fields_loader({}, output_market="csi500")
    with pytest.raises(ConnectionError, match="unreachable"):
        load(_request("industry"))


def test_loader_rejects_a_taxonomy_with_no_labels(
    monkeypatch: pytest.MonkeyPatch, patched: dict
) -> None:
    def unlabeled(config, panel, *, taxonomy, value_col):
        frame = panel[["datetime", "instrument"]].copy()
        frame[value_col] = None
        return frame, {"provenance": None, "membership_rows": 0, "coverage_ratio": 0.0}

    monkeypatch.setattr(inputs, "build_industry_exposure_panel", unlabeled)
    load = inputs.make_external_fields_loader({}, output_market="csi500")
    with pytest.raises(ValueError, match="no 'sw_l3' label"):
        load(_request("industry_subindustry"))


def test_loader_keeps_partially_labeled_industry(
    monkeypatch: pytest.MonkeyPatch, patched: dict
) -> None:
    def partial(config, panel, *, taxonomy, value_col):
        frame = panel[["datetime", "instrument"]].copy()
        frame[value_col] = np.where(frame["instrument"] == "SH600000", "A", None)
        return frame, {"provenance": None, "membership_rows": 1, "coverage_ratio": 0.5}

    monkeypatch.setattr(inputs, "build_industry_exposure_panel", partial)
    fields = inputs.make_external_fields_loader({}, output_market="csi500")(_request("industry"))
    frame = fields.get("industry").frame
    assert frame["value"].isna().sum() == len(DATES)
    assert fields.to_manifest()["industry"]["source"]["coverage_ratio"] == 0.5


class _FakeD:
    def __init__(self, frame):
        self.frame = frame
        self.calls = []

    def features(self, instruments, fields, start_time, end_time, freq):
        self.calls.append((instruments, fields, start_time, end_time, freq))
        return self.frame


def _patch_qlib(monkeypatch: pytest.MonkeyPatch, frame) -> _FakeD:
    import qlib.data

    fake = _FakeD(frame)
    monkeypatch.setattr(inputs, "init_qlib", lambda **kwargs: None)
    monkeypatch.setattr(qlib.data, "D", fake)
    return fake


def test_index_series_reads_the_requested_instrument_as_fp64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = pd.MultiIndex.from_product([["SH000905"], DATES], names=["instrument", "datetime"])
    frame = pd.DataFrame(
        {"$open": np.arange(5, dtype="float32"), "$close": np.arange(5, dtype="float32")},
        index=index,
    )
    fake = _patch_qlib(monkeypatch, frame)

    series = inputs._load_index_series(_request("benchmark_close"), "SH000905", ["$open", "$close"])

    assert fake.calls == [
        (["SH000905"], ["$open", "$close"], str(DATES[0].date()), str(DATES[-1].date()), "day")
    ]
    assert list(series.columns) == ["datetime", "$open", "$close"]
    assert (series.dtypes[["$open", "$close"]] == "float64").all()


@pytest.mark.parametrize("empty", [None, pd.DataFrame()])
def test_index_series_fails_when_qlib_has_no_data(monkeypatch: pytest.MonkeyPatch, empty) -> None:
    _patch_qlib(monkeypatch, empty)
    with pytest.raises(ValueError, match="no \\['\\$close'\\] for benchmark 'SH000999'"):
        inputs._load_index_series(_request("benchmark_close"), "SH000999", ["$close"])


def test_index_gaps_stay_missing_in_the_supplied_field(
    monkeypatch: pytest.MonkeyPatch, patched: dict
) -> None:
    def gappy(request, instrument, fields):
        frame = pd.DataFrame({"datetime": DATES})
        frame[fields[0]] = [3000.0, np.nan, 3002.0, 3003.0, 3004.0]
        return frame

    monkeypatch.setattr(inputs, "_load_index_series", gappy)
    fields = inputs.make_external_fields_loader({}, output_market="csi500")(
        _request("benchmark_close")
    )
    assert fields.get("benchmark_close").frame["value"].isna().sum() == 1


def test_main_resolves_the_output_market_like_build_factor_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = {}

    def fake_build(*, config, factor_sets, market, external_fields_loader):
        seen["market"] = market
        return {
            "market": "x",
            "panel_shape": [0, 0],
            "feature_panel_path": "p",
            "feature_mapping_path": "m",
            "report_path": "r",
        }

    def fake_loader(config, *, output_market):
        seen["output_market"] = output_market
        return lambda request: None

    monkeypatch.setattr(inputs, "build_factor_panel", fake_build)
    monkeypatch.setattr(inputs, "make_external_fields_loader", fake_loader)
    config = {"data": {"market": "csi300"}, "factor_panel": {"market": "CSI500"}}
    monkeypatch.setattr(inputs, "load_config", lambda path: config)

    for argv, expected in [
        (["prog", "--config", "c.yaml", "--market", "csi1000"], "csi1000"),
        (["prog", "--config", "c.yaml"], "csi500"),
    ]:
        monkeypatch.setattr("sys.argv", argv)
        inputs.main()
        assert seen["output_market"] == expected

    config["factor_panel"] = {}
    monkeypatch.setattr("sys.argv", ["prog", "--config", "c.yaml"])
    inputs.main()
    assert seen["output_market"] == "csi300"


def test_market_cap_column_defaults_to_total_value() -> None:
    assert inputs.market_cap_column({}) == "total_mv"
    assert inputs.market_cap_column({"factor_panel": {"market_cap_column": "FREE_MV"}}) == "free_mv"
    with pytest.raises(ValueError, match="market_cap_column"):
        inputs.market_cap_column({"factor_panel": {"market_cap_column": "mv"}})


def test_loader_supplies_market_cap_on_shared_keys(patched: dict) -> None:
    load = inputs.make_external_fields_loader({}, output_market="csi500")
    fields = load(_request("industry", "market_cap"))

    assert fields.names() == ("industry", "market_cap")
    # One Qlib key load serves both the industry and the cap field.
    assert len(patched["keys"]) == 1
    assert patched["caps"] == ["total_mv"]
    source = fields.to_manifest()["market_cap"]["source"]
    assert source["dataset"] == "float_market_cap"
    assert source["market_cap_column"] == "total_mv"
    assert source["keys_market"] == "csiall"
    assert fields.get("market_cap").scope == "instrument"


@pytest.mark.parametrize("column", ["total_mv", "circ_mv", "free_mv"])
def test_loader_keeps_partial_market_cap_gaps_for_every_column(
    monkeypatch: pytest.MonkeyPatch, patched: dict, column: str
) -> None:
    seen: list[str] = []

    def partial(config, panel, *, column, value_col):
        seen.append(column)
        frame = panel[["datetime", "instrument"]].copy()
        frame[value_col] = 1.0e10
        frame.loc[frame.index[:3], value_col] = np.nan
        return frame, {"coverage_ratio": 0.7, "non_positive_rows": 0}

    monkeypatch.setattr(inputs, "attach_market_cap", partial)
    load = inputs.make_external_fields_loader(
        {"factor_panel": {"market_cap_column": column}}, output_market="csi500"
    )
    fields = load(_request("market_cap", market="csi500"))

    assert seen == [column]
    values = fields.get("market_cap").frame["value"]
    # A partial gap is a data gap: the missing keys stay NaN, nothing is filled.
    assert values.isna().sum() == 3
    assert values.notna().sum() == len(KEYS) - 3
    source = fields.to_manifest()["market_cap"]["source"]
    assert source["market_cap_column"] == column
    assert source["coverage_ratio"] == 0.7
    assert source["keys_market"] == "csi500"


def test_loader_rejects_a_market_cap_with_no_values(
    monkeypatch: pytest.MonkeyPatch, patched: dict
) -> None:
    def empty(config, panel, *, column, value_col):
        frame = panel[["datetime", "instrument"]].copy()
        frame[value_col] = np.nan
        return frame, {"coverage_ratio": 0.0}

    monkeypatch.setattr(inputs, "attach_market_cap", empty)
    load = inputs.make_external_fields_loader(
        {"factor_panel": {"market_cap_column": "circ_mv"}}, output_market="csi500"
    )
    with pytest.raises(ValueError, match="no 'circ_mv' value"):
        load(_request("market_cap"))
