from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from model_bench.core.vendor_codes import (
    VendorCodeResolver,
    collapse_vendor_join_collisions,
    is_legacy_bse_symbol,
    preferred_mirror_instrument,
    symbol_aliases,
)
from model_bench.data.filters import apply_trading_filters
from model_bench.data.industry import expand_membership_as_of, normalize_membership_frame
from model_bench.data.instrument_codes import (
    collapse_panel_vendor_collisions,
    require_legacy_bse_resolved,
    resolve_vendor_code_resolver,
)
from model_bench.data.market_cap import attach_market_cap, normalize_market_cap_frame
from model_bench.data.reference import maybe_join_reference_data


def _bse_map() -> VendorCodeResolver:
    return VendorCodeResolver.from_records(
        [
            {
                "vendor": "tushare",
                "vendor_code": "430047.BJ",
                "instrument": "920047.BJSE",
                "valid_from": "2020-11-24",
                "valid_to": "2025-10-09",
                "source": "code_change",
            },
            {
                "vendor": "tushare",
                "vendor_code": "837023.BJ",
                "instrument": "920123.BJSE",
                "valid_from": "2020-07-27",
                "valid_to": "2025-10-09",
                "source": "code_change",
            },
        ]
    )


def test_symbol_aliases_cover_vendor_formats() -> None:
    assert set(symbol_aliases("BJ430047")) >= {"BJ430047", "430047.BJ", "430047.BJSE"}


def test_resolver_is_bidirectional_and_ignores_as_of_dates() -> None:
    resolver = _bse_map()
    assert resolver.resolve("BJ430047") == "920047.BJSE"
    assert resolver.resolve("430047.BJ") == "920047.BJSE"
    assert resolver.resolve("430047.BJSE") == "920047.BJSE"
    assert resolver.resolve("920047.BJSE") == "920047.BJSE"
    assert resolver.resolve("BJ920047") == "920047.BJSE"
    # qlib 镜像在换码日之后仍用旧码；lookup 不能按 valid_to 切走
    assert resolver.resolve("BJ430047") == "920047.BJSE"


def test_resolver_does_not_use_last_three_digit_heuristic() -> None:
    resolver = _bse_map()
    assert resolver.resolve("837023.BJ") == "920123.BJSE"
    assert resolver.resolve("837023.BJ") != "920023.BJSE"


def test_resolver_does_not_rewrite_native_920_listings() -> None:
    resolver = _bse_map()
    assert resolver.resolve("920808.BJSE") == "920808.BJSE"
    assert resolver.resolve("BJ920808") == "920808.BJSE"


def test_resolver_unmapped_a_share_stays_format_conversion() -> None:
    resolver = _bse_map()
    assert resolver.resolve("SH600000") == "600000.XSHG"
    assert resolver.resolve("000001.SZ") == "000001.XSHE"


def test_resolve_series_maps_uniques_and_keeps_nulls() -> None:
    resolver = _bse_map()
    series = pd.Series(
        ["BJ430047", "SH600000", "BJ430047", None, "837023.BJ"],
        index=[10, 11, 12, 13, 14],
        name="instrument",
    )
    out = resolver.resolve_series(series)
    assert list(out.index) == [10, 11, 12, 13, 14]
    assert out.tolist()[:3] == ["920047.BJSE", "600000.XSHG", "920047.BJSE"]
    assert pd.isna(out.iloc[3])
    assert out.iloc[4] == "920123.BJSE"
    # Same codes as row-wise resolve; repeats do not change the mapping.
    expected = [None if pd.isna(v) else resolver.resolve(str(v)) for v in series]
    aligned = [None if pd.isna(v) else v for v in out.tolist()]
    assert aligned == expected


def test_resolver_rejects_alias_mapped_to_two_instruments() -> None:
    with pytest.raises(ValueError, match="maps to both"):
        VendorCodeResolver.from_records(
            [
                {"vendor_code": "430047.BJ", "instrument": "920047.BJSE"},
                {"vendor_code": "BJ430047", "instrument": "920999.BJSE"},
            ]
        )


def test_maybe_join_keeps_qlib_mirror_code_after_920_resolve(monkeypatch) -> None:
    base_df = pd.DataFrame(
        {
            "datetime": ["2025-10-10", "2025-10-10"],
            "instrument": ["BJ430047", "SH600000"],
            "close": [10.0, 20.0],
        }
    )
    captured: dict[str, object] = {}

    def _fake_bundle(*args, **kwargs):
        captured["symbols"] = kwargs.get("symbols")
        return (
            pd.DataFrame(
                {
                    "trade_date": [pd.Timestamp("2025-10-10").date()] * 2,
                    "wind_code": ["920047.BJ", "600000.SH"],
                    "paused": [False, False],
                    "is_st": [False, False],
                    "limit_exempt": [False, False],
                }
            ),
            {"daily_status": {"rows": 2, "columns": ["paused"]}},
        )

    monkeypatch.setattr(
        "model_bench.data.reference.load_warehouse_reference_bundle",
        _fake_bundle,
    )
    config = {
        "reference": {
            "enabled": True,
            "columns": ["paused", "is_st", "limit_exempt"],
            "vendor_code_resolver": _bse_map(),
        }
    }
    out, stats = maybe_join_reference_data(base_df, config)
    assert out["instrument"].tolist() == ["BJ430047", "SH600000"]
    assert out["wind_code"].tolist() == ["920047.BJ", "600000.SH"]
    assert captured["symbols"] == ["600000.SH", "920047.BJ"]
    assert stats["matched_rows"] == 2
    assert stats["matched_ratio"] == 1.0
    assert stats["vendor_code_map_size"] > 0
    assert stats["unresolved_legacy_bse"] == []
    assert stats["resolve_collisions"] == []


def test_maybe_join_reports_same_day_rename_aliases_without_dropping(monkeypatch) -> None:
    resolver = VendorCodeResolver.from_records(
        [{"vendor_code": "601313.SH", "instrument": "601360.XSHG"}]
    )
    base_df = pd.DataFrame(
        {
            "datetime": ["2015-06-01", "2015-06-01", "2015-06-01"],
            "instrument": ["SH601313", "SH601360", "SH600000"],
            "close": [10.0, 11.0, 20.0],
        }
    )

    def _fake_bundle(*args, **kwargs):
        assert kwargs.get("symbols") == ["600000.SH", "601360.SH"]
        return (
            pd.DataFrame(
                {
                    "trade_date": [pd.Timestamp("2015-06-01").date()] * 2,
                    "wind_code": ["601360.SH", "600000.SH"],
                    "paused": [True, False],
                    "is_st": [True, False],
                    "limit_exempt": [False, False],
                }
            ),
            {"daily_status": {"rows": 2, "columns": ["paused"]}},
        )

    monkeypatch.setattr(
        "model_bench.data.reference.load_warehouse_reference_bundle",
        _fake_bundle,
    )
    out, stats = maybe_join_reference_data(
        base_df,
        {
            "reference": {
                "enabled": True,
                "columns": ["paused", "is_st", "limit_exempt"],
                "vendor_code_resolver": resolver,
            }
        },
    )
    assert out["instrument"].tolist() == ["SH601313", "SH601360", "SH600000"]
    assert out["wind_code"].tolist() == ["601360.SH", "601360.SH", "600000.SH"]
    assert out["paused"].tolist() == [True, True, False]
    assert stats["rows_before"] == 3
    assert stats["rows_after"] == 3
    assert stats["matched_rows"] == 3
    assert len(stats["resolve_collisions"]) == 1
    collision = stats["resolve_collisions"][0]
    assert collision["vendor_join"] == "601360.XSHG"
    assert collision["kept_instrument"] == "SH601360"
    assert collision["dropped_instruments"] == ["SH601313"]


def test_maybe_join_still_fails_closed_when_bse_map_missing(monkeypatch) -> None:
    base_df = pd.DataFrame(
        {"datetime": ["2025-10-10"], "instrument": ["BJ430047"], "close": [10.0]}
    )

    def _fake_bundle(*args, **kwargs):
        return (
            pd.DataFrame(
                {
                    "trade_date": [pd.Timestamp("2025-10-10").date()],
                    "wind_code": ["920047.BJ"],
                    "paused": [False],
                    "is_st": [False],
                    "limit_exempt": [False],
                }
            ),
            {"daily_status": {"rows": 1}},
        )

    monkeypatch.setattr(
        "model_bench.data.reference.load_warehouse_reference_bundle",
        _fake_bundle,
    )
    config = {"reference": {"enabled": True, "columns": ["paused", "is_st", "limit_exempt"]}}
    with pytest.raises(ValueError, match="BJ430047"):
        maybe_join_reference_data(base_df, config)


def test_expand_membership_joins_old_qlib_code_to_new_warehouse_instrument() -> None:
    membership = normalize_membership_frame(
        pd.DataFrame(
            {
                "instrument": ["920047.BJSE"],
                "taxonomy": ["sw_l1"],
                "industry_code": ["801880"],
                "industry_name": ["汽车"],
                "valid_from": ["2024-01-02"],
                "valid_to": [None],
                "derivation": ["interval_record"],
                "source": ["tushare"],
            }
        )
    )
    panel = pd.DataFrame({"datetime": pd.to_datetime(["2024-06-03"]), "instrument": ["BJ430047"]})
    out = expand_membership_as_of(membership, panel, resolver=_bse_map())
    assert out["instrument"].tolist() == ["BJ430047"]
    assert out["industry"].tolist() == ["801880"]


def test_attach_market_cap_joins_via_resolver(monkeypatch) -> None:
    caps = normalize_market_cap_frame(
        pd.DataFrame(
            {
                "instrument": ["920047.BJSE", "600000.XSHG"],
                "datetime": ["2024-06-03", "2024-06-03"],
                "market_cap": [1.1e9, 1.2e11],
            }
        )
    )
    monkeypatch.setattr("model_bench.data.market_cap.fetch_market_cap", lambda config, **kw: caps)
    panel = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-06-03", "2024-06-03"]),
            "instrument": ["BJ430047", "SH600000"],
        }
    )
    out, stats = attach_market_cap(
        {"reference": {"vendor_code_resolver": _bse_map()}},
        panel,
    )
    assert out["instrument"].tolist() == ["BJ430047", "SH600000"]
    assert out["market_cap"].tolist() == [1.1e9, 1.2e11]
    assert stats["covered_rows"] == 2
    assert stats["resolve_collisions"] == []


def test_preferred_mirror_instrument_keeps_current_qlib_code() -> None:
    assert preferred_mirror_instrument("601360.XSHG", ["SH601313", "SH601360"]) == "SH601360"


def test_collapse_vendor_join_collisions_keeps_current_code_and_reports() -> None:
    resolver = VendorCodeResolver.from_records(
        [{"vendor_code": "601313.SH", "instrument": "601360.XSHG"}]
    )
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2015-06-01", "2015-06-01", "2015-06-02"]),
            "instrument": ["SH601313", "SH601360", "SH601313"],
            "_vendor_join": resolver.resolve_series(["SH601313", "SH601360", "SH601313"]),
        }
    )
    collapsed, collisions = collapse_vendor_join_collisions(
        frame, date_col="datetime", instrument_col="instrument"
    )
    assert collapsed["instrument"].tolist() == ["SH601360", "SH601313"]
    assert collapsed["datetime"].tolist() == list(pd.to_datetime(["2015-06-01", "2015-06-02"]))
    assert len(collisions) == 1
    assert collisions[0]["vendor_join"] == "601360.XSHG"
    assert collisions[0]["kept_instrument"] == "SH601360"
    assert collisions[0]["dropped_instruments"] == ["SH601313"]
    assert collisions[0]["overlap_dates"] == 1


def test_collapse_vendor_join_collisions_only_drops_overlap_rows() -> None:
    resolver = VendorCodeResolver.from_records(
        [{"vendor_code": "601313.SH", "instrument": "601360.XSHG"}]
    )
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2015-06-01"] * 4),
            "instrument": ["SZ000001", "SH601313", "SH600000", "SH601360"],
            "extra": [1, 2, 3, 4],
            "_vendor_join": resolver.resolve_series(
                ["SZ000001", "SH601313", "SH600000", "SH601360"]
            ),
        }
    )
    collapsed, collisions = collapse_vendor_join_collisions(
        frame, date_col="datetime", instrument_col="instrument"
    )
    assert collapsed["instrument"].tolist() == ["SZ000001", "SH600000", "SH601360"]
    assert collapsed["extra"].tolist() == [1, 3, 4]
    assert collisions[0]["dropped_instruments"] == ["SH601313"]


def test_collapse_panel_vendor_collisions_is_the_only_drop() -> None:
    resolver = VendorCodeResolver.from_records(
        [{"vendor_code": "601313.SH", "instrument": "601360.XSHG"}]
    )
    panel = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2015-06-01"] * 3),
            "instrument": ["SH601313", "SH601360", "SH600000"],
            "close": [10.0, 11.0, 20.0],
        }
    )
    out, stats = collapse_panel_vendor_collisions(
        panel, {"reference": {"vendor_code_resolver": resolver}}
    )
    assert out["instrument"].tolist() == ["SH601360", "SH600000"]
    assert stats["rows_before"] == 3
    assert stats["rows_after"] == 2
    assert stats["resolve_collisions"][0]["dropped_instruments"] == ["SH601313"]


def test_apply_trading_filters_fails_closed_when_reference_join_drops_rows(monkeypatch) -> None:
    panel = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2015-06-01"] * 3),
            "instrument": ["SH601313", "SH601360", "SH600000"],
            "close": [10.0, 11.0, 20.0],
        }
    )

    def _fake_join(df, config, **kwargs):
        out = df.loc[df["instrument"] != "SH601313"].copy()
        out["paused"] = False
        out["is_st"] = False
        out["has_bar"] = True
        return out, {"matched_ratio": 1.0, "matched_rows": 2}

    monkeypatch.setattr("model_bench.data.filters.maybe_join_reference_data", _fake_join)
    with pytest.raises(ValueError, match="must not drop instruments"):
        apply_trading_filters(
            panel,
            data_config={"freq": "day"},
            filter_config={
                "enabled": True,
                "flag_source": "reference",
                "drop_st": True,
                "drop_suspended": True,
                "drop_new_listing": False,
                "drop_limit_up_down": False,
            },
            pipeline_config={"reference": {"enabled": True}},
        )


def test_apply_trading_filters_marks_both_rename_aliases_suspended(monkeypatch) -> None:
    resolver = VendorCodeResolver.from_records(
        [{"vendor_code": "601313.SH", "instrument": "601360.XSHG"}]
    )
    panel = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2015-06-01"] * 3),
            "instrument": ["SH601313", "SH601360", "SH600000"],
            "close": [10.0, 11.0, 20.0],
        }
    )

    def _fake_bundle(*args, **kwargs):
        return (
            pd.DataFrame(
                {
                    "trade_date": [pd.Timestamp("2015-06-01").date()] * 2,
                    "wind_code": ["601360.SH", "600000.SH"],
                    "paused": [True, False],
                    "is_st": [True, False],
                    "has_bar": [True, True],
                    "limit_exempt": [False, False],
                    "high_limit": [12.0, 22.0],
                    "low_limit": [8.0, 18.0],
                    "close_raw": [10.0, 20.0],
                }
            ),
            {"daily_status": {"rows": 2}},
        )

    monkeypatch.setattr(
        "model_bench.data.reference.load_warehouse_reference_bundle",
        _fake_bundle,
    )
    filtered, stats = apply_trading_filters(
        panel,
        data_config={"freq": "day"},
        filter_config={
            "enabled": True,
            "flag_source": "reference",
            "drop_st": True,
            "drop_suspended": True,
            "drop_new_listing": False,
            "drop_limit_up_down": False,
        },
        pipeline_config={
            "reference": {
                "enabled": True,
                "columns": [
                    "paused",
                    "is_st",
                    "has_bar",
                    "limit_exempt",
                    "high_limit",
                    "low_limit",
                    "close_raw",
                ],
                "vendor_code_resolver": resolver,
            }
        },
    )
    assert filtered["instrument"].tolist() == ["SH600000"]
    assert stats["rows_before"] == 3
    assert stats["rows_after"] == 1


def test_attach_market_cap_collapses_same_day_rename_aliases(monkeypatch) -> None:
    resolver = VendorCodeResolver.from_records(
        [{"vendor_code": "601313.SH", "instrument": "601360.XSHG"}]
    )
    caps = normalize_market_cap_frame(
        pd.DataFrame(
            {
                "instrument": ["601360.XSHG", "600000.XSHG"],
                "datetime": ["2015-06-01", "2015-06-01"],
                "market_cap": [3.3e10, 1.2e11],
            }
        )
    )
    monkeypatch.setattr("model_bench.data.market_cap.fetch_market_cap", lambda config, **kw: caps)
    panel = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2015-06-01", "2015-06-01", "2015-06-01"]),
            "instrument": ["SH601313", "SH601360", "SH600000"],
        }
    )
    out, stats = attach_market_cap(
        {"reference": {"vendor_code_resolver": resolver}},
        panel,
    )
    assert out["instrument"].tolist() == ["SH601313", "SH601360", "SH600000"]
    assert out["market_cap"].tolist() == [3.3e10, 3.3e10, 1.2e11]
    assert stats["panel_rows"] == 3
    assert stats["covered_rows"] == 3
    assert len(stats["resolve_collisions"]) == 1
    collision = stats["resolve_collisions"][0]
    assert collision["vendor_join"] == "601360.XSHG"
    assert collision["kept_instrument"] == "SH601360"
    assert collision["dropped_instruments"] == ["SH601313"]
    assert collision["overlap_dates"] == 1


def test_resolve_vendor_code_resolver_uses_injected_records() -> None:
    resolver = resolve_vendor_code_resolver(
        {
            "reference": {
                "instrument_code_map": [{"vendor_code": "430047.BJ", "instrument": "920047.BJSE"}]
            }
        }
    )
    assert resolver.resolve("BJ430047") == "920047.BJSE"


def test_resolve_vendor_code_resolver_identity_without_clickhouse_host() -> None:
    resolver = resolve_vendor_code_resolver({"clickhouse": {"database": "quant_ods"}})
    assert resolver.size == 0
    assert resolver.resolve("BJ430047") == "430047.BJSE"


def test_machine_wide_ch_host_does_not_turn_on_live_reads(monkeypatch) -> None:
    # Internal #466: CH_HOST is set on every machine that reads ClickHouse; a config that declares
    # no ClickHouse source must still get the identity resolver, not a live query.
    monkeypatch.setenv("CH_HOST", "192.0.2.1")

    def _unexpected_fetch(config):
        raise AssertionError(f"live instrument map read for {config}")

    monkeypatch.setattr(
        "model_bench.data.instrument_codes.fetch_instrument_code_map", _unexpected_fetch
    )
    resolver = resolve_vendor_code_resolver({})
    assert resolver.size == 0
    assert resolver.resolve("BJ430047") == "430047.BJSE"


def test_is_legacy_bse_symbol_detects_old_prefixes_only() -> None:
    assert is_legacy_bse_symbol("BJ430047")
    assert is_legacy_bse_symbol("837023.BJ")
    assert is_legacy_bse_symbol("870001.BJSE")
    assert not is_legacy_bse_symbol("BJ920047")
    assert not is_legacy_bse_symbol("SH600000")
    assert not is_legacy_bse_symbol("920808.BJSE")


def test_require_legacy_bse_resolved_lists_unmapped_codes() -> None:
    resolver = _bse_map()
    with pytest.raises(ValueError, match=r"1 legacy BSE.*BJ831999"):
        require_legacy_bse_resolved(resolver, ["BJ430047", "BJ831999"])
    assert require_legacy_bse_resolved(VendorCodeResolver(), ["BJ430047"]) == []
    assert require_legacy_bse_resolved(resolver, ["BJ430047", "SH600000"]) == []
    assert (
        require_legacy_bse_resolved(
            resolver,
            ["BJ831999"],
            config={"reference": {"require_legacy_bse_resolved": False}},
        )
        == []
    )


def test_maybe_join_fails_closed_on_unmapped_legacy_bse(monkeypatch) -> None:
    monkeypatch.setattr(
        "model_bench.data.reference.load_warehouse_reference_bundle",
        lambda *a, **k: (
            pd.DataFrame(
                {
                    "trade_date": [pd.Timestamp("2025-10-10").date()],
                    "wind_code": ["920047.BJ"],
                    "paused": [False],
                    "is_st": [False],
                    "limit_exempt": [False],
                }
            ),
            {"daily_status": {"rows": 1}},
        ),
    )
    config = {
        "reference": {
            "enabled": True,
            "columns": ["paused", "is_st", "limit_exempt"],
            "vendor_code_resolver": _bse_map(),
        }
    }
    panel = pd.DataFrame(
        {"datetime": ["2025-10-10", "2025-10-10"], "instrument": ["BJ430047", "BJ831999"]}
    )
    with pytest.raises(ValueError, match="BJ831999"):
        maybe_join_reference_data(panel, config)


def test_resolver_loads_from_highfreq_config_path(tmp_path: Path, monkeypatch) -> None:
    hf = tmp_path / "hf.yaml"
    hf.write_text("clickhouse:\n  host: 192.0.2.1\n  database: quant_ods\n", encoding="utf-8")

    def _fake_fetch(config):
        assert config["clickhouse"]["host"] == "192.0.2.1"
        return pd.DataFrame([{"vendor_code": "430047.BJ", "instrument": "920047.BJSE"}])

    monkeypatch.setattr("model_bench.data.instrument_codes.fetch_instrument_code_map", _fake_fetch)
    resolver = resolve_vendor_code_resolver({"reference": {"highfreq_config_path": str(hf)}})
    assert resolver.resolve("BJ430047") == "920047.BJSE"


def test_resolver_raises_when_clickhouse_map_is_empty(monkeypatch) -> None:
    monkeypatch.setattr(
        "model_bench.data.instrument_codes.fetch_instrument_code_map",
        lambda config: pd.DataFrame(
            columns=["vendor", "vendor_code", "instrument", "valid_from", "valid_to", "source"]
        ),
    )
    with pytest.raises(ValueError, match="returned no rows"):
        resolve_vendor_code_resolver({"reference": {"clickhouse": {"host": "192.0.2.1"}}})


def test_wind_spellings_list_every_vendor_code_of_one_instrument() -> None:
    resolver = VendorCodeResolver.from_records(
        [{"vendor_code": "430017.BJ", "instrument": "920017.BJ"}]
    )

    assert resolver.wind_spellings("BJ920017") == ("430017.BJ", "920017.BJ")
    assert resolver.wind_spellings("430017.BJ") == ("430017.BJ", "920017.BJ")
    assert resolver.wind_spellings("SZ000001") == ("000001.SZ",)
    assert VendorCodeResolver().wind_spellings("BJ920017") == ("920017.BJ",)
