from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from model_bench.data import reference as reference_module
from model_bench.data.config import validate_data_config
from model_bench.data.dataset import build_feature_panel
from model_bench.data.filters import apply_trading_filters
from model_bench.data.reference import JOIN_KEYS, maybe_join_reference_data
from model_bench.data.reference_tables import (
    normalize_reference_frame,
)


def test_maybe_join_reference_data_merges_on_qlib_instrument(monkeypatch) -> None:
    base_df = pd.DataFrame(
        {
            "datetime": ["2025-01-20", "2025-01-20", "2025-01-21"],
            "instrument": ["SZ000001", "SH600000", "SZ000001"],
            "close": [10.0, 20.0, 10.5],
        }
    )

    def _fake_bundle(*args, **kwargs):
        reference_df = pd.DataFrame(
            {
                "trade_date": [
                    pd.Timestamp("2025-01-20").date(),
                    pd.Timestamp("2025-01-21").date(),
                ],
                "wind_code": ["000001.SZ", "000001.SZ"],
                "paused": [0, 1],
                "is_st": [False, False],
                "adj_factor": [1.0, 1.1],
            }
        )
        return reference_df, {"daily_status": {"rows": 2, "columns": ["paused"]}}

    monkeypatch.setattr(
        "model_bench.data.reference.load_warehouse_reference_bundle",
        _fake_bundle,
    )

    config = {
        "reference": {
            "enabled": True,
            "instrument_format": "qlib",
            "join_daily_status": True,
            "join_is_st": True,
            "join_adj_factor": True,
            "columns": ["paused", "is_st", "adj_factor"],
            # 600000 有一行没有参考数据；本例只看 join 结果，显式放开匹配率门槛
            "min_match_ratio": 0.0,
        }
    }
    out, stats = maybe_join_reference_data(base_df, config)

    assert stats["min_match_ratio"] == 0.0
    assert out["wind_code"].tolist() == ["000001.SZ", "600000.SH", "000001.SZ"]
    assert out.loc[0, "paused"] == 0
    assert pd.isna(out.loc[1, "paused"])
    assert out.loc[2, "paused"] == 1
    assert out.loc[0, "adj_factor"] == 1.0
    assert pd.isna(out.loc[1, "adj_factor"])
    assert out.loc[2, "adj_factor"] == 1.1
    assert stats["enabled"] is True
    assert stats["matched_rows"] == 2
    assert stats["coverage"]["paused"]["non_null_rows"] == 2


def test_maybe_join_reference_data_fails_closed_below_min_match_ratio(monkeypatch) -> None:
    """A panel row without reference data would pass every reference-based filter,
    so the default (min_match_ratio=1.0) refuses a partial match and names the gap."""
    base_df = pd.DataFrame(
        {
            "datetime": ["2025-01-20", "2025-01-20", "2025-01-21"],
            "instrument": ["SZ000001", "SH600000", "SZ000001"],
            "close": [10.0, 20.0, 10.5],
        }
    )

    def _fake_bundle(*args, **kwargs):
        return (
            pd.DataFrame(
                {
                    "trade_date": [pd.Timestamp("2025-01-20").date()],
                    "wind_code": ["000001.SZ"],
                    "paused": [0],
                }
            ),
            {"daily_status": {"rows": 1, "columns": ["paused"]}},
        )

    monkeypatch.setattr("model_bench.data.reference.load_warehouse_reference_bundle", _fake_bundle)
    config = {"reference": {"enabled": True, "columns": ["paused"]}}

    with pytest.raises(
        ValueError, match=r"33\.3333%.*min_match_ratio=1\.0.*SH600000.*2025-01-20\.\.2025-01-21"
    ):
        maybe_join_reference_data(base_df, config)

    # An explicit, lower threshold lets the same join through and is echoed in stats.
    config["reference"]["min_match_ratio"] = 0.3
    _, stats = maybe_join_reference_data(base_df, config)
    assert stats["matched_rows"] == 1
    assert stats["min_match_ratio"] == 0.3

    config["reference"]["min_match_ratio"] = 1.5
    with pytest.raises(ValueError, match="within \\[0, 1\\]"):
        maybe_join_reference_data(base_df, config)


def test_maybe_join_reference_data_anchors_coverage_on_daily_status_row(monkeypatch) -> None:
    """A key with close_raw / adj_factor but no daily_status row is *not* covered: every
    tradability flag derived from it would be NULL and the filter would wave it through."""
    base_df = pd.DataFrame(
        {
            "datetime": ["2025-01-20", "2025-01-20"],
            "instrument": ["SZ000001", "SH600000"],
            "close": [10.0, 20.0],
        }
    )

    def _fake_bundle(*args, **kwargs):
        return (
            pd.DataFrame(
                {
                    "trade_date": [pd.Timestamp("2025-01-20").date()] * 2,
                    "wind_code": ["000001.SZ", "600000.SH"],
                    "paused": [False, None],
                    "is_st": [False, None],
                    "limit_exempt": [False, None],
                    "high_limit": [10.8, None],
                    "low_limit": [8.9, None],
                    "close_raw": [10.0, 20.0],
                    "adj_factor": [1.5, 2.0],
                }
            ),
            {"daily_status": {"rows": 1}, "daily_bar": {"rows": 2}, "adj_factor": {"rows": 2}},
        )

    monkeypatch.setattr("model_bench.data.reference.load_warehouse_reference_bundle", _fake_bundle)
    config = {"reference": {"enabled": True}}

    with pytest.raises(ValueError, match=r"50\.0000%.*no daily_status row.*SH600000"):
        maybe_join_reference_data(base_df, config)

    config["reference"]["min_match_ratio"] = 0.5
    out, stats = maybe_join_reference_data(base_df, config)
    assert stats["matched_on"] == "daily_status_row"
    assert stats["matched_rows"] == 1
    assert out.loc[out["instrument"] == "SH600000", "adj_factor"].tolist() == [2.0]


def test_maybe_join_reference_data_requires_a_status_anchor_column(monkeypatch) -> None:
    base_df = pd.DataFrame(
        {"datetime": ["2025-01-20"], "instrument": ["SZ000001"], "close": [10.0]}
    )
    monkeypatch.setattr(
        "model_bench.data.reference.load_warehouse_reference_bundle",
        lambda *a, **k: (
            pd.DataFrame(
                {
                    "trade_date": [pd.Timestamp("2025-01-20").date()],
                    "wind_code": ["000001.SZ"],
                    "high_limit": [10.8],
                    "low_limit": [8.9],
                }
            ),
            {},
        ),
    )
    config = {"reference": {"enabled": True, "columns": ["high_limit", "low_limit"]}}
    with pytest.raises(ValueError, match="anchored on the daily_status row"):
        maybe_join_reference_data(base_df, config)

    # Without any status table the fallback is "any reference value", stated in stats.
    config["reference"].update({"join_daily_status": False, "join_is_st": False})
    _, stats = maybe_join_reference_data(base_df, config)
    assert stats["matched_on"] == "any_reference_column"
    assert stats["matched_ratio"] == 1.0


def test_load_local_reference_bundle_refuses_to_pad_non_null_columns(tmp_path: Path) -> None:
    """A bundle without `paused` must not be padded with NULL: the filter's column check
    would pass while every suspension flag it derives stays NULL."""
    bundle_path = tmp_path / "reference_bundle.parquet"
    pd.DataFrame(
        {
            "trade_date": ["2025-01-20"],
            "wind_code": ["000001.SZ"],
            "is_st": [0],
            "limit_exempt": [False],
        }
    ).to_parquet(bundle_path, index=False)
    config = {
        "reference": {
            "enabled": True,
            "local_bundle_path": str(bundle_path),
            "columns": ["paused", "is_st", "limit_exempt", "has_bar", "high_limit"],
        }
    }

    with pytest.raises(ValueError, match=r"\['paused'\].*declares non-null"):
        reference_module.load_local_reference_bundle(
            config, start_date="2025-01-20", end_date="2025-01-20"
        )

    # Nullable columns the bundle lacks are still padded (has_bar is NULL before 2008).
    config["reference"]["columns"] = ["is_st", "limit_exempt", "has_bar", "high_limit"]
    out, _ = reference_module.load_local_reference_bundle(
        config, start_date="2025-01-20", end_date="2025-01-20"
    )
    assert out["has_bar"].isna().all()
    assert out["high_limit"].isna().all()


def test_status_anchor_columns_are_non_null_in_the_catalog() -> None:
    """Coverage is anchored on columns the data-connector catalog declares non-null, so
    "present" really means "the daily_status row exists". Guard against catalog drift."""
    from data_connector.catalog import get_dataset_spec

    spec = get_dataset_spec("reference_status")
    for column in reference_module.STATUS_ANCHOR_COLUMNS:
        assert spec.column(column).nullable is False, column
    for bundle_col, (dataset, catalog_col) in reference_module.CATALOG_COLUMN_MAP.items():
        assert catalog_col in get_dataset_spec(dataset).column_names, bundle_col


def test_maybe_join_reference_data_preserves_wind_code_source_column(monkeypatch) -> None:
    base_df = pd.DataFrame(
        {
            "datetime": ["2025-01-20", "2025-01-21"],
            "wind_code": ["000001.SZ", "600000.SH"],
            "paused": [99, 99],
            "close": [10.0, 20.0],
        }
    )

    def _fake_bundle(*args, **kwargs):
        reference_df = pd.DataFrame(
            {
                "trade_date": [
                    pd.Timestamp("2025-01-20").date(),
                    pd.Timestamp("2025-01-21").date(),
                ],
                "wind_code": ["000001.SZ", "600000.SH"],
                "paused": [0, 1],
            }
        )
        return reference_df, {"daily_status": {"rows": 2, "columns": ["paused"]}}

    monkeypatch.setattr(
        "model_bench.data.reference.load_warehouse_reference_bundle",
        _fake_bundle,
    )

    out, stats = maybe_join_reference_data(
        base_df,
        {
            "reference": {
                "enabled": True,
                "instrument_format": "wind",
                "columns": ["paused"],
            }
        },
        instrument_col="wind_code",
    )

    assert out["wind_code"].tolist() == ["000001.SZ", "600000.SH"]
    assert out["paused"].tolist() == [0, 1]
    assert stats["matched_rows"] == 2


def test_maybe_join_reference_data_supports_local_bundle(tmp_path: Path) -> None:
    bundle_path = tmp_path / "reference_bundle.parquet"
    pd.DataFrame(
        {
            "trade_date": ["2025-01-20", "2025-01-21"],
            "wind_code": ["000001.SZ", "600000.SH"],
            "paused": [0, 1],
            "is_st": [0, 0],
            "high_limit": [10.8, 21.0],
            "low_limit": [9.5, 19.0],
            "pre_close": [10.0, 20.0],
        }
    ).to_parquet(bundle_path, index=False)

    base_df = pd.DataFrame(
        {
            "datetime": ["2025-01-20", "2025-01-21"],
            "instrument": ["SZ000001", "SH600000"],
            "close": [10.0, 20.0],
        }
    )

    out, stats = maybe_join_reference_data(
        base_df,
        {
            "reference": {
                "enabled": True,
                "local_bundle_path": str(bundle_path),
                "instrument_format": "qlib",
                "columns": ["paused", "is_st", "high_limit", "low_limit", "pre_close"],
            }
        },
    )

    assert out["wind_code"].tolist() == ["000001.SZ", "600000.SH"]
    assert out["paused"].tolist() == [0, 1]
    assert out["high_limit"].tolist() == [10.8, 21.0]
    assert stats["source"] == "local_bundle"
    assert stats["matched_rows"] == 2
    assert stats["tables"]["local_bundle"]["path"] == str(bundle_path)


def test_build_feature_panel_includes_reference_stats(tmp_path: Path, monkeypatch) -> None:
    raw_df = pd.DataFrame(
        {
            "datetime": pd.to_datetime(
                [
                    "2025-01-20",
                    "2025-01-20",
                    "2025-01-21",
                    "2025-01-21",
                    "2025-01-22",
                    "2025-01-22",
                ]
            ),
            "instrument": [
                "SZ000001",
                "SH600000",
                "SZ000001",
                "SH600000",
                "SZ000001",
                "SH600000",
            ],
            "open": [10.0, 20.0, 10.2, 20.2, 10.4, 20.4],
            "low": [9.8, 19.8, 10.0, 20.0, 10.2, 20.2],
            "high": [10.3, 20.3, 10.5, 20.5, 10.7, 20.7],
            "close": [10.1, 20.1, 10.3, 20.3, 10.6, 20.6],
            "volume": [100, 200, 110, 210, 120, 220],
            "amount": [1010, 4020, 1133, 4263, 1272, 4532],
        }
    )

    def _fake_load_raw_kline_data(**kwargs):
        feature_cols = ["open", "low", "high", "close", "volume", "amount"]
        feature_mapping = {col: col for col in feature_cols}
        return raw_df.copy(), feature_cols, feature_mapping

    def _fake_apply_trading_filters(df, data_config, filter_config, *, pipeline_config=None):
        return df.copy(), {"enabled": False, "rows_before": len(df), "rows_after": len(df)}

    def _fake_reference_join(df, config, *, date_col, instrument_col):
        out = df.copy()
        out["wind_code"] = [
            "000001.SZ",
            "600000.SH",
            "000001.SZ",
            "600000.SH",
            "000001.SZ",
            "600000.SH",
        ]
        out["paused"] = [0, 0, 0, 1, 0, 0]
        return out, {
            "enabled": True,
            "matched_rows": 6,
            "coverage": {"paused": {"non_null_rows": 6}},
        }

    monkeypatch.setattr("model_bench.data.dataset.load_raw_kline_data", _fake_load_raw_kline_data)
    monkeypatch.setattr(
        "model_bench.data.dataset.apply_trading_filters", _fake_apply_trading_filters
    )
    monkeypatch.setattr("model_bench.data.dataset.maybe_join_reference_data", _fake_reference_join)

    config = {
        "data": {
            "provider_uri": str(tmp_path),
            "market": "csi500",
            "freq": "day",
            "start_time": "2025-01-20",
            "end_time": "2025-01-22",
            "region": "cn",
        },
        "features": {
            "input_type": "raw_kline",
            "raw_kline_cols": ["open", "low", "high", "close", "volume", "amount"],
        },
        "preprocess": {
            "enabled": True,
            "raw_kline_enabled": False,
        },
        "labels": {
            "close_col": "close",
            "horizons": [1],
            "trade_delay": 1,
            "label_cols": ["label_1d"],
        },
        "dataset": {
            "lookback": 2,
            "drop_nan_window": True,
        },
        "split": {
            "method": "time",
            "train_start": "2025-01-20",
            "train_end": "2025-01-21",
            "valid_start": "2025-01-22",
            "valid_end": "2025-01-22",
            "test_start": "2025-01-23",
            "test_end": "2025-01-23",
        },
        "outputs": {
            "feature_panel_path": str(tmp_path / "panel.parquet"),
            "feature_mapping_path": str(tmp_path / "mapping.json"),
            "dataset_path": str(tmp_path / "dataset.npz"),
            "report_path": str(tmp_path / "report.txt"),
        },
        "reference": {
            "enabled": True,
        },
        "trading_filter": {
            "enabled": False,
        },
    }

    panel_df, feature_cols, stats = build_feature_panel(config)

    assert feature_cols == ["open", "low", "high", "close", "volume", "amount"]
    assert "wind_code" in panel_df.columns
    assert "paused" in panel_df.columns
    assert stats["reference"]["enabled"] is True
    assert stats["reference"]["matched_rows"] == 6
    assert Path(config["outputs"]["feature_panel_path"]).exists()


def test_validate_data_config_requires_reference_source_when_enabled(tmp_path: Path) -> None:
    config = {
        "paths": {
            "shared_data_root": str(tmp_path / "shared"),
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
            "feature_dir": str(tmp_path / "feature"),
            "dataset_dir": str(tmp_path / "dataset"),
            "report_dir": str(tmp_path / "report"),
            "output_dir": str(tmp_path / "output"),
        },
        "data": {
            "provider_uri": str(tmp_path / "qlib"),
            "market": "csi500",
            "freq": "day",
            "start_time": "2025-01-20",
            "end_time": "2025-01-22",
            "region": "cn",
        },
        "features": {
            "input_type": "raw_kline",
        },
        "preprocess": {
            "enabled": False,
        },
        "labels": {
            "close_col": "close",
            "horizons": [1],
            "label_cols": ["label_1d"],
            "trade_delay": 1,
        },
        "dataset": {
            "lookback": 2,
            "drop_nan_window": True,
        },
        "split": {
            "method": "time",
            "train_start": "2025-01-20",
            "train_end": "2025-01-22",
            "valid_start": "2025-01-23",
            "valid_end": "2025-01-23",
            "test_start": "2025-01-24",
            "test_end": "2025-01-24",
        },
        "outputs": {
            "feature_panel_path": str(tmp_path / "panel.parquet"),
            "feature_mapping_path": str(tmp_path / "mapping.json"),
            "dataset_path": str(tmp_path / "dataset.npz"),
            "report_path": str(tmp_path / "report.txt"),
        },
        "reference": {
            "enabled": True,
        },
    }

    with pytest.raises(ValueError, match="reference.enabled=true"):
        validate_data_config(config)


def test_validate_data_config_allows_local_reference_bundle(tmp_path: Path) -> None:
    bundle_path = tmp_path / "reference_bundle.parquet"
    pd.DataFrame(
        {
            "trade_date": ["2025-01-20"],
            "wind_code": ["000001.SZ"],
            "paused": [0],
        }
    ).to_parquet(bundle_path, index=False)

    config = {
        "paths": {
            "shared_data_root": str(tmp_path / "shared"),
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
            "feature_dir": str(tmp_path / "feature"),
            "dataset_dir": str(tmp_path / "dataset"),
            "report_dir": str(tmp_path / "report"),
            "output_dir": str(tmp_path / "output"),
        },
        "data": {
            "provider_uri": str(tmp_path / "qlib"),
            "market": "csi500",
            "freq": "day",
            "start_time": "2025-01-20",
            "end_time": "2025-01-22",
            "region": "cn",
        },
        "features": {
            "input_type": "raw_kline",
        },
        "preprocess": {
            "enabled": False,
        },
        "labels": {
            "close_col": "close",
            "horizons": [1],
            "label_cols": ["label_1d"],
            "trade_delay": 1,
        },
        "dataset": {
            "lookback": 2,
            "drop_nan_window": True,
        },
        "split": {
            "method": "time",
            "train_start": "2025-01-20",
            "train_end": "2025-01-22",
            "valid_start": "2025-01-23",
            "valid_end": "2025-01-23",
            "test_start": "2025-01-24",
            "test_end": "2025-01-24",
        },
        "outputs": {
            "feature_panel_path": str(tmp_path / "panel.parquet"),
            "feature_mapping_path": str(tmp_path / "mapping.json"),
            "dataset_path": str(tmp_path / "dataset.npz"),
            "report_path": str(tmp_path / "report.txt"),
        },
        "reference": {
            "enabled": True,
            "local_bundle_path": str(bundle_path),
        },
    }

    validate_data_config(config)


def test_apply_trading_filters_supports_reference_flag_source(monkeypatch) -> None:
    base_df = pd.DataFrame(
        {
            "datetime": pd.to_datetime(
                [
                    "2025-01-20",
                    "2025-01-20",
                    "2025-01-21",
                    "2025-01-21",
                ]
            ),
            "instrument": ["SZ000001", "SH600000", "SZ000001", "SH600000"],
            "close": [10.0, 20.0, 10.5, 20.5],
        }
    )

    def _fake_reference_join(df, config, *, date_col, instrument_col):
        out = df.copy()
        key = list(zip(out["datetime"].dt.strftime("%Y-%m-%d"), out["instrument"], strict=False))
        mapping = {
            ("2025-01-20", "SZ000001"): {
                "wind_code": "000001.SZ",
                "paused": 0,
                "is_st": False,
                "high_limit": 10.8,
                "low_limit": 9.5,
            },
            ("2025-01-20", "SH600000"): {
                "wind_code": "600000.SH",
                "paused": 1,
                "is_st": False,
                "high_limit": 21.0,
                "low_limit": 19.0,
            },
            ("2025-01-21", "SZ000001"): {
                "wind_code": "000001.SZ",
                "paused": 0,
                "is_st": True,
                "high_limit": 11.0,
                "low_limit": 10.0,
            },
            ("2025-01-21", "SH600000"): {
                "wind_code": "600000.SH",
                "paused": 0,
                "is_st": False,
                "high_limit": 20.5,
                "low_limit": 19.5,
            },
        }
        out["wind_code"] = [mapping[item]["wind_code"] for item in key]
        out["paused"] = [mapping[item]["paused"] for item in key]
        out["is_st"] = [mapping[item]["is_st"] for item in key]
        out["high_limit"] = [mapping[item]["high_limit"] for item in key]
        out["low_limit"] = [mapping[item]["low_limit"] for item in key]
        out["close_raw"] = out["close"]  # 面板价在本例中即原始价
        return out, {
            "enabled": True,
            "matched_rows": 4,
            "matched_ratio": 1.0,
            "coverage": {"paused": {"non_null_rows": 4}},
        }

    monkeypatch.setattr(
        "model_bench.data.filters.maybe_join_reference_data",
        _fake_reference_join,
    )

    filtered_df, stats = apply_trading_filters(
        base_df,
        data_config={"freq": "day"},
        filter_config={
            "enabled": True,
            "flag_source": "reference",
            "drop_st": True,
            "drop_suspended": True,
            "drop_new_listing": False,
            "drop_limit_up_down": True,
            "limit_epsilon": 1.0e-6,
        },
        pipeline_config={"reference": {"enabled": True}},
    )

    assert filtered_df["instrument"].tolist() == ["SZ000001"]
    assert stats["rows_before"] == 4
    assert stats["rows_after"] == 1
    assert stats["reason_counts"]["drop_suspended"] == 1
    assert stats["reason_counts"]["drop_st"] == 1
    assert stats["reason_counts"]["drop_limit_up_down"] == 1
    assert stats["field_stats"]["flag_source"] == "reference"


def test_apply_trading_filters_reference_source_requires_pipeline_config() -> None:
    base_df = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2025-01-20"]),
            "instrument": ["SZ000001"],
            "close": [10.0],
        }
    )

    with pytest.raises(ValueError, match="pipeline_config"):
        apply_trading_filters(
            base_df,
            data_config={"freq": "day"},
            filter_config={
                "enabled": True,
                "flag_source": "reference",
                "drop_st": True,
                "drop_suspended": True,
                "drop_new_listing": False,
                "drop_limit_up_down": False,
            },
        )


def test_load_warehouse_reference_bundle_refuses_empty_table_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty reference table must name itself and stop the run: merged in silently, it
    turns every tradability filter into a no-op."""
    from model_bench.data import reference as reference_module

    def _empty(_config, _start, _end, *, symbols=None):
        return normalize_reference_frame(
            pd.DataFrame({"symbol": [], "trade_date": [], "paused": []})
        )

    monkeypatch.setattr(reference_module, "fetch_daily_status", _empty)
    monkeypatch.setattr(reference_module, "fetch_daily_bar_close", _empty)
    monkeypatch.setattr(reference_module, "fetch_adj_factor", _empty)

    config = {
        "reference": {
            "enabled": True,
            "clickhouse": {"host": "localhost", "port": 8123, "database": "quant_ods"},
        }
    }
    with pytest.raises(
        ValueError, match=r"'daily_status'.*2020-01-02\.\.2020-01-31.*known_coverage"
    ):
        reference_module.load_warehouse_reference_bundle(
            config, start_date="2020-01-02", end_date="2020-01-31"
        )


def test_load_local_reference_bundle_refuses_window_without_rows(tmp_path: Path) -> None:
    bundle_path = tmp_path / "reference_bundle.parquet"
    pd.DataFrame(
        {"trade_date": ["2025-01-20"], "wind_code": ["000001.SZ"], "paused": [0]}
    ).to_parquet(bundle_path, index=False)
    config = {
        "reference": {
            "enabled": True,
            "local_bundle_path": str(bundle_path),
            "columns": ["paused", "has_bar"],
        }
    }

    with pytest.raises(ValueError, match=r"local_bundle:.*2024-01-02\.\.2024-01-31"):
        reference_module.load_local_reference_bundle(
            config, start_date="2024-01-02", end_date="2024-01-31"
        )

    config["reference"]["allow_empty_tables"] = True
    with pytest.warns(RuntimeWarning, match="local_bundle:"):
        out, stats = reference_module.load_local_reference_bundle(
            config, start_date="2024-01-02", end_date="2024-01-31"
        )
    assert out.empty
    assert stats["local_bundle"]["rows"] == 0


def test_load_warehouse_reference_bundle_warns_instead_of_keyerror_when_table_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With allow_empty_tables the empty table is only a warning that names itself,
    and never a KeyError inside the merge."""
    from model_bench.data import reference as reference_module

    def _empty(_config, _start, _end, *, symbols=None):
        return normalize_reference_frame(
            pd.DataFrame({"symbol": [], "trade_date": [], "paused": []})
        )

    def _populated(_config, _start, _end, *, symbols=None):
        return normalize_reference_frame(
            pd.DataFrame(
                {
                    "symbol": ["000001.XSHE"],
                    "trade_date": ["2025-01-20"],
                    "adj_factor": [12.5],
                }
            )
        )

    monkeypatch.setattr(reference_module, "fetch_daily_status", _empty)
    monkeypatch.setattr(reference_module, "fetch_daily_bar_close", _empty)
    monkeypatch.setattr(reference_module, "fetch_adj_factor", _populated)

    config = {
        "reference": {
            "enabled": True,
            "allow_empty_tables": True,
            "clickhouse": {"host": "localhost", "port": 8123, "database": "quant_ods"},
        }
    }

    with pytest.warns(RuntimeWarning, match="daily_status"):
        merged, stats = reference_module.load_warehouse_reference_bundle(
            config, start_date="2020-01-02", end_date="2020-01-31"
        )

    assert list(stats) == ["daily_status", "daily_bar", "adj_factor"]
    assert stats["daily_status"]["rows"] == 0
    assert stats["adj_factor"]["rows"] == 1
    assert set(JOIN_KEYS).issubset(merged.columns)
    assert merged["wind_code"].tolist() == ["000001.SZ"]


def test_load_warehouse_reference_bundle_rejects_table_without_join_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A table that lost the join key must say so, not drop it silently."""
    from model_bench.data import reference as reference_module

    def _no_key(_config, _start, _end, *, symbols=None):
        return pd.DataFrame({"trade_date": ["2025-01-20"], "paused": [0]})

    monkeypatch.setattr(reference_module, "fetch_daily_status", _no_key)
    config = {
        "reference": {
            "enabled": True,
            "join_daily_bar": False,
            "join_adj_factor": False,
            "clickhouse": {"host": "localhost", "port": 8123, "database": "quant_ods"},
        }
    }

    with pytest.raises(ValueError, match="missing join column"):
        reference_module.load_warehouse_reference_bundle(
            config, start_date="2025-01-20", end_date="2025-01-21"
        )


def test_load_warehouse_reference_bundle_accepts_legacy_join_fq_factors_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`join_fq_factors: false` (JoinQuant-era key) still switches the factor table off."""
    from model_bench.data import reference as reference_module

    calls: list[str] = []

    def _status(_config, _start, _end, *, symbols=None):
        calls.append("daily_status")
        return normalize_reference_frame(
            pd.DataFrame({"symbol": ["600000.XSHG"], "trade_date": ["2025-01-20"], "paused": [0]})
        )

    def _never(_config, _start, _end, *, symbols=None):
        raise AssertionError("factor table must not be fetched")

    monkeypatch.setattr(reference_module, "fetch_daily_status", _status)
    monkeypatch.setattr(reference_module, "fetch_adj_factor", _never)
    config = {
        "reference": {
            "enabled": True,
            "join_daily_bar": False,
            "join_fq_factors": False,
            "clickhouse": {"host": "localhost", "port": 8123, "database": "quant_ods"},
        }
    }
    merged, stats = reference_module.load_warehouse_reference_bundle(
        config, start_date="2025-01-20", end_date="2025-01-20"
    )
    assert calls == ["daily_status"] and list(stats) == ["daily_status"]
    assert merged["wind_code"].tolist() == ["600000.SH"]


def test_apply_trading_filters_reference_uses_has_bar_and_raw_close(monkeypatch) -> None:
    """Long suspensions missed by `paused` are caught by has_bar; limits compare raw prices;
    NULL limits (limit_exempt) never flag."""
    base_df = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2025-01-20"] * 4),
            "instrument": ["SZ000001", "SH600000", "SH688001", "BJ430047"],
            "close": [105.0, 20.0, 50.0, 8.0],  # 000001 的面板价是复权价
        }
    )

    # 600000 长期停牌未被 suspend_d 标（has_bar false）；430047 日线未覆盖（has_bar NULL）；
    # 688001 当日免涨跌幅（涨跌停价 NULL）；000001 原始价正好涨停，但面板复权价 105 不会误判
    rows = {
        "SZ000001": ("000001.SZ", True, 10.5, 8.6, False, 10.5),
        "SH600000": ("600000.SH", False, 22.0, 18.0, False, 20.0),
        "SH688001": ("688001.SH", True, None, None, True, 50.0),
        "BJ430047": ("430047.BJ", None, 8.8, 7.2, False, 8.0),
    }

    def _fake_reference_join(df, config, *, date_col, instrument_col):
        out = df.copy()  # apply_trading_filters 已按 (datetime, instrument) 排序，按证券取值
        picked = [rows[str(inst)] for inst in out[instrument_col]]
        out["wind_code"] = [r[0] for r in picked]
        out["paused"] = 0
        out["has_bar"] = [r[1] for r in picked]
        out["is_st"] = False
        out["high_limit"] = [r[2] for r in picked]
        out["low_limit"] = [r[3] for r in picked]
        out["limit_exempt"] = [r[4] for r in picked]
        out["close_raw"] = [r[5] for r in picked]
        return out, {"enabled": True, "matched_rows": 4, "matched_ratio": 1.0, "coverage": {}}

    monkeypatch.setattr("model_bench.data.filters.maybe_join_reference_data", _fake_reference_join)
    filtered_df, stats = apply_trading_filters(
        base_df,
        data_config={"freq": "day"},
        filter_config={
            "enabled": True,
            "flag_source": "reference",
            "drop_st": True,
            "drop_suspended": True,
            "drop_new_listing": False,
            "drop_limit_up_down": True,
            "limit_epsilon": 1.0e-6,
        },
        pipeline_config={"reference": {"enabled": True}},
    )
    assert filtered_df["instrument"].tolist() == ["BJ430047", "SH688001"]
    assert stats["reason_counts"]["drop_suspended"] == 1  # 600000：has_bar false
    assert stats["reason_counts"]["drop_limit_up_down"] == 1  # 000001：原始价封板，复权价不会误判
    assert stats["field_stats"]["limit_close_source"] == "reference.close_raw"


def test_apply_trading_filters_reference_requires_columns_regardless_of_strict_flag(
    monkeypatch,
) -> None:
    """drop_limit_up_down=true with no limit columns must not silently drop nothing;
    strict_field_check only governs the qlib field search."""
    base_df = pd.DataFrame(
        {"datetime": pd.to_datetime(["2025-01-20"]), "instrument": ["SZ000001"], "close": [10.0]}
    )

    def _fake_reference_join(df, config, *, date_col, instrument_col):
        out = df.copy()
        out["wind_code"] = ["000001.SZ"]
        out["paused"] = [0]
        out["is_st"] = [False]
        return out, {"enabled": True, "matched_rows": 1, "matched_ratio": 1.0, "coverage": {}}

    monkeypatch.setattr("model_bench.data.filters.maybe_join_reference_data", _fake_reference_join)
    with pytest.raises(ValueError, match="high_limit.*low_limit.*reference.columns"):
        apply_trading_filters(
            base_df,
            data_config={"freq": "day"},
            filter_config={
                "enabled": True,
                "flag_source": "reference",
                "drop_new_listing": False,
                "strict_field_check": False,
            },
            pipeline_config={"reference": {"enabled": True}},
        )


def test_apply_trading_filters_reference_refuses_adjusted_close_without_raw_price(
    monkeypatch,
) -> None:
    base_df = pd.DataFrame(
        {"datetime": pd.to_datetime(["2025-01-20"]), "instrument": ["SZ000001"], "close": [105.0]}
    )

    def _fake_reference_join(df, config, *, date_col, instrument_col):
        out = df.copy()
        out["wind_code"] = ["000001.SZ"]
        out["paused"] = [0]
        out["is_st"] = [False]
        out["high_limit"] = [10.5]
        out["low_limit"] = [8.6]
        return out, {"enabled": True, "matched_rows": 1, "matched_ratio": 1.0, "coverage": {}}

    monkeypatch.setattr("model_bench.data.filters.maybe_join_reference_data", _fake_reference_join)
    with pytest.raises(ValueError, match="raw-price close"):
        apply_trading_filters(
            base_df,
            data_config={"freq": "day"},
            filter_config={"enabled": True, "flag_source": "reference", "drop_new_listing": False},
            pipeline_config={"reference": {"enabled": True}},
        )
