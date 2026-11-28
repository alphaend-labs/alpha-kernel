from __future__ import annotations

import numpy as np
import pandas as pd

from model_bench.data.data_check import (
    _check_split_safe_labels,
    _check_window_dataset_split_safe_labels,
    _report_status,
)


def _panel() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    return pd.DataFrame(
        {
            "datetime": dates,
            "instrument": ["AAA"] * len(dates),
            "split": ["train", "train", "train", "valid", "valid", "valid"],
            "close": np.arange(10.0, 16.0),
        }
    )


def _dataset(*, crossing: bool) -> dict[str, object]:
    date = pd.Timestamp("2024-01-02") if crossing else pd.Timestamp("2024-01-01")
    return {
        "X": np.zeros((1, 2, 1), dtype=np.float32),
        "y": np.array([[0.1]], dtype=np.float32),
        "instrument": np.array(["AAA"], dtype=object),
        "datetime": np.array([date], dtype="datetime64[ns]"),
        "split": np.array(["train"], dtype=object),
        "label_cols": np.array(["label_1d"], dtype=object),
        "dataset_layout": np.array("single_asset", dtype=object),
    }


def _multihorizon_dataset(*, crossing: bool) -> dict[str, object]:
    date = pd.Timestamp("2024-01-02") if crossing else pd.Timestamp("2024-01-01")
    return {
        "X": np.zeros((1, 2, 1), dtype=np.float32),
        "y": np.array([[0.1, np.nan]], dtype=np.float32),
        "instrument": np.array(["AAA"], dtype=object),
        "datetime": np.array([date], dtype="datetime64[ns]"),
        "split": np.array(["train"], dtype=object),
        "label_cols": np.array(["label_1d", "label_5d"], dtype=object),
        "dataset_layout": np.array("single_asset", dtype=object),
    }


def test_dataset_split_safe_check_detects_crossing_label() -> None:
    lines = _check_window_dataset_split_safe_labels(
        _panel(),
        _dataset(crossing=True),
        {"labels": {"horizons": [1], "trade_delay": 1}},
    )

    assert "dataset_split_safe_crossing_row_count: 1" in lines
    assert "dataset_split_safe_status: FAIL" in lines


def test_alphaloop_profile_reports_crossing_as_not_applicable() -> None:
    lines = _check_window_dataset_split_safe_labels(
        _panel(),
        _dataset(crossing=True),
        {
            "dataset": {"profile": "alphaloop_compatible"},
            "labels": {"horizons": [1], "trade_delay": 1},
        },
    )

    assert "dataset_split_safe_crossing_row_count: 1" in lines
    assert any(line.startswith("dataset_split_safe_status: NOT_APPLICABLE") for line in lines)
    assert _report_status(lines) == "PASS"


def test_alphaloop_profile_still_fails_on_unknown_dataset_key() -> None:
    dataset = _dataset(crossing=False)
    dataset["instrument"] = np.array(["UNKNOWN"], dtype=object)

    lines = _check_window_dataset_split_safe_labels(
        _panel(),
        dataset,
        {
            "dataset": {"profile": "alphaloop_compatible"},
            "labels": {"horizons": [1], "trade_delay": 1},
        },
    )

    assert any(line.startswith("dataset_split_safe_unknown_key_count: 1") for line in lines)
    assert "dataset_split_safe_status: FAIL (unknown dataset/panel keys)" in lines
    assert _report_status(lines) == "FAIL"


def test_dataset_split_safe_check_accepts_in_split_label() -> None:
    lines = _check_window_dataset_split_safe_labels(
        _panel(),
        _dataset(crossing=False),
        {"labels": {"horizons": [1], "trade_delay": 1}},
    )

    assert "dataset_split_safe_crossing_row_count: 0" in lines
    assert "dataset_split_safe_status: PASS" in lines


def test_dataset_split_safe_check_reports_crossing_horizon_with_other_nan() -> None:
    lines = _check_window_dataset_split_safe_labels(
        _panel(),
        _multihorizon_dataset(crossing=True),
        {"labels": {"horizons": [1, 5], "trade_delay": 1}},
    )

    assert "dataset_split_safe_label_1d_crossing_count: 1" in lines
    assert "dataset_split_safe_label_5d_crossing_count: 0" in lines
    assert "dataset_split_safe_crossing_row_count: 1" in lines
    assert "dataset_split_safe_status: FAIL" in lines


def test_report_status_distinguishes_failure_and_incomplete_checks() -> None:
    assert (
        _report_status(["dataset_split_safe_status: FAIL (unknown dataset/panel keys)"]) == "FAIL"
    )
    assert _report_status(["dataset_split_safe_status: INCOMPLETE"]) == "INCOMPLETE"
    assert _report_status(["dataset_split_safe_status: PASS"]) == "PASS"
    assert _report_status(["dataset_split_safe_crossing_row_count: 1"]) == "INCOMPLETE"


def test_dataset_split_safe_check_uses_market_calendar_after_row_filtering() -> None:
    dates = pd.date_range("2024-01-01", periods=16, freq="D")
    panel = pd.DataFrame(
        [
            {
                "datetime": date,
                "instrument": instrument,
                "split": "train" if index < 8 else "valid",
                "close": 10.0 + index,
            }
            for instrument in ("AAA", "BBB")
            for index, date in enumerate(dates)
            if not (instrument == "AAA" and index in {3, 4})
        ]
    )
    dataset = {
        "X": np.zeros((1, 2, 1), dtype=np.float32),
        "y": np.array([[0.1]], dtype=np.float32),
        "instrument": np.array(["AAA"], dtype=object),
        "datetime": np.array([dates[0]], dtype="datetime64[ns]"),
        "split": np.array(["train"], dtype=object),
        "label_cols": np.array(["label_5d"], dtype=object),
        "dataset_layout": np.array("single_asset", dtype=object),
    }

    lines = _check_window_dataset_split_safe_labels(
        panel,
        dataset,
        {"labels": {"horizons": [5], "trade_delay": 1}},
    )

    assert "dataset_split_safe_label_5d_crossing_count: 0" in lines
    assert "dataset_split_safe_status: PASS" in lines


def test_panel_value_recheck_is_not_applicable_for_alphaloop_profile() -> None:
    lines = _check_split_safe_labels(
        _panel(),
        {
            "dataset": {"profile": "alphaloop_compatible"},
            "labels": {"horizons": [1], "trade_delay": 1},
        },
    )

    assert "split_safe_label_status: NOT_APPLICABLE" in lines


def test_panel_value_recheck_is_not_applicable_after_trading_filter() -> None:
    lines = _check_split_safe_labels(
        _panel(),
        {
            "labels": {"horizons": [1], "trade_delay": 1},
            "trading_filter": {"enabled": True},
        },
    )

    assert "split_safe_label_status: NOT_APPLICABLE" in lines
