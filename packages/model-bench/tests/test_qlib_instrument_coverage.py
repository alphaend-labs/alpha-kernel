from __future__ import annotations

import pytest

from model_bench.data.qlib_universe import inspect_qlib_instrument_coverage


def _provider(tmp_path, *, instrument_text: str, calendar_text: str):
    (tmp_path / "instruments").mkdir(parents=True)
    (tmp_path / "calendars").mkdir(parents=True)
    (tmp_path / "instruments" / "csi500.txt").write_text(instrument_text, encoding="utf-8")
    (tmp_path / "calendars" / "day.txt").write_text(calendar_text, encoding="utf-8")


def test_missing_provider_files_are_recorded_as_not_checked(tmp_path) -> None:
    result = inspect_qlib_instrument_coverage(str(tmp_path), "csi500", "2026-06-16")

    assert result["status"] == "not_checked"
    assert result["reason"] == "instrument_or_calendar_file_missing"


def test_unparseable_provider_files_are_recorded(tmp_path) -> None:
    _provider(tmp_path, instrument_text="header\n", calendar_text="not-a-date\n")

    result = inspect_qlib_instrument_coverage(str(tmp_path), "csi500", "2026-06-16")

    assert result["status"] == "unparseable"
    assert result["instruments_file_max_end"] is None
    assert result["calendar_last_day"] is None


def test_provider_uri_tilde_is_expanded(tmp_path, monkeypatch) -> None:
    home = tmp_path / "home"
    provider = home / "qlib" / "qlib_data" / "cn_data"
    _provider(
        provider,
        instrument_text="000001.SZ\t2020-01-01\t2026-06-15\n",
        calendar_text="2026-06-15\n2026-06-16\n",
    )
    monkeypatch.setenv("HOME", str(home))

    with pytest.raises(ValueError, match="expires at 2026-06-15"):
        inspect_qlib_instrument_coverage("~/qlib/qlib_data/cn_data", "csi500", "2026-06-16")


def test_expired_strict_index_list_fails_closed(tmp_path) -> None:
    _provider(
        tmp_path,
        instrument_text="000001.SZ\t2020-01-01\t2026-06-15\n",
        calendar_text="2026-06-15\n2026-06-16\n",
    )

    with pytest.raises(ValueError, match="expires at 2026-06-15.*calendar last day 2026-06-16"):
        inspect_qlib_instrument_coverage(str(tmp_path), "csi500", "2026-06-16")


def test_unmanaged_market_only_warns_when_expired(tmp_path) -> None:
    _provider(
        tmp_path,
        instrument_text="000001.SZ\t2020-01-01\t2026-06-15\n",
        calendar_text="2026-06-15\n2026-06-16\n",
    )
    (tmp_path / "instruments" / "csi800.txt").write_text(
        "000001.SZ\t2020-01-01\t2026-06-15\n",
        encoding="utf-8",
    )

    with pytest.warns(RuntimeWarning, match="expires at 2026-06-15"):
        result = inspect_qlib_instrument_coverage(str(tmp_path), "csi800", "2026-06-16")

    assert result["status"] == "expired"
    assert result["instruments_file_max_end"] == "2026-06-15"
    assert result["calendar_last_day"] == "2026-06-16"


def test_no_failure_when_requested_window_stops_at_list_end(tmp_path) -> None:
    _provider(
        tmp_path,
        instrument_text="000001.SZ\t2020-01-01\t2026-06-15\n",
        calendar_text="2026-06-15\n2026-06-16\n",
    )

    result = inspect_qlib_instrument_coverage(str(tmp_path), "csi500", "2026-06-15")

    assert result["status"] == "ok"
    assert result["expired"] is False
