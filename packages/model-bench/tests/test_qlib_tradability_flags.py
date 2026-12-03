"""The Qlib flag source of apply_trading_filters, against a stand-in for qlib's ``D``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from model_bench.data.filters import apply_trading_filters


class _FakeQlibD:
    """Answers ``D.features`` the way qlib does: an (instrument, datetime) index and one
    column per requested field, named by the field expression itself (``$volume``)."""

    def __init__(self, store: pd.DataFrame) -> None:
        self._store = store.set_index(["instrument", "datetime"]).sort_index()

    def features(self, instruments, fields, start_time, end_time, freq="day"):
        missing = [field for field in fields if field not in self._store.columns]
        if missing:
            raise ValueError(f"unknown fields {missing}")
        out = self._store.loc[:, list(fields)]
        instrument_level = out.index.get_level_values("instrument")
        datetime_level = out.index.get_level_values("datetime")
        mask = (
            instrument_level.isin(list(instruments))
            & (datetime_level >= pd.Timestamp(start_time))
            & (datetime_level <= pd.Timestamp(end_time))
        )
        return out.loc[mask]


_DATES = pd.to_datetime(["2024-06-25", "2024-06-26", "2024-06-27", "2024-06-28"])
_KEY = ("2024-06-26", "SH600000")


def _source(
    defaults: dict[str, float] | None = None,
    overrides: dict[tuple[str, str], dict[str, float]] | None = None,
) -> pd.DataFrame:
    """Qlib data for two instruments on every date, stored as float32 like qlib's .bin files."""
    base = {"$close": 10.0, "$volume": 1.0, **(defaults or {})}
    rows = []
    for dt in _DATES:
        for instrument in ["SH600000", "SH600026"]:
            values = {**base, **(overrides or {}).get((str(dt.date()), instrument), {})}
            rows.append({"instrument": instrument, "datetime": dt, **values})
    frame = pd.DataFrame(rows)
    fields = [col for col in frame.columns if col.startswith("$")]
    frame[fields] = frame[fields].astype(np.float32)
    return frame


def _panel() -> pd.DataFrame:
    """SH600000 is in the index all window; SH600026 joins it on the last date only."""
    rows = [{"datetime": dt, "instrument": "SH600000", "close": 10.0} for dt in _DATES]
    rows.append({"datetime": _DATES[-1], "instrument": "SH600026", "close": 10.0})
    return pd.DataFrame(rows)


_FILTER: dict[str, Any] = {
    "enabled": True,
    "flag_source": "qlib",
    "drop_st": False,
    "drop_suspended": True,
    "drop_new_listing": False,
    "drop_limit_up_down": False,
}
_LIMIT_FILTER = {**_FILTER, "drop_suspended": False, "drop_limit_up_down": True}


def _use_fake_qlib(monkeypatch: pytest.MonkeyPatch, source: pd.DataFrame) -> None:
    monkeypatch.setattr("qlib.data.D", _FakeQlibD(source))


def _kept(filtered: pd.DataFrame) -> set[tuple[str, str]]:
    return set(
        zip(filtered["datetime"].dt.strftime("%Y-%m-%d"), filtered["instrument"], strict=True)
    )


def test_qlib_flags_outside_the_panel_are_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """An instrument that enters the index partway through the window gets flags for the
    whole window from qlib; those extra keys must not fail the coverage check."""
    _use_fake_qlib(monkeypatch, _source())

    filtered, stats = apply_trading_filters(
        _panel(), data_config={"freq": "day"}, filter_config=_FILTER
    )

    assert stats["rows_before"] == 5
    assert stats["rows_after"] == 5
    assert stats["field_stats"]["flag_rows_outside_panel"] == 3
    assert len(filtered) == 5


def test_qlib_flags_missing_for_a_panel_row_still_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restricting the flags to the panel must not hide a panel row that has no flag."""
    source = _source()
    source = source.loc[
        ~((source["instrument"] == "SH600026") & (source["datetime"] == _DATES[-1]))
    ]
    _use_fake_qlib(monkeypatch, source)

    with pytest.raises(ValueError, match="do not cover every panel row"):
        apply_trading_filters(_panel(), data_config={"freq": "day"}, filter_config=_FILTER)


@pytest.mark.parametrize("volume", [0.0, np.nan], ids=["zero", "nan"])
def test_qlib_no_volume_marks_the_row_suspended(
    monkeypatch: pytest.MonkeyPatch, volume: float
) -> None:
    """Qlib names its columns ``$volume``; the flag must still be read from them. The public
    release stores a suspended day as a NaN row, other mirrors as zero volume."""
    _use_fake_qlib(monkeypatch, _source(overrides={_KEY: {"$volume": volume}}))

    filtered, stats = apply_trading_filters(
        _panel(), data_config={"freq": "day"}, filter_config=_FILTER
    )

    assert stats["reason_counts"]["drop_suspended"] == 1
    assert _KEY not in _kept(filtered)
    assert stats["rows_after"] == 4


def _limit_source(close_adj: float, factor: float) -> pd.DataFrame:
    """Raw limits 11.0 / 9.0 everywhere; other rows sit at a raw close of 10.0."""
    return _source(
        defaults={
            "$close": 10.0 * factor,
            "$factor": factor,
            "$up_limit": 11.0,
            "$down_limit": 9.0,
        },
        overrides={_KEY: {"$close": close_adj}},
    )


def test_qlib_limit_test_compares_raw_close_with_raw_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """$close is adjusted (raw * $factor) and the limits are raw prices: an adjusted close
    of 1.1 with factor 0.1 is a raw 11.0, which is the upper limit."""
    _use_fake_qlib(monkeypatch, _limit_source(close_adj=1.1, factor=0.1))

    filtered, stats = apply_trading_filters(
        _panel(), data_config={"freq": "day"}, filter_config=_LIMIT_FILTER
    )

    assert stats["reason_counts"]["drop_limit_up_down"] == 1
    assert _KEY not in _kept(filtered)
    assert stats["field_stats"]["factor_field"] == "$factor"


def test_qlib_limit_test_absorbs_float32_rounding(monkeypatch: pytest.MonkeyPatch) -> None:
    """float32 storage leaves close / factor off the cent by more than the 1e-6 epsilon."""
    factor, raw_close = 3.2711, 57.31
    off_by = abs(float(np.float32(raw_close * factor)) / float(np.float32(factor)) - raw_close)
    assert off_by > 1e-6  # the case this test is for
    source = _limit_source(close_adj=raw_close * factor, factor=factor)
    at_key = (source["instrument"] == _KEY[1]) & (source["datetime"] == pd.Timestamp(_KEY[0]))
    source.loc[at_key, "$up_limit"] = np.float32(raw_close)
    _use_fake_qlib(monkeypatch, source)

    filtered, stats = apply_trading_filters(
        _panel(), data_config={"freq": "day"}, filter_config=_LIMIT_FILTER
    )

    assert stats["reason_counts"]["drop_limit_up_down"] == 1
    assert _KEY not in _kept(filtered)


def test_qlib_limit_test_without_factor_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without an adjustment factor there is no raw close to compare the limits with."""
    source = _limit_source(close_adj=1.1, factor=0.1).drop(columns=["$factor"])
    _use_fake_qlib(monkeypatch, source)

    with pytest.raises(ValueError, match="raw-price close"):
        apply_trading_filters(_panel(), data_config={"freq": "day"}, filter_config=_LIMIT_FILTER)


def test_qlib_limit_fields_without_factor_are_fine_when_limits_are_not_filtered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With drop_limit_up_down off the limit flags are never read, so a source with limit
    fields but no factor field must run as it did before the price-basis fix."""
    source = _limit_source(close_adj=1.1, factor=0.1).drop(columns=["$factor"])
    _use_fake_qlib(monkeypatch, source)

    filtered, stats = apply_trading_filters(
        _panel(), data_config={"freq": "day"}, filter_config=_FILTER
    )

    assert stats["rows_after"] == 5
    assert stats["field_stats"]["factor_field"] is None
    assert len(filtered) == 5


@pytest.mark.parametrize("bad_factor", [np.nan, 0.0, np.inf], ids=["nan", "zero", "inf"])
def test_qlib_limit_test_refuses_an_unusable_factor_on_a_panel_row(
    monkeypatch: pytest.MonkeyPatch, bad_factor: float
) -> None:
    """A row whose close and limits are present but whose factor cannot un-adjust the close
    must not pass as "not at a limit"."""
    source = _limit_source(close_adj=1.0, factor=0.1)
    at_key = (source["instrument"] == _KEY[1]) & (source["datetime"] == pd.Timestamp(_KEY[0]))
    source.loc[at_key, "$factor"] = np.float32(bad_factor)
    _use_fake_qlib(monkeypatch, source)

    with pytest.raises(ValueError, match="NaN, zero or infinite on 1 panel rows"):
        apply_trading_filters(_panel(), data_config={"freq": "day"}, filter_config=_LIMIT_FILTER)


@pytest.mark.parametrize("missing_limit", ["$down_limit", "$up_limit"])
@pytest.mark.parametrize(
    ("factor", "raises"), [(0.1, False), (np.nan, True)], ids=["usable", "nan"]
)
def test_qlib_limit_test_with_one_finite_limit_still_needs_a_usable_factor(
    monkeypatch: pytest.MonkeyPatch, missing_limit: str, factor: float, raises: bool
) -> None:
    """The upper and lower tests run independently, so a row with only one finite limit is
    still tested and must not slip past the factor check."""
    at_limit = 11.0 if missing_limit == "$down_limit" else 9.0
    source = _limit_source(close_adj=at_limit * 0.1, factor=0.1)
    at_key = (source["instrument"] == _KEY[1]) & (source["datetime"] == pd.Timestamp(_KEY[0]))
    source.loc[at_key, missing_limit] = np.float32(np.nan)
    source.loc[at_key, "$factor"] = np.float32(factor)
    _use_fake_qlib(monkeypatch, source)

    if raises:
        with pytest.raises(ValueError, match="NaN, zero or infinite on 1 panel rows"):
            apply_trading_filters(
                _panel(), data_config={"freq": "day"}, filter_config=_LIMIT_FILTER
            )
        return
    filtered, stats = apply_trading_filters(
        _panel(), data_config={"freq": "day"}, filter_config=_LIMIT_FILTER
    )
    assert stats["reason_counts"]["drop_limit_up_down"] == 1
    assert _KEY not in _kept(filtered)


def test_qlib_unusable_factor_outside_the_panel_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bad factor on a date the panel does not hold for that instrument is never used."""
    source = _limit_source(close_adj=1.0, factor=0.1)
    outside = (source["instrument"] == "SH600026") & (source["datetime"] == _DATES[0])
    source.loc[outside, "$factor"] = np.float32(np.nan)
    _use_fake_qlib(monkeypatch, source)

    filtered, stats = apply_trading_filters(
        _panel(), data_config={"freq": "day"}, filter_config=_LIMIT_FILTER
    )

    assert stats["rows_after"] == 5
    assert "_limit_factor_unusable" not in filtered.columns


def test_qlib_listing_age_is_independent_of_membership_and_panel_start(monkeypatch, tmp_path):
    _use_fake_qlib(monkeypatch, _source())
    (tmp_path / "calendars").mkdir()
    (tmp_path / "calendars/day.txt").write_text(
        "2024-06-24\n2024-06-25\n2024-06-26\n2024-06-27\n2024-06-28\n"
    )
    (tmp_path / "instruments").mkdir()
    (tmp_path / "instruments/all.txt").write_text(
        "SH600000\t2024-06-25\t2024-06-28\nSH600026\t2024-06-24\t2024-06-28\n"
    )
    config = {"provider_uri": str(tmp_path)}
    filters = {**_FILTER, "drop_new_listing": True, "min_listed_days": 3}
    panel = _panel()
    # Omit day two for the IPO to catch an implementation that counts panel rows.
    panel = panel.loc[panel["datetime"] != _DATES[1]]
    full, stats = apply_trading_filters(panel, config, filters)
    expected = {("2024-06-27", "SH600000"), ("2024-06-28", "SH600000"), ("2024-06-28", "SH600026")}
    assert _kept(full) == expected
    assert stats["reason_counts"]["drop_new_listing"] == 1
    assert stats["field_stats"]["listing_age"]["source"] == "qlib_all_instruments"
    later, _ = apply_trading_filters(panel.loc[panel["datetime"] >= _DATES[2]], config, filters)
    assert _kept(later) == expected


def test_qlib_first_calendar_session_listing_is_left_censored(monkeypatch, tmp_path):
    _use_fake_qlib(monkeypatch, _source())
    (tmp_path / "calendars").mkdir()
    (tmp_path / "calendars/day.txt").write_text("2024-06-25\n2024-06-26\n2024-06-27\n2024-06-28\n")
    (tmp_path / "instruments").mkdir()
    (tmp_path / "instruments/all.txt").write_text(
        "SH600000\t2024-06-25\t2024-06-28\nSH600026\t2024-06-28\t2024-06-28\n"
    )
    panel = _panel()
    filtered, stats = apply_trading_filters(
        panel.loc[panel["datetime"] >= _DATES[2]],
        {"provider_uri": str(tmp_path)},
        {**_FILTER, "drop_new_listing": True, "min_listed_days": 3},
    )

    assert _kept(filtered) == {(str(day.date()), "SH600000") for day in _DATES[2:]}
    assert stats["reason_counts"]["drop_new_listing"] == 1
    assert stats["field_stats"]["listing_age"]["left_censored_policy"] == (
        "require_minimum_observed_sessions"
    )
    assert stats["field_stats"]["listing_age"]["left_censored_rows"] == 2
