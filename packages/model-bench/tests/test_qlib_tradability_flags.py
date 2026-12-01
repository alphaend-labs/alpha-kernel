"""The Qlib flag source of apply_trading_filters, against a stand-in for qlib's ``D``."""

from __future__ import annotations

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


def _source(volume_by_key: dict[tuple[str, str], float] | None = None) -> pd.DataFrame:
    """Qlib data for two instruments on every date; volume 1.0 unless overridden."""
    overrides = volume_by_key or {}
    rows = []
    for dt in _DATES:
        for instrument in ["SH600000", "SH600026"]:
            volume = overrides.get((str(dt.date()), instrument), 1.0)
            rows.append(
                {"instrument": instrument, "datetime": dt, "$close": 10.0, "$volume": volume}
            )
    return pd.DataFrame(rows)


def _panel() -> pd.DataFrame:
    """SH600000 is in the index all window; SH600026 joins it on the last date only."""
    rows = [{"datetime": dt, "instrument": "SH600000", "close": 10.0} for dt in _DATES]
    rows.append({"datetime": _DATES[-1], "instrument": "SH600026", "close": 10.0})
    return pd.DataFrame(rows)


_FILTER = {
    "enabled": True,
    "flag_source": "qlib",
    "drop_st": False,
    "drop_suspended": True,
    "drop_new_listing": False,
    "drop_limit_up_down": False,
}


def _use_fake_qlib(monkeypatch: pytest.MonkeyPatch, source: pd.DataFrame) -> None:
    monkeypatch.setattr("qlib.data.D", _FakeQlibD(source))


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


def test_qlib_zero_volume_marks_the_row_suspended(monkeypatch: pytest.MonkeyPatch) -> None:
    """Qlib names its columns ``$volume``; the flag must still be read from them."""
    _use_fake_qlib(monkeypatch, _source({("2024-06-26", "SH600000"): 0.0}))

    filtered, stats = apply_trading_filters(
        _panel(), data_config={"freq": "day"}, filter_config=_FILTER
    )

    assert stats["reason_counts"]["drop_suspended"] == 1
    kept = set(
        zip(filtered["datetime"].dt.strftime("%Y-%m-%d"), filtered["instrument"], strict=True)
    )
    assert ("2024-06-26", "SH600000") not in kept
    assert stats["rows_after"] == 4
