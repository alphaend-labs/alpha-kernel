"""The production provider reads members' full histories and applies membership.

``D.features`` on a market config crops each instrument to its membership
spans, so a rolling node computed locally used to start at the day an
instrument joined the index, while the same node delegated to Qlib saw the
full history.  The provider now resolves the market's members over the whole
provider range, reads those instruments by list (full histories), and builds
the run's ``UniverseMembership`` from the same spans.

These tests use a fake Qlib facade.  Agreement with Qlib's own delegated
results on real data is a reconciliation, recorded in the operator mapping table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.data import qlib as qlib_data
from factor_kernel.data.qlib import QlibMarketUniverse, load_qlib_features, load_qlib_universe
from factor_kernel.factors import FactorRunSpec, FactorSpec, evaluate_factor_batch
from factor_kernel.factors.expr import evaluator as evaluator_module
from factor_kernel.factors.expr.definedness import UniverseMembership, universe_membership_scope
from factor_kernel.factors.expr.field_frame import field_frame_evaluator

pytestmark = pytest.mark.spec("SPEC-0005")

BACKENDS = ("pandas", "numpy")
DATES = pd.bdate_range("2024-01-01", periods=12, name="datetime")
INSTRUMENTS = ("A", "B", "C", "D")
# B joins on day 5.  C's membership is split into two adjacent spans (as Qlib's
# index files often store it), then C leaves on day 8.  D was a member only on
# days 0-1, before any output start used below.
SPANS = {
    "A": ((DATES[0], DATES[-1]),),
    "B": ((DATES[5], DATES[-1]),),
    "C": ((DATES[0], DATES[3]), (DATES[4], DATES[7])),
    "D": ((DATES[0], DATES[1]),),
}
CLOSE = pd.DataFrame(
    np.random.default_rng(7).uniform(5.0, 15.0, size=(len(DATES), len(INSTRUMENTS))),
    index=DATES,
    columns=list(INSTRUMENTS),
)
MARKET = CLOSE.stack().rename("$close").reset_index()
MARKET.columns = ["datetime", "instrument", "$close"]


def _clip(
    start: str, end: str, spans_by_name=SPANS
) -> dict[str, tuple[tuple[pd.Timestamp, pd.Timestamp], ...]]:
    # Qlib clips day-granular spans against the query range as timestamps.
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    out = {}
    for name, spans in spans_by_name.items():
        kept = tuple((max(a, lo), min(b, hi)) for a, b in spans if max(a, lo) <= min(b, hi))
        if kept:
            out[name] = kept
    return out


class _FakeD:
    """The slice of ``qlib.data.D`` the provider uses."""

    def __init__(self, market=MARKET, spans=SPANS, dates=DATES) -> None:
        self.features_instruments: list[object] = []
        self.market, self.spans, self.dates = market, spans, dates

    def instruments(self, market: str) -> dict[str, str]:
        return {"market": market}

    def list_instruments(self, config, start_time, end_time, freq, as_list):
        assert config == {"market": "csi300"} and not as_list
        clipped = _clip(start_time, end_time, self.spans)
        return {name: list(spans) for name, spans in clipped.items()}

    def calendar(self, start_time=None, end_time=None, freq="day"):
        dates = self.dates
        lo = pd.Timestamp(start_time) if start_time is not None else dates[0]
        hi = pd.Timestamp(end_time) if end_time is not None else dates[-1]
        return list(dates[(dates >= lo) & (dates <= hi)])

    def features(self, instruments, fields, start_time, end_time, freq):
        self.features_instruments.append(instruments)
        market = self.market
        rows = market[market["datetime"].between(pd.Timestamp(start_time), pd.Timestamp(end_time))]
        if isinstance(instruments, dict):
            spans = _clip(start_time, end_time, self.spans)
            keep = [
                any(a <= date <= b for a, b in spans.get(name, ()))
                for date, name in zip(rows["datetime"], rows["instrument"], strict=True)
            ]
            rows = rows[keep]
        else:
            rows = rows[rows["instrument"].isin(instruments)]
        return rows.set_index(["instrument", "datetime"])[list(fields)]


@pytest.fixture
def fake_d(monkeypatch: pytest.MonkeyPatch) -> _FakeD:
    fake = _FakeD()
    monkeypatch.setattr(qlib_data, "init_qlib", lambda **_: None)
    monkeypatch.setattr(evaluator_module, "init_qlib", lambda **_: None)
    monkeypatch.setattr("qlib.data.D", fake)
    return fake


def test_universe_lists_every_member_of_the_range(fake_d: _FakeD) -> None:
    universe = load_qlib_universe(
        provider_uri="/tmp/qlib",
        region="cn",
        market="csi300",
        start_time=str(DATES[0].date()),
        end_time=str(DATES[-1].date()),
        freq="day",
    )
    assert universe.instruments == INSTRUMENTS
    assert list(universe.calendar) == list(DATES)
    later = load_qlib_universe(
        provider_uri="/tmp/qlib",
        region="cn",
        market="csi300",
        start_time=str(DATES[4].date()),
        end_time=str(DATES[-1].date()),
        freq="day",
    )
    assert later.instruments == ("A", "B", "C")


def test_features_read_a_list_in_full_and_a_market_cropped(fake_d: _FakeD) -> None:
    common = {
        "provider_uri": "/tmp/qlib",
        "region": "cn",
        "market": "csi300",
        "fields": ["$close"],
        "start_time": str(DATES[0].date()),
        "end_time": str(DATES[-1].date()),
        "freq": "day",
    }
    full = load_qlib_features(**common, instruments=("B",))
    assert fake_d.features_instruments[-1] == ["B"]
    assert len(full) == len(DATES)
    cropped = load_qlib_features(**common)
    assert fake_d.features_instruments[-1] == {"market": "csi300"}
    assert (cropped.loc[cropped["instrument"] == "B", "datetime"] >= DATES[5]).all()


def test_membership_from_spans_reads_adjacent_spans_as_one() -> None:
    membership = UniverseMembership.from_spans(DATES, SPANS)
    member = pd.DataFrame(membership.mask.T, index=DATES, columns=list(membership.instruments))
    assert member["C"].tolist() == [True] * 8 + [False] * 4
    assert member["B"].tolist() == [False] * 5 + [True] * 7
    assert member["D"].tolist() == [True] * 2 + [False] * 10


# Three trading days of three bars each; Qlib stores the spans as midnight dates.
BARS = pd.DatetimeIndex(
    [
        f"{day} {time}"
        for day in ("2024-01-02", "2024-01-03", "2024-01-04")
        for time in ("09:31", "10:00", "15:00")
    ],
    name="datetime",
)
DAY = [pd.Timestamp(day) for day in ("2024-01-02", "2024-01-03", "2024-01-04")]


def test_membership_from_spans_covers_every_bar_of_the_span_dates() -> None:
    spans = {"A": ((DAY[0], DAY[2]),), "B": ((DAY[0], DAY[1]),), "C": ((DAY[1], DAY[1]),)}
    membership = UniverseMembership.from_spans(BARS, spans)
    member = pd.DataFrame(membership.mask.T, index=BARS, columns=list(membership.instruments))
    assert member["A"].all()
    # B's span ends on day 1 (midnight): all three bars of that day are members.
    assert member["B"].tolist() == [True] * 6 + [False] * 3
    assert member["C"].tolist() == [False] * 3 + [True] * 3 + [False] * 3
    with pytest.raises(ValueError, match="sorted calendar"):
        UniverseMembership.from_spans(BARS[::-1], spans)


@pytest.mark.parametrize("backend", BACKENDS)
def test_intraday_provider_keeps_the_last_membership_day(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    close = pd.DataFrame(
        np.random.default_rng(3).uniform(5.0, 15.0, size=(len(BARS), 3)),
        index=BARS,
        columns=["A", "B", "C"],
    )
    market = close.stack().rename("$close").reset_index()
    market.columns = ["datetime", "instrument", "$close"]
    spans = {"A": ((DAY[0], DAY[2]),), "B": ((DAY[0], DAY[1]),), "C": ((DAY[0], DAY[2]),)}
    fake = _FakeD(market, spans, BARS)
    monkeypatch.setattr(qlib_data, "init_qlib", lambda **_: None)
    monkeypatch.setattr(evaluator_module, "init_qlib", lambda **_: None)
    monkeypatch.setattr("qlib.data.D", fake)
    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time=str(BARS[0]),
        end_time=str(BARS[-1]),
        freq="1min",
        history_policy="instrument_observation_continuity",
        history_start_time=str(BARS[0]),
        execution_backend=backend,
    )
    (panel,) = _batch(["RANK($close)"], run_spec)
    keys = set(zip(panel["datetime"], panel["instrument"], strict=True))
    member_b = {(bar, "B") for bar in BARS[:6]}
    assert member_b <= keys
    assert not any((bar, "B") in keys for bar in BARS[6:])
    # On its last membership day B still ranks inside the cross-section.
    ranks = panel.set_index(["datetime", "instrument"])["factor_value"]
    expected = close.loc[BARS[3:6]].rank(axis=1, pct=True)["B"]
    assert [ranks[(bar, "B")] for bar in BARS[3:6]] == expected.tolist()


def _batch(expressions: list[str], run_spec: FactorRunSpec, **kwargs):
    specs = [FactorSpec(str(i), str(i), expression) for i, expression in enumerate(expressions)]
    result = evaluate_factor_batch(specs, run_spec, **kwargs)
    assert result.failure_count == 0, [item.error for item in result.results]
    return [item.panel for item in result.results]


EXPRESSIONS = [
    "$close",
    "TS_ARGMAX($close, 4)",
    "RANK(TS_ARGMAX($close, 4))",
    "TS_MEAN(RANK($close), 3)",
    "TS_MEAN(IF(RANK($close) > 0.5, 1, 0), 3)",
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("start", [DATES[0], DATES[6]])
def test_provider_path_equals_full_history_with_membership(
    fake_d: _FakeD, backend: str, start: pd.Timestamp
) -> None:
    """The production provider gives the same keys and values as full histories
    evaluated under the spans' membership, for both history policies."""
    membership = UniverseMembership.from_spans(DATES, SPANS)
    for policy in ("instrument_observation_continuity", "provider_extended_window"):
        run_spec = FactorRunSpec(
            provider_uri="/tmp/qlib",
            market="csi300",
            start_time=str(start.date()),
            end_time=str(DATES[-1].date()),
            history_policy=policy,
            history_start_time=(
                str(DATES[0].date()) if policy == "instrument_observation_continuity" else None
            ),
            execution_backend=backend,
        )
        produced = _batch(EXPRESSIONS, run_spec)
        with universe_membership_scope(membership):
            expected = _batch(EXPRESSIONS, run_spec, qlib_evaluator=field_frame_evaluator(MARKET))
        for expression, got, want in zip(EXPRESSIONS, produced, expected, strict=True):
            pd.testing.assert_frame_equal(
                got.reset_index(drop=True),
                want.reset_index(drop=True),
                obj=f"{policy} {expression}",
            )
    # Every provider read passed an instrument list, never the market config.
    assert fake_d.features_instruments
    assert all(isinstance(item, list) for item in fake_d.features_instruments)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_rolling_node_on_a_new_member_reads_history_before_it_joined(
    fake_d: _FakeD, backend: str
) -> None:
    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time=str(DATES[5].date()),
        end_time=str(DATES[-1].date()),
        history_policy="instrument_observation_continuity",
        history_start_time=str(DATES[0].date()),
        execution_backend=backend,
    )
    (panel,) = _batch(["TS_ARGMAX($close, 4)"], run_spec)
    value = panel.set_index(["datetime", "instrument"])["factor_value"]
    # B joined on day 5; its window there spans days 2-5.
    window = CLOSE["B"].iloc[2:6].to_numpy()
    assert value[(DATES[5], "B")] == float(3 - int(np.argmax(window)))
    # D left before the output start and C after day 7: no output keys.
    instruments_by_day = panel.groupby("datetime")["instrument"].apply(set)
    assert "D" not in set(panel["instrument"])
    assert instruments_by_day[DATES[8]] == {"A", "B"}


def test_a_fixed_universe_without_spans_keeps_old_behaviour(monkeypatch) -> None:
    """A provider seam that declares no membership leaves every key in place."""
    empty = QlibMarketUniverse("csi300", "", "", pd.DatetimeIndex([]), {})
    monkeypatch.setattr(evaluator_module, "_provider_universe", lambda *_a, **_k: (empty, None))
    monkeypatch.setattr(
        evaluator_module,
        "load_qlib_features",
        lambda **kwargs: MARKET[["datetime", "instrument", *kwargs["fields"]]].copy(),
    )
    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time=str(DATES[0].date()),
        end_time=str(DATES[-1].date()),
        history_policy="instrument_observation_continuity",
        history_start_time=str(DATES[0].date()),
    )
    (panel,) = _batch(["RANK($close)"], run_spec)
    assert len(panel) == len(MARKET)
