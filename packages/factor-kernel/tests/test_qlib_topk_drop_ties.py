"""Boundary ties of the qlib_topk_drop selection (internal issue #378)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.portfolio import run_portfolio_backtest
from factor_kernel.portfolio.construction import build_qlib_topk_dropout_orders
from factor_kernel.portfolio.numpy_components import _build_qlib_orders


def _pandas_cuts(
    scores: dict[str, float], holdings: list[str], *, top_k: int, drop_n: int
) -> tuple[list[str], pd.DataFrame]:
    cuts: list[str] = []
    _, orders = build_qlib_topk_dropout_orders(
        prediction_slice=pd.DataFrame({"instrument": list(scores), "pred": list(scores.values())}),
        current_holdings_df=pd.DataFrame(
            {
                "instrument": holdings,
                "current_notional": [1.0] * len(holdings),
                "prev_weight": [1.0 / max(len(holdings), 1)] * len(holdings),
            }
        ),
        signal_date=pd.Timestamp("2024-01-02"),
        execution_date=pd.Timestamp("2024-01-03"),
        top_k=top_k,
        drop_n=drop_n,
        nav=1.0,
        boundary_tie_cuts=cuts,
    )
    return cuts, orders


def _numpy_cuts(
    scores: dict[str, float], holdings: list[str], *, top_k: int, drop_n: int
) -> tuple[list[str], list[dict[str, object]]]:
    instruments = np.array(sorted(scores), dtype=str)
    pred = np.array([scores[name] for name in instruments], dtype=np.float64)
    ordered = np.array(
        sorted(range(len(instruments)), key=lambda idx: (-pred[idx], instruments[idx])),
        dtype=np.int64,
    )
    holding_notional = np.array(
        [1.0 if name in holdings else 0.0 for name in instruments], dtype=np.float64
    )
    cuts: list[str] = []
    _, orders = _build_qlib_orders(
        ordered=ordered,
        raw_pred=pred,
        holdings=holding_notional,
        instruments=instruments,
        signal_date=pd.Timestamp("2024-01-02"),
        execution_date=pd.Timestamp("2024-01-03"),
        top_k=top_k,
        drop_n=drop_n,
        nav=1.0,
        tie_score=pred,
        boundary_tie_cuts=cuts,
    )
    return cuts, orders


# Each case: scores, current holdings, top_k, drop_n, expected cuts.
TIE_CASES = {
    # No holdings: buy the top 2; B and C tie across the buy cut (2025-07-02 shape).
    "buy": ({"A": 0.9, "B": 0.5, "C": 0.5, "D": 0.1}, [], 2, 1, ["buy"]),
    # No holdings: C and D tie at n_drop + top_k = 3, past the buy cut at 2. Qlib buys
    # A, B whichever of C, D it lists first, so nothing is reported (internal #380 review).
    "past_buy_cut": ({"A": 0.9, "B": 0.8, "C": 0.5, "D": 0.5}, [], 2, 1, []),
    # Both holdings are sold, so the buy count equals the candidate count (2) and the
    # B/C tie at that shared cut decides the second buy (2025-07-02 / 07-03 shape).
    "buy_all_sold": (
        {"A": 0.9, "B": 0.5, "C": 0.5, "X": 0.1, "Y": 0.05},
        ["X", "Y"],
        2,
        2,
        ["buy"],
    ),
    # Held B ties with candidate C at the sell cut: Qlib may sell B and buy C instead.
    "sell": ({"A": 0.9, "B": 0.4, "C": 0.4, "D": 0.1}, ["A", "B"], 2, 1, ["sell"]),
    # A and B tie entirely inside the selected set: no decision can change.
    "inside": ({"A": 0.9, "B": 0.9, "C": 0.5, "D": 0.4, "E": 0.1}, [], 3, 1, []),
    "none": ({"A": 0.9, "B": 0.8, "C": 0.5, "D": 0.4, "E": 0.1}, ["A", "C"], 2, 1, []),
}


@pytest.mark.spec("SPEC-0009")
@pytest.mark.parametrize("builder", [_pandas_cuts, _numpy_cuts], ids=["pandas", "numpy"])
@pytest.mark.parametrize("case", list(TIE_CASES))
def test_boundary_ties_are_reported_only_across_a_cut(builder, case: str) -> None:
    scores, holdings, top_k, drop_n, expected = TIE_CASES[case]
    cuts, _ = builder(scores, holdings, top_k=top_k, drop_n=drop_n)
    assert cuts == expected


def test_tie_detection_does_not_change_the_orders() -> None:
    scores, holdings, top_k, drop_n, _ = TIE_CASES["sell"]
    _, with_detection = _pandas_cuts(scores, holdings, top_k=top_k, drop_n=drop_n)
    _, without_detection = build_qlib_topk_dropout_orders(
        prediction_slice=pd.DataFrame({"instrument": list(scores), "pred": list(scores.values())}),
        current_holdings_df=pd.DataFrame(
            {"instrument": holdings, "current_notional": [1.0, 1.0], "prev_weight": [0.5, 0.5]}
        ),
        signal_date=pd.Timestamp("2024-01-02"),
        execution_date=pd.Timestamp("2024-01-03"),
        top_k=top_k,
        drop_n=drop_n,
        nav=1.0,
    )
    pd.testing.assert_frame_equal(with_detection, without_detection)


def _run(preds: dict[str, dict[str, float]], execution_backend: str, construction: str):
    prediction = pd.DataFrame(
        [
            {"datetime": date, "instrument": name, "horizon": "1d", "pred": pred, "target": 0.0}
            for date, scores in preds.items()
            for name, pred in scores.items()
        ]
    )
    names = sorted({name for scores in preds.values() for name in scores})
    dates = ("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05")
    market = pd.DataFrame(
        [
            {
                "datetime": date,
                "instrument": name,
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10_000.0,
            }
            for date in dates
            for name in names
        ]
    )
    return run_portfolio_backtest(
        prediction_df=prediction,
        execution_panel_df=market,
        horizon="1d",
        construction_method=construction,
        top_k=1,
        drop_n=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        signal_diagnostics_enabled=False,
        execution_backend=execution_backend,
    )


@pytest.mark.spec("SPEC-0009")
@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_engine_reports_first_boundary_tie_execution_date(execution_backend: str) -> None:
    preds = {
        "2024-01-02": {"AAA": 1.0, "BBB": 0.0},
        "2024-01-03": {"AAA": 0.5, "BBB": 0.5},
    }
    result = _run(preds, execution_backend, "qlib_topk_drop")
    assert result.selection_ties == {
        "boundary_tie_days": 1,
        "first_boundary_tie_date": pd.Timestamp("2024-01-04"),
    }


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_engine_without_ties_reports_null_first_date(execution_backend: str) -> None:
    preds = {
        "2024-01-02": {"AAA": 1.0, "BBB": 0.0},
        "2024-01-03": {"AAA": 0.0, "BBB": 1.0},
    }
    result = _run(preds, execution_backend, "qlib_topk_drop")
    assert result.selection_ties == {"boundary_tie_days": 0, "first_boundary_tie_date": None}
    # Other constructions do not follow Qlib's cut points, so the field does not apply.
    assert _run(preds, execution_backend, "topk").selection_ties is None


def _qlib_decisions(
    scores: dict[str, float],
    holdings: list[str],
    *,
    top_k: int,
    drop_n: int,
    rng: np.random.Generator | None,
) -> tuple[frozenset[str], frozenset[str]]:
    """Qlib ``TopkDropoutStrategy`` (bottom sell, top buy) with equal scores in random
    order; ``rng=None`` breaks ties by instrument code, which is what portfolio_v1 does."""
    tiebreak = {name: (rng.random() if rng is not None else name) for name in scores}

    def desc(names) -> list[str]:
        return sorted(names, key=lambda name: (-scores[name], tiebreak[name]))

    last = desc(holdings)
    today = desc([name for name in scores if name not in holdings])[
        : max(drop_n + top_k - len(last), 0)
    ]
    combined = desc(dict.fromkeys([*last, *today]))
    bottom = set(combined[-drop_n:]) if drop_n else set()
    sell = [name for name in last if name in bottom]
    buy = today[: max(len(sell) + top_k - len(last), 0)]
    return frozenset(sell), frozenset(buy)


@pytest.mark.spec("SPEC-0009")
def test_every_tie_that_can_change_qlib_decisions_is_reported() -> None:
    """Randomized check against Qlib's selection with shuffled tie order (internal #380 review).

    No missed report is allowed; over-reporting is tolerated only at the sell cut.
    """
    rng = np.random.default_rng(380)
    names = [f"S{idx:02d}" for idx in range(30)]
    over_reported: dict[str, int] = {"sell": 0, "buy": 0}
    for _ in range(600):
        universe = list(rng.choice(names, size=int(rng.integers(6, 20)), replace=False))
        scores = {name: float(rng.integers(0, 6)) / 5 for name in universe}
        top_k = int(rng.integers(2, 6))
        drop_n = int(rng.integers(1, top_k + 1))
        holdings = sorted(rng.choice(universe, size=int(rng.integers(0, top_k + 1)), replace=False))
        by_code = _qlib_decisions(scores, holdings, top_k=top_k, drop_n=drop_n, rng=None)
        outcomes = {by_code} | {
            _qlib_decisions(scores, holdings, top_k=top_k, drop_n=drop_n, rng=rng)
            for _ in range(40)
        }
        cuts, orders = _pandas_cuts(scores, holdings, top_k=top_k, drop_n=drop_n)
        numpy_cuts, _ = _numpy_cuts(scores, holdings, top_k=top_k, drop_n=drop_n)
        assert cuts == numpy_cuts
        kernel = (
            frozenset(orders.loc[orders["side"] == "sell", "instrument"]),
            frozenset(orders.loc[orders["side"] == "buy", "instrument"]),
        )
        assert kernel == by_code
        if len(outcomes) > 1:
            assert cuts, (scores, holdings, top_k, drop_n)
        else:
            for cut in cuts:
                over_reported[cut] += 1
    assert over_reported["buy"] == 0, over_reported
