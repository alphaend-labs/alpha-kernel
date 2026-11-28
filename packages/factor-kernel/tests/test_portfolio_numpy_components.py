"""Direct regressions for the NumPy helpers kept for the daily account migration."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from factor_kernel.portfolio import numpy_components
from factor_kernel.portfolio.execution_schema import EPS, ExecutionPolicy


@pytest.fixture
def sparse_frames():
    dates = pd.date_range("2024-01-02", periods=2)
    market = pd.DataFrame(
        [
            (dates[1], "BBB", 20.0, 21.0, 1_000.0),
            (dates[0], "AAA", 10.0, 11.0, 500.0),
            (dates[1], "AAA", 12.0, 13.0, 600.0),
        ],
        columns=["datetime", "instrument", "open", "close", "amount"],
    ).assign(
        trade_factor=1.0,
        is_suspended_flag=False,
        is_st_flag=False,
        is_limit_up_flag=False,
        is_limit_down_flag=False,
    )
    signal = pd.DataFrame(
        [(dates[0], "CCC", 0.2), (dates[0], "AAA", 0.9), (dates[1], "BBB", 0.8)],
        columns=["datetime", "instrument", "pred"],
    )
    return signal, market


@pytest.mark.parametrize("entry_price", ["open", "close"])
def test_build_panel_state_aligns_sparse_market_and_signals(sparse_frames, entry_price):
    signal, market = sparse_frames
    panel = numpy_components._build_panel_state(
        signal, market, entry_price=entry_price, adv_window=1
    )

    assert panel.dates.equals(pd.date_range("2024-01-02", periods=2))
    assert panel.instruments.tolist() == ["AAA", "BBB", "CCC"]
    assert panel.market_present.tolist() == [[True, True], [False, True], [False, False]]
    assert panel.signal_present.tolist() == [[True, False], [False, True], [True, False]]
    np.testing.assert_allclose(panel.pred, [[0.9, np.nan], [np.nan, 0.8], [0.2, np.nan]])
    np.testing.assert_allclose(panel.close_price, [[11.0, 13.0], [np.nan, 21.0], [np.nan, np.nan]])
    expected_aaa = [10.0, 12.0] if entry_price == "open" else [11.0, 13.0]
    np.testing.assert_allclose(panel.entry_price[0], expected_aaa)
    np.testing.assert_allclose(
        panel.adv_notional, [[np.nan, 500.0], [np.nan, np.nan], [np.nan, np.nan]]
    )


def test_execute_day_uses_shared_coordinator_and_entry_price(sparse_frames, monkeypatch):
    signal, market = sparse_frames
    panel = numpy_components._build_panel_state(signal, market, entry_price="open")
    _, orders = numpy_components._build_qlib_orders(
        ordered=np.array([0, 2]),
        raw_pred=panel.pred[:, 0],
        holdings=np.zeros(3),
        instruments=panel.instruments,
        signal_date=panel.dates[0],
        execution_date=panel.dates[1],
        top_k=1,
        drop_n=1,
        nav=120.0,
        tie_score=panel.pred[:, 0],
    )
    calls = []
    execute = numpy_components.execute_daily_intents

    def recording_execute(intents, market_batch, account, policy):
        calls.append(market_batch.price.tolist())
        return execute(intents, market_batch, account, policy)

    monkeypatch.setattr(numpy_components, "execute_daily_intents", recording_execute)
    result = numpy_components._execute_day(
        orders,
        panel=panel,
        execution_index=1,
        holdings=np.zeros(3),
        cash=120.0,
        policy=ExecutionPolicy(budget_policy="qlib_equal"),
    )

    assert calls == [[12.0]]
    assert result.fills.fill_amount.tolist() == pytest.approx([10.0])
    assert result.fills.fill_price.tolist() == pytest.approx([12.0])


def test_direct_dust_sell_intent_pruned_without_holdings_mutation() -> None:
    """Pruning removes sell order when expected fill <= EPS without mutating holdings."""

    instruments = np.array(["AAA", "BBB"], dtype=str)
    # Holdings has 1.42e-12 in AAA, BBB is empty
    holdings = np.array([1.42e-12, 0.0], dtype=np.float64)
    holdings_before = holdings.copy()

    # Target: select only BBB (1), so AAA (0) must be sold
    selected = np.array([1], dtype=np.int64)
    day_orders = numpy_components._rebalance_order_rows(
        selected,
        holdings=holdings,
        instruments=instruments,
        signal_date=pd.Timestamp("2024-01-01"),
        execution_date=pd.Timestamp("2024-01-02"),
        nav=100.0,
        min_trade_threshold=0.0,
    )
    # The raw construction generated a sell order for AAA
    sell_orders = [o for o in day_orders if o["side"] == "sell" and o["instrument"] == "AAA"]
    assert len(sell_orders) == 1
    assert abs(float(sell_orders[0]["delta_notional"])) == pytest.approx(1.42e-12)

    # Partial execution policy with 0.5 ratio: expected fill is 0.71e-12 <= EPS
    policy = ExecutionPolicy(fill_model="partial", max_fill_ratio=0.5)
    filtered = numpy_components._filter_dust_sell_orders(day_orders, policy)

    # AAA dust sell intent must be completely pruned
    filtered_sells = [o for o in filtered if o["side"] == "sell"]
    assert len(filtered_sells) == 0
    assert [order["execution_sequence"] for order in filtered] == [0]

    # Input holdings array MUST remain untouched
    np.testing.assert_array_equal(holdings, holdings_before)


def test_tiny_positive_ratio_prunes_sell_when_desired_notional_is_dust() -> None:

    orders = [
        {
            "instrument": "AAA",
            "side": "sell",
            "delta_notional": -1.0,
            "execution_sequence": 0,
        }
    ]
    policy = ExecutionPolicy(fill_model="partial", max_fill_ratio=1.0e-13)

    assert numpy_components._filter_dust_sell_orders(orders, policy) == []


def test_max_fill_ratio_zero_retains_normal_large_sell_intents() -> None:
    """When max_fill_ratio=0.0 (overall non-trading), large strategic sells are retained as audit events."""

    instruments = np.array(["AAA", "BBB"], dtype=str)
    # Holdings has 100.0 in AAA (normal non-dust holding)
    holdings = np.array([100.0, 0.0], dtype=np.float64)
    selected = np.array([1], dtype=np.int64)
    day_orders = numpy_components._rebalance_order_rows(
        selected,
        holdings=holdings,
        instruments=instruments,
        signal_date=pd.Timestamp("2024-01-01"),
        execution_date=pd.Timestamp("2024-01-02"),
        nav=100.0,
        min_trade_threshold=0.0,
    )
    # Policy has fill_ratio=0.0
    policy = ExecutionPolicy(fill_model="partial", max_fill_ratio=0.0)
    filtered = numpy_components._filter_dust_sell_orders(day_orders, policy)
    sells = [o for o in filtered if o["side"] == "sell"]
    assert len(sells) == 1
    assert sells[0]["instrument"] == "AAA"
    assert abs(float(sells[0]["delta_notional"])) == 100.0


@pytest.mark.parametrize("rotation_days", [10, 50])
def test_partial_rotations_prune_dust_and_conserve_cash_and_holdings(rotation_days):
    dates = pd.bdate_range("2024-01-02", periods=100)
    market = pd.DataFrame(
        [(date, instrument) for date in dates for instrument in ("AAA", "BBB")],
        columns=["datetime", "instrument"],
    ).assign(
        close=10.0,
        trade_factor=1.0,
        is_suspended_flag=False,
        is_st_flag=False,
        is_limit_up_flag=False,
        is_limit_down_flag=False,
    )
    signal = market[["datetime", "instrument"]].assign(pred=1.0)
    panel = numpy_components._build_panel_state(signal, market, entry_price="close")
    policy = ExecutionPolicy(fill_model="partial", max_fill_ratio=0.5)
    holdings = np.zeros(2)
    cash = 100.0
    pruned = 0
    for index, execution_date in enumerate(dates[1:], start=1):
        orders = numpy_components._rebalance_order_rows(
            np.array([(index - 1) // rotation_days % 2]),
            holdings=holdings,
            instruments=panel.instruments,
            signal_date=dates[index - 1],
            execution_date=execution_date,
            nav=100.0,
            min_trade_threshold=0.0,
        )
        filtered = numpy_components._filter_dust_sell_orders(orders, policy)
        pruned += len(orders) - len(filtered)
        result = numpy_components._execute_day(
            filtered,
            panel=panel,
            execution_index=index,
            holdings=holdings,
            cash=cash,
            policy=policy,
        )
        sells = result.fills.side == "sell"
        assert (np.abs(result.fills.fill_notional[sells]) > EPS).all()
        numpy_components._restore_holdings(holdings, panel=panel, execution=result)
        cash = result.account.cash_end
        assert cash >= 0.0
        assert cash + holdings.sum() == pytest.approx(100.0, rel=0.0, abs=1e-11)

    if rotation_days == 50:
        assert pruned > 0


@pytest.mark.parametrize(
    ("tie_break", "expected"),
    [
        ("instrument_asc", [2 / 3, 1.0, 0.0, 1 / 3, np.nan]),
        ("none", [1.0, 2 / 3, 0.0, 1 / 3, np.nan]),
    ],
)
def test_rank_scores_uses_tie_break_and_ranks_missing_last(tie_break, expected):
    ranks = numpy_components._rank_scores(
        np.array([5.0, 5.0, np.nan, -2.0, 10.0]),
        np.array([True, True, True, True, False]),
        instruments=np.array(["BBB", "AAA", "CCC", "DDD", "EEE"]),
        tie_break=tie_break,
    )
    np.testing.assert_allclose(ranks, expected)


@pytest.mark.parametrize(
    ("mask", "expected"),
    [([False, False], [np.nan, np.nan]), ([False, True], [np.nan, 1.0])],
)
def test_rank_scores_empty_and_singleton(mask, expected):
    ranks = numpy_components._rank_scores(
        np.array([5.0, 1.0]), np.array(mask), instruments=np.array(["AAA", "BBB"])
    )
    np.testing.assert_allclose(ranks, expected)


@pytest.mark.parametrize(
    ("method", "held", "drop_n", "expected"),
    [
        ("topk", [2, 3], 1, [0, 1]),
        ("topk_drop", [2, 3], 1, [0, 2]),
        ("topk_drop", [2, 3], 0, [2, 3]),
        ("stable", [2, 3], 1, [2, 3]),
        ("stable", [3], 1, [0, 3]),
        ("topk_drop", [4], 1, [0, 1]),
    ],
)
def test_select_candidates_respects_turnover_and_buffer(method, held, drop_n, expected):
    current = np.isin(np.arange(5), held)
    selected = numpy_components._select_candidates(
        np.arange(4), current_mask=current, method=method, top_k=2, buffer=2, drop_n=drop_n
    )
    assert selected.tolist() == expected

    targets = numpy_components._equal_weight_target_rows(
        selected,
        raw_pred=np.array([5.0, 4.0, 3.0, 2.0, 1.0]),
        instruments=np.array(["AAA", "BBB", "CCC", "DDD", "EEE"]),
        signal_date=pd.Timestamp("2024-01-02"),
        execution_date=pd.Timestamp("2024-01-03"),
    )
    assert [target["rank"] for target in targets] == [1, 2]
    assert [target["pred"] for target in targets] == [5.0 - index for index in expected]
    assert [target["target_weight"] for target in targets] == [0.5, 0.5]


@pytest.mark.parametrize("trade_unit", [None, 1.0])
def test_resolved_qlib_orders_targets_fills_and_holdings(sparse_frames, trade_unit):
    signal, market = sparse_frames
    panel = numpy_components._build_panel_state(signal, market, entry_price="open")
    holdings = np.array([60.0, 0.0, 30.0])
    signal_date, execution_date = panel.dates
    targets, orders = numpy_components._build_qlib_orders(
        ordered=np.array([1, 2, 0]),
        raw_pred=np.array([0.1, 0.9, 0.5]),
        holdings=holdings,
        instruments=panel.instruments,
        signal_date=signal_date,
        execution_date=execution_date,
        top_k=2,
        drop_n=1,
        nav=120.0,
    )
    assert [(order["instrument"], order["side"]) for order in orders] == [
        ("AAA", "sell"),
        ("BBB", "buy"),
    ]
    assert [target["target_weight"] for target in targets] == [0.0, 0.25]
    result = numpy_components._execute_day(
        orders,
        panel=panel,
        execution_index=1,
        holdings=holdings,
        cash=30.0,
        policy=ExecutionPolicy(budget_policy="qlib_equal", risk_degree=0.8, trade_unit=trade_unit),
    )
    numpy_components._resolve_order_notionals(orders, execution=result, nav=120.0)
    numpy_components._resolve_qlib_target_weights(targets, day_orders=orders)
    fills = numpy_components._fill_rows_from_execution(
        orders,
        execution=result,
        signal_date=signal_date,
        execution_date=execution_date,
        nav=120.0,
        trade_unit=trade_unit,
    )
    assert [order["delta_notional"] for order in orders] == pytest.approx([-60.0, 72.0])
    assert [order["target_notional"] for order in orders] == pytest.approx([0.0, 72.0])
    assert [target["target_weight"] for target in targets] == pytest.approx([0.6, 0.25])
    assert [fill["target_weight"] for fill in fills] == pytest.approx([0.0, 0.6])
    assert [fill["prev_weight"] for fill in fills] == pytest.approx([0.5, 0.0])
    assert [fill["execution_sequence"] for fill in fills] == [0, 1]
    assert [fill["fill_price"] for fill in fills] == [12.0, 20.0]
    assert [fill["total_cost"] for fill in fills] == [0.0, 0.0]
    buy_notional = 72.0 if trade_unit is None else 60.0
    assert [fill["fill_notional"] for fill in fills] == pytest.approx([-60.0, buy_notional])
    assert [fill["fill_weight"] for fill in fills] == pytest.approx([-0.5, buy_notional / 120.0])
    if trade_unit is None:
        assert all(np.isnan(fill["trade_unit"]) for fill in fills)
    else:
        assert [fill["trade_unit"] for fill in fills] == [1.0, 1.0]

    numpy_components._restore_holdings(holdings, panel=panel, execution=result)
    np.testing.assert_allclose(holdings, [0.0, buy_notional, 30.0])


def test_restore_holdings_handles_empty_and_rejects_foreign_instruments(sparse_frames):
    signal, market = sparse_frames
    panel = numpy_components._build_panel_state(signal, market, entry_price="open")
    holdings = np.zeros(3)
    result = numpy_components._execute_day(
        [],
        panel=panel,
        execution_index=1,
        holdings=holdings,
        cash=10.0,
        policy=ExecutionPolicy(),
    )
    holdings[:] = [1.0, 2.0, 3.0]
    numpy_components._restore_holdings(holdings, panel=panel, execution=result)
    np.testing.assert_array_equal(holdings, np.zeros(3))

    for instrument in ("AAB", "ZZZ"):
        account = replace(
            result.account, instrument=np.array([instrument]), holding_notional=np.array([1.0])
        )
        with pytest.raises(RuntimeError, match="outside the panel domain"):
            numpy_components._restore_holdings(
                holdings, panel=panel, execution=replace(result, account=account)
            )
