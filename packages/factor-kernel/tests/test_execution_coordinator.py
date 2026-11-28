from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.portfolio.execution_coordinator import execute_daily_intents
from factor_kernel.portfolio.execution_preflight import preflight_intents
from factor_kernel.portfolio.execution_schema import (
    EPS,
    AccountStateBatch,
    ExecutionPolicy,
    MarketStateBatch,
    OrderIntentBatch,
)


def _intents(
    rows: list[tuple[str, str, float, float, float, int]],
) -> OrderIntentBatch:
    return OrderIntentBatch(
        instrument=np.array([row[0] for row in rows]),
        side=np.array([row[1] for row in rows]),
        requested_notional=np.array([row[2] for row in rows]),
        previous_notional=np.array([row[3] for row in rows]),
        priority=np.array([row[4] for row in rows]),
        execution_sequence=np.array([row[5] for row in rows]),
    )


def _market(
    instruments: list[str],
    *,
    prices: list[float] | None = None,
    present: list[bool] | None = None,
    suspended: list[bool] | None = None,
    limit_up: list[bool] | None = None,
    limit_down: list[bool] | None = None,
    trade_factor: list[float] | None = None,
    adv_notional: list[float] | None = None,
) -> MarketStateBatch:
    size = len(instruments)
    return MarketStateBatch(
        instrument=np.array(instruments),
        present=np.array(present if present is not None else [True] * size),
        price=np.array(prices if prices is not None else [1.0] * size),
        suspended=np.array(suspended if suspended is not None else [False] * size),
        limit_up=np.array(limit_up if limit_up is not None else [False] * size),
        limit_down=np.array(limit_down if limit_down is not None else [False] * size),
        trade_factor=np.array(trade_factor if trade_factor is not None else [float("nan")] * size),
        adv_notional=np.array(
            adv_notional if adv_notional is not None else [float("nan")] * size,
            dtype=np.float64,
        ),
    )


def _account(holdings: dict[str, float], *, cash: float) -> AccountStateBatch:
    return AccountStateBatch(
        instrument=np.array(list(holdings)),
        holding_notional=np.array(list(holdings.values())),
        cash=cash,
    )


@pytest.mark.spec("SPEC-0009")
def test_schema_is_columnar_read_only_and_rejects_inconsistent_side() -> None:
    intents = _intents([("AAA", "buy", 10.0, 0.0, 1.0, 0)])

    assert intents.requested_notional.dtype == np.float64
    assert not intents.requested_notional.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        intents.requested_notional[0] = 2.0
    with pytest.raises(ValueError, match="side contradicts"):
        _intents([("AAA", "sell", 10.0, 0.0, 1.0, 0)])
    unresolved = _intents([("NEW", "buy", 0.0, 0.0, 1.0, 0)])
    assert unresolved.side.tolist() == ["buy"]


def test_preflight_distinguishes_directional_and_all_trade_limit_modes() -> None:
    intents = _intents(
        [
            ("UP_SELL", "sell", 0.0, 1.0, 1.0, 0),
            ("DOWN_BUY", "buy", 1.0, 0.0, 1.0, 1),
        ]
    )
    market = _market(
        ["UP_SELL", "DOWN_BUY"],
        limit_up=[True, False],
        limit_down=[False, True],
    )

    directional = preflight_intents(
        intents, market, ExecutionPolicy(limit_trade_mode="directional")
    )
    all_trades = preflight_intents(intents, market, ExecutionPolicy(limit_trade_mode="all_trades"))

    assert directional.executable.tolist() == [True, True]
    assert all_trades.executable.tolist() == [False, False]
    assert all_trades.block_reason.tolist() == ["blocked_limit_up", "blocked_limit_down"]


def test_coordinator_executes_sells_before_buys_regardless_of_global_sequence() -> None:
    intents = _intents(
        [
            ("BUY", "buy", 10.0, 0.0, 1.0, 0),
            ("SELL", "sell", 0.0, 10.0, 1.0, 99),
        ]
    )

    result = execute_daily_intents(
        intents,
        _market(["BUY", "SELL"]),
        _account({"SELL": 10.0}, cash=0.0),
        ExecutionPolicy(),
    )

    assert result.fills.instrument.tolist() == ["SELL", "BUY"]
    assert result.fills.fill_notional.tolist() == pytest.approx([-10.0, 10.0])
    assert result.account.cash_after_sells == pytest.approx(10.0)
    assert result.account.cash_end == pytest.approx(0.0)
    assert result.account.instrument.tolist() == ["BUY"]


def test_target_budget_uses_explicit_sequence_and_per_fill_minimum_cost() -> None:
    intents = _intents(
        [
            ("LATER", "buy", 6.0, 0.0, 100.0, 1),
            ("FIRST", "buy", 6.0, 0.0, 0.0, 0),
        ]
    )

    result = execute_daily_intents(
        intents,
        _market(["LATER", "FIRST"]),
        _account({}, cash=12.0),
        ExecutionPolicy(min_cost=5.0),
    )

    assert result.fills.instrument.tolist() == ["FIRST", "LATER"]
    assert result.fills.status.tolist() == ["filled", "cash_limited"]
    assert result.fills.fill_notional.tolist() == pytest.approx([6.0, 0.0])
    assert result.fills.total_cost.tolist() == pytest.approx([5.0, 0.0])
    assert result.account.cash_end == pytest.approx(1.0)


def test_qlib_budget_uses_actual_sell_cash_and_counts_blocked_buy_decisions() -> None:
    intents = _intents(
        [
            ("MISSING_SELL", "sell", 0.0, 10.0, 1.0, 0),
            ("BUY_OK", "buy", 1.0, 0.0, 2.0, 1),
            ("BUY_BLOCKED", "buy", 1.0, 0.0, 1.0, 2),
        ]
    )
    market = _market(
        ["MISSING_SELL", "BUY_OK", "BUY_BLOCKED"],
        prices=[float("nan"), 1.0, 1.0],
        present=[False, True, True],
        suspended=[False, False, True],
    )

    result = execute_daily_intents(
        intents,
        market,
        _account({"MISSING_SELL": 10.0}, cash=10.0),
        ExecutionPolicy(budget_policy="qlib_equal", risk_degree=0.8),
    )

    by_name = {name: idx for idx, name in enumerate(result.fills.instrument.astype(str).tolist())}
    assert result.fills.status[by_name["MISSING_SELL"]] == "no_market_data"
    assert result.fills.status[by_name["BUY_BLOCKED"]] == "blocked_suspended"
    assert result.fills.requested_notional[by_name["BUY_OK"]] == pytest.approx(4.0)
    assert result.fills.fill_notional[by_name["BUY_OK"]] == pytest.approx(4.0)
    assert result.account.cash_after_sells == pytest.approx(10.0)
    assert result.account.cash_end == pytest.approx(6.0)


def test_position_clip_keeps_amount_notional_and_cost_consistent() -> None:
    intents = _intents([("AAA", "sell", 0.0, 10.0, 1.0, 0)])
    result = execute_daily_intents(
        intents,
        _market(["AAA"], prices=[2.0]),
        _account({"AAA": 4.0}, cash=0.0),
        ExecutionPolicy(sell_cost_bps=10.0),
    )

    fill = result.fills
    assert fill.fill_notional[0] == pytest.approx(-4.0)
    assert fill.fill_amount[0] == pytest.approx(2.0)
    assert abs(fill.fill_notional[0]) == pytest.approx(fill.fill_amount[0] * fill.fill_price[0])
    assert fill.total_cost[0] == pytest.approx(0.004)
    assert fill.status[0] == "position_limited_partial"


def test_cash_limited_trade_unit_buy_remains_lot_and_amount_consistent() -> None:
    intents = _intents([("AAA", "buy", 1000.0, 0.0, 1.0, 0)])

    result = execute_daily_intents(
        intents,
        _market(["AAA"], prices=[10.0], trade_factor=[1.0]),
        _account({}, cash=755.0),
        ExecutionPolicy(trade_unit=10.0, min_cost=5.0),
    )

    fill = result.fills
    assert fill.status[0] == "cash_limited_partial"
    assert fill.fill_amount[0] == pytest.approx(70.0)
    assert fill.fill_amount[0] % 10.0 == pytest.approx(0.0)
    assert fill.fill_notional[0] == pytest.approx(700.0)
    assert fill.fill_notional[0] == pytest.approx(fill.fill_amount[0] * fill.fill_price[0])
    assert fill.total_cost[0] == pytest.approx(5.0)
    assert result.account.cash_end == pytest.approx(50.0)


def test_rebalance_carry_preserves_blocked_audit_and_cancels_other_intents() -> None:
    intents = _intents(
        [
            ("SELL", "sell", 0.0, 10.0, 1.0, 0),
            ("BUY", "buy", 10.0, 0.0, 1.0, 1),
        ]
    )

    result = execute_daily_intents(
        intents,
        _market(["SELL", "BUY"], limit_up=[False, True]),
        _account({"SELL": 10.0}, cash=0.0),
        ExecutionPolicy(non_tradable_action="rebalance_carry"),
    )

    assert result.fills.instrument.tolist() == ["SELL", "BUY"]
    assert result.fills.status.tolist() == ["rebalance_carried", "blocked_limit_up"]
    assert result.fills.fill_notional.tolist() == pytest.approx([0.0, 0.0])
    assert result.fills.fill_amount.tolist() == pytest.approx([0.0, 0.0])
    assert result.fills.total_cost.tolist() == pytest.approx([0.0, 0.0])
    assert result.account.cash_end == pytest.approx(0.0)
    assert result.account.instrument.tolist() == ["SELL"]
    assert result.account.holding_notional.tolist() == pytest.approx([10.0])


def test_unresolved_qlib_buy_is_sized_after_actual_sell_fill() -> None:
    intents = _intents([("SELL", "sell", 0.0, 10.0, 1.0, 0), ("BUY", "buy", 0.0, 0.0, 1.0, 1)])
    result = execute_daily_intents(
        intents,
        _market(["SELL", "BUY"]),
        _account({"SELL": 10.0}, cash=0.0),
        ExecutionPolicy(budget_policy="qlib_equal", risk_degree=0.95),
    )
    assert result.fills.instrument.tolist() == ["SELL", "BUY"]
    assert result.fills.requested_notional.tolist() == pytest.approx([-10.0, 9.5])
    assert result.fills.fill_notional.tolist() == pytest.approx([-10.0, 9.5])
    assert result.account.cash_end == pytest.approx(0.5)


def test_empty_intents_preserve_account_and_emit_versioned_empty_audit() -> None:
    result = execute_daily_intents(
        _intents([]),
        _market([]),
        _account({"HELD": 7.0}, cash=3.0),
        ExecutionPolicy(),
    )

    assert result.schema_version == "1.1.0"
    assert result.fills.intent_index.size == 0
    assert result.preflight.executable.size == 0
    assert result.account.instrument.tolist() == ["HELD"]
    assert result.account.holding_notional.tolist() == pytest.approx([7.0])
    assert result.account.cash_end == pytest.approx(3.0)


def test_multiple_sell_minimum_fees_reduce_qlib_buy_budget_per_fill() -> None:
    intents = _intents(
        [
            ("SELL_A", "sell", 0.0, 3.0, 0.0, 0),
            ("SELL_B", "sell", 0.0, 3.0, 0.0, 1),
            ("BUY", "buy", 0.0, 0.0, 0.0, 2),
        ]
    )
    result = execute_daily_intents(
        intents,
        _market(["SELL_A", "SELL_B", "BUY"]),
        _account({"SELL_A": 3.0, "SELL_B": 3.0}, cash=100.0),
        ExecutionPolicy(budget_policy="qlib_equal", min_cost=5.0),
    )

    assert result.fills.total_cost.tolist() == pytest.approx([5.0, 5.0, 5.0])
    assert result.account.cash_after_sells == pytest.approx(96.0)
    assert result.fills.requested_notional.tolist() == pytest.approx([-3.0, -3.0, 96.0])
    assert result.fills.fill_notional.tolist() == pytest.approx([-3.0, -3.0, 91.0])
    assert result.account.cash_end == pytest.approx(0.0)


def test_zero_ratio_partial_model_keeps_buy_and_sell_partial_status() -> None:
    result = execute_daily_intents(
        _intents(
            [
                ("SELL", "sell", 0.0, 10.0, 0.0, 0),
                ("BUY", "buy", 10.0, 0.0, 0.0, 1),
            ]
        ),
        _market(["SELL", "BUY"]),
        _account({"SELL": 10.0}, cash=10.0),
        ExecutionPolicy(fill_model="partial", max_fill_ratio=0.0),
    )

    assert result.fills.status.tolist() == ["partially_filled", "partially_filled"]
    assert result.fills.fill_notional.tolist() == pytest.approx([0.0, 0.0])
    assert result.fills.fill_amount.tolist() == pytest.approx([0.0, 0.0])
    assert result.fills.total_cost.tolist() == pytest.approx([0.0, 0.0])
    assert result.account.cash_end == pytest.approx(10.0)


def test_sufficient_cash_trade_unit_buy_is_marked_filled() -> None:
    # Requested 1050 notional at price 10 with trade_unit 10. Max lots = 10 (1000 notional).
    # Cash is 2000, more than enough to cover 1000 notional + costs.
    # The truncation from 1050 to 1000 is due to trade_unit rounding, NOT cash limit.
    intents = _intents([("AAA", "buy", 1050.0, 0.0, 1.0, 0)])
    result = execute_daily_intents(
        intents,
        _market(["AAA"], prices=[10.0], trade_factor=[1.0]),
        _account({}, cash=2000.0),
        ExecutionPolicy(trade_unit=10.0, min_cost=5.0),
    )

    fill = result.fills
    assert fill.status[0] == "filled"
    assert fill.fill_amount[0] == pytest.approx(100.0)
    assert fill.fill_notional[0] == pytest.approx(1000.0)
    assert fill.total_cost[0] == pytest.approx(5.0)
    assert result.account.cash_end == pytest.approx(995.0)


def test_large_scale_turnover_cash_invariant_tolerates_float64_precision() -> None:
    from factor_kernel.portfolio.execution_coordinator import _cash_invariant_tolerance

    # 1. Direct tolerance scaling test: new formula rtol=1e-11 vs old formula rtol=1e-8
    scale_1e8 = 1.0e8
    new_tol_1e8 = _cash_invariant_tolerance(scale_1e8)
    old_tol_1e8 = 1.0e-7 + 1.0e-8 * scale_1e8
    assert new_tol_1e8 == pytest.approx(0.0010001, rel=1e-6)
    assert old_tol_1e8 == pytest.approx(1.0000001, rel=1e-6)

    # Discrepancy of 0.01 at 1e8 scale is rejected by new formula but passed by old formula
    discrepancy = 0.01
    assert discrepancy > new_tol_1e8  # New formula catches 1-cent leak
    assert discrepancy < old_tol_1e8  # Old formula would unsafely accept 1-cent leak

    # 2. Simulate large scale (~1e8 cash) portfolio execution near full investment where
    # 50 fills accumulate float64 sequential rounding difference against batch sum.
    # In the original crash: coordinator=6.536823504371569, fills_accounting=6.536823500719038
    # with diff ~3.65e-9, which failed old residual-cash tolerance (atol=1e-9 + rtol=1e-10 * 6.5 = 1.65e-9).
    # Tightened turnover-scaled tolerance (rtol=1e-11) tolerates ~0.001 error and passes safely.
    instruments = [f"STK_{i:03d}" for i in range(50)]
    buy_intents = [
        (inst, "buy", 2_000_000.0, 0.0, float(i + 1), i) for i, inst in enumerate(instruments)
    ]
    intents = _intents(buy_intents)
    prices = [100.0 + i * 0.1 for i in range(50)]
    initial_cash = 99_805_827.975 + 6.536823504371569
    result = execute_daily_intents(
        intents,
        _market(instruments, prices=prices, trade_factor=[1.0] * 50),
        _account({}, cash=initial_cash),
        ExecutionPolicy(trade_unit=100.0, buy_cost_bps=5.0, min_cost=5.0),
    )
    assert len(result.fills.status) == 50
    assert result.account.cash_end == pytest.approx(6.536823504371569, abs=1e-6)

    # Assert that this case would fail the old residual-cash based tolerance formula
    expected_cash = (
        initial_cash
        - float(result.fills.fill_notional.sum())
        - float(result.fills.total_cost.sum())
    )
    assert not np.isclose(result.account.cash_end, expected_cash, atol=1.0e-9, rtol=1.0e-10)


def test_cash_invariant_discrepancy_raises_runtime_error_with_rich_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from factor_kernel.portfolio.execution_coordinator import execute_daily_intents

    intents = _intents([("STK_000", "buy", 100.0, 0.0, 1.0, 0)])
    market = _market(["STK_000"], prices=[10.0])

    # Monkeypatch tolerance to be negative so any non-zero diff triggers RuntimeError
    monkeypatch.setattr(
        "factor_kernel.portfolio.execution_coordinator._cash_invariant_tolerance",
        lambda scale: -1.0,
    )
    with pytest.raises(RuntimeError) as exc_info:
        execute_daily_intents(
            intents,
            market,
            _account({}, cash=100.0),
            ExecutionPolicy(fill_model="full", trade_unit=None),
        )
    msg = str(exc_info.value)
    for kw in ["coordinator", "fills_accounting", "diff", "allowed_tol"]:
        assert kw in msg


def test_sell_fill_below_eps_returns_position_limited() -> None:
    from factor_kernel.portfolio.execution_fills import execute_sell_fill

    # An order that requests selling with desired <= EPS must return position_limited, not filled
    fill = execute_sell_fill(
        1.42e-12,
        available_position=1.42e-12,
        available_cash=100.0,
        price=10.0,
        policy=ExecutionPolicy(fill_model="partial", max_fill_ratio=0.5),
    )
    assert fill.fill_notional == 0.0
    assert fill.status == "position_limited"


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_tiny_positive_fill_ratio_executes_material_desired_notional(side: str) -> None:
    from factor_kernel.portfolio.execution_fills import execute_buy_fill, execute_sell_fill

    policy = ExecutionPolicy(fill_model="partial", max_fill_ratio=1.0e-13)
    if side == "buy":
        fill = execute_buy_fill(
            1.0e8,
            available_cash=1.0e8,
            price=10.0,
            trade_factor=1.0,
            policy=policy,
        )
        expected = 1.0e-5
    else:
        fill = execute_sell_fill(
            1.0e8,
            available_position=1.0e8,
            available_cash=0.0,
            price=10.0,
            policy=policy,
        )
        expected = -1.0e-5

    assert fill.fill_notional == pytest.approx(expected)
    assert fill.status == "partially_filled"


def test_construction_functions_preserve_input_holdings_immutability() -> None:
    from factor_kernel.portfolio.numpy_components import _build_qlib_orders, _rebalance_order_rows

    instruments = np.array(["AAA", "BBB", "CCC"], dtype=str)
    holdings_orig = np.array([100.0, 0.0, 50.0], dtype=np.float64)
    holdings_rebalance = holdings_orig.copy()
    selected = np.array([1, 2], dtype=np.int64)

    # Call _rebalance_order_rows
    _rebalance_order_rows(
        selected,
        holdings=holdings_rebalance,
        nav=150.0,
        min_trade_threshold=0.0,
        instruments=instruments,
        signal_date=pd.Timestamp("2024-01-01"),
        execution_date=pd.Timestamp("2024-01-02"),
    )
    # Holdings must NOT be mutated in-place
    np.testing.assert_array_equal(holdings_rebalance, holdings_orig)

    # Call _build_qlib_orders
    holdings_qlib = holdings_orig.copy()
    ordered = np.array([1, 2, 0], dtype=np.int64)
    raw_pred = np.array([0.1, 0.9, 0.5], dtype=np.float64)
    _build_qlib_orders(
        ordered=ordered,
        raw_pred=raw_pred,
        holdings=holdings_qlib,
        instruments=instruments,
        signal_date=pd.Timestamp("2024-01-01"),
        execution_date=pd.Timestamp("2024-01-02"),
        top_k=2,
        drop_n=1,
        nav=150.0,
    )
    np.testing.assert_array_equal(holdings_qlib, holdings_orig)


@pytest.mark.parametrize("method", ["topk", "topk_drop", "stable", "qlib_topk_drop"])
def test_max_fill_ratio_zero_and_tiny_conserves_holdings_and_nav(method: str) -> None:
    from factor_kernel.portfolio.engine import run_portfolio_backtest

    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    instruments = ["S0", "S1"]
    signal_records = [
        {"datetime": d, "instrument": ins, "pred": float(i), "split": "test", "horizon": "1d"}
        for d in dates
        for i, ins in enumerate(instruments)
    ]
    market_records = [
        {
            "datetime": d,
            "instrument": ins,
            "open": 10.0,
            "close": 10.0,
            "is_suspended_flag": False,
            "is_limit_up_flag": False,
            "is_limit_down_flag": False,
            "trade_factor": 1.0,
            "is_st_flag": False,
            "return": 0.0,
        }
        for d in dates
        for ins in instruments
    ]
    signal_df = pd.DataFrame(signal_records)
    market_df = pd.DataFrame(market_records)

    for fill_ratio in [0.0, 1.0e-15]:
        res = run_portfolio_backtest(
            prediction_df=signal_df.assign(target=0.0),
            execution_panel_df=market_df,
            strategy_mode="long_only",
            construction_method=method,
            top_k=1,
            drop_n=1,
            rebalance_every_n_days=1,
            buffer=0,
            min_trade_threshold=0.0,
            drop_st=False,
            risk_degree=1.0,
            trade_delay=1,
            entry_price="close",
            non_tradable_action="carry",
            fill_model="partial",
            max_fill_ratio=fill_ratio,
            commission_bps=0.0,
            slippage_bps=0.0,
            buy_cost_bps=None,
            sell_cost_bps=None,
            min_cost=0.0,
            signal_stability_enabled=False,
            signal_stability_penalty_strength=0.0,
            signal_diagnostics_enabled=False,
            missing_return_policy="zero",
            initial_cash=100.0,
            trade_unit=None,
            limit_trade_mode="directional",
        )
        # NAV must be strictly positive and conserved
        assert (res.account["nav_end"] > 0.0).all()
        assert np.allclose(
            res.account["nav_end"],
            res.account["cash_end"] + res.account["gross_exposure_end"],
            atol=1.0e-12,
            rtol=0.0,
        )
        # When fill_ratio == 0, no trades occur, so cash_end must remain 100.0
        if fill_ratio == 0.0:
            assert np.allclose(res.account["cash_end"], 100.0, atol=1.0e-12, rtol=0.0)


def _run_account_test_helper(
    signal_df: pd.DataFrame,
    market_df: pd.DataFrame,
    *,
    initial_cash: float = 100.0,
    fill_model: str = "partial",
    max_fill_ratio: float = 0.5,
    top_k: int = 1,
    drop_n: int = 1,
    construction_method: str = "topk",
):
    from factor_kernel.portfolio.engine import run_portfolio_backtest

    return run_portfolio_backtest(
        prediction_df=signal_df.assign(target=0.0),
        execution_panel_df=market_df,
        strategy_mode="long_only",
        construction_method=construction_method,
        top_k=top_k,
        drop_n=drop_n,
        rebalance_every_n_days=1,
        buffer=0,
        min_trade_threshold=0.0,
        drop_st=False,
        risk_degree=1.0,
        trade_delay=1,
        entry_price="close",
        non_tradable_action="carry",
        fill_model=fill_model,
        max_fill_ratio=max_fill_ratio,
        commission_bps=0.0,
        slippage_bps=0.0,
        buy_cost_bps=None,
        sell_cost_bps=None,
        min_cost=0.0,
        signal_stability_enabled=False,
        signal_stability_penalty_strength=0.0,
        signal_diagnostics_enabled=False,
        missing_return_policy="zero",
        initial_cash=initial_cash,
        trade_unit=None,
        limit_trade_mode="directional",
    )


def test_100_days_partial_fill_decay_alternating_signals_conserves_nav() -> None:
    """Under 100 days of partial decay, no dust sells are emitted and NAV is conserved."""
    from factor_kernel.portfolio.execution_schema import EPS

    dates = pd.date_range("2024-01-01", periods=100, freq="B")
    instruments = ["AAA", "BBB"]

    # Alternating signals force periodic rebalancing between AAA and BBB
    signal_records = []
    for day_idx, dt in enumerate(dates):
        pred_a = 1.0 if (day_idx // 10) % 2 == 0 else -1.0
        pred_b = -pred_a
        signal_records.append(
            {"datetime": dt, "instrument": "AAA", "pred": pred_a, "split": "test", "horizon": "1d"}
        )
        signal_records.append(
            {"datetime": dt, "instrument": "BBB", "pred": pred_b, "split": "test", "horizon": "1d"}
        )

    market_records = [
        {
            "datetime": dt,
            "instrument": ins,
            "open": 10.0,
            "close": 10.0 + 0.05 * (day_idx % 3),
            "is_suspended_flag": False,
            "is_limit_up_flag": False,
            "is_limit_down_flag": False,
            "trade_factor": 1.0,
            "is_st_flag": False,
            "return": 0.0,
        }
        for day_idx, dt in enumerate(dates)
        for ins in instruments
    ]

    res = _run_account_test_helper(
        signal_df=pd.DataFrame(signal_records),
        market_df=pd.DataFrame(market_records),
        fill_model="partial",
        max_fill_ratio=0.5,
        initial_cash=100.0,
    )

    # 1. No dust sell orders emitted in orders table
    dust_orders = res.orders[
        (res.orders["side"] == "sell")
        & (res.orders["delta_notional"].abs() * 0.5 <= EPS)
        & (res.orders["delta_notional"].abs() > 0.0)
    ]
    assert len(dust_orders) == 0

    # 2. No zero-fill sell records in fills table
    zero_fills = res.fills[
        (res.fills["side"] == "sell") & (res.fills["fill_notional"].abs() <= EPS)
    ]
    assert len(zero_fills) == 0

    # 3. Daily NAV conservation holds
    assert np.allclose(
        res.account["nav_end"],
        res.account["cash_end"] + res.account["gross_exposure_end"],
        atol=1.0e-11,
        rtol=0.0,
    )
    assert (res.account["cash_end"] >= -1.0e-12).all()


def test_max_fill_ratio_tiny_with_alternating_signals_conserves_nav_after_entry() -> None:
    """A tiny positive ratio enters a position and never silently drops it on later rotation."""
    dates = pd.date_range("2024-01-01", periods=10, freq="B")
    instruments = ["AAA", "BBB"]

    # Initial cash 1e8 * 1e-13 fill ratio = 1e-5 initial entry notional (> EPS).
    signal_records = []
    for day_idx, dt in enumerate(dates):
        pred_a = 1.0 if day_idx < 5 else -1.0
        pred_b = -pred_a
        signal_records.append(
            {"datetime": dt, "instrument": "AAA", "pred": pred_a, "split": "test", "horizon": "1d"}
        )
        signal_records.append(
            {"datetime": dt, "instrument": "BBB", "pred": pred_b, "split": "test", "horizon": "1d"}
        )

    market_records = [
        {
            "datetime": dt,
            "instrument": ins,
            "open": 10.0,
            "close": 10.0,
            "is_suspended_flag": False,
            "is_limit_up_flag": False,
            "is_limit_down_flag": False,
            "trade_factor": 1.0,
            "is_st_flag": False,
            "return": 0.0,
        }
        for dt in dates
        for ins in instruments
    ]

    res = _run_account_test_helper(
        signal_df=pd.DataFrame(signal_records),
        market_df=pd.DataFrame(market_records),
        fill_model="partial",
        max_fill_ratio=1.0e-13,
        initial_cash=1.0e8,
    )
    material_fills = res.fills[res.fills["fill_notional"].abs() > EPS]
    assert not material_fills.empty
    assert material_fills["side"].eq("buy").any()
    assert (res.holdings["end_notional"] > EPS).any()
    assert res.holdings["instrument"].eq("AAA").any()
    zero_sell_fills = res.fills[
        res.fills["side"].eq("sell") & res.fills["fill_notional"].abs().le(EPS)
    ]
    # The daily account records unexecuted sell intents when the partial amount
    # falls below EPS. They must carry no fees or change to the position.
    assert zero_sell_fills["status"].eq("position_limited").all()
    assert zero_sell_fills["total_cost"].eq(0.0).all()
    original_position = res.holdings.loc[res.holdings["instrument"].eq("AAA"), "end_notional"]
    assert original_position.iloc[-1] == pytest.approx(original_position.max(), abs=EPS)
    assert (res.account["nav_end"] > 0.0).all()
    assert np.allclose(
        res.account["nav_end"],
        res.account["cash_end"] + res.account["gross_exposure_end"],
        atol=1.0e-7,
        rtol=0.0,
    )


def test_impact_model_disabled_leaves_zero_impact_cost() -> None:
    result = execute_daily_intents(
        _intents([("AAA", "buy", 1000.0, 0.0, 1.0, 0)]),
        _market(["AAA"], adv_notional=[10000.0]),
        _account({}, cash=2000.0),
        ExecutionPolicy(impact_model="disabled"),
    )
    fill = result.fills
    assert fill.status.tolist() == ["filled"]
    assert fill.impact_bps.tolist() == [0.0]
    assert fill.impact_cost.tolist() == [0.0]
    assert fill.adv_notional.tolist() == pytest.approx([10000.0])
    assert fill.participation_rate.tolist() == [0.0]


def test_impact_model_sqrt_computes_exact_bps_and_cost() -> None:
    # notional = 1000, ADV = 10000 -> participation = 0.1
    # impact_bps = 0.1 * (0.1 ** 0.5) * 10000 = 316.227766... bps
    # impact_cost = 1000 * impact_bps / 10000 = 31.6227766...
    policy = ExecutionPolicy(
        impact_model="sqrt",
        impact_coefficient=0.1,
        impact_exponent=0.5,
    )
    result = execute_daily_intents(
        _intents([("AAA", "buy", 1000.0, 0.0, 1.0, 0)]),
        _market(["AAA"], adv_notional=[10000.0]),
        _account({}, cash=2000.0),
        policy,
    )
    fill = result.fills
    assert fill.status.tolist() == ["filled"]
    expected_part = 0.1
    expected_bps = 0.1 * np.sqrt(0.1) * 10000.0
    expected_cost = 1000.0 * expected_bps / 10000.0
    assert fill.participation_rate[0] == pytest.approx(expected_part)
    assert fill.impact_bps[0] == pytest.approx(expected_bps)
    assert fill.impact_cost[0] == pytest.approx(expected_cost)


def test_impact_model_capping_with_impact_max_bps() -> None:
    # Uncapped bps would be ~316.2, capped at 50.0 bps
    policy = ExecutionPolicy(
        impact_model="sqrt",
        impact_coefficient=0.1,
        impact_exponent=0.5,
        impact_max_bps=50.0,
    )
    result = execute_daily_intents(
        _intents([("AAA", "buy", 1000.0, 0.0, 1.0, 0)]),
        _market(["AAA"], adv_notional=[10000.0]),
        _account({}, cash=2000.0),
        policy,
    )
    fill = result.fills
    assert fill.status.tolist() == ["filled"]
    assert fill.impact_bps[0] == pytest.approx(50.0)
    assert fill.impact_cost[0] == pytest.approx(1000.0 * 50.0 / 10000.0)


def test_impact_model_fail_closed_on_missing_or_nonpositive_adv() -> None:
    policy = ExecutionPolicy(impact_model="sqrt", impact_coefficient=0.1)
    # 1. Missing ADV (NaN)
    result_nan = execute_daily_intents(
        _intents([("AAA", "buy", 1000.0, 0.0, 1.0, 0)]),
        _market(["AAA"], adv_notional=[float("nan")]),
        _account({}, cash=2000.0),
        policy,
    )
    assert result_nan.fills.status.tolist() == ["no_adv_data"]
    assert result_nan.preflight.block_reason.tolist() == ["no_adv_data"]
    assert result_nan.fills.fill_notional.tolist() == [0.0]

    # 2. Non-positive ADV (0.0)
    result_zero = execute_daily_intents(
        _intents([("AAA", "sell", 500.0, 500.0, 1.0, 0)]),
        _market(["AAA"], adv_notional=[0.0]),
        _account({"AAA": 500.0}, cash=100.0),
        policy,
    )
    assert result_zero.fills.status.tolist() == ["no_adv_data"]
    assert result_zero.preflight.block_reason.tolist() == ["no_adv_data"]


def test_buy_budget_with_impact_cost_preserves_non_negative_cash() -> None:
    # Account has 1000 cash, buy requested 1000.
    # Because impact cost is added, buying 1000 would require > 1000 cash.
    # The bisection solver should scale down fill_notional so cash_end >= 0.
    policy = ExecutionPolicy(
        impact_model="sqrt",
        impact_coefficient=0.2,
        impact_exponent=0.5,
    )
    result = execute_daily_intents(
        _intents([("AAA", "buy", 1000.0, 0.0, 1.0, 0)]),
        _market(["AAA"], adv_notional=[5000.0]),
        _account({}, cash=1000.0),
        policy,
    )
    fill = result.fills
    assert fill.status.tolist() == ["cash_limited_partial"]
    assert fill.fill_notional[0] < 1000.0
    assert result.account.cash_end >= 0.0
    # Required cash: fill_notional + impact_cost == initial cash (within tolerance)
    assert fill.fill_notional[0] + fill.impact_cost[0] == pytest.approx(1000.0, abs=1e-5)


@pytest.mark.spec("SPEC-0009")
def test_impact_sell_then_lot_buy_reconciles_cash_independently() -> None:
    policy = ExecutionPolicy(
        impact_model="sqrt",
        impact_coefficient=0.02,
        commission_bps=10.0,
        slippage_bps=5.0,
        trade_unit=100.0,
        fill_model="partial",
        max_fill_ratio=0.5,
    )
    result = execute_daily_intents(
        _intents([("AAA", "sell", 0.0, 4000.0, 0.0, 0), ("BBB", "buy", 8000.0, 0.0, 1.0, 1)]),
        _market(
            ["AAA", "BBB"],
            prices=[10.0, 10.0],
            trade_factor=[1.0, 1.0],
            adv_notional=[100000.0, 100000.0],
        ),
        _account({"AAA": 4000.0}, cash=0.0),
        policy,
    )
    fills = result.fills
    assert fills.fill_notional[0] == -2000.0
    assert fills.fill_notional[1] == 1000.0
    absolute = np.abs(fills.fill_notional)
    expected_impact = absolute * 0.02 * np.sqrt(absolute / 100000.0)
    np.testing.assert_allclose(fills.impact_cost, expected_impact, rtol=1e-14)
    expected_fee = absolute * 0.0015 + expected_impact
    np.testing.assert_allclose(fills.total_cost, expected_fee, rtol=1e-14)
    assert result.account.cash_end == pytest.approx(2000.0 - 1000.0 - expected_fee.sum())
    assert result.account.cash_end >= 0
