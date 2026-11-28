"""Independent numeric oracles for the versioned daily cost contract."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from factor_kernel.backtest_api import (
    DailyBacktestRequest,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
    run_backend_comparison,
    run_daily_backtest,
)
from factor_kernel.portfolio.costs import CostSpec
from factor_kernel.portfolio.execution_cash import affordable_buy, trade_costs
from factor_kernel.portfolio.execution_fills import execute_buy_fill, execute_sell_fill
from factor_kernel.portfolio.execution_schema import ExecutionPolicy

pytestmark = pytest.mark.spec("SPEC-0009")


@pytest.mark.parametrize("side,base", [("buy", 500.0), ("sell", 1500.0)])
@pytest.mark.parametrize("slip,extra", [(0, 0.0), (5, 500.0), (10, 1000.0)])
def test_million_notional_independent_increment(side, base, slip, extra):
    policy = ExecutionPolicy(
        cost_mode="separate_slippage",
        buy_cost_bps=5,
        sell_cost_bps=15,
        slippage_bps=slip,
        min_cost=5,
    )
    bps, fee, slippage, total = trade_costs(1_000_000, side=side, policy=policy)
    assert (fee, slippage, total) == (base, extra, base + extra)
    assert bps == (5 if side == "buy" else 15) + slip


@pytest.mark.parametrize(
    "notional,base,slip,total",
    [
        (0, 0, 0, 0),
        (1000, 5, 1, 6),
        (100_000, 50, 100, 150),
    ],
)
@pytest.mark.parametrize("side_specific", [True, False])
def test_floor_applies_only_to_base_fee(notional, base, slip, total, side_specific):
    policy = ExecutionPolicy(
        cost_mode="separate_slippage",
        commission_bps=5,
        buy_cost_bps=5 if side_specific else None,
        slippage_bps=10,
        min_cost=5,
    )
    assert trade_costs(notional, side="buy", policy=policy)[1:] == (base, slip, total)


def test_one_sided_override_falls_back_to_commission_only():
    policy = ExecutionPolicy(
        cost_mode="separate_slippage", commission_bps=3, buy_cost_bps=5, slippage_bps=10
    )
    assert trade_costs(1_000_000, side="buy", policy=policy) == (15, 500, 1000, 1500)
    assert trade_costs(1_000_000, side="sell", policy=policy) == (13, 300, 1000, 1300)


@pytest.mark.parametrize("slip", [0, 5, 10])
def test_legacy_side_override_is_exact(slip):
    policy = ExecutionPolicy(buy_cost_bps=5, sell_cost_bps=15, slippage_bps=slip)
    assert trade_costs(1_000_000, side="buy", policy=policy) == (5, 500, 0, 500)
    assert trade_costs(1_000_000, side="sell", policy=policy) == (15, 1500, 0, 1500)


def test_legacy_symmetric_floor_and_one_sided_reclassification():
    policy = ExecutionPolicy(commission_bps=5, slippage_bps=10, min_cost=5)
    assert trade_costs(1000, side="buy", policy=policy) == (15, 4, 1, 5)
    policy = ExecutionPolicy(commission_bps=3, slippage_bps=2, buy_cost_bps=5)
    assert trade_costs(1_000_000, side="sell", policy=policy) == (5, 500, 0, 500)


@pytest.mark.parametrize(
    "factor,requested,cash,amount", [(1, 1000, 1005, 100), (0.5, 2000, 2005, 200)]
)
@pytest.mark.parametrize("slip", [0, 5, 10])
def test_cash_lot_boundary_includes_independent_slippage(factor, requested, cash, amount, slip):
    policy = ExecutionPolicy(
        cost_mode="separate_slippage", buy_cost_bps=5, slippage_bps=slip, min_cost=5, trade_unit=100
    )
    actual_notional, actual_amount = affordable_buy(
        requested, available_cash=cash, price=10, trade_factor=factor, policy=policy
    )
    assert (actual_notional, actual_amount) == ((requested, amount) if slip == 0 else (0, 0))


def test_partial_fill_charges_actual_notional_once():
    policy = ExecutionPolicy(
        cost_mode="separate_slippage",
        buy_cost_bps=5,
        slippage_bps=10,
        min_cost=5,
        fill_model="partial",
        max_fill_ratio=0.25,
    )
    fill = execute_buy_fill(1000, available_cash=10000, price=10, trade_factor=1, policy=policy)
    assert (fill.fill_notional, fill.commission_cost, fill.slippage_cost, fill.total_cost) == (
        250,
        5,
        0.25,
        5.25,
    )


@pytest.mark.parametrize("side,expected", [("buy", 11500), ("sell", 12500)])
def test_base_slippage_and_known_adv_impact_compose(side, expected):
    # participation=.01; coefficient=.1 => impact=100bps, independently 10000 yuan.
    policy = ExecutionPolicy(
        cost_mode="separate_slippage",
        buy_cost_bps=5,
        sell_cost_bps=15,
        slippage_bps=10,
        impact_model="sqrt",
        impact_coefficient=0.1,
        impact_exponent=0.5,
    )
    if side == "buy":
        fill = execute_buy_fill(
            1_000_000,
            available_cash=2_000_000,
            price=10,
            trade_factor=1,
            policy=policy,
            adv_notional=100_000_000,
        )
    else:
        fill = execute_sell_fill(
            1_000_000,
            available_cash=0,
            available_position=1_000_000,
            price=10,
            policy=policy,
            adv_notional=100_000_000,
        )
    assert fill.impact_bps == pytest.approx(100)
    assert fill.impact_cost == pytest.approx(10000)
    assert fill.total_cost == pytest.approx(expected)
    assert fill.total_cost == pytest.approx(
        fill.commission_cost + fill.slippage_cost + fill.impact_cost
    )


def test_continuous_cash_search_and_unaffordable_sell():
    policy = ExecutionPolicy(
        cost_mode="separate_slippage", commission_bps=0, slippage_bps=10, min_cost=5
    )
    n, amount = affordable_buy(1000, available_cash=1000, price=10, trade_factor=1, policy=policy)
    assert n == pytest.approx(995 / 1.001)
    assert amount * 10 + 5 + n * 0.001 == pytest.approx(1000)
    sell = execute_sell_fill(4, available_position=4, available_cash=0, price=10, policy=policy)
    assert sell.status == "cash_limited" and sell.total_cost == 0


@pytest.mark.parametrize(
    "name", ["commission_bps", "slippage_bps", "min_cost", "buy_cost_bps", "sell_cost_bps"]
)
@pytest.mark.parametrize("value", [-1, np.nan, np.inf])
def test_cost_parameters_fail_closed(name, value):
    with pytest.raises(ValueError, match=name):
        ExecutionPolicy(cost_mode="separate_slippage", **{name: value})


def test_effective_manifest_discloses_legacy_override_and_fallback():
    manifest = CostSpec("legacy", 3, 10, 5, None, 5).to_manifest()
    assert manifest["effective"]["buy"]["slippage_bps"] == 0
    assert manifest["effective"]["buy"]["overridden_parameters"] == [
        "commission_bps",
        "slippage_bps",
    ]
    assert manifest["effective"]["sell"]["base_bps"] == 13
    assert manifest["effective"]["sell"]["slippage_bps"] == 0
    assert manifest["requested"]["slippage_bps"] == 10
    assert manifest["minimum_fee_scope"] == "base_plus_slippage"


def request(execution=None, backend="portfolio_v1"):
    return DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/unused", market="csi300"),
        start_time="2024-01-02",
        end_time="2024-01-05",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=1, n_drop=1),
        execution=execution or DailyExecutionSpec(),
        backend=backend,
    )


@pytest.mark.parametrize("slip", [0, 5, 10])
def test_new_cost_contract_roundtrips_and_is_not_qlib_reconcilable(slip):
    req = request(DailyExecutionSpec(cost_mode="separate_slippage", slippage_bps=slip))
    assert not req.qlib_reconcilable
    assert DailyBacktestRequest.from_dict(req.to_dict()) == req
    with pytest.raises(ValueError, match="qlib_daily_v1 does not support"):
        replace(req, backend="qlib_daily_v1")


def test_public_legacy_slippage_is_rejected():
    with pytest.raises(ValueError, match="requires cost_mode"):
        DailyExecutionSpec(slippage_bps=5)
    with pytest.raises(TypeError, match="unexpected keyword"):
        DailyExecutionSpec(slipage_bps=5)


@pytest.mark.parametrize("backend", ["portfolio_v1", "qlib_daily_v1"])
def test_runner_defends_bypassed_cost_declaration_before_io(backend):
    req = request(backend=backend)
    object.__setattr__(req.execution, "slippage_bps", 5)
    signal = pd.DataFrame({"datetime": ["2024-01-02"], "instrument": ["AAA"], "score": [1]})
    with pytest.raises(ValueError, match="cost_mode|independent slippage"):
        run_daily_backtest(
            req, signal, qlib_initializer=lambda *_: pytest.fail("must fail before IO")
        )


def test_backend_comparison_rejects_new_mode():
    req = request(DailyExecutionSpec(cost_mode="separate_slippage"))
    with pytest.raises(ValueError, match="qlib_daily_v1 does not support"):
        run_backend_comparison(req, pd.DataFrame())


@pytest.mark.parametrize("cash", [1015.0, 1016.0, 5080.0, 10000.0])
def test_nonlinear_impact_slippage_floor_budget_matches_independent_lot_enumeration(cash):
    policy = ExecutionPolicy(
        cost_mode="separate_slippage",
        buy_cost_bps=5,
        slippage_bps=10,
        min_cost=5,
        trade_unit=100,
        impact_model="sqrt",
        impact_coefficient=0.1,
    )
    # Exhaustive independent oracle: 20 candidate lots, known price/factor/ADV.
    amounts = [n * 1000.0 for n in range(21)]

    def required(n):
        return n + (max(n * 0.0005, 5) if n else 0) + n * 0.001 + n * 0.1 * (n / 100000.0) ** 0.5

    expected = max(n for n in amounts if required(n) <= cash)
    actual, shares = affordable_buy(
        20000, available_cash=cash, price=10, trade_factor=1, policy=policy, adv_notional=100000
    )
    assert actual == expected
    assert shares * 10 == actual
    fill = execute_buy_fill(
        20000, available_cash=cash, price=10, trade_factor=1, policy=policy, adv_notional=100000
    )
    assert fill.fill_notional == expected
    assert fill.fill_notional + fill.total_cost == pytest.approx(required(expected))
