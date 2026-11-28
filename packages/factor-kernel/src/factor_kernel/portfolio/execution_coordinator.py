"""Backend-neutral, NumPy-native daily portfolio execution coordinator."""

from __future__ import annotations

import numpy as np

from .execution_cash import qlib_equal_buy_notional
from .execution_fills import FillComputation, execute_buy_fill, execute_sell_fill
from .execution_preflight import BLOCK_REASONS, preflight_intents
from .execution_schema import (
    EPS,
    AccountResultBatch,
    AccountStateBatch,
    ExecutionPolicy,
    ExecutionResult,
    FillResultBatch,
    MarketStateBatch,
    OrderIntentBatch,
)


def _cash_invariant_tolerance(scale: float) -> float:
    return 1.0e-7 + 1.0e-11 * max(float(scale), 1.0)


def execute_daily_intents(
    intents: OrderIntentBatch,
    market: MarketStateBatch,
    account: AccountStateBatch,
    policy: ExecutionPolicy,
) -> ExecutionResult:
    """Run preflight → sells → realized cash → buy budget → buys → accounting."""
    preflight = preflight_intents(intents, market, policy)
    holding_by_instrument = {
        str(instrument): float(notional)
        for instrument, notional in zip(account.instrument, account.holding_notional, strict=True)
    }
    sell_indices = _phase_indices(intents, "sell")
    buy_indices = _phase_indices(intents, "buy")
    hold_indices = _phase_indices(intents, "hold")
    execution_order = np.concatenate([sell_indices, buy_indices, hold_indices])
    cancelled_rebalance = policy.non_tradable_action == "rebalance_carry" and any(
        str(reason) in BLOCK_REASONS for reason in preflight.block_reason.tolist()
    )

    cash = float(account.cash)
    fill_by_intent: dict[int, FillComputation] = {}
    resolved_request = intents.delta_notional.copy()

    for raw_idx in sell_indices:
        idx = int(raw_idx)
        adv = float(market.adv_notional[idx]) if market.adv_notional is not None else np.nan
        if not preflight.executable[idx]:
            fill_by_intent[idx] = _empty_fill(str(preflight.block_reason[idx]), adv_notional=adv)
            continue
        if cancelled_rebalance:
            fill_by_intent[idx] = _empty_fill("rebalance_carried", adv_notional=adv)
            continue
        instrument = str(intents.instrument[idx])
        available = holding_by_instrument.get(instrument, 0.0)
        fill = execute_sell_fill(
            max(-float(resolved_request[idx]), 0.0),
            available_position=available,
            available_cash=cash,
            price=float(preflight.fill_price[idx]),
            policy=policy,
            adv_notional=adv,
        )
        fill_by_intent[idx] = fill
        holding_by_instrument[instrument] = max(available + fill.fill_notional, 0.0)
        cash += -fill.fill_notional - fill.total_cost

    cash_after_sells = max(cash, 0.0)
    if policy.budget_policy == "qlib_equal":
        qlib_buy_notional = qlib_equal_buy_notional(
            cash_after_sells=cash_after_sells,
            decision_buy_count=len(buy_indices),
            risk_degree=float(policy.risk_degree),
        )
        resolved_request[buy_indices] = qlib_buy_notional

    for raw_idx in buy_indices:
        idx = int(raw_idx)
        adv = float(market.adv_notional[idx]) if market.adv_notional is not None else np.nan
        if not preflight.executable[idx]:
            fill_by_intent[idx] = _empty_fill(str(preflight.block_reason[idx]), adv_notional=adv)
            continue
        if cancelled_rebalance:
            fill_by_intent[idx] = _empty_fill("rebalance_carried", adv_notional=adv)
            continue
        requested_buy = max(float(resolved_request[idx]), 0.0)
        fill = execute_buy_fill(
            requested_buy,
            available_cash=cash,
            price=float(preflight.fill_price[idx]),
            trade_factor=float(preflight.trade_factor[idx]),
            policy=policy,
            adv_notional=adv,
        )
        fill_by_intent[idx] = fill
        instrument = str(intents.instrument[idx])
        holding_by_instrument[instrument] = (
            holding_by_instrument.get(instrument, 0.0) + fill.fill_notional
        )
        cash -= fill.fill_notional + fill.total_cost

    for raw_idx in hold_indices:
        idx = int(raw_idx)
        adv = float(market.adv_notional[idx]) if market.adv_notional is not None else np.nan
        fill_by_intent[idx] = _empty_fill("no_trade", adv_notional=adv)

    if cash < -1.0e-8:
        raise RuntimeError(f"Execution coordinator produced negative cash: {cash}.")
    cash = max(cash, 0.0)

    fills = _materialize_fills(
        intents,
        preflight.fill_price,
        preflight.trade_factor,
        execution_order=execution_order,
        resolved_request=resolved_request,
        fill_by_intent=fill_by_intent,
    )
    instruments = np.array(sorted(holding_by_instrument), dtype=str)
    holdings = np.array(
        [max(holding_by_instrument[name], 0.0) for name in instruments], dtype=np.float64
    )
    keep = holdings > EPS
    filled = np.abs(fills.fill_notional) > EPS
    total_buys = float(fills.fill_notional[filled & (fills.side == "buy")].sum())
    total_sells = float(-fills.fill_notional[filled & (fills.side == "sell")].sum())
    total_cost = float(fills.total_cost.sum())
    expected_cash = float(account.cash) + total_sells - total_buys - total_cost
    diff = abs(cash - expected_cash)
    scale = float(account.cash) + total_sells + total_buys + total_cost
    allowed_tol = _cash_invariant_tolerance(scale)
    if diff > allowed_tol:
        raise RuntimeError(
            "Execution cash invariant failed: "
            f"coordinator={cash}, fills_accounting={expected_cash}, diff={diff}, allowed_tol={allowed_tol}."
        )
    account_result = AccountResultBatch(
        instrument=instruments[keep],
        holding_notional=holdings[keep],
        cash_after_sells=cash_after_sells,
        cash_end=cash,
        total_cost=total_cost,
        total_buys=total_buys,
        total_sells=total_sells,
    )
    return ExecutionResult(preflight=preflight, fills=fills, account=account_result)


def _phase_indices(intents: OrderIntentBatch, side: str) -> np.ndarray:
    indices = np.flatnonzero(intents.side == side)
    if not len(indices):
        return indices
    # execution_sequence is authoritative; priority and instrument make duplicate
    # sequences deterministic without replacing strategy-declared order.
    # buy_priority is 1-based rank (lower number = higher priority), so sort ascending.
    ordered = np.lexsort(
        (
            intents.instrument[indices],
            intents.priority[indices],
            intents.execution_sequence[indices],
        )
    )
    return indices[ordered]


def _empty_fill(status: str, *, adv_notional: float = np.nan) -> FillComputation:
    return FillComputation(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, status, adv_notional=adv_notional)


def _materialize_fills(
    intents: OrderIntentBatch,
    fill_price: np.ndarray,
    trade_factor: np.ndarray,
    *,
    execution_order: np.ndarray,
    resolved_request: np.ndarray,
    fill_by_intent: dict[int, FillComputation],
) -> FillResultBatch:
    computations = [fill_by_intent[int(idx)] for idx in execution_order]
    return FillResultBatch(
        intent_index=execution_order,
        instrument=intents.instrument[execution_order],
        side=intents.side[execution_order],
        requested_notional=resolved_request[execution_order],
        fill_notional=np.array([item.fill_notional for item in computations], dtype=np.float64),
        fill_amount=np.array([item.fill_amount for item in computations], dtype=np.float64),
        fill_price=fill_price[execution_order],
        trade_factor=trade_factor[execution_order],
        cost_bps=np.array([item.cost_bps for item in computations], dtype=np.float64),
        commission_cost=np.array([item.commission_cost for item in computations], dtype=np.float64),
        slippage_cost=np.array([item.slippage_cost for item in computations], dtype=np.float64),
        total_cost=np.array([item.total_cost for item in computations], dtype=np.float64),
        status=np.array([item.status for item in computations], dtype=str),
        execution_sequence=intents.execution_sequence[execution_order],
        adv_notional=np.array([item.adv_notional for item in computations], dtype=np.float64),
        participation_rate=np.array(
            [item.participation_rate for item in computations], dtype=np.float64
        ),
        impact_bps=np.array([item.impact_bps for item in computations], dtype=np.float64),
        impact_cost=np.array([item.impact_cost for item in computations], dtype=np.float64),
    )
