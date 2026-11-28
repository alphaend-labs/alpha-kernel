"""Single-order fill primitives used by the columnar execution coordinator."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from .execution_cash import affordable_buy, cash_required_for_buy, impact_costs, trade_costs
from .execution_schema import EPS, ExecutionPolicy


class FillComputation(NamedTuple):
    fill_notional: float
    fill_amount: float
    cost_bps: float
    commission_cost: float
    slippage_cost: float
    total_cost: float
    status: str
    adv_notional: float = np.nan
    participation_rate: float = 0.0
    impact_bps: float = 0.0
    impact_cost: float = 0.0


def execute_sell_fill(
    requested_sell: float,
    *,
    available_position: float,
    available_cash: float,
    price: float,
    policy: ExecutionPolicy,
    adv_notional: float = np.nan,
) -> FillComputation:
    """Execute one sell without exceeding the long position or making cash negative."""
    requested = max(float(requested_sell), 0.0)
    ratio = float(policy.max_fill_ratio) if policy.fill_model == "partial" else 1.0
    desired = requested * ratio
    if requested > EPS and ratio == 0.0:
        return FillComputation(
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "partially_filled", adv_notional=adv_notional
        )
    magnitude = min(desired, max(float(available_position), 0.0))
    if magnitude <= EPS:
        return FillComputation(
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "position_limited", adv_notional=adv_notional
        )
    cost_bps, commission, slippage, fee_total = trade_costs(magnitude, side="sell", policy=policy)
    participation, impact_bps, impact_cost = impact_costs(
        magnitude, adv_notional=adv_notional, policy=policy
    )
    total = fee_total + impact_cost
    if float(available_cash) + magnitude + 1.0e-10 < total:
        return FillComputation(
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "cash_limited", adv_notional=adv_notional
        )
    if magnitude < desired - 1.0e-10:
        status = "position_limited_partial"
    elif ratio < 1.0:
        status = "partially_filled"
    else:
        status = "filled"
    return FillComputation(
        -magnitude,
        magnitude / float(price),
        cost_bps,
        commission,
        slippage,
        total,
        status,
        adv_notional=adv_notional,
        participation_rate=participation,
        impact_bps=impact_bps,
        impact_cost=impact_cost,
    )


def execute_buy_fill(
    requested_buy: float,
    *,
    available_cash: float,
    price: float,
    trade_factor: float,
    policy: ExecutionPolicy,
    adv_notional: float = np.nan,
) -> FillComputation:
    """Execute one buy while preserving cash, lot-size, amount, and fee consistency."""
    requested = max(float(requested_buy), 0.0)
    ratio = float(policy.max_fill_ratio) if policy.fill_model == "partial" else 1.0
    desired = requested * ratio
    if requested > EPS and ratio == 0.0:
        return FillComputation(
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "partially_filled", adv_notional=adv_notional
        )
    notional, amount = affordable_buy(
        desired,
        available_cash=float(available_cash),
        price=float(price),
        trade_factor=float(trade_factor),
        policy=policy,
        adv_notional=adv_notional,
    )
    if notional <= EPS:
        rounded_to_zero = False
        if policy.trade_unit is not None and np.isfinite(trade_factor) and trade_factor > 0.0:
            rounded_to_zero = (desired / float(price) * float(trade_factor) + 0.1) // float(
                policy.trade_unit
            ) <= 0.0
        status = (
            "trade_unit_zero"
            if rounded_to_zero
            and cash_required_for_buy(desired, policy=policy, adv_notional=adv_notional)
            <= float(available_cash) + 1.0e-10
            else "cash_limited"
        )
        return FillComputation(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, status, adv_notional=adv_notional)
    cost_bps, commission, slippage, fee_total = trade_costs(notional, side="buy", policy=policy)
    participation, impact_bps, impact_cost = impact_costs(
        notional, adv_notional=adv_notional, policy=policy
    )
    total = fee_total + impact_cost
    if policy.trade_unit is not None and np.isfinite(trade_factor) and trade_factor > 0.0:
        lot_amount = float(policy.trade_unit) / float(trade_factor)
        requested_amount = desired / float(price)
        max_lots = max(
            int(math.floor((requested_amount * float(trade_factor) + 0.1) / policy.trade_unit)),
            0,
        )
        lot_bounded_desired = float(max_lots) * lot_amount * float(price)
    else:
        lot_bounded_desired = desired

    if notional < lot_bounded_desired - 1.0e-10:
        status = "cash_limited_partial"
    elif ratio < 1.0:
        status = "partially_filled"
    else:
        status = "filled"
    return FillComputation(
        notional,
        amount,
        cost_bps,
        commission,
        slippage,
        total,
        status,
        adv_notional=adv_notional,
        participation_rate=participation,
        impact_bps=impact_bps,
        impact_cost=impact_cost,
    )
