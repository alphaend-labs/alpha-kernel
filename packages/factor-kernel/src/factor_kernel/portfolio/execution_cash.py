"""Cash, fee, and lot-size primitives for portfolio execution."""

from __future__ import annotations

import math

import numpy as np

from .execution_schema import EPS, ExecutionPolicy


def impact_costs(
    notional: float,
    *,
    adv_notional: float = np.nan,
    policy: ExecutionPolicy,
) -> tuple[float, float, float]:
    """Return (participation_rate, impact_bps, impact_cost) for one trade under policy."""
    traded = abs(float(notional))
    if policy.impact_model == "disabled" or traded <= EPS:
        return 0.0, 0.0, 0.0
    if not np.isfinite(adv_notional) or float(adv_notional) <= 0.0:
        return np.nan, np.nan, 0.0
    participation = traded / float(adv_notional)
    raw_bps = (
        float(policy.impact_coefficient)
        * (participation ** float(policy.impact_exponent))
        * 10_000.0
    )
    if policy.impact_max_bps is not None:
        impact_bps = min(raw_bps, float(policy.impact_max_bps))
    else:
        impact_bps = raw_bps
    impact_cost = traded * impact_bps / 10_000.0
    return participation, impact_bps, impact_cost


def trade_costs(
    notional: float,
    *,
    side: str,
    policy: ExecutionPolicy,
) -> tuple[float, float, float, float]:
    """Return cost bps, commission, slippage, and total for one actual fill."""
    traded = abs(float(notional))
    if traded <= EPS:
        return 0.0, 0.0, 0.0, 0.0
    if policy.cost_mode == "separate_slippage":
        configured = policy.buy_cost_bps if side == "buy" else policy.sell_cost_bps
        base_bps = float(policy.commission_bps) if configured is None else float(configured)
        commission = max(traded * base_bps / 10000.0, float(policy.min_cost))
        slippage = traded * float(policy.slippage_bps) / 10000.0
        return base_bps + float(policy.slippage_bps), commission, slippage, commission + slippage
    symmetric_bps = float(policy.commission_bps) + float(policy.slippage_bps)
    side_specific = policy.buy_cost_bps is not None or policy.sell_cost_bps is not None
    if side_specific:
        configured = policy.buy_cost_bps if side == "buy" else policy.sell_cost_bps
        cost_bps = symmetric_bps if configured is None else float(configured)
        raw_cost = traded * cost_bps / 10000.0
        total = max(raw_cost, float(policy.min_cost))
        return cost_bps, total, 0.0, total

    commission = traded * float(policy.commission_bps) / 10000.0
    slippage = traded * float(policy.slippage_bps) / 10000.0
    raw_cost = commission + slippage
    total = max(raw_cost, float(policy.min_cost))
    commission += total - raw_cost
    return symmetric_bps, commission, slippage, total


def cash_required_for_buy(
    notional: float,
    *,
    policy: ExecutionPolicy,
    adv_notional: float = np.nan,
) -> float:
    """Return notional plus actual per-order cost for one buy, including impact cost."""
    _, _, _, fee_total = trade_costs(notional, side="buy", policy=policy)
    _, _, impact_cost = impact_costs(notional, adv_notional=adv_notional, policy=policy)
    return max(float(notional), 0.0) + fee_total + impact_cost


def affordable_buy(
    requested_notional: float,
    *,
    available_cash: float,
    price: float,
    trade_factor: float,
    policy: ExecutionPolicy,
    adv_notional: float = np.nan,
) -> tuple[float, float]:
    """Resolve a self-consistent buy notional and amount under cash, impact, and lot constraints."""
    requested = max(float(requested_notional), 0.0)
    cash = max(float(available_cash), 0.0)
    if requested <= EPS or cash <= EPS:
        return 0.0, 0.0
    if not np.isfinite(price) or float(price) <= 0.0:
        raise ValueError("price must be finite and positive for an executable buy.")

    if policy.trade_unit is not None and np.isfinite(trade_factor) and trade_factor > 0.0:
        lot_amount = float(policy.trade_unit) / float(trade_factor)
        requested_amount = requested / float(price)
        max_lots = max(
            int(math.floor((requested_amount * float(trade_factor) + 0.1) / policy.trade_unit)),
            0,
        )
        low = 0
        high = max_lots
        while low < high:
            mid = (low + high + 1) // 2
            candidate = float(mid) * lot_amount * float(price)
            if (
                cash_required_for_buy(candidate, policy=policy, adv_notional=adv_notional)
                <= cash + 1.0e-10
            ):
                low = mid
            else:
                high = mid - 1
        amount = float(low) * lot_amount
        return amount * float(price), amount

    if cash_required_for_buy(requested, policy=policy, adv_notional=adv_notional) <= cash + 1.0e-10:
        return requested, requested / float(price)

    low = 0.0
    high = requested
    for _ in range(80):
        mid = (low + high) / 2.0
        if cash_required_for_buy(mid, policy=policy, adv_notional=adv_notional) <= cash:
            low = mid
        else:
            high = mid
    if (
        low <= EPS
        or cash_required_for_buy(low, policy=policy, adv_notional=adv_notional) > cash + 1.0e-9
    ):
        return 0.0, 0.0
    return low, low / float(price)


def qlib_equal_buy_notional(
    *,
    cash_after_sells: float,
    decision_buy_count: int,
    risk_degree: float,
) -> float:
    """Size every Qlib buy decision from actual post-sell cash."""
    if decision_buy_count <= 0:
        return 0.0
    return max(float(cash_after_sells), 0.0) * float(risk_degree) / int(decision_buy_count)
