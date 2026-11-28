"""Backend-neutral market eligibility checks for portfolio execution."""

from __future__ import annotations

import numpy as np

from .execution_schema import (
    ExecutionPolicy,
    MarketStateBatch,
    OrderIntentBatch,
    PreflightResultBatch,
)

BLOCK_REASONS = frozenset(
    {
        "no_market_data",
        "blocked_suspended",
        "blocked_limit_up",
        "blocked_limit_down",
        "no_adv_data",
    }
)


def preflight_intents(
    intents: OrderIntentBatch,
    market: MarketStateBatch,
    policy: ExecutionPolicy,
) -> PreflightResultBatch:
    """Evaluate market rules without mutating cash, positions, or intent sizing."""
    if intents.size != market.size or not np.array_equal(intents.instrument, market.instrument):
        raise ValueError("MarketStateBatch must align one-to-one with OrderIntentBatch.")

    executable = np.ones(intents.size, dtype=np.bool_)
    reasons = np.full(intents.size, "", dtype="U32")
    inactive = intents.side == "hold"
    executable[inactive] = False
    reasons[inactive] = "no_trade"

    active = ~inactive
    missing_market = active & (~market.present | ~np.isfinite(market.price) | (market.price <= 0.0))
    executable[missing_market] = False
    reasons[missing_market] = "no_market_data"

    suspended = active & executable & market.suspended
    executable[suspended] = False
    reasons[suspended] = "blocked_suspended"

    if policy.limit_trade_mode == "all_trades":
        limit_up = active & executable & market.limit_up
        executable[limit_up] = False
        reasons[limit_up] = "blocked_limit_up"
        limit_down = active & executable & market.limit_down
        executable[limit_down] = False
        reasons[limit_down] = "blocked_limit_down"
    else:
        limit_up = active & executable & (intents.side == "buy") & market.limit_up
        executable[limit_up] = False
        reasons[limit_up] = "blocked_limit_up"
        limit_down = active & executable & (intents.side == "sell") & market.limit_down
        executable[limit_down] = False
        reasons[limit_down] = "blocked_limit_down"

    if policy.impact_model != "disabled":
        missing_adv = (
            active & executable & (~np.isfinite(market.adv_notional) | (market.adv_notional <= 0.0))
        )
        executable[missing_adv] = False
        reasons[missing_adv] = "no_adv_data"

    return PreflightResultBatch(
        executable=executable,
        block_reason=reasons,
        fill_price=market.price,
        trade_factor=market.trade_factor,
    )
