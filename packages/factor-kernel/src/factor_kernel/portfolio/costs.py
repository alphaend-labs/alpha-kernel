"""Versioned daily cost declarations and effective audit metadata."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

COST_MODES = ("legacy", "separate_slippage")
COST_KEYS = frozenset(
    {"cost_mode", "commission_bps", "slippage_bps", "buy_cost_bps", "sell_cost_bps", "min_cost"}
)


def normalize_cost_mode(value: str) -> str:
    mode = str(value).strip().lower()
    if mode not in COST_MODES:
        raise ValueError(f"cost_mode must be one of {COST_MODES}, got {value!r}.")
    return mode


def default_slippage_bps(cost_mode: str) -> float:
    return 2.0 if normalize_cost_mode(cost_mode) == "legacy" else 0.0


@dataclass(frozen=True)
class CostSpec:
    """Resolved costs in bps; legacy fields keep their historical meanings."""

    cost_mode: str = "legacy"
    commission_bps: float = 0.0
    slippage_bps: float = 0.0
    buy_cost_bps: float | None = None
    sell_cost_bps: float | None = None
    min_cost: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "cost_mode", normalize_cost_mode(self.cost_mode))
        for name in ("commission_bps", "slippage_bps", "min_cost", "buy_cost_bps", "sell_cost_bps"):
            value = getattr(self, name)
            if value is None and name in {"buy_cost_bps", "sell_cost_bps"}:
                continue
            try:
                valid = value is not None and math.isfinite(float(value)) and float(value) >= 0
            except (TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                raise ValueError(
                    f"costs.{name} must be finite and non-negative"
                    + (" or None." if name in {"buy_cost_bps", "sell_cost_bps"} else ".")
                )

    def to_manifest(self, *, impact: dict[str, Any] | None = None) -> dict[str, Any]:
        legacy = self.cost_mode == "legacy"
        side_specific = self.buy_cost_bps is not None or self.sell_cost_bps is not None
        sides = {}
        for side in ("buy", "sell"):
            configured = getattr(self, f"{side}_cost_bps")
            ignored = []
            if legacy and side_specific:
                base = (
                    float(self.commission_bps) + float(self.slippage_bps)
                    if configured is None
                    else float(configured)
                )
                slip = 0.0
                source = (
                    "commission_bps + slippage_bps" if configured is None else f"{side}_cost_bps"
                )
                if configured is not None:
                    ignored = ["commission_bps", "slippage_bps"]
            else:
                base = float(self.commission_bps) if configured is None else float(configured)
                slip = float(self.slippage_bps)
                source = "commission_bps" if configured is None else f"{side}_cost_bps"
                if configured is not None:
                    ignored = ["commission_bps"]
            sides[side] = {
                "base_bps": base,
                "slippage_bps": slip,
                "nominal_cost_bps": base + slip,
                "base_source": source,
                "overridden_parameters": ignored,
            }
        return {
            "cost_contract_version": "daily_cost/v1" if legacy else "daily_cost/v2",
            "cost_mode": self.cost_mode,
            "application": "cost_addon",
            "rate_unit": "bps",
            "notional_basis": "absolute_actual_fill_notional",
            "minimum_fee_scope": "base_plus_slippage" if legacy else "base_fee_only",
            "minimum_fee_unit": "per_actual_fill",
            "zero_fill_cost": 0.0,
            "cost_bps_scope": "nominal_base_plus_slippage_excluding_floor_and_impact",
            "requested": asdict(self),
            "effective": sides,
            "impact": dict(impact or {"model": "disabled"}),
        }


def cost_spec_from_config(backtest_cfg: Mapping[str, Any]) -> CostSpec:
    """Validate owned cost keys even for callers bypassing framework validation."""
    costs = backtest_cfg.get("costs", {})
    execution = backtest_cfg.get("execution", {})
    if not isinstance(costs, Mapping) or not isinstance(execution, Mapping):
        raise ValueError("portfolio_v1 costs and execution must be mappings.")
    unknown = sorted(set(costs) - COST_KEYS)
    fee_keys = COST_KEYS | {"buy_cost_rate", "sell_cost_rate"}
    misplaced = sorted(set(execution) & fee_keys)
    misplaced_root = sorted(set(backtest_cfg) & fee_keys)
    if misplaced_root:
        raise ValueError(
            f"Misplaced backtest cost fields {misplaced_root}; use backtest.costs instead."
        )
    if unknown:
        raise ValueError(f"Unknown portfolio_v1 costs fields: {unknown}.")
    if misplaced:
        raise ValueError(
            f"Misplaced execution cost fields {misplaced}; use backtest.costs instead."
        )
    mode = normalize_cost_mode(costs.get("cost_mode", "legacy"))
    resolved = CostSpec(
        cost_mode=mode,
        commission_bps=costs.get("commission_bps", 3.0),
        slippage_bps=costs.get("slippage_bps", default_slippage_bps(mode)),
        buy_cost_bps=costs.get("buy_cost_bps"),
        sell_cost_bps=costs.get("sell_cost_bps"),
        min_cost=costs.get("min_cost", 0.0),
    )
    side_specific = resolved.buy_cost_bps is not None or resolved.sell_cost_bps is not None
    if (
        mode == "legacy"
        and "slippage_bps" in costs
        and float(resolved.slippage_bps) != 0.0
        and side_specific
    ):
        raise ValueError(
            "costs.slippage_bps with buy_cost_bps or sell_cost_bps requires "
            "cost_mode='separate_slippage'."
        )
    return resolved
