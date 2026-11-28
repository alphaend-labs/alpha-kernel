"""Columnar contracts for backend-neutral daily portfolio execution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .costs import CostSpec

EPS = 1.0e-12
EXECUTION_SCHEMA_VERSION = "1.1.0"
VALID_SIDES = frozenset({"buy", "sell", "hold"})
VALID_BUDGET_POLICIES = frozenset({"target_notional", "qlib_equal"})
VALID_FILL_MODELS = frozenset({"full", "partial"})
VALID_LIMIT_MODES = frozenset({"directional", "all_trades"})
VALID_NON_TRADABLE_ACTIONS = frozenset({"carry", "rebalance_carry"})
VALID_IMPACT_MODELS = frozenset({"disabled", "sqrt"})


def _readonly_array(
    value: np.ndarray | list[object],
    *,
    name: str,
    dtype: np.dtype[object] | type[object] | str,
    length: int | None = None,
) -> np.ndarray:
    out = np.asarray(value, dtype=dtype).copy()
    if out.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")
    if length is not None and len(out) != length:
        raise ValueError(f"{name} length differs from the batch length.")
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class OrderIntentBatch:
    """Strategy decisions for one execution date, stored as structure-of-arrays."""

    instrument: np.ndarray
    side: np.ndarray
    requested_notional: np.ndarray
    previous_notional: np.ndarray
    priority: np.ndarray
    execution_sequence: np.ndarray

    def __post_init__(self) -> None:
        instrument = _readonly_array(self.instrument, name="instrument", dtype=str)
        size = len(instrument)
        side = _readonly_array(self.side, name="side", dtype=str, length=size)
        invalid_sides = sorted(set(side.tolist()).difference(VALID_SIDES))
        if invalid_sides:
            raise ValueError(f"side contains unsupported values: {invalid_sides}")
        requested = _readonly_array(
            self.requested_notional,
            name="requested_notional",
            dtype=np.float64,
            length=size,
        )
        previous = _readonly_array(
            self.previous_notional,
            name="previous_notional",
            dtype=np.float64,
            length=size,
        )
        priority = _readonly_array(self.priority, name="priority", dtype=np.float64, length=size)
        sequence = _readonly_array(
            self.execution_sequence,
            name="execution_sequence",
            dtype=np.int64,
            length=size,
        )
        if len(set(instrument.tolist())) != size:
            raise ValueError("OrderIntentBatch requires at most one intent per instrument.")
        if not np.isfinite(requested).all() or not np.isfinite(previous).all():
            raise ValueError("Intent notionals must be finite.")
        if (requested < -EPS).any() or (previous < -EPS).any():
            raise ValueError("Intent notionals must be non-negative magnitudes.")
        if not np.isfinite(priority).all():
            raise ValueError("priority must be finite.")
        delta = requested - previous
        contradictory = (
            ((side == "buy") & (delta < -EPS))
            | ((side == "sell") & (delta > EPS))
            | ((side == "hold") & (np.abs(delta) > EPS))
        )
        if contradictory.any():
            raise ValueError("side contradicts requested_notional - previous_notional.")
        for name, value in {
            "instrument": instrument,
            "side": side,
            "requested_notional": requested,
            "previous_notional": previous,
            "priority": priority,
            "execution_sequence": sequence,
        }.items():
            object.__setattr__(self, name, value)

    @property
    def size(self) -> int:
        return len(self.instrument)

    @property
    def delta_notional(self) -> np.ndarray:
        out = self.requested_notional - self.previous_notional
        out.setflags(write=False)
        return out


@dataclass(frozen=True, eq=False)
class MarketStateBatch:
    """Execution-date market rules aligned one-to-one with order intents."""

    instrument: np.ndarray
    present: np.ndarray
    price: np.ndarray
    suspended: np.ndarray
    limit_up: np.ndarray
    limit_down: np.ndarray
    trade_factor: np.ndarray
    adv_notional: np.ndarray | None = None

    def __post_init__(self) -> None:
        instrument = _readonly_array(self.instrument, name="instrument", dtype=str)
        size = len(instrument)
        adv_input = (
            np.full(size, np.nan, dtype=np.float64)
            if self.adv_notional is None
            else self.adv_notional
        )
        adv_array = _readonly_array(
            adv_input,
            name="adv_notional",
            dtype=np.float64,
            length=size,
        )
        if np.isinf(adv_array).any():
            raise ValueError("adv_notional must not contain infinite values.")
        if (adv_array < -EPS).any():
            raise ValueError("adv_notional must be non-negative.")

        normalized = {
            "instrument": instrument,
            "present": _readonly_array(self.present, name="present", dtype=np.bool_, length=size),
            "price": _readonly_array(self.price, name="price", dtype=np.float64, length=size),
            "suspended": _readonly_array(
                self.suspended, name="suspended", dtype=np.bool_, length=size
            ),
            "limit_up": _readonly_array(
                self.limit_up, name="limit_up", dtype=np.bool_, length=size
            ),
            "limit_down": _readonly_array(
                self.limit_down, name="limit_down", dtype=np.bool_, length=size
            ),
            "trade_factor": _readonly_array(
                self.trade_factor,
                name="trade_factor",
                dtype=np.float64,
                length=size,
            ),
            "adv_notional": adv_array,
        }
        for name, value in normalized.items():
            object.__setattr__(self, name, value)

    @property
    def size(self) -> int:
        return len(self.instrument)


@dataclass(frozen=True, eq=False)
class AccountStateBatch:
    """Cash and long-only positions before execution."""

    instrument: np.ndarray
    holding_notional: np.ndarray
    cash: float

    def __post_init__(self) -> None:
        instrument = _readonly_array(self.instrument, name="instrument", dtype=str)
        holdings = _readonly_array(
            self.holding_notional,
            name="holding_notional",
            dtype=np.float64,
            length=len(instrument),
        )
        if len(set(instrument.tolist())) != len(instrument):
            raise ValueError("AccountStateBatch instruments must be unique.")
        if not np.isfinite(holdings).all() or (holdings < -EPS).any():
            raise ValueError("holding_notional must contain finite non-negative values.")
        if not np.isfinite(float(self.cash)) or float(self.cash) < -EPS:
            raise ValueError("cash must be finite and non-negative.")
        object.__setattr__(self, "instrument", instrument)
        object.__setattr__(self, "holding_notional", holdings)
        object.__setattr__(self, "cash", max(float(self.cash), 0.0))


@dataclass(frozen=True)
class ExecutionPolicy:
    """Execution semantics shared by every construction strategy."""

    budget_policy: str = "target_notional"
    risk_degree: float = 1.0
    fill_model: str = "full"
    max_fill_ratio: float = 1.0
    commission_bps: float = 0.0
    slippage_bps: float = 0.0
    buy_cost_bps: float | None = None
    sell_cost_bps: float | None = None
    min_cost: float = 0.0
    trade_unit: float | None = None
    limit_trade_mode: str = "directional"
    non_tradable_action: str = "carry"
    impact_model: str = "disabled"
    impact_coefficient: float = 0.0
    impact_exponent: float = 0.5
    adv_window: int = 20
    impact_max_bps: float | None = None
    cost_mode: str = "legacy"

    def __post_init__(self) -> None:
        costs = CostSpec(
            self.cost_mode,
            self.commission_bps,
            self.slippage_bps,
            self.buy_cost_bps,
            self.sell_cost_bps,
            self.min_cost,
        )
        object.__setattr__(self, "cost_mode", costs.cost_mode)
        normalized_budget = str(self.budget_policy).strip().lower()
        normalized_fill = str(self.fill_model).strip().lower()
        normalized_limit = str(self.limit_trade_mode).strip().lower()
        normalized_action = str(self.non_tradable_action).strip().lower()
        normalized_impact = str(self.impact_model).strip().lower()
        if normalized_budget not in VALID_BUDGET_POLICIES:
            raise ValueError(f"budget_policy must be one of: {sorted(VALID_BUDGET_POLICIES)}")
        if normalized_fill not in VALID_FILL_MODELS:
            raise ValueError(f"fill_model must be one of: {sorted(VALID_FILL_MODELS)}")
        if normalized_limit not in VALID_LIMIT_MODES:
            raise ValueError(f"limit_trade_mode must be one of: {sorted(VALID_LIMIT_MODES)}")
        if normalized_action not in VALID_NON_TRADABLE_ACTIONS:
            raise ValueError(
                f"non_tradable_action must be one of: {sorted(VALID_NON_TRADABLE_ACTIONS)}"
            )
        if normalized_impact not in VALID_IMPACT_MODELS:
            raise ValueError(f"impact_model must be one of: {sorted(VALID_IMPACT_MODELS)}")
        for name in ("risk_degree", "max_fill_ratio"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be within [0, 1].")
        if self.trade_unit is not None and (
            not np.isfinite(float(self.trade_unit)) or float(self.trade_unit) <= 0.0
        ):
            raise ValueError("trade_unit must be None or finite and positive.")

        coeff = float(self.impact_coefficient)
        if not np.isfinite(coeff) or coeff < 0.0:
            raise ValueError("impact_coefficient must be finite and non-negative.")
        exp = float(self.impact_exponent)
        if not np.isfinite(exp) or exp <= 0.0:
            raise ValueError("impact_exponent must be finite and positive.")
        if int(self.adv_window) < 1:
            raise ValueError("adv_window must be at least 1.")
        if self.impact_max_bps is not None:
            max_bps = float(self.impact_max_bps)
            if not np.isfinite(max_bps) or max_bps < 0.0:
                raise ValueError("impact_max_bps must be None or finite and non-negative.")
            object.__setattr__(self, "impact_max_bps", max_bps)
        else:
            object.__setattr__(self, "impact_max_bps", None)

        object.__setattr__(self, "budget_policy", normalized_budget)
        object.__setattr__(self, "fill_model", normalized_fill)
        object.__setattr__(self, "limit_trade_mode", normalized_limit)
        object.__setattr__(self, "non_tradable_action", normalized_action)
        object.__setattr__(self, "impact_model", normalized_impact)
        object.__setattr__(self, "impact_coefficient", coeff)
        object.__setattr__(self, "impact_exponent", exp)
        object.__setattr__(self, "adv_window", int(self.adv_window))


@dataclass(frozen=True, eq=False)
class PreflightResultBatch:
    """Market eligibility decision for every intent, including blocked intents."""

    executable: np.ndarray
    block_reason: np.ndarray
    fill_price: np.ndarray
    trade_factor: np.ndarray

    def __post_init__(self) -> None:
        executable = _readonly_array(self.executable, name="executable", dtype=np.bool_)
        size = len(executable)
        normalized = {
            "executable": executable,
            "block_reason": _readonly_array(
                self.block_reason, name="block_reason", dtype=str, length=size
            ),
            "fill_price": _readonly_array(
                self.fill_price, name="fill_price", dtype=np.float64, length=size
            ),
            "trade_factor": _readonly_array(
                self.trade_factor, name="trade_factor", dtype=np.float64, length=size
            ),
        }
        for name, value in normalized.items():
            object.__setattr__(self, name, value)


@dataclass(frozen=True, eq=False)
class FillResultBatch:
    """Final per-intent audit records in actual execution order."""

    intent_index: np.ndarray
    instrument: np.ndarray
    side: np.ndarray
    requested_notional: np.ndarray
    fill_notional: np.ndarray
    fill_amount: np.ndarray
    fill_price: np.ndarray
    trade_factor: np.ndarray
    cost_bps: np.ndarray
    commission_cost: np.ndarray
    slippage_cost: np.ndarray
    total_cost: np.ndarray
    status: np.ndarray
    execution_sequence: np.ndarray
    adv_notional: np.ndarray | None = None
    participation_rate: np.ndarray | None = None
    impact_bps: np.ndarray | None = None
    impact_cost: np.ndarray | None = None

    def __post_init__(self) -> None:
        intent_index = _readonly_array(self.intent_index, name="intent_index", dtype=np.int64)
        size = len(intent_index)
        adv_val = (
            np.full(size, np.nan, dtype=np.float64)
            if self.adv_notional is None
            else self.adv_notional
        )
        part_val = (
            np.zeros(size, dtype=np.float64)
            if self.participation_rate is None
            else self.participation_rate
        )
        imp_bps_val = (
            np.zeros(size, dtype=np.float64) if self.impact_bps is None else self.impact_bps
        )
        imp_cost_val = (
            np.zeros(size, dtype=np.float64) if self.impact_cost is None else self.impact_cost
        )
        definitions: dict[str, tuple[np.ndarray | list[object], object]] = {
            "instrument": (self.instrument, str),
            "side": (self.side, str),
            "requested_notional": (self.requested_notional, np.float64),
            "fill_notional": (self.fill_notional, np.float64),
            "fill_amount": (self.fill_amount, np.float64),
            "fill_price": (self.fill_price, np.float64),
            "trade_factor": (self.trade_factor, np.float64),
            "cost_bps": (self.cost_bps, np.float64),
            "commission_cost": (self.commission_cost, np.float64),
            "slippage_cost": (self.slippage_cost, np.float64),
            "total_cost": (self.total_cost, np.float64),
            "status": (self.status, str),
            "execution_sequence": (self.execution_sequence, np.int64),
            "adv_notional": (adv_val, np.float64),
            "participation_rate": (part_val, np.float64),
            "impact_bps": (imp_bps_val, np.float64),
            "impact_cost": (imp_cost_val, np.float64),
        }
        object.__setattr__(self, "intent_index", intent_index)
        for name, (value, dtype) in definitions.items():
            object.__setattr__(
                self,
                name,
                _readonly_array(value, name=name, dtype=dtype, length=size),
            )


@dataclass(frozen=True, eq=False)
class AccountResultBatch:
    """Post-execution account state derived exclusively from actual fills."""

    instrument: np.ndarray
    holding_notional: np.ndarray
    cash_after_sells: float
    cash_end: float
    total_cost: float
    total_buys: float
    total_sells: float

    def __post_init__(self) -> None:
        instrument = _readonly_array(self.instrument, name="instrument", dtype=str)
        holdings = _readonly_array(
            self.holding_notional,
            name="holding_notional",
            dtype=np.float64,
            length=len(instrument),
        )
        if (holdings < -EPS).any() or not np.isfinite(holdings).all():
            raise ValueError("Post-execution holdings must be finite and non-negative.")
        for name in ("cash_after_sells", "cash_end", "total_cost", "total_buys", "total_sells"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < -1.0e-9:
                raise ValueError(f"{name} must be finite and non-negative.")
            object.__setattr__(self, name, max(value, 0.0))
        object.__setattr__(self, "instrument", instrument)
        object.__setattr__(self, "holding_notional", holdings)


@dataclass(frozen=True)
class ExecutionResult:
    """Coordinator output with full preflight, fill, and account audit chain."""

    preflight: PreflightResultBatch
    fills: FillResultBatch
    account: AccountResultBatch
    schema_version: str = EXECUTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != EXECUTION_SCHEMA_VERSION:
            raise ValueError(
                "Unsupported execution schema version: "
                f"{self.schema_version!r}; expected {EXECUTION_SCHEMA_VERSION!r}."
            )
