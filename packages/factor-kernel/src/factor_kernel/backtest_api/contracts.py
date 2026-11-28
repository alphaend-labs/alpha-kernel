"""Public, backend-neutral contracts for daily backtest execution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from os.path import expanduser
from typing import Any, Literal

import pandas as pd

from factor_kernel.portfolio.costs import CostSpec
from factor_kernel.semantics import CANONICAL_DAILY_V1, FactorEvaluationPolicy

API_VERSION = "backtest_request/v1"
QLIB_DAILY_BACKEND = "qlib_daily_v1"
PORTFOLIO_V1_BACKEND = "portfolio_v1"

# Every backend names the limit-gate observations it can actually execute. A
# mode absent from a backend's tuple must fail closed while the request is
# being built, never be silently downgraded to the legacy close gate (internal #333).
SUPPORTED_LIMIT_GATE_MODES: dict[str, tuple[str, ...]] = {
    PORTFOLIO_V1_BACKEND: ("legacy_close", "causal_open"),
    QLIB_DAILY_BACKEND: ("legacy_close",),
}


def supported_limit_gate_modes(backend: str) -> tuple[str, ...]:
    """Return the limit-gate modes ``backend`` executes; unknown backends raise."""
    try:
        return SUPPORTED_LIMIT_GATE_MODES[backend]
    except KeyError:
        raise ValueError(f"Unsupported v1 backend: {backend!r}.") from None


@dataclass(frozen=True)
class MarketDataSpec:
    """A versioned reference to the market data used by an execution backend.

    ``~`` is expanded eagerly so every backend and the resolved manifest use the
    same absolute local provider path.
    """

    provider_uri: str
    market: str
    region: str = "cn"
    frequency: Literal["day"] = "day"
    instrument_format: Literal["qlib"] = "qlib"
    instruments: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not self.provider_uri:
            raise ValueError("market_data.provider_uri must not be empty.")
        object.__setattr__(self, "provider_uri", expanduser(self.provider_uri))
        if self.instruments is not None:
            if isinstance(self.instruments, (str, bytes)):
                raise TypeError("market_data.instruments must be a sequence of instrument names.")
            instruments = tuple(self.instruments)
            if any(not isinstance(item, str) or not item.strip() for item in instruments):
                raise ValueError("market_data.instruments must contain non-empty strings.")
            object.__setattr__(
                self, "instruments", tuple(item.strip() for item in instruments) or None
            )
        if not self.market and not self.instruments:
            raise ValueError("market_data requires market or explicit instruments.")
        if self.frequency != "day":
            raise ValueError("Only daily market data is supported by backtest_request/v1.")


@dataclass(frozen=True)
class TopkDropoutStrategySpec:
    """Stable subset of Qlib TopkDropout parameters exposed by v1.

    The default risk degree deliberately matches Qlib's TopkDropoutStrategy
    default and AlphaLoop's existing implicit behavior.

    ``rebalance_every_n_days`` is the only portfolio-construction knob beyond
    Qlib's TopkDropout parameters. ``1`` is the daily rotation both backends
    share; a larger value keeps the TopkDropout rule but only decides on every
    N-th signal-bearing execution session (holdings are still marked to market
    in between).
    Only ``portfolio_v1`` executes it; ``qlib_daily_v1`` fails closed on any
    value other than ``1`` because Qlib's TopkDropoutStrategy has no such step.

    Phase: the anchor is the first execution session inside the request window
    that carries a signal, and the counter only advances on sessions with a
    signal, so "every N days" means every N-th signal-bearing execution session.
    Shifting ``start_time`` therefore shifts the rebalance phase. The resolved
    anchor is reported as ``manifest["rebalance_anchor_date"]``;
    ``manifest["qlib_reconcilable"]`` is ``True`` only when the request has no
    ``portfolio_v1``-only feature and no runtime reference panel is applied.
    """

    topk: int
    n_drop: int
    risk_degree: float = 0.95
    rebalance_every_n_days: int = 1

    def __post_init__(self) -> None:
        if self.topk <= 0:
            raise ValueError("strategy.topk must be positive.")
        if self.n_drop <= 0 or self.n_drop > self.topk:
            raise ValueError("strategy.n_drop must be in [1, topk].")
        if not 0.0 <= self.risk_degree <= 1.0:
            raise ValueError("strategy.risk_degree must be in [0, 1].")
        if isinstance(self.rebalance_every_n_days, bool) or not isinstance(
            self.rebalance_every_n_days, int
        ):
            raise TypeError("strategy.rebalance_every_n_days must be an int.")
        if self.rebalance_every_n_days < 1:
            raise ValueError("strategy.rebalance_every_n_days must be at least 1.")


@dataclass(frozen=True)
class DailyExecutionSpec:
    """Execution assumptions that both Qlib and future backends must name.

    ``trade_unit`` is expressed in unadjusted shares. ``None`` explicitly
    disables lot rounding; the daily China-equity default mirrors Qlib's
    regional default instead of relying on the process-wide Qlib config.
    """

    deal_price: Literal["open", "close", "vwap"] = "open"
    limit_threshold: float = 0.095
    limit_gate_mode: Literal["legacy_close", "causal_open"] = "legacy_close"
    buy_cost_rate: float = 0.0005
    sell_cost_rate: float = 0.0015
    min_cost: float = 5.0
    account: float = 100_000_000.0
    trade_unit: float | None = 100.0
    limit_trade_mode: Literal["directional", "all_trades"] = "all_trades"
    impact_model: Literal["disabled", "sqrt"] = "disabled"
    impact_coefficient: float = 0.0
    impact_exponent: float = 0.5
    adv_window: int = 20
    impact_max_bps: float | None = None
    execution_backend: Literal["pandas", "numpy"] = "pandas"
    reference_mode: Literal["legacy", "optional", "required"] = "legacy"
    reference_min_match_ratio: float = 1.0
    cost_mode: Literal["legacy", "separate_slippage"] = "legacy"
    slippage_bps: float = 0.0

    def __post_init__(self) -> None:
        costs = self.resolved_costs()
        object.__setattr__(self, "cost_mode", costs.cost_mode)
        if not 0.0 <= self.limit_threshold < 1.0:
            raise ValueError("execution.limit_threshold must be in [0, 1).")
        if self.limit_gate_mode not in {"legacy_close", "causal_open"}:
            raise ValueError("execution.limit_gate_mode must be 'legacy_close' or 'causal_open'.")
        if min(self.buy_cost_rate, self.sell_cost_rate, self.min_cost) < 0.0:
            raise ValueError("execution costs must be non-negative.")
        if self.account <= 0:
            raise ValueError("execution.account must be positive.")
        if self.trade_unit is not None and self.trade_unit <= 0:
            raise ValueError("execution.trade_unit must be positive or None.")
        if self.limit_trade_mode not in {"directional", "all_trades"}:
            raise ValueError("execution.limit_trade_mode must be 'directional' or 'all_trades'.")
        if self.impact_model not in {"disabled", "sqrt"}:
            raise ValueError("execution.impact_model must be 'disabled' or 'sqrt'.")
        if self.impact_coefficient < 0.0:
            raise ValueError("execution.impact_coefficient must be non-negative.")
        if self.impact_exponent <= 0.0:
            raise ValueError("execution.impact_exponent must be positive.")
        if self.adv_window < 1:
            raise ValueError("execution.adv_window must be at least 1.")
        if self.impact_max_bps is not None and self.impact_max_bps < 0.0:
            raise ValueError("execution.impact_max_bps must be non-negative or None.")
        if self.execution_backend not in {"pandas", "numpy"}:
            raise ValueError("execution.execution_backend must be 'pandas' or 'numpy'.")
        if self.reference_mode not in {"legacy", "optional", "required"}:
            raise ValueError(
                "execution.reference_mode must be 'legacy', 'optional', or 'required'."
            )
        if not 0.0 <= float(self.reference_min_match_ratio) <= 1.0:
            raise ValueError("execution.reference_min_match_ratio must be within [0, 1].")
        if self.limit_gate_mode == "causal_open" and float(self.reference_min_match_ratio) != 1.0:
            raise ValueError(
                "execution.reference_min_match_ratio must be exactly 1.0 when "
                "limit_gate_mode='causal_open'."
            )
        if self.limit_gate_mode == "causal_open" and self.deal_price != "open":
            raise ValueError("execution.limit_gate_mode='causal_open' requires deal_price='open'.")
        if self.limit_gate_mode == "causal_open" and self.reference_mode != "required":
            raise ValueError(
                "execution.limit_gate_mode='causal_open' requires reference_mode='required'."
            )

    def resolved_costs(self) -> CostSpec:
        """Resolve the public API's side rates without silently swallowing slippage."""
        costs = CostSpec(
            self.cost_mode,
            0.0,
            self.slippage_bps,
            self.buy_cost_rate * 10000.0,
            self.sell_cost_rate * 10000.0,
            self.min_cost,
        )
        if costs.cost_mode == "legacy" and float(self.slippage_bps) != 0.0:
            raise ValueError("execution.slippage_bps requires cost_mode='separate_slippage'.")
        return costs


def qlib_daily_unsupported_reason(
    strategy: TopkDropoutStrategySpec, execution: DailyExecutionSpec
) -> str | None:
    """Return why ``qlib_daily_v1`` cannot execute this declaration, or ``None``.

    This is the single source of the Qlib backend's fail-closed conditions: the
    request contract raises on it, the runner re-checks it, and
    ``DailyBacktestRequest.qlib_reconcilable`` is derived from it, so a new
    ``portfolio_v1``-only feature only needs to be added here.
    """
    if execution.cost_mode != "legacy" or float(execution.slippage_bps) != 0.0:
        return (
            "qlib_daily_v1 does not support independent slippage or cost_mode="
            f"{execution.cost_mode!r}; use backend='portfolio_v1'."
        )
    supported_modes = supported_limit_gate_modes(QLIB_DAILY_BACKEND)
    if execution.limit_gate_mode not in supported_modes:
        return (
            f"backend={QLIB_DAILY_BACKEND!r} does not support "
            f"execution.limit_gate_mode={execution.limit_gate_mode!r} "
            f"(supported: {list(supported_modes)!r}). "
            "Qlib Exchange derives its daily limit gate from same-day $change; "
            "use backend='portfolio_v1' with an explicit causal execution panel."
        )
    if execution.reference_mode != "legacy":
        return (
            f"backend={QLIB_DAILY_BACKEND!r} does not consume explicit daily reference status "
            f"with execution.reference_mode={execution.reference_mode!r}. "
            "Use backend='portfolio_v1' with reference_panel=... for fail-closed status joins."
        )
    if execution.impact_model != "disabled":
        return (
            f"backend={QLIB_DAILY_BACKEND!r} does not support impact_model={execution.impact_model!r}. "
            "Qlib SimulatorExecutor cannot execute market impact cost models. "
            "Use backend='portfolio_v1' which natively supports execution.impact_model."
        )
    if strategy.rebalance_every_n_days != 1:
        return (
            f"backend={QLIB_DAILY_BACKEND!r} does not support "
            f"strategy.rebalance_every_n_days={strategy.rebalance_every_n_days}. "
            "Qlib TopkDropoutStrategy decides on every session. "
            "Use backend='portfolio_v1' which executes periodic rebalancing."
        )
    return None


@dataclass(frozen=True)
class DailyBacktestRequest:
    """Public request for a daily TopkDropout execution run.

    The request intentionally names only portable strategy and execution
    concepts.  It does not accept arbitrary Qlib classes or executor kwargs.
    ``factor_evaluation_policy`` is the immutable provenance contract for the
    supplied score panel; both backends record the same object but do not
    reinterpret already-materialized signal values.
    """

    market_data: MarketDataSpec
    start_time: str
    end_time: str
    benchmark: str
    strategy: TopkDropoutStrategySpec
    execution: DailyExecutionSpec
    factor_evaluation_policy: FactorEvaluationPolicy = CANONICAL_DAILY_V1
    run_id: str = "daily_backtest"
    backend: Literal["qlib_daily_v1", "portfolio_v1"] = QLIB_DAILY_BACKEND
    api_version: str = API_VERSION
    signal_kind: Literal["factor_value", "model_prediction", "ensemble_score"] = "model_prediction"
    signal_available_at: Literal["market_close"] = "market_close"
    signal_lag_sessions: int = 1
    signal_diagnostics_enabled: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.api_version != API_VERSION:
            raise ValueError(f"Unsupported api_version: {self.api_version!r}.")
        if self.backend not in {QLIB_DAILY_BACKEND, PORTFOLIO_V1_BACKEND}:
            raise ValueError(f"Unsupported v1 backend: {self.backend!r}.")
        if not self.run_id:
            raise ValueError("run_id must not be empty.")
        if pd.Timestamp(self.start_time) > pd.Timestamp(self.end_time):
            raise ValueError("start_time must not be after end_time.")
        if not self.benchmark:
            raise ValueError("benchmark must not be empty.")
        if not isinstance(self.factor_evaluation_policy, FactorEvaluationPolicy):
            raise TypeError("factor_evaluation_policy must be a FactorEvaluationPolicy instance.")
        if self.signal_lag_sessions != 1:
            raise ValueError(
                "qlib_daily_v1 fixes signal_lag_sessions=1 because TopkDropoutStrategy "
                "uses the previous trading step's signal."
            )
        if not isinstance(self.signal_diagnostics_enabled, bool):
            raise TypeError("signal_diagnostics_enabled must be a bool.")
        if self.backend == QLIB_DAILY_BACKEND:
            reason = qlib_daily_unsupported_reason(self.strategy, self.execution)
            if reason is not None:
                raise ValueError(reason)
        else:
            supported_modes = supported_limit_gate_modes(self.backend)
            if self.execution.limit_gate_mode not in supported_modes:
                raise ValueError(
                    f"backend={self.backend!r} does not support "
                    f"execution.limit_gate_mode={self.execution.limit_gate_mode!r} "
                    f"(supported: {list(supported_modes)!r})."
                )

    @property
    def qlib_reconcilable(self) -> bool:
        """Whether the same request could also run on ``qlib_daily_v1``.

        Derived from the fail-closed conditions of the Qlib backend, so a
        ``portfolio_v1`` result flagged ``True`` follows the same rules as
        :func:`run_backend_comparison`'s Qlib run; any feature that only
        ``portfolio_v1`` executes (periodic rebalance, impact model) makes it
        ``False``. Rule alignment is a request-level fact: the two backends agree
        bit for bit only while no selection cut separates equal scores, which the
        result manifest reports as ``selection_ties`` (from
        ``first_boundary_tie_date`` on, holdings may differ). A reference panel
        supplied at runtime also makes the result manifest non-reconcilable,
        including when the request's reference mode is legacy.
        """
        return qlib_daily_unsupported_reason(self.strategy, self.execution) is None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> DailyBacktestRequest:
        """Restore a request emitted by :meth:`to_dict`."""
        declaration = dict(value)
        declaration["market_data"] = MarketDataSpec(**dict(declaration["market_data"]))
        declaration["strategy"] = TopkDropoutStrategySpec(**dict(declaration["strategy"]))
        declaration["execution"] = DailyExecutionSpec(**dict(declaration["execution"]))
        declaration["factor_evaluation_policy"] = FactorEvaluationPolicy(
            **dict(declaration["factor_evaluation_policy"])
        )
        return cls(**declaration)


@dataclass
class DailyBacktestResult:
    """Normalized result while retaining Qlib-native report and positions."""

    request: DailyBacktestRequest
    daily_report: pd.DataFrame
    # Historical scalar metrics plus the nested ``qlib_compatible_metrics`` block.
    metrics: dict[str, Any]
    manifest: dict[str, Any]
    positions: pd.DataFrame | None = None
    raw_indicator: Any = None
