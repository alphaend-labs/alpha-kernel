"""Portfolio capital capacity and sensitivity analysis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .metrics import compute_no_adv_diagnostics

if TYPE_CHECKING:
    from .interface import PortfolioBacktestInput


@dataclass(frozen=True)
class CapacityConstraints:
    """Constraints for defining the capital capacity of a portfolio strategy."""

    max_participation_rate: float = 0.10  # e.g., max 10% of ADV
    max_impact_bps: float = 50.0  # e.g., max 50 bps impact per trade

    def __post_init__(self) -> None:
        for name in ("max_participation_rate", "max_impact_bps"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")


@dataclass(frozen=True)
class CapitalSensitivityPoint:
    """Evaluation point for a specific capital scale."""

    capital: float
    capital_multiplier: float
    annualized_return: float
    net_return: float
    total_cost: float
    impact_cost: float
    max_drawdown: float
    max_participation_rate: float
    max_impact_bps: float
    limiting_date: str | None
    limiting_instrument: str | None
    limiting_constraint: (
        str | None
    )  # "participation_rate" | "impact_bps" | "cash_depletion" | "missing_adv" | None
    is_feasible: bool
    data_status: str = "complete"  # "complete" | "missing_adv"
    missing_adv_count: int = 0
    missing_adv_dates: list[str] = field(default_factory=list)
    no_adv_diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PortfolioCapacitySummary:
    """Summary of portfolio capacity and capital sensitivity analysis."""

    base_capital: float
    max_capital: float | None
    max_capital_multiplier: float | None
    is_constrained: bool
    limiting_date: str | None
    limiting_instrument: str | None
    limiting_constraint: str | None
    max_participation_rate: float
    max_impact_bps: float
    constraints: dict[str, float]
    sensitivity_grid: list[dict[str, Any]]
    data_status: str = "complete"  # "complete" | "missing_adv"
    diagnostics_capital_multiplier: float | None = None
    capacity_status: str = "constrained"  # "constrained" | "unconstrained" | "zero" | "unknown"
    missing_adv_count: int = 0
    missing_adv_dates: list[str] = field(default_factory=list)
    no_adv_diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_fills_capacity(
    fills_df: pd.DataFrame,
    constraints: CapacityConstraints | None = None,
) -> dict[str, Any]:
    """Analyze a fills dataframe to determine peak participation, impact, and constraints."""
    c = constraints or CapacityConstraints()
    default_result: dict[str, Any] = {
        "max_participation_rate": 0.0,
        "max_impact_bps": 0.0,
        "limiting_date": None,
        "limiting_instrument": None,
        "limiting_constraint": None,
        "is_feasible": True,
        "data_status": "complete",
        "missing_adv_count": 0,
        "missing_adv_dates": [],
    }
    if fills_df.empty:
        return default_result

    if "fill_notional" in fills_df.columns:
        executed = fills_df[fills_df["fill_notional"].abs() > 1e-12].copy()
    elif "fill_amount" in fills_df.columns:
        executed = fills_df[fills_df["fill_amount"].abs() > 1e-12].copy()
    elif "fill_shares" in fills_df.columns:
        executed = fills_df[fills_df["fill_shares"].abs() > 1e-12].copy()
    else:
        executed = fills_df.copy()

    # Check for orders explicitly blocked by missing ADV data
    if "status" in fills_df and fills_df["status"].astype(str).eq("no_adv_data").any():
        blocked = fills_df[fills_df["status"].astype(str).eq("no_adv_data")]
        blocked_dates = (
            sorted(blocked["execution_date"].dropna().astype(str).unique().tolist())
            if "execution_date" in blocked.columns
            else []
        )
        blocked_inst = (
            str(blocked["instrument"].iloc[0])
            if "instrument" in blocked.columns and not blocked.empty
            else None
        )
        return {
            **default_result,
            "is_feasible": False,
            "limiting_constraint": "missing_adv",
            "limiting_date": blocked_dates[0] if blocked_dates else None,
            "limiting_instrument": blocked_inst,
            "data_status": "missing_adv",
            "missing_adv_count": int(len(blocked)),
            "missing_adv_dates": blocked_dates,
        }

    if executed.empty:
        return {**default_result, "is_feasible": False, "limiting_constraint": "no_execution"}

    if "adv_notional" in executed:
        adv = executed["adv_notional"].to_numpy(dtype=float)
        invalid_adv = ~np.isfinite(adv) | (adv <= 0)
        if invalid_adv.any():
            invalid_rows = executed[invalid_adv]
            invalid_dates = (
                sorted(invalid_rows["execution_date"].dropna().astype(str).unique().tolist())
                if "execution_date" in invalid_rows.columns
                else []
            )
            invalid_inst = (
                str(invalid_rows["instrument"].iloc[0])
                if "instrument" in invalid_rows.columns and not invalid_rows.empty
                else None
            )
            return {
                **default_result,
                "is_feasible": False,
                "limiting_constraint": "missing_adv",
                "limiting_date": invalid_dates[0] if invalid_dates else None,
                "limiting_instrument": invalid_inst,
                "data_status": "missing_adv",
                "missing_adv_count": int(invalid_adv.sum()),
                "missing_adv_dates": invalid_dates,
            }
        executed["participation_rate"] = executed["fill_notional"].abs() / adv
    for name in ("participation_rate", "impact_bps"):
        if name not in executed or not np.isfinite(executed[name]).all():
            return {**default_result, "is_feasible": False, "limiting_constraint": "missing_audit"}

    max_part = 0.0
    part_date = None
    part_inst = None
    if "participation_rate" in executed.columns:
        valid_part = executed.dropna(subset=["participation_rate"])
        if not valid_part.empty:
            idx_part = valid_part["participation_rate"].idxmax()
            row_part = valid_part.loc[idx_part]
            max_part = float(row_part["participation_rate"])
            part_date = str(row_part.get("execution_date", ""))
            part_inst = str(row_part.get("instrument", ""))

    max_bps = 0.0
    bps_date = None
    bps_inst = None
    if "impact_bps" in executed.columns:
        valid_bps = executed.dropna(subset=["impact_bps"])
        if not valid_bps.empty:
            idx_bps = valid_bps["impact_bps"].idxmax()
            row_bps = valid_bps.loc[idx_bps]
            max_bps = float(row_bps["impact_bps"])
            bps_date = str(row_bps.get("execution_date", ""))
            bps_inst = str(row_bps.get("instrument", ""))

    violates_part = max_part > c.max_participation_rate
    violates_bps = max_bps > c.max_impact_bps

    limiting_constraint = None
    limiting_date = None
    limiting_inst = None

    if violates_part and violates_bps:
        ratio_part = max_part / max(c.max_participation_rate, 1e-9)
        ratio_bps = max_bps / max(c.max_impact_bps, 1e-9)
        if ratio_part >= ratio_bps:
            limiting_constraint = "participation_rate"
            limiting_date = part_date
            limiting_inst = part_inst
        else:
            limiting_constraint = "impact_bps"
            limiting_date = bps_date
            limiting_inst = bps_inst
    elif violates_part:
        limiting_constraint = "participation_rate"
        limiting_date = part_date
        limiting_inst = part_inst
    elif violates_bps:
        limiting_constraint = "impact_bps"
        limiting_date = bps_date
        limiting_inst = bps_inst
    else:
        # If neither violated, record whichever has the highest utilization of constraint
        ratio_part = max_part / max(c.max_participation_rate, 1e-9)
        ratio_bps = max_bps / max(c.max_impact_bps, 1e-9)
        if ratio_part >= ratio_bps and ratio_part > 0:
            limiting_date = part_date
            limiting_inst = part_inst
        elif ratio_bps > 0:
            limiting_date = bps_date
            limiting_inst = bps_inst

    is_feasible = not (violates_part or violates_bps)

    return {
        "max_participation_rate": max_part,
        "max_impact_bps": max_bps,
        "limiting_date": limiting_date,
        "limiting_instrument": limiting_inst,
        "limiting_constraint": limiting_constraint,
        "is_feasible": is_feasible,
        "data_status": "complete",
        "missing_adv_count": 0,
        "missing_adv_dates": [],
    }


def evaluate_capital_level(
    backtest_input: PortfolioBacktestInput,
    capital_multiplier: float,
    constraints: CapacityConstraints | None = None,
    *,
    override_impact_model: str | None = None,
) -> CapitalSensitivityPoint:
    """Run a backtest for a single capital scale and evaluate feasibility."""
    from .interface import run_portfolio_backtest_e2e

    c = constraints or CapacityConstraints()
    base_capital = float(backtest_input.initial_cash)
    if not np.isfinite(capital_multiplier) or capital_multiplier <= 0:
        raise ValueError("capital_multiplier must be finite and positive.")
    scaled_capital = float(base_capital * capital_multiplier)

    modified_params: dict[str, Any] = {"initial_cash": scaled_capital}
    if override_impact_model is not None:
        modified_params["impact_model"] = override_impact_model

    run_input = replace(backtest_input, **modified_params)
    result = run_portfolio_backtest_e2e(run_input)

    curve = result.portfolio_curve
    nav_col = (
        "nav_end" if ("nav_end" in curve.columns) else ("nav" if ("nav" in curve.columns) else None)
    )
    if nav_col is not None and not curve.empty:
        nav_final = float(curve[nav_col].iloc[-1])
        nav_initial = scaled_capital
        nav_min = float(curve[nav_col].min())
    else:
        nav_final = scaled_capital
        nav_initial = scaled_capital
        nav_min = scaled_capital

    net_return = (nav_final / nav_initial - 1.0) if nav_initial > 0 else 0.0
    annualized_return = float(result.metrics.get("top_annualized_return", net_return))
    max_drawdown = float(result.metrics.get("top_max_drawdown", 0.0))

    fills = result.fills
    if not fills.empty and "total_cost" in fills.columns:
        total_cost = float(fills["total_cost"].sum())
    elif not fills.empty and "cost" in fills.columns:
        cost_sum = float(fills["cost"].sum())
        impact_sum = float(fills["impact_cost"].sum()) if "impact_cost" in fills.columns else 0.0
        total_cost = cost_sum + impact_sum
    else:
        total_cost = 0.0

    impact_cost_sum = (
        float(fills["impact_cost"].sum())
        if not fills.empty and "impact_cost" in fills.columns
        else 0.0
    )

    cash_col = (
        "cash_end"
        if ("cash_end" in result.account.columns)
        else ("cash" if ("cash" in result.account.columns) else None)
    )
    cash_min = (
        float(result.account[cash_col].min())
        if (cash_col is not None and not result.account.empty)
        else 0.0
    )
    cash_depleted = nav_min <= 0.0 or cash_min < -1e-6

    cap_info = analyze_fills_capacity(fills, c)
    is_feasible = cap_info["is_feasible"] and not cash_depleted
    limiting_constraint = (
        "cash_depletion"
        if (cash_depleted and cap_info["limiting_constraint"] is None)
        else cap_info["limiting_constraint"]
    )

    return CapitalSensitivityPoint(
        capital=scaled_capital,
        capital_multiplier=capital_multiplier,
        annualized_return=annualized_return,
        net_return=net_return,
        total_cost=total_cost,
        impact_cost=impact_cost_sum,
        max_drawdown=max_drawdown,
        max_participation_rate=cap_info["max_participation_rate"],
        max_impact_bps=cap_info["max_impact_bps"],
        limiting_date=cap_info["limiting_date"],
        limiting_instrument=cap_info["limiting_instrument"],
        limiting_constraint=limiting_constraint,
        is_feasible=is_feasible,
        data_status=str(cap_info.get("data_status", "complete")),
        missing_adv_count=int(cap_info.get("missing_adv_count", 0)),
        missing_adv_dates=list(cap_info.get("missing_adv_dates", [])),
        no_adv_diagnostics=compute_no_adv_diagnostics(fills),
    )


def run_capital_sensitivity_analysis(
    backtest_input: PortfolioBacktestInput,
    multipliers: Sequence[float] | None = None,
    constraints: CapacityConstraints | None = None,
    *,
    override_impact_model: str | None = None,
    bisection_steps: int = 8,
) -> tuple[PortfolioCapacitySummary, pd.DataFrame]:
    """Evaluate portfolio capacity across a capital multiplier grid with bisection refinement."""
    c = constraints or CapacityConstraints()
    raw_multipliers = (
        list(multipliers)
        if multipliers is not None
        else [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    )
    if any(not np.isfinite(float(m)) or float(m) <= 0 for m in raw_multipliers):
        raise ValueError("Multipliers must be finite and positive.")
    if (
        isinstance(bisection_steps, bool)
        or not isinstance(bisection_steps, int)
        or bisection_steps < 0
    ):
        raise ValueError("bisection_steps must be a non-negative integer.")
    sorted_multipliers = sorted(set(float(m) for m in raw_multipliers))
    if not sorted_multipliers:
        raise ValueError("Multipliers sequence must contain at least one positive float.")

    points: list[CapitalSensitivityPoint] = []
    for mult in sorted_multipliers:
        point = evaluate_capital_level(
            backtest_input,
            mult,
            c,
            override_impact_model=override_impact_model,
        )
        points.append(point)

    base_capital = float(backtest_input.initial_cash)
    has_missing_adv = any(p.data_status == "missing_adv" for p in points)

    empty_no_adv_diag: dict[str, Any] = {
        "blocked_order_count": 0,
        "blocked_day_count": 0,
        "blocked_instrument_count": 0,
        "first_date": None,
        "last_date": None,
    }

    if has_missing_adv:
        # ADV data is insufficient; do NOT report capacity as zero!
        # Report one actual run, never synthesize orders from a limiting instrument.
        # The lowest tested multiplier with missing ADV is the diagnostic reference.
        first_missing_pt = next(p for p in points if p.data_status == "missing_adv")
        all_missing_dates = first_missing_pt.missing_adv_dates
        total_missing_count = first_missing_pt.missing_adv_count
        no_adv_diag = first_missing_pt.no_adv_diagnostics
        summary = PortfolioCapacitySummary(
            base_capital=base_capital,
            max_capital=None,
            max_capital_multiplier=None,
            is_constrained=True,
            limiting_date=first_missing_pt.limiting_date,
            limiting_instrument=first_missing_pt.limiting_instrument,
            limiting_constraint="missing_adv",
            max_participation_rate=0.0,
            max_impact_bps=0.0,
            constraints={
                "max_participation_rate": c.max_participation_rate,
                "max_impact_bps": c.max_impact_bps,
            },
            sensitivity_grid=[p.to_dict() for p in points],
            data_status="missing_adv",
            capacity_status="unknown",
            missing_adv_count=total_missing_count,
            missing_adv_dates=all_missing_dates,
            no_adv_diagnostics=no_adv_diag,
            diagnostics_capital_multiplier=first_missing_pt.capital_multiplier,
        )
        return summary, pd.DataFrame([p.to_dict() for p in points])

    feasible_points = [p for p in points if p.is_feasible]
    infeasible_points = [p for p in points if not p.is_feasible]

    if not feasible_points:
        # Even the lowest tested capital is infeasible
        lowest = points[0]
        summary = PortfolioCapacitySummary(
            base_capital=base_capital,
            max_capital=0.0,
            max_capital_multiplier=0.0,
            is_constrained=True,
            limiting_date=lowest.limiting_date,
            limiting_instrument=lowest.limiting_instrument,
            limiting_constraint=lowest.limiting_constraint,
            max_participation_rate=lowest.max_participation_rate,
            max_impact_bps=lowest.max_impact_bps,
            constraints={
                "max_participation_rate": c.max_participation_rate,
                "max_impact_bps": c.max_impact_bps,
            },
            sensitivity_grid=[p.to_dict() for p in points],
            data_status="complete",
            capacity_status="zero",
            missing_adv_count=0,
            missing_adv_dates=[],
            no_adv_diagnostics=empty_no_adv_diag,
        )
        return summary, pd.DataFrame([p.to_dict() for p in points])

    if not infeasible_points:
        # All tested points are feasible
        highest = points[-1]
        summary = PortfolioCapacitySummary(
            base_capital=base_capital,
            max_capital=highest.capital,
            max_capital_multiplier=highest.capital_multiplier,
            is_constrained=False,
            limiting_date=highest.limiting_date,
            limiting_instrument=highest.limiting_instrument,
            limiting_constraint=None,
            max_participation_rate=highest.max_participation_rate,
            max_impact_bps=highest.max_impact_bps,
            constraints={
                "max_participation_rate": c.max_participation_rate,
                "max_impact_bps": c.max_impact_bps,
            },
            sensitivity_grid=[p.to_dict() for p in points],
            data_status="complete",
            capacity_status="unconstrained",
            missing_adv_count=0,
            missing_adv_dates=[],
            no_adv_diagnostics=empty_no_adv_diag,
        )
        return summary, pd.DataFrame([p.to_dict() for p in points])

    # A strategy rerun can change holdings non-monotonically. Do not bisect a
    # reversed bracket or claim a capacity boundary across disconnected regions.
    if max(p.capital_multiplier for p in feasible_points) > min(
        p.capital_multiplier for p in infeasible_points
    ):
        raise ValueError("Non-monotonic capacity grid; inspect the strategy and refine the grid.")

    # Bisection search between the highest feasible and lowest infeasible
    last_feasible_mult = max(p.capital_multiplier for p in feasible_points)
    first_infeasible_mult = min(p.capital_multiplier for p in infeasible_points)

    low = last_feasible_mult
    high = first_infeasible_mult
    best_feasible_point = [p for p in feasible_points if p.capital_multiplier == low][0]

    limiting_point = min(infeasible_points, key=lambda p: p.capital_multiplier)
    for _ in range(bisection_steps):
        mid = (low + high) / 2.0
        pt = evaluate_capital_level(
            backtest_input,
            mid,
            c,
            override_impact_model=override_impact_model,
        )
        points.append(pt)
        if pt.is_feasible:
            low = mid
            best_feasible_point = pt
        else:
            high = mid
            limiting_point = pt

    points.sort(key=lambda point: point.capital_multiplier)
    summary = PortfolioCapacitySummary(
        base_capital=base_capital,
        max_capital=best_feasible_point.capital,
        max_capital_multiplier=best_feasible_point.capital_multiplier,
        is_constrained=True,
        limiting_date=limiting_point.limiting_date,
        limiting_instrument=limiting_point.limiting_instrument,
        limiting_constraint=limiting_point.limiting_constraint,
        max_participation_rate=best_feasible_point.max_participation_rate,
        max_impact_bps=best_feasible_point.max_impact_bps,
        constraints={
            "max_participation_rate": c.max_participation_rate,
            "max_impact_bps": c.max_impact_bps,
        },
        sensitivity_grid=[p.to_dict() for p in points],
        data_status="complete",
        capacity_status="constrained",
        missing_adv_count=0,
        missing_adv_dates=[],
        no_adv_diagnostics=empty_no_adv_diag,
    )
    return summary, pd.DataFrame([p.to_dict() for p in points])


def estimate_portfolio_capacity(
    backtest_input: PortfolioBacktestInput,
    constraints: CapacityConstraints | None = None,
    multipliers: Sequence[float] | None = None,
    *,
    override_impact_model: str | None = None,
) -> PortfolioCapacitySummary:
    """Convenience entry point to estimate portfolio capacity summary."""
    summary, _ = run_capital_sensitivity_analysis(
        backtest_input,
        multipliers=multipliers,
        constraints=constraints,
        override_impact_model=override_impact_model,
    )
    return summary
