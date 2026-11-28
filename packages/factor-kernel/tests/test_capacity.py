"""Unit tests for portfolio capital capacity and sensitivity analysis."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from factor_kernel.portfolio import (
    CapacityConstraints,
    analyze_fills_capacity,
    build_portfolio_backtest_input,
    estimate_portfolio_capacity,
    evaluate_capital_level,
    run_capital_sensitivity_analysis,
    run_portfolio_backtest_e2e,
)


def test_analyze_fills_capacity_empty() -> None:
    empty = pd.DataFrame()
    res = analyze_fills_capacity(empty)
    assert res["is_feasible"] is True
    assert res["max_participation_rate"] == 0.0
    assert res["max_impact_bps"] == 0.0
    assert res["limiting_constraint"] is None


def test_analyze_fills_capacity_constraint_violations() -> None:
    fills = pd.DataFrame(
        [
            {
                "execution_date": "2024-01-02",
                "instrument": "AAA",
                "fill_shares": 100.0,
                "fill_notional": 1000.0,
                "participation_rate": 0.05,
                "impact_bps": 20.0,
            },
            {
                "execution_date": "2024-01-03",
                "instrument": "BBB",
                "fill_shares": 200.0,
                "fill_notional": 4000.0,
                "participation_rate": 0.15,  # Exceeds 0.10
                "impact_bps": 35.0,
            },
            {
                "execution_date": "2024-01-04",
                "instrument": "AAA",
                "fill_shares": 150.0,
                "fill_notional": 1500.0,
                "participation_rate": 0.08,
                "impact_bps": 60.0,  # Exceeds 50.0
            },
        ]
    )
    constraints = CapacityConstraints(max_participation_rate=0.10, max_impact_bps=50.0)
    res = analyze_fills_capacity(fills, constraints)

    assert res["is_feasible"] is False
    assert res["max_participation_rate"] == pytest.approx(0.15)
    assert res["max_impact_bps"] == pytest.approx(60.0)
    # Ratio: participation = 0.15 / 0.10 = 1.5; impact = 60.0 / 50.0 = 1.2
    # So limiting constraint is participation_rate on BBB on 2024-01-03
    assert res["limiting_constraint"] == "participation_rate"
    assert res["limiting_instrument"] == "BBB"
    assert res["limiting_date"] == "2024-01-03"


def test_capacity_sensitivity_and_bisection_search() -> None:
    # Build a small multi-day panel
    dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06"]
    rows: list[dict[str, object]] = []
    for dt in dates:
        for inst, close, amt in [("AAA", 10.0, 50_000.0), ("BBB", 20.0, 50_000.0)]:
            rows.append(
                {
                    "datetime": dt,
                    "instrument": inst,
                    "open": close,
                    "close": close,
                    "volume": amt / close,
                    "amount": amt,
                    "label_1d": 0.01,
                    "split": "test",
                }
            )
    exec_panel = pd.DataFrame(rows)

    pred_rows: list[dict[str, object]] = []
    for dt in dates[1:-1]:
        pred_rows.append(
            {
                "datetime": dt,
                "instrument": "AAA",
                "score": 0.8,
                "pred": 0.8,
                "target": 0.0,
                "horizon": "1d",
            }
        )
        pred_rows.append(
            {
                "datetime": dt,
                "instrument": "BBB",
                "score": 0.2,
                "pred": 0.2,
                "target": 0.0,
                "horizon": "1d",
            }
        )
    pred_df = pd.DataFrame(pred_rows)

    backtest_cfg = {
        "horizon": "1d",
        "construction": {"top_k": 1},
        "execution": {
            "trade_delay": 1,
            "entry_price": "close",
            "impact_model": "sqrt",
            "impact_coefficient": 0.01,
            "impact_exponent": 0.5,
            "adv_window": 2,
        },
        "costs": {"commission_bps": 0.0, "slippage_bps": 0.0},
        "account": {"initial_cash": 10_000.0},
    }

    backtest_input = build_portfolio_backtest_input(
        prediction_df=pred_df,
        execution_panel_df=exec_panel,
        backtest_cfg=backtest_cfg,
        metric_names=None,
    )

    constraints = CapacityConstraints(max_participation_rate=0.20, max_impact_bps=40.0)
    summary, sens_df = run_capital_sensitivity_analysis(
        backtest_input,
        multipliers=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
        constraints=constraints,
    )

    assert not sens_df.empty
    assert len(summary.sensitivity_grid) >= 6
    assert summary.base_capital == pytest.approx(10_000.0)
    # At multiplier 0.1, capital=1000, trade size is small so participation rate is low and feasible
    assert summary.sensitivity_grid[0]["is_feasible"] is True

    # Check that estimate_portfolio_capacity returns a consistent summary
    direct_summary = estimate_portfolio_capacity(
        backtest_input,
        constraints=constraints,
        multipliers=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
    )
    assert direct_summary.max_capital == pytest.approx(summary.max_capital)


def test_capacity_fee_accounting_includes_commission_slippage_and_impact() -> None:
    """Verify that evaluate_capital_level accurately captures commission, slippage and impact fees."""
    dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    rows: list[dict[str, object]] = []
    for dt in dates:
        for inst, close, amt in [("AAA", 10.0, 50_000.0), ("BBB", 20.0, 50_000.0)]:
            rows.append(
                {
                    "datetime": dt,
                    "instrument": inst,
                    "open": close,
                    "close": close,
                    "volume": amt / close,
                    "amount": amt,
                    "label_1d": 0.01,
                    "split": "test",
                }
            )
    exec_panel = pd.DataFrame(rows)

    pred_rows: list[dict[str, object]] = []
    for dt in dates[1:-1]:
        pred_rows.append(
            {
                "datetime": dt,
                "instrument": "AAA",
                "score": 0.8,
                "pred": 0.8,
                "target": 0.0,
                "horizon": "1d",
            }
        )
        pred_rows.append(
            {
                "datetime": dt,
                "instrument": "BBB",
                "score": 0.2,
                "pred": 0.2,
                "target": 0.0,
                "horizon": "1d",
            }
        )
    pred_df = pd.DataFrame(pred_rows)

    backtest_cfg = {
        "horizon": "1d",
        "construction": {"top_k": 1},
        "execution": {
            "trade_delay": 1,
            "entry_price": "close",
            "impact_model": "sqrt",
            "impact_coefficient": 0.02,
            "impact_exponent": 0.5,
            "adv_window": 2,
        },
        "costs": {"commission_bps": 10.0, "slippage_bps": 5.0},
        "account": {"initial_cash": 10_000.0},
    }

    backtest_input = build_portfolio_backtest_input(
        prediction_df=pred_df,
        execution_panel_df=exec_panel,
        backtest_cfg=backtest_cfg,
        metric_names=None,
    )

    pt = evaluate_capital_level(backtest_input, capital_multiplier=1.0)
    result = run_portfolio_backtest_e2e(backtest_input)

    fills = result.fills
    assert not fills.empty
    assert "total_cost" in fills.columns
    assert "impact_cost" in fills.columns
    assert "commission_cost" in fills.columns
    assert "slippage_cost" in fills.columns

    comm_sum = float(fills["commission_cost"].sum())
    slip_sum = float(fills["slippage_cost"].sum())
    impact_sum = float(fills["impact_cost"].sum())
    total_cost_sum = float(fills["total_cost"].sum())

    # All three components must be positive
    assert comm_sum > 0.0
    assert slip_sum > 0.0
    assert impact_sum > 0.0

    # Total cost equals sum of all three components
    assert total_cost_sum == pytest.approx(comm_sum + slip_sum + impact_sum)

    # Capacity point must accurately capture total_cost and impact_cost
    assert pt.total_cost == pytest.approx(total_cost_sum)
    assert pt.impact_cost == pytest.approx(impact_sum)
    assert pt.total_cost > pt.impact_cost


def test_account_backend_impact_cost_consistency() -> None:
    """Verify forward_return and qlib_daily profiles compute consistent impact costs."""
    dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    rows: list[dict[str, object]] = []
    for dt in dates:
        for inst, close, amt in [("AAA", 10.0, 100_000.0), ("BBB", 20.0, 100_000.0)]:
            rows.append(
                {
                    "datetime": dt,
                    "instrument": inst,
                    "open": close,
                    "close": close,
                    "volume": amt / close,
                    "amount": amt,
                    "label_1d": 0.01,
                    "split": "test",
                }
            )
    exec_panel = pd.DataFrame(rows)

    pred_rows: list[dict[str, object]] = []
    for idx, dt in enumerate(dates[1:-2]):
        pred_rows.append(
            {
                "datetime": dt,
                "instrument": "AAA",
                "score": 0.8,
                "pred": 0.8 if idx % 2 == 0 else 0.2,
                "target": 0.0,
                "horizon": "1d",
            }
        )
        pred_rows.append(
            {
                "datetime": dt,
                "instrument": "BBB",
                "score": 0.2,
                "pred": 0.2 if idx % 2 == 0 else 0.8,
                "target": 0.0,
                "horizon": "1d",
            }
        )
    pred_df = pd.DataFrame(pred_rows)

    base_cfg = {
        "horizon": "1d",
        "construction": {"top_k": 1},
        "execution": {
            "trade_delay": 1,
            "entry_price": "close",
            "impact_model": "sqrt",
            "impact_coefficient": 0.05,
            "impact_exponent": 0.5,
            "adv_window": 1,
        },
        "costs": {"commission_bps": 5.0, "slippage_bps": 2.5},
        "account": {"initial_cash": 10_000.0},
    }

    cfg_fwd = deepcopy(base_cfg)
    cfg_fwd["execution"]["execution_backend"] = "numpy"

    cfg_qlib = deepcopy(base_cfg)

    input_fwd = build_portfolio_backtest_input(
        prediction_df=pred_df,
        execution_panel_df=exec_panel,
        backtest_cfg=cfg_fwd,
        metric_names=None,
    )
    input_qlib = build_portfolio_backtest_input(
        prediction_df=pred_df,
        execution_panel_df=exec_panel,
        backtest_cfg=cfg_qlib,
        metric_names=None,
    )

    res_fwd = run_portfolio_backtest_e2e(input_fwd)
    res_qlib = run_portfolio_backtest_e2e(input_qlib)

    fills_fwd = res_fwd.fills[res_fwd.fills["fill_notional"].abs() > 0].reset_index(drop=True)
    fills_qlib = res_qlib.fills[res_qlib.fills["fill_notional"].abs() > 0].reset_index(drop=True)

    assert not fills_fwd.empty
    assert not fills_qlib.empty
    assert len(fills_fwd) == len(fills_qlib)
    assert (fills_fwd.fill_notional < 0).any()
    assert (fills_fwd.fill_notional > 0).any()

    for col in ["participation_rate", "impact_bps", "impact_cost", "total_cost", "fill_notional"]:
        np.testing.assert_array_equal(
            fills_fwd[col].to_numpy(),
            fills_qlib[col].to_numpy(),
            err_msg=f"Discrepancy found in column {col} between NumPy and pandas",
        )


@pytest.mark.parametrize("profile", ["numpy", "pandas"])
def test_capacity_return_includes_first_session_cost(profile: str) -> None:
    dates = pd.date_range("2024-01-01", periods=4)
    panel = pd.DataFrame(
        {"datetime": dates, "instrument": "AAA", "open": 10.0, "close": 10.0, "amount": 100_000.0}
    )
    predictions = pd.DataFrame(
        {"datetime": dates[:-1], "instrument": "AAA", "pred": 1.0, "target": 0.0, "horizon": "1d"}
    )
    inp = build_portfolio_backtest_input(
        prediction_df=predictions,
        execution_panel_df=panel,
        metric_names=None,
        backtest_cfg={
            "construction": {"top_k": 1},
            "execution": {
                "execution_backend": profile,
                "adv_window": 1,
                "impact_model": "sqrt",
                "impact_coefficient": 0.02,
            },
            "account": {"initial_cash": 10_000.0},
            "costs": {"commission_bps": 10.0, "slippage_bps": 5.0},
        },
    )
    pt = evaluate_capital_level(inp, 1.0)
    result = run_portfolio_backtest_e2e(inp)
    assert pt.net_return < 0
    assert pt.net_return == pytest.approx(result.account.nav_end.iloc[-1] / 10_000.0 - 1)
    assert pt.net_return == pytest.approx(-pt.total_cost / 10_000.0)


def test_capacity_rejects_missing_adv_and_counts_participation_when_disabled() -> None:
    blocked = pd.DataFrame(
        {
            "fill_notional": [0.0],
            "status": ["no_adv_data"],
            "execution_date": ["2024-01-02"],
            "instrument": ["AAA"],
        }
    )
    res = analyze_fills_capacity(blocked)
    assert not res["is_feasible"]
    assert res["data_status"] == "missing_adv"
    assert res["limiting_constraint"] == "missing_adv"
    assert res["missing_adv_count"] == 1
    assert res["missing_adv_dates"] == ["2024-01-02"]
    assert res["limiting_instrument"] == "AAA"

    fills = pd.DataFrame(
        {
            "fill_notional": [100.0],
            "adv_notional": [100.0],
            "impact_bps": [0.0],
            "participation_rate": [0.0],
        }
    )
    info = analyze_fills_capacity(fills)
    assert info["max_participation_rate"] == 1.0
    assert not info["is_feasible"]
    assert info["data_status"] == "complete"
    assert info["missing_adv_count"] == 0
    assert info["missing_adv_dates"] == []


def test_capacity_does_not_report_infeasible_capital_as_limit(monkeypatch) -> None:
    from types import SimpleNamespace

    from factor_kernel.portfolio import capacity

    def point(inp, mult, *args, **kwargs):
        return capacity.CapitalSensitivityPoint(
            capital=inp.initial_cash * mult,
            capital_multiplier=mult,
            annualized_return=0.0,
            net_return=0.0,
            total_cost=0.0,
            impact_cost=0.0,
            max_drawdown=0.0,
            max_participation_rate=1.0,
            max_impact_bps=100.0,
            limiting_date="2024-01-01",
            limiting_instrument="AAA",
            limiting_constraint="participation_rate",
            is_feasible=False,
            data_status="complete",
        )

    monkeypatch.setattr(capacity, "evaluate_capital_level", point)
    summary, _ = run_capital_sensitivity_analysis(SimpleNamespace(initial_cash=1000.0), [1.0, 2.0])
    assert summary.max_capital == 0.0
    assert summary.max_capital_multiplier == 0.0
    assert summary.capacity_status == "zero"
    assert summary.data_status == "complete"


def test_capacity_missing_adv_reports_unknown_status_and_null_capital(monkeypatch) -> None:
    from types import SimpleNamespace

    from factor_kernel.portfolio import capacity

    def point(inp, mult, *args, **kwargs):
        return capacity.CapitalSensitivityPoint(
            capital=inp.initial_cash * mult,
            capital_multiplier=mult,
            annualized_return=0.0,
            net_return=0.0,
            total_cost=0.0,
            impact_cost=0.0,
            max_drawdown=0.0,
            max_participation_rate=0.0,
            max_impact_bps=0.0,
            limiting_date="2024-01-02",
            limiting_instrument="AAA",
            limiting_constraint="missing_adv",
            is_feasible=False,
            data_status="missing_adv",
            missing_adv_count=3,
            missing_adv_dates=["2024-01-02"],
            no_adv_diagnostics={
                "blocked_order_count": 3,
                "blocked_day_count": 1,
                "blocked_instrument_count": 2,
                "first_date": "2024-01-02",
                "last_date": "2024-01-02",
            },
        )

    monkeypatch.setattr(capacity, "evaluate_capital_level", point)
    summary, _ = run_capital_sensitivity_analysis(SimpleNamespace(initial_cash=1000.0), [1.0, 2.0])
    assert summary.max_capital is None
    assert summary.max_capital_multiplier is None
    assert summary.capacity_status == "unknown"
    assert summary.data_status == "missing_adv"
    assert summary.missing_adv_count == 3
    assert summary.missing_adv_dates == ["2024-01-02"]
    assert summary.no_adv_diagnostics["blocked_order_count"] == 3
    assert summary.no_adv_diagnostics["blocked_instrument_count"] == 2
    assert summary.diagnostics_capital_multiplier == 1.0
    assert summary.no_adv_diagnostics["blocked_day_count"] == 1
    assert summary.no_adv_diagnostics["first_date"] == "2024-01-02"
    assert summary.no_adv_diagnostics["last_date"] == "2024-01-02"

    d = summary.to_dict()
    assert d["max_capital"] is None
    assert d["capacity_status"] == "unknown"
    assert d["data_status"] == "missing_adv"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0.0, -1.0])
def test_capacity_thresholds_require_finite_positive_values(value: float) -> None:
    with pytest.raises(ValueError):
        CapacityConstraints(max_participation_rate=value)


@pytest.mark.parametrize("multipliers", [[1.0], [1.0, 2.0, 10.0]])
def test_capacity_diagnostics_preserve_real_orders(monkeypatch, multipliers):
    from types import SimpleNamespace

    from factor_kernel.portfolio import interface
    from factor_kernel.portfolio.metrics import compute_no_adv_diagnostics

    fills = pd.DataFrame(
        {
            "execution_date": ["2024-01-02"] * 3 + ["2024-01-03"],
            "instrument": ["AAA", "BBB", "AAA", "CCC"],
            "status": ["no_adv_data"] * 4,
            "fill_notional": [0.0] * 4,
        }
    )
    monkeypatch.setattr(
        interface,
        "run_portfolio_backtest_e2e",
        lambda inp: SimpleNamespace(
            fills=fills, portfolio_curve=pd.DataFrame(), account=pd.DataFrame(), metrics={}
        ),
    )
    inp = build_portfolio_backtest_input(
        prediction_df=pd.DataFrame(),
        execution_panel_df=pd.DataFrame(),
        backtest_cfg={"construction": {"top_k": 1}},
        metric_names=None,
    )
    summary, grid = run_capital_sensitivity_analysis(inp, multipliers)
    assert summary.missing_adv_count == 4
    assert summary.no_adv_diagnostics == compute_no_adv_diagnostics(fills)
    assert summary.no_adv_diagnostics["blocked_instrument_count"] == 3
    assert summary.no_adv_diagnostics["blocked_day_count"] == 2
    assert grid["missing_adv_count"].tolist() == [4] * len(multipliers)
    assert summary.diagnostics_capital_multiplier == 1.0
