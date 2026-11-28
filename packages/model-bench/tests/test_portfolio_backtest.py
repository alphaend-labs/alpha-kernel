import pandas as pd
import pytest
import yaml

from factor_kernel.portfolio.accounting import mark_holdings_to_qlib_bar_close
from factor_kernel.portfolio.construction import (
    build_qlib_topk_dropout_orders,
    build_rebalance_orders,
    score_signal_stability,
    select_rebalance_candidates,
)
from factor_kernel.portfolio.execution import execute_qlib_daily_orders
from factor_kernel.portfolio.execution_adapters import execute_pandas_daily_intents
from factor_kernel.portfolio.execution_schema import ExecutionPolicy
from factor_kernel.portfolio.interface import (
    build_portfolio_backtest_input,
    resolve_portfolio_v1_backtest_defaults,
    validate_portfolio_v1_eval_requirements,
)
from factor_kernel.portfolio.market import prepare_execution_panel
from factor_kernel.portfolio.signal import prepare_selection_signal
from model_bench.evaluation.config import resolve_eval_defaults, validate_eval_config
from model_bench.evaluation.evaluator import evaluate_all
from model_bench.evaluation.portfolio_backtest import run_portfolio_backtest
from repo_env import REPO_ROOT


def _prediction_frame(score_by_date: list[tuple[str, dict[str, float]]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "datetime": dt,
                "instrument": instrument,
                "split": "test",
                "horizon": "1d",
                "pred": pred,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            }
            for dt, scores in score_by_date
            for instrument, pred in scores.items()
        ]
    )


def _execution_panel(
    close_by_date: list[tuple[str, dict[str, float]]],
    *,
    flags: dict[tuple[str, str], dict[str, object]] | None = None,
) -> pd.DataFrame:
    flag_map = flags or {}
    rows: list[dict[str, object]] = []
    for dt, closes in close_by_date:
        for instrument, close in closes.items():
            row: dict[str, object] = {
                "datetime": dt,
                "instrument": instrument,
                "open": close,
                "close": close,
                "volume": 1000.0,
                "amount": close * 1000.0,
            }
            row.update(flag_map.get((dt, instrument), {}))
            rows.append(row)
    return pd.DataFrame(rows)


def test_prepare_selection_signal_preserves_pred_and_breaks_ties_by_instrument() -> None:
    prediction_slice = pd.DataFrame(
        {
            "instrument": ["SZ000001", "SH600000", "SH600001", "SH600002"],
            "pred": [1.0, 1.0, 0.5, float("nan")],
        }
    )

    selected = prepare_selection_signal(
        prediction_slice,
        score_col="pred",
        tie_break="instrument_asc",
    )

    assert selected["pred"].tolist()[:3] == [1.0, 1.0, 0.5]
    assert pd.isna(selected["pred"].iloc[-1])
    assert selected.sort_values("selection_score", ascending=False)["instrument"].tolist() == [
        "SH600000",
        "SZ000001",
        "SH600001",
        "SH600002",
    ]
    assert selected.loc[selected["pred"].eq(1.0), "selection_tie_size"].tolist() == [2, 2]


def test_prepare_selection_signal_emits_rank_for_none_and_keeps_raw_score() -> None:
    prediction_slice = pd.DataFrame({"instrument": ["B", "A", "C"], "pred": [1.0, 1.0, 0.5]})

    selected = prepare_selection_signal(prediction_slice, score_col="pred", tie_break="none")

    # none keeps the raw score for construction but still emits the audit rank column.
    assert selected["selection_score"].tolist() == [1.0, 1.0, 0.5]
    assert "selection_rank" in selected.columns
    assert selected.set_index("instrument")["selection_rank"].to_dict() == {"A": 1, "B": 2, "C": 3}


def test_prepare_selection_signal_rejects_non_unique_index() -> None:
    prediction_slice = pd.DataFrame({"instrument": ["A", "B"], "pred": [1.0, 0.5]}, index=[0, 0])

    with pytest.raises(ValueError, match="unique index"):
        prepare_selection_signal(prediction_slice, score_col="pred", tie_break="instrument_asc")


def _two_signal_prediction_frame() -> pd.DataFrame:
    return _prediction_frame(
        [
            ("2024-01-01", {"AAA": 0.9, "BBB": 0.1}),
            ("2024-01-02", {"AAA": 0.2, "BBB": 0.8}),
        ]
    )


def _four_day_execution_panel(
    *,
    flags: dict[tuple[str, str], dict[str, object]] | None = None,
) -> pd.DataFrame:
    return _execution_panel(
        [
            ("2024-01-01", {"AAA": 10.0, "BBB": 20.0}),
            ("2024-01-02", {"AAA": 10.0, "BBB": 20.0}),
            ("2024-01-03", {"AAA": 12.0, "BBB": 18.0}),
            ("2024-01-04", {"AAA": 12.0, "BBB": 19.8}),
        ],
        flags=flags,
    )


def test_portfolio_backtest_exact_no_cost_accounting() -> None:
    result = run_portfolio_backtest(
        prediction_df=_two_signal_prediction_frame(),
        execution_panel_df=_four_day_execution_panel(),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    assert result.target_weights["instrument"].tolist() == ["AAA", "BBB"]
    assert result.target_weights["target_weight"].tolist() == [1.0, 1.0]
    assert result.target_weights["execution_date"].astype(str).tolist() == [
        "2024-01-02",
        "2024-01-03",
    ]

    first_fill = result.fills[result.fills["signal_date"].astype(str) == "2024-01-01"].iloc[0]
    assert first_fill["instrument"] == "AAA"
    assert first_fill["side"] == "buy"
    assert first_fill["status"] == "filled"
    assert float(first_fill["fill_notional"]) == pytest.approx(1.0)
    assert float(first_fill["fill_weight"]) == pytest.approx(1.0)
    assert float(first_fill["total_cost"]) == pytest.approx(0.0)

    second_fills = result.fills[result.fills["signal_date"].astype(str) == "2024-01-02"]
    fill_by_instrument = second_fills.set_index("instrument")
    assert fill_by_instrument.loc["AAA", "side"] == "sell"
    assert fill_by_instrument.loc["BBB", "side"] == "buy"
    assert float(fill_by_instrument.loc["AAA", "fill_notional"]) == pytest.approx(-1.2)
    assert float(fill_by_instrument.loc["BBB", "fill_notional"]) == pytest.approx(1.0)

    first_account = result.account.iloc[0]
    assert float(first_account["nav_before"]) == pytest.approx(1.0)
    assert float(first_account["gross_nav_end"]) == pytest.approx(1.0)
    assert float(first_account["nav_end"]) == pytest.approx(1.0)
    assert float(first_account["cash_end"]) == pytest.approx(0.0)
    assert float(first_account["gross_return"]) == pytest.approx(0.0)
    assert float(first_account["top_return"]) == pytest.approx(0.0)
    assert float(first_account["benchmark_return"]) == pytest.approx(0.0)
    assert float(first_account["top_excess_return"]) == pytest.approx(0.0)
    assert float(first_account["top_turnover"]) == pytest.approx(1.0)

    second_account = result.account.iloc[1]
    assert float(second_account["nav_before"]) == pytest.approx(1.0)
    assert float(second_account["gross_nav_end"]) == pytest.approx(1.2)
    assert float(second_account["nav_end"]) == pytest.approx(1.2)
    assert float(second_account["top_turnover"]) == pytest.approx(2.2)
    assert float(second_account["top_return"]) == pytest.approx(0.2)
    assert float(second_account["benchmark_return"]) == pytest.approx(0.05)

    assert result.holdings["instrument"].tolist() == ["AAA", "BBB"]
    assert result.holdings["realized_return"].tolist() == pytest.approx([0.0, 0.0])
    assert result.holdings["end_notional"].tolist() == pytest.approx([1.0, 1.0])
    assert result.holdings["end_weight"].tolist() == pytest.approx([1.0, 1.0 / 1.2])

    final_curve = result.portfolio_curve.iloc[-1]
    assert float(final_curve["cumulative_top_return"]) == pytest.approx(0.2)
    assert float(final_curve["cumulative_benchmark_return"]) == pytest.approx(0.05)
    assert float(final_curve["cumulative_top_excess_return"]) == pytest.approx(0.15)


def test_portfolio_backtest_exact_cost_accounting() -> None:
    cost_rate = 15.0 / 10000.0
    first_buy_notional = 1.0 / (1.0 + cost_rate)
    first_cost = first_buy_notional * cost_rate
    first_gross_nav = 1.0
    first_nav_end = first_buy_notional
    second_sell_notional = first_nav_end * (1.2)
    second_sell_cost = second_sell_notional * cost_rate
    second_cash_after_sells = second_sell_notional - second_sell_cost
    second_buy_notional = first_nav_end
    second_cash_end = second_cash_after_sells - second_buy_notional * (1.0 + cost_rate)
    second_buy_cost = second_buy_notional * cost_rate
    second_gross_nav = second_sell_notional
    second_nav_end = second_buy_notional + second_cash_end

    result = run_portfolio_backtest(
        prediction_df=_two_signal_prediction_frame(),
        execution_panel_df=_four_day_execution_panel(),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=10.0,
        slippage_bps=5.0,
        initial_cash=1.0,
    )

    first_fill = result.fills[result.fills["signal_date"].astype(str) == "2024-01-01"].iloc[0]
    assert first_fill["status"] == "cash_limited_partial"
    assert float(first_fill["fill_notional"]) == pytest.approx(first_buy_notional)
    assert float(first_fill["commission_cost"]) == pytest.approx(first_cost * 10.0 / 15.0)
    assert float(first_fill["slippage_cost"]) == pytest.approx(first_cost * 5.0 / 15.0)
    assert float(first_fill["total_cost"]) == pytest.approx(first_cost)

    first_account = result.account.iloc[0]
    assert float(first_account["gross_nav_end"]) == pytest.approx(first_gross_nav)
    assert float(first_account["nav_end"]) == pytest.approx(first_nav_end)
    assert float(first_account["cash_end"]) == pytest.approx(0.0, abs=1.0e-10)
    assert float(first_account["cash_end"]) >= 0.0
    assert float(first_account["gross_return"]) == pytest.approx(first_gross_nav - 1.0)
    assert float(first_account["top_return"]) == pytest.approx(first_nav_end - 1.0)
    assert float(first_account["trading_cost"]) == pytest.approx(first_cost)
    assert float(first_account["cost_drag"]) == pytest.approx(first_cost)

    second_fills = result.fills[result.fills["signal_date"].astype(str) == "2024-01-02"]
    fill_by_instrument = second_fills.set_index("instrument")
    assert fill_by_instrument.loc["AAA", "status"] == "filled"
    assert fill_by_instrument.loc["BBB", "status"] == "filled"
    assert float(fill_by_instrument.loc["AAA", "fill_notional"]) == pytest.approx(
        -second_sell_notional
    )
    assert float(fill_by_instrument.loc["BBB", "fill_notional"]) == pytest.approx(
        second_buy_notional
    )
    assert second_fills["total_cost"].sum() == pytest.approx(second_sell_cost + second_buy_cost)

    second_account = result.account.iloc[1]
    assert float(second_account["gross_nav_end"]) == pytest.approx(second_gross_nav)
    assert float(second_account["nav_end"]) == pytest.approx(second_nav_end)
    assert float(second_account["cash_end"]) == pytest.approx(second_cash_end)
    assert float(second_account["cash_end"]) >= 0.0
    assert float(second_account["trading_cost"]) == pytest.approx(
        second_sell_cost + second_buy_cost
    )
    assert float(second_account["gross_return"]) == pytest.approx(
        second_gross_nav / first_nav_end - 1.0
    )
    assert float(second_account["top_return"]) == pytest.approx(
        second_nav_end / first_nav_end - 1.0
    )
    assert float(second_account["cost_drag"]) == pytest.approx(
        (second_sell_cost + second_buy_cost) / first_nav_end
    )
    assert result.holdings["end_weight"].tolist() == pytest.approx(
        [1.0, second_buy_notional / second_nav_end]
    )


def test_buy_order_is_cancelled_when_cash_cannot_cover_min_cost() -> None:
    result = run_portfolio_backtest(
        prediction_df=_two_signal_prediction_frame(),
        execution_panel_df=_four_day_execution_panel(),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        min_cost=5.0,
        initial_cash=1.0,
    )

    first_fill = result.fills[result.fills["signal_date"].astype(str) == "2024-01-01"].iloc[0]
    assert first_fill["side"] == "buy"
    assert first_fill["status"] == "cash_limited"
    assert float(first_fill["fill_notional"]) == pytest.approx(0.0)
    assert float(first_fill["fill_weight"]) == pytest.approx(0.0)
    assert float(first_fill["total_cost"]) == pytest.approx(0.0)

    first_account = result.account.iloc[0]
    assert float(first_account["nav_before"]) == pytest.approx(1.0)
    assert float(first_account["cash_end"]) == pytest.approx(1.0)
    assert float(first_account["gross_exposure_end"]) == pytest.approx(0.0)
    assert float(first_account["nav_end"]) == pytest.approx(1.0)
    assert float(first_account["top_turnover"]) == pytest.approx(0.0)
    assert result.holdings.empty


def test_buy_cash_limit_is_applied_sequentially_with_min_cost() -> None:
    result = run_portfolio_backtest(
        prediction_df=_two_signal_prediction_frame(),
        execution_panel_df=_four_day_execution_panel(),
        horizon="1d",
        top_k=2,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        min_cost=5.0,
        initial_cash=12.0,
    )

    first_fills = result.fills[result.fills["signal_date"].astype(str) == "2024-01-01"]
    fill_by_instrument = first_fills.set_index("instrument")
    assert fill_by_instrument.loc["AAA", "status"] == "filled"
    assert fill_by_instrument.loc["BBB", "status"] == "cash_limited"
    assert float(fill_by_instrument.loc["AAA", "fill_notional"]) == pytest.approx(6.0)
    assert float(fill_by_instrument.loc["AAA", "total_cost"]) == pytest.approx(5.0)
    assert float(fill_by_instrument.loc["BBB", "fill_notional"]) == pytest.approx(0.0)
    assert float(fill_by_instrument.loc["BBB", "total_cost"]) == pytest.approx(0.0)

    first_account = result.account.iloc[0]
    assert float(first_account["cash_end"]) == pytest.approx(1.0)
    assert float(first_account["gross_exposure_end"]) == pytest.approx(6.0)
    assert float(first_account["nav_end"]) == pytest.approx(7.0)
    assert float(first_account["top_turnover"]) == pytest.approx(0.5)


def test_sell_order_is_cancelled_when_proceeds_cannot_cover_min_cost() -> None:
    result = run_portfolio_backtest(
        prediction_df=_two_signal_prediction_frame(),
        execution_panel_df=_execution_panel(
            [
                ("2024-01-01", {"AAA": 10.0, "BBB": 20.0}),
                ("2024-01-02", {"AAA": 10.0, "BBB": 20.0}),
                ("2024-01-03", {"AAA": 1.0, "BBB": 20.0}),
                ("2024-01-04", {"AAA": 1.0, "BBB": 20.0}),
            ]
        ),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        min_cost=5.0,
        initial_cash=5.5,
    )

    first_fill = result.fills[result.fills["signal_date"].astype(str) == "2024-01-01"].iloc[0]
    assert first_fill["status"] == "cash_limited_partial"
    assert float(first_fill["fill_notional"]) == pytest.approx(0.5)
    assert float(first_fill["total_cost"]) == pytest.approx(5.0)
    assert float(result.account.iloc[0]["nav_end"]) == pytest.approx(0.5)

    second_fills = result.fills[result.fills["signal_date"].astype(str) == "2024-01-02"]
    fill_by_instrument = second_fills.set_index("instrument")
    assert fill_by_instrument.loc["AAA", "side"] == "sell"
    assert fill_by_instrument.loc["AAA", "status"] == "cash_limited"
    assert float(fill_by_instrument.loc["AAA", "fill_notional"]) == pytest.approx(0.0)
    assert float(fill_by_instrument.loc["AAA", "total_cost"]) == pytest.approx(0.0)
    assert fill_by_instrument.loc["BBB", "side"] == "buy"
    assert fill_by_instrument.loc["BBB", "status"] == "cash_limited"
    assert float(fill_by_instrument.loc["BBB", "fill_notional"]) == pytest.approx(0.0)

    second_account = result.account.iloc[1]
    assert float(second_account["cash_end"]) == pytest.approx(0.0)
    assert float(second_account["gross_exposure_end"]) == pytest.approx(0.05)
    assert float(second_account["nav_end"]) == pytest.approx(0.05)
    assert float(second_account["top_turnover"]) == pytest.approx(0.0)


def test_sell_fill_is_clipped_to_current_position_notional() -> None:
    orders = pd.DataFrame(
        [
            {
                "signal_date": pd.Timestamp("2024-01-01"),
                "execution_date": pd.Timestamp("2024-01-02"),
                "instrument": "AAA",
                "prev_weight": 1.0,
                "target_weight": 0.0,
                "delta_weight": -2.0,
                "prev_notional": 3.0,
                "target_notional": 0.0,
                "delta_notional": -6.0,
                "side": "sell",
            }
        ]
    )
    market = _execution_panel([("2024-01-02", {"AAA": 10.0})])
    market["is_suspended_flag"] = False
    market["is_limit_up_flag"] = False
    market["is_limit_down_flag"] = False

    current = pd.DataFrame([{"instrument": "AAA", "current_notional": 3.0}])

    res = execute_pandas_daily_intents(
        orders_df=orders,
        execution_market_df=market,
        current_holdings_df=current,
        cash_before=0.0,
        nav=3.0,
        entry_price_col="close",
        policy=ExecutionPolicy(commission_bps=0.0, slippage_bps=0.0),
    )

    fill = res.fills.iloc[0]
    assert fill["status"] == "filled"
    assert float(fill["fill_notional"]) == pytest.approx(-3.0)
    assert float(fill["fill_weight"]) == pytest.approx(-1.0)


def test_coordinator_enforces_position_limits_against_naked_shorting() -> None:
    orders = pd.DataFrame(
        [
            {
                "signal_date": pd.Timestamp("2024-01-01"),
                "execution_date": pd.Timestamp("2024-01-02"),
                "instrument": "AAA",
                "prev_weight": 1.0,
                "target_weight": 0.0,
                "delta_weight": -2.0,
                "prev_notional": 3.0,
                "target_notional": 0.0,
                "delta_notional": -6.0,
                "side": "sell",
            }
        ]
    )
    market = _execution_panel([("2024-01-02", {"AAA": 10.0})])
    market["is_suspended_flag"] = False
    market["is_limit_up_flag"] = False
    market["is_limit_down_flag"] = False
    current = pd.DataFrame([{"instrument": "AAA", "current_notional": 0.0}])

    res = execute_pandas_daily_intents(
        orders_df=orders,
        execution_market_df=market,
        current_holdings_df=current,
        cash_before=0.0,
        nav=3.0,
        entry_price_col="close",
        policy=ExecutionPolicy(commission_bps=0.0, slippage_bps=0.0),
    )

    fill = res.fills.iloc[0]
    assert fill["status"] == "position_limited"
    assert float(fill["fill_notional"]) == pytest.approx(0.0)
    assert float(fill["fill_weight"]) == pytest.approx(0.0)


def test_qlib_all_trade_limit_gate_blocks_both_order_directions() -> None:
    orders = pd.DataFrame(
        [
            {
                "signal_date": pd.Timestamp("2024-01-01"),
                "execution_date": pd.Timestamp("2024-01-02"),
                "instrument": instrument,
                "prev_weight": 1.0 if side == "sell" else 0.0,
                "target_weight": 0.0 if side == "sell" else 1.0,
                "delta_weight": -1.0 if side == "sell" else 1.0,
                "prev_notional": 1.0 if side == "sell" else 0.0,
                "target_notional": 0.0 if side == "sell" else 1.0,
                "delta_notional": -1.0 if side == "sell" else 1.0,
                "side": side,
            }
            for instrument, side in [
                ("LIMIT_UP_BUY", "buy"),
                ("LIMIT_UP_SELL", "sell"),
                ("LIMIT_DOWN_BUY", "buy"),
                ("LIMIT_DOWN_SELL", "sell"),
            ]
        ]
    )
    market = pd.DataFrame(
        [
            {
                "instrument": instrument,
                "close": 10.0,
                "is_suspended_flag": False,
                "is_limit_up_flag": "UP" in instrument,
                "is_limit_down_flag": "DOWN" in instrument,
            }
            for instrument in orders["instrument"]
        ]
    )
    current = pd.DataFrame(
        [
            {"instrument": "LIMIT_UP_SELL", "current_notional": 1.0},
            {"instrument": "LIMIT_DOWN_SELL", "current_notional": 1.0},
        ]
    )

    res = execute_pandas_daily_intents(
        orders_df=orders,
        execution_market_df=market,
        current_holdings_df=current,
        cash_before=10.0,
        nav=12.0,
        entry_price_col="close",
        policy=ExecutionPolicy(
            commission_bps=0.0,
            slippage_bps=0.0,
            limit_trade_mode="all_trades",
        ),
    )
    fills = res.fills.set_index("instrument")

    assert fills["status"].to_dict() == {
        "LIMIT_UP_BUY": "blocked_limit_up",
        "LIMIT_UP_SELL": "blocked_limit_up",
        "LIMIT_DOWN_BUY": "blocked_limit_down",
        "LIMIT_DOWN_SELL": "blocked_limit_down",
    }
    assert fills["fill_notional"].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0])


def test_portfolio_backtest_supports_asymmetric_buy_sell_costs() -> None:
    buy_rate = 5.0 / 10000.0
    sell_rate = 15.0 / 10000.0
    first_buy_notional = 1.0 / (1.0 + buy_rate)
    first_buy_cost = first_buy_notional * buy_rate
    second_sell_notional = first_buy_notional
    second_sell_cost = second_sell_notional * sell_rate
    second_available_cash = second_sell_notional - second_sell_cost
    second_buy_notional = second_available_cash / (1.0 + buy_rate)
    second_buy_cost = second_buy_notional * buy_rate

    result = run_portfolio_backtest(
        prediction_df=_two_signal_prediction_frame(),
        execution_panel_df=_execution_panel(
            [
                ("2024-01-01", {"AAA": 10.0, "BBB": 20.0}),
                ("2024-01-02", {"AAA": 10.0, "BBB": 20.0}),
                ("2024-01-03", {"AAA": 10.0, "BBB": 20.0}),
                ("2024-01-04", {"AAA": 10.0, "BBB": 20.0}),
            ]
        ),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        buy_cost_bps=5.0,
        sell_cost_bps=15.0,
        initial_cash=1.0,
    )

    first_fill = result.fills[result.fills["signal_date"].astype(str) == "2024-01-01"].iloc[0]
    assert first_fill["side"] == "buy"
    assert first_fill["status"] == "cash_limited_partial"
    assert float(first_fill["fill_notional"]) == pytest.approx(first_buy_notional)
    assert float(first_fill["cost_bps"]) == pytest.approx(5.0)
    assert float(first_fill["total_cost"]) == pytest.approx(first_buy_cost)

    second_fills = result.fills[result.fills["signal_date"].astype(str) == "2024-01-02"]
    second_by_instrument = second_fills.set_index("instrument")
    assert second_by_instrument.loc["AAA", "side"] == "sell"
    assert second_by_instrument.loc["BBB", "side"] == "buy"
    assert float(second_by_instrument.loc["AAA", "cost_bps"]) == pytest.approx(15.0)
    assert float(second_by_instrument.loc["BBB", "cost_bps"]) == pytest.approx(5.0)
    assert float(second_by_instrument.loc["AAA", "fill_notional"]) == pytest.approx(
        -second_sell_notional
    )
    assert float(second_by_instrument.loc["BBB", "fill_notional"]) == pytest.approx(
        second_buy_notional
    )
    assert float(second_by_instrument.loc["AAA", "total_cost"]) == pytest.approx(second_sell_cost)
    assert float(second_by_instrument.loc["BBB", "total_cost"]) == pytest.approx(second_buy_cost)

    assert result.account["trading_cost"].tolist() == pytest.approx(
        [first_buy_cost, second_sell_cost + second_buy_cost]
    )
    assert result.account["cash_end"].tolist() == pytest.approx([0.0, 0.0], abs=1.0e-12)
    assert result.account["nav_end"].tolist() == pytest.approx(
        [first_buy_notional, second_buy_notional]
    )
    assert result.portfolio_curve["cumulative_top_return"].iloc[-1] == pytest.approx(
        second_buy_notional - 1.0
    )


def test_portfolio_backtest_applies_min_cost_only_to_filled_orders() -> None:
    result = run_portfolio_backtest(
        prediction_df=_prediction_frame([("2024-01-01", {"AAA": 1.0})]),
        execution_panel_df=_execution_panel(
            [
                ("2024-01-01", {"AAA": 10.0}),
                ("2024-01-02", {"AAA": 10.0}),
                ("2024-01-03", {"AAA": 11.0}),
            ]
        ),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        buy_cost_bps=5.0,
        sell_cost_bps=15.0,
        min_cost=0.01,
        initial_cash=1.0,
    )

    fill = result.fills.iloc[0]
    assert fill["status"] == "cash_limited_partial"
    assert float(fill["fill_notional"]) == pytest.approx(0.99)
    assert float(fill["cost_bps"]) == pytest.approx(5.0)
    assert float(fill["commission_cost"]) == pytest.approx(0.01)
    assert float(fill["slippage_cost"]) == pytest.approx(0.0)
    assert float(fill["total_cost"]) == pytest.approx(0.01)

    account = result.account.iloc[0]
    assert float(account["cash_end"]) == pytest.approx(0.0, abs=1.0e-12)
    assert float(account["gross_nav_end"]) == pytest.approx(1.0)
    assert float(account["nav_end"]) == pytest.approx(0.99)
    assert float(account["top_return"]) == pytest.approx(-0.01)
    assert float(account["cost_drag"]) == pytest.approx(0.01)


def test_portfolio_backtest_uses_external_benchmark_returns() -> None:
    result = run_portfolio_backtest(
        prediction_df=_two_signal_prediction_frame(),
        execution_panel_df=_four_day_execution_panel(),
        benchmark_panel_df=pd.DataFrame(
            [
                {"datetime": "2024-01-02", "benchmark_return": -0.03},
                {"datetime": "2024-01-03", "benchmark_return": 0.07},
            ]
        ),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    assert result.account["benchmark_return"].tolist() == pytest.approx([-0.03, 0.07])
    assert result.account["top_excess_return"].tolist() == pytest.approx([0.03, 0.13])
    assert result.portfolio_curve["cumulative_benchmark_return"].iloc[-1] == pytest.approx(
        0.97 * 1.07 - 1.0
    )
    assert result.portfolio_curve["cumulative_top_excess_return"].iloc[-1] == pytest.approx(0.16)


def test_portfolio_backtest_computes_external_benchmark_from_prices() -> None:
    result = run_portfolio_backtest(
        prediction_df=_prediction_frame([("2024-01-01", {"AAA": 1.0})]),
        execution_panel_df=_execution_panel(
            [
                ("2024-01-01", {"AAA": 10.0}),
                ("2024-01-02", {"AAA": 10.0}),
                ("2024-01-03", {"AAA": 11.0}),
            ]
        ),
        benchmark_panel_df=pd.DataFrame(
            [
                {"datetime": "2024-01-01", "instrument": "SH000300", "open": 100.0, "close": 100.0},
                {"datetime": "2024-01-02", "instrument": "SH000300", "open": 200.0, "close": 100.0},
                {"datetime": "2024-01-03", "instrument": "SH000300", "open": 300.0, "close": 240.0},
            ]
        ),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="open",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    assert result.account["execution_date"].astype(str).tolist() == ["2024-01-02"]
    assert result.account["benchmark_return"].tolist() == pytest.approx([0.0])


def test_portfolio_eval_passes_external_benchmark_panel() -> None:
    resolved = resolve_eval_defaults(
        {
            "eval": {
                "enabled": True,
                "load_feature_panel": True,
                "metrics": {"error": [], "factor": [], "backtest": ["top_annualized_return"]},
                "backtest": {
                    "enabled": True,
                    "engine": "portfolio_v1",
                    "horizon": "1d",
                    "construction": {"method": "topk", "top_k": 1},
                    "execution": {
                        "trade_delay": 1,
                        "entry_price": "close",
                        "missing_return_policy": "raise",
                    },
                    "costs": {"commission_bps": 0.0, "slippage_bps": 0.0},
                    "account": {"initial_cash": 1.0},
                },
            }
        }
    )
    results = evaluate_all(
        prediction_frames={"test": _two_signal_prediction_frame()},
        eval_config=resolved["eval"],
        feature_panel_df=_four_day_execution_panel(),
        benchmark_panel_df=pd.DataFrame(
            [
                {"datetime": "2024-01-02", "benchmark_return": -0.03},
                {"datetime": "2024-01-03", "benchmark_return": 0.07},
            ]
        ),
    )

    account = results["account_frames"]["test"]
    assert account["benchmark_return"].tolist() == pytest.approx([-0.03, 0.07])
    assert account["top_excess_return"].tolist() == pytest.approx([0.03, 0.13])
    assert set(results["qlib_compatible_metrics"]) == {"test"}
    assert results["qlib_compatible_metrics"]["test"]["metadata"]["mode"] == "sum"


def test_eval_qlib_compatible_metrics_are_absent_for_non_portfolio_backtests() -> None:
    resolved = resolve_eval_defaults(
        {
            "eval": {
                "enabled": True,
                "metrics": {"error": [], "factor": [], "backtest": []},
                "backtest": {"enabled": False},
            }
        }
    )

    results = evaluate_all(
        prediction_frames={"test": _two_signal_prediction_frame()},
        eval_config=resolved["eval"],
    )

    assert results["qlib_compatible_metrics"] == {}


def test_qlib_daily_accounting_computes_external_benchmark_as_close_to_close_return() -> None:
    result = run_portfolio_backtest(
        prediction_df=_prediction_frame([("2024-01-01", {"AAA": 1.0})]),
        execution_panel_df=_execution_panel(
            [
                ("2024-01-01", {"AAA": 10.0}),
                ("2024-01-02", {"AAA": 10.0}),
                ("2024-01-03", {"AAA": 10.0}),
            ]
        ),
        benchmark_panel_df=pd.DataFrame(
            [
                {"datetime": "2024-01-01", "instrument": "SH000300", "open": 100.0, "close": 100.0},
                {"datetime": "2024-01-02", "instrument": "SH000300", "open": 200.0, "close": 220.0},
                {"datetime": "2024-01-03", "instrument": "SH000300", "open": 300.0, "close": 600.0},
            ]
        ),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="open",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    assert result.account["execution_date"].astype(str).tolist() == ["2024-01-02"]
    assert result.account["benchmark_return"].tolist() == pytest.approx([1.2])


def test_qlib_daily_accounting_computes_fallback_benchmark_as_close_to_close_return() -> None:
    result = run_portfolio_backtest(
        prediction_df=_prediction_frame([("2024-01-01", {"AAA": 1.0})]),
        execution_panel_df=_execution_panel(
            [
                ("2024-01-01", {"AAA": 10.0}),
                ("2024-01-02", {"AAA": 12.0}),
                ("2024-01-03", {"AAA": 12.0}),
            ],
            flags={("2024-01-02", "AAA"): {"open": 6.0}},
        ),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="open",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    assert result.account["execution_date"].astype(str).tolist() == ["2024-01-02"]
    assert result.account["benchmark_return"].tolist() == pytest.approx([0.2])


def test_portfolio_backtest_marks_to_market_on_dates_without_signals() -> None:
    prediction_df = _prediction_frame(
        [
            ("2024-01-01", {"AAA": 0.9, "BBB": 0.1}),
            ("2024-01-03", {"AAA": 0.9, "BBB": 0.1}),
        ]
    )
    execution_panel_df = _execution_panel(
        [
            ("2024-01-01", {"AAA": 10.0, "BBB": 20.0}),
            ("2024-01-02", {"AAA": 10.0, "BBB": 20.0}),
            ("2024-01-03", {"AAA": 12.0, "BBB": 20.0}),
            ("2024-01-04", {"AAA": 18.0, "BBB": 20.0}),
            ("2024-01-05", {"AAA": 18.0, "BBB": 20.0}),
        ]
    )

    result = run_portfolio_backtest(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel_df,
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    assert result.account["signal_date"].astype(str).tolist() == [
        "2024-01-01",
        "2024-01-02",
        "2024-01-03",
    ]
    assert result.account["execution_date"].astype(str).tolist() == [
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
    ]
    assert result.account["top_return"].tolist() == pytest.approx([0.0, 0.2, 0.5])
    assert result.account["top_turnover"].tolist() == pytest.approx([1.0, 0.0, 0.5])
    assert result.account["nav_end"].tolist() == pytest.approx([1.0, 1.2, 1.8])
    no_signal_holdings = result.holdings[result.holdings["signal_date"].astype(str) == "2024-01-02"]
    assert no_signal_holdings["instrument"].tolist() == ["AAA"]
    assert no_signal_holdings["realized_return"].tolist() == pytest.approx([0.0])
    assert no_signal_holdings["end_notional"].tolist() == pytest.approx([1.2])
    assert "2024-01-02" not in set(result.target_weights["signal_date"].astype(str))
    assert "2024-01-02" not in set(result.orders["signal_date"].astype(str))
    assert "2024-01-02" not in set(result.fills["signal_date"].astype(str))


def test_portfolio_backtest_does_not_mark_post_signal_lookahead_dates() -> None:
    result = run_portfolio_backtest(
        prediction_df=_prediction_frame([("2024-01-01", {"AAA": 1.0})]),
        execution_panel_df=_execution_panel(
            [
                ("2024-01-01", {"AAA": 10.0}),
                ("2024-01-02", {"AAA": 10.0}),
                ("2024-01-03", {"AAA": 11.0}),
                ("2024-01-04", {"AAA": 12.0}),
            ]
        ),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    assert result.account["signal_date"].astype(str).tolist() == ["2024-01-01"]
    assert result.account["execution_date"].astype(str).tolist() == ["2024-01-02"]
    assert result.account["return_end_date"].astype(str).tolist() == ["2024-01-02"]
    assert result.account["top_return"].tolist() == pytest.approx([0.0])


def test_portfolio_backtest_rebalance_frequency_counts_signal_dates_only() -> None:
    prediction_df = _prediction_frame(
        [
            ("2024-01-01", {"AAA": 0.9, "BBB": 0.1}),
            ("2024-01-03", {"AAA": 0.1, "BBB": 0.9}),
        ]
    )
    execution_panel_df = _execution_panel(
        [
            ("2024-01-01", {"AAA": 10.0, "BBB": 20.0}),
            ("2024-01-02", {"AAA": 10.0, "BBB": 20.0}),
            ("2024-01-03", {"AAA": 12.0, "BBB": 20.0}),
            ("2024-01-04", {"AAA": 18.0, "BBB": 20.0}),
            ("2024-01-05", {"AAA": 18.0, "BBB": 20.0}),
        ]
    )

    result = run_portfolio_backtest(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel_df,
        horizon="1d",
        top_k=1,
        rebalance_every_n_days=2,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    assert result.account["signal_date"].astype(str).tolist() == [
        "2024-01-01",
        "2024-01-02",
        "2024-01-03",
    ]
    assert result.account["top_return"].tolist() == pytest.approx([0.0, 0.2, 0.5])
    assert result.account["top_turnover"].tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert result.target_weights["signal_date"].astype(str).tolist() == ["2024-01-01"]
    assert result.target_weights["instrument"].tolist() == ["AAA"]
    assert result.orders["signal_date"].astype(str).tolist() == ["2024-01-01"]
    assert result.fills["signal_date"].astype(str).tolist() == ["2024-01-01"]
    final_holdings = result.holdings[result.holdings["signal_date"].astype(str) == "2024-01-03"]
    assert final_holdings["instrument"].tolist() == ["AAA"]
    assert final_holdings["end_notional"].tolist() == pytest.approx([1.8])


def test_qlib_daily_accounting_marks_open_deal_to_same_day_close() -> None:
    result = run_portfolio_backtest(
        prediction_df=_prediction_frame([("2024-01-01", {"AAA": 1.0})]),
        execution_panel_df=_execution_panel(
            [
                ("2024-01-01", {"AAA": 10.0}),
                ("2024-01-02", {"AAA": 10.0}),
                ("2024-01-03", {"AAA": 10.0}),
            ]
        ).assign(
            open=lambda df: df["datetime"].map(
                {"2024-01-01": 10.0, "2024-01-02": 10.0, "2024-01-03": 100.0}
            ),
            close=lambda df: df["datetime"].map(
                {"2024-01-01": 10.0, "2024-01-02": 12.0, "2024-01-03": 120.0}
            ),
        ),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="open",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    account = result.account.iloc[0]
    assert account["execution_date"] == pd.Timestamp("2024-01-02")
    assert account["return_end_date"] == pd.Timestamp("2024-01-02")
    assert float(account["gross_nav_end"]) == pytest.approx(1.2)
    assert float(account["nav_end"]) == pytest.approx(1.2)
    assert float(account["top_return"]) == pytest.approx(0.2)
    assert result.holdings["end_notional"].tolist() == pytest.approx([1.2])
    assert result.holdings["realized_return"].tolist() == pytest.approx([0.2])


def test_qlib_daily_accounting_marks_existing_holdings_once_per_bar() -> None:
    result = run_portfolio_backtest(
        prediction_df=_prediction_frame(
            [
                ("2024-01-01", {"AAA": 1.0}),
                ("2024-01-02", {"AAA": 1.0}),
            ]
        ),
        execution_panel_df=_execution_panel(
            [
                ("2024-01-01", {"AAA": 10.0}),
                ("2024-01-02", {"AAA": 10.0}),
                ("2024-01-03", {"AAA": 10.0}),
                ("2024-01-04", {"AAA": 10.0}),
            ]
        ).assign(
            open=lambda df: df["datetime"].map(
                {
                    "2024-01-01": 10.0,
                    "2024-01-02": 10.0,
                    "2024-01-03": 12.0,
                    "2024-01-04": 100.0,
                }
            ),
            close=lambda df: df["datetime"].map(
                {
                    "2024-01-01": 10.0,
                    "2024-01-02": 12.0,
                    "2024-01-03": 14.4,
                    "2024-01-04": 120.0,
                }
            ),
        ),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="open",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    assert result.account["execution_date"].astype(str).tolist() == [
        "2024-01-02",
        "2024-01-03",
    ]
    assert result.account["return_end_date"].astype(str).tolist() == [
        "2024-01-02",
        "2024-01-03",
    ]
    assert result.account["top_return"].tolist() == pytest.approx([0.2, 0.2])
    assert result.account["nav_end"].tolist() == pytest.approx([1.2, 1.44])


def test_qlib_daily_accounting_does_not_double_count_sell_fill() -> None:
    holdings = pd.DataFrame([{"instrument": "AAA", "post_trade_notional": 4.0}])
    fills = pd.DataFrame(
        [
            {
                "instrument": "AAA",
                "fill_notional": -6.0,
                "fill_price": 10.0,
            }
        ]
    )
    market = pd.DataFrame(
        [
            {
                "instrument": "AAA",
                "open": 10.0,
                "close": 11.0,
                "previous_close": 10.0,
                "bar_return_open_1d": 0.1,
            }
        ]
    )

    marked = mark_holdings_to_qlib_bar_close(
        holdings_df=holdings,
        fills_df=fills,
        execution_market_df=market,
        entry_price_col="open",
    )

    assert float(marked.loc[0, "end_notional"]) == pytest.approx(4.4)
    assert float(marked.loc[0, "realized_return"]) == pytest.approx(0.1)


def test_qlib_daily_accounting_marks_held_stock_when_open_is_missing() -> None:
    """Qlib marks an existing position from close even when it cannot trade at open."""
    marked = mark_holdings_to_qlib_bar_close(
        holdings_df=pd.DataFrame([{"instrument": "AAA", "post_trade_notional": 10.0}]),
        fills_df=pd.DataFrame(
            [{"instrument": "AAA", "fill_notional": 0.0, "fill_price": float("nan")}]
        ),
        execution_market_df=pd.DataFrame(
            [
                {
                    "instrument": "AAA",
                    "open": float("nan"),
                    "close": 12.0,
                    "previous_close": 10.0,
                }
            ]
        ),
        entry_price_col="open",
        previous_mark_price=pd.Series({"AAA": 10.0}),
    )

    assert float(marked.loc[0, "end_notional"]) == pytest.approx(12.0)
    assert float(marked.loc[0, "mark_price"]) == pytest.approx(12.0)
    assert bool(marked.loc[0, "missing_return"]) is False


def test_qlib_daily_blocked_sell_marks_from_last_valid_close_after_missing_bar() -> None:
    panel = pd.DataFrame(
        [
            {
                "datetime": dt,
                "instrument": instrument,
                "open": open_price,
                "close": close_price,
                "volume": 1000.0,
                "amount": 10000.0,
                "is_limit_up_flag": limit_up,
            }
            for dt, values in [
                ("2024-01-01", {"AAA": (10.0, 10.0, False), "BBB": (10.0, 10.0, False)}),
                ("2024-01-02", {"AAA": (10.0, 10.0, False), "BBB": (10.0, 10.0, False)}),
                (
                    "2024-01-03",
                    {"AAA": (float("nan"), float("nan"), False), "BBB": (10.0, 10.0, False)},
                ),
                ("2024-01-04", {"AAA": (20.0, 22.0, True), "BBB": (10.0, 10.0, False)}),
                ("2024-01-05", {"AAA": (22.0, 22.0, False), "BBB": (10.0, 10.0, False)}),
            ]
            for instrument, (open_price, close_price, limit_up) in values.items()
        ]
    )
    result = run_portfolio_backtest(
        prediction_df=_prediction_frame(
            [
                ("2024-01-01", {"AAA": 1.0, "BBB": 0.0}),
                ("2024-01-03", {"AAA": 0.0, "BBB": 1.0}),
            ]
        ),
        execution_panel_df=panel,
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="open",
        limit_trade_mode="all_trades",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    fills = result.fills.set_index(["execution_date", "instrument"])
    assert fills.loc[(pd.Timestamp("2024-01-04"), "AAA"), "status"] == "blocked_limit_up"
    suspended_bar = result.account.loc[
        result.account["execution_date"] == pd.Timestamp("2024-01-03")
    ].iloc[0]
    assert float(suspended_bar["nav_end"]) == pytest.approx(1.0)
    assert int(suspended_bar["missing_return_count"]) == 0
    marked_holding = result.holdings.loc[
        (result.holdings["execution_date"] == pd.Timestamp("2024-01-04"))
        & (result.holdings["instrument"] == "AAA")
    ].iloc[0]
    assert float(marked_holding["end_notional"]) == pytest.approx(2.2)
    assert float(marked_holding["realized_return"]) == pytest.approx(0.1)


def test_portfolio_backtest_raises_on_missing_held_return_by_default() -> None:
    prediction_df = _prediction_frame([("2024-01-01", {"AAA": 0.9, "BBB": 0.1})])
    execution_panel_df = _execution_panel(
        [
            ("2024-01-01", {"AAA": 10.0, "BBB": 20.0}),
            ("2024-01-02", {"AAA": float("nan"), "BBB": 20.0}),
            ("2024-01-03", {"BBB": 20.0}),
        ]
    )
    execution_panel_df.loc[execution_panel_df["instrument"].eq("AAA"), "open"] = 10.0

    with pytest.raises(ValueError, match="Missing qlib daily mark-to-market returns.*AAA"):
        run_portfolio_backtest(
            prediction_df=prediction_df,
            execution_panel_df=execution_panel_df,
            horizon="1d",
            top_k=1,
            trade_delay=1,
            entry_price="open",
            commission_bps=0.0,
            slippage_bps=0.0,
            initial_cash=1.0,
        )
    execution_panel_df.loc[execution_panel_df["instrument"].eq("AAA"), "open"] = 10.0


def test_portfolio_backtest_can_record_value_missing_close_in_zero_policy() -> None:
    prediction_df = _prediction_frame([("2024-01-01", {"AAA": 0.9, "BBB": 0.1})])
    execution_panel_df = _execution_panel(
        [
            ("2024-01-01", {"AAA": 10.0, "BBB": 20.0}),
            ("2024-01-02", {"AAA": float("nan"), "BBB": 20.0}),
            ("2024-01-03", {"BBB": 20.0}),
        ]
    )
    execution_panel_df.loc[execution_panel_df["instrument"].eq("AAA"), "open"] = 10.0

    result = run_portfolio_backtest(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel_df,
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="open",
        missing_return_policy="zero",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )
    execution_panel_df.loc[execution_panel_df["instrument"].eq("AAA"), "open"] = 10.0

    assert result.account["missing_return_count"].tolist() == [0]
    assert result.account["top_return"].tolist() == pytest.approx([0.0])
    assert result.holdings["missing_return"].tolist() == [False]
    assert result.holdings["realized_return"].tolist() == pytest.approx([0.0])
    assert result.diagnostics["top_missing_return_count"] == 0.0
    assert result.diagnostics["top_missing_return_periods"] == 0.0


def test_build_rebalance_orders_computes_exact_deltas_for_existing_holdings() -> None:
    current_holdings_df = pd.DataFrame(
        [
            {"instrument": "AAA", "current_notional": 0.6, "prev_weight": 0.6},
            {"instrument": "BBB", "current_notional": 0.4, "prev_weight": 0.4},
        ]
    )
    target_weights_df = pd.DataFrame(
        [
            {"instrument": "AAA", "target_weight": 0.5},
            {"instrument": "CCC", "target_weight": 0.5},
        ]
    )

    orders = build_rebalance_orders(
        current_holdings_df=current_holdings_df,
        target_weights_df=target_weights_df,
        signal_date=pd.Timestamp("2024-01-02"),
        execution_date=pd.Timestamp("2024-01-03"),
        nav=1.0,
    ).set_index("instrument")

    assert set(orders.index) == {"AAA", "BBB", "CCC"}
    assert orders.loc["AAA", "side"] == "sell"
    assert float(orders.loc["AAA", "prev_weight"]) == pytest.approx(0.6)
    assert float(orders.loc["AAA", "target_weight"]) == pytest.approx(0.5)
    assert float(orders.loc["AAA", "delta_notional"]) == pytest.approx(-0.1)
    assert orders.loc["BBB", "side"] == "sell"
    assert float(orders.loc["BBB", "target_weight"]) == pytest.approx(0.0)
    assert float(orders.loc["BBB", "delta_notional"]) == pytest.approx(-0.4)
    assert orders.loc["CCC", "side"] == "buy"
    assert float(orders.loc["CCC", "prev_weight"]) == pytest.approx(0.0)
    assert float(orders.loc["CCC", "target_weight"]) == pytest.approx(0.5)
    assert float(orders.loc["CCC", "delta_notional"]) == pytest.approx(0.5)


def test_blocked_buy_current_semantics_sell_old_position_and_hold_cash() -> None:
    result = run_portfolio_backtest(
        prediction_df=_two_signal_prediction_frame(),
        execution_panel_df=_four_day_execution_panel(
            flags={("2024-01-03", "BBB"): {"is_limit_up_flag": True}}
        ),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    second_fills = result.fills[result.fills["signal_date"].astype(str) == "2024-01-02"]
    fill_by_instrument = second_fills.set_index("instrument")
    assert fill_by_instrument.loc["AAA", "status"] == "filled"
    assert fill_by_instrument.loc["AAA", "side"] == "sell"
    assert float(fill_by_instrument.loc["AAA", "fill_notional"]) == pytest.approx(-1.2)
    assert fill_by_instrument.loc["BBB", "status"] == "blocked_limit_up"
    assert fill_by_instrument.loc["BBB", "side"] == "buy"
    assert float(fill_by_instrument.loc["BBB", "fill_notional"]) == pytest.approx(0.0)

    second_account = result.account.iloc[1]
    assert float(second_account["nav_before"]) == pytest.approx(1.0)
    assert float(second_account["cash_end"]) == pytest.approx(1.2)
    assert float(second_account["gross_exposure_end"]) == pytest.approx(0.0)
    assert float(second_account["nav_end"]) == pytest.approx(1.2)
    assert float(second_account["top_turnover"]) == pytest.approx(1.2)
    assert float(second_account["top_return"]) == pytest.approx(0.2)

    second_day_holdings = result.holdings[
        result.holdings["signal_date"].astype(str) == "2024-01-02"
    ]
    assert second_day_holdings.empty


def test_drop_st_filters_new_candidates_on_execution_date() -> None:
    result = run_portfolio_backtest(
        prediction_df=_prediction_frame(
            [
                ("2024-01-01", {"AAA": 0.9, "BBB": 0.8}),
            ]
        ),
        execution_panel_df=_four_day_execution_panel(
            flags={("2024-01-02", "AAA"): {"is_st_flag": True}}
        ),
        horizon="1d",
        top_k=1,
        drop_st=True,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    assert result.target_weights["instrument"].tolist() == ["BBB"]
    first_fill = result.fills.iloc[0]
    assert first_fill["instrument"] == "BBB"
    assert first_fill["side"] == "buy"
    assert first_fill["status"] == "filled"
    assert float(first_fill["fill_notional"]) == pytest.approx(1.0)


def test_drop_st_removes_current_holding_from_targets_but_allows_sell() -> None:
    prediction_df = _prediction_frame(
        [
            ("2024-01-01", {"AAA": 0.9, "BBB": 0.1}),
            ("2024-01-02", {"AAA": 0.9, "BBB": 0.8}),
        ]
    )
    result = run_portfolio_backtest(
        prediction_df=prediction_df,
        execution_panel_df=_four_day_execution_panel(
            flags={("2024-01-03", "AAA"): {"is_st_flag": True}}
        ),
        horizon="1d",
        top_k=1,
        drop_st=True,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    second_targets = result.target_weights[
        result.target_weights["signal_date"].astype(str) == "2024-01-02"
    ]
    assert second_targets["instrument"].tolist() == ["BBB"]
    second_fills = result.fills[result.fills["signal_date"].astype(str) == "2024-01-02"].set_index(
        "instrument"
    )
    assert second_fills.loc["AAA", "side"] == "sell"
    assert second_fills.loc["AAA", "status"] == "filled"
    assert float(second_fills.loc["AAA", "fill_notional"]) == pytest.approx(-1.2)
    assert second_fills.loc["BBB", "side"] == "buy"
    assert second_fills.loc["BBB", "status"] == "filled"
    assert float(second_fills.loc["BBB", "fill_notional"]) == pytest.approx(1.0)


def test_blocked_sell_constrains_new_buys_to_available_cash() -> None:
    result = run_portfolio_backtest(
        prediction_df=_two_signal_prediction_frame(),
        execution_panel_df=_four_day_execution_panel(
            flags={("2024-01-03", "AAA"): {"is_limit_down_flag": True}}
        ),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    second_fills = result.fills[result.fills["signal_date"].astype(str) == "2024-01-02"]
    fill_by_instrument = second_fills.set_index("instrument")
    assert fill_by_instrument.loc["AAA", "side"] == "sell"
    assert fill_by_instrument.loc["AAA", "status"] == "blocked_limit_down"
    assert float(fill_by_instrument.loc["AAA", "fill_notional"]) == pytest.approx(0.0)
    assert fill_by_instrument.loc["BBB", "side"] == "buy"
    assert fill_by_instrument.loc["BBB", "status"] == "cash_limited"
    assert float(fill_by_instrument.loc["BBB", "fill_notional"]) == pytest.approx(0.0)

    second_account = result.account.iloc[1]
    assert float(second_account["nav_before"]) == pytest.approx(1.0)
    assert float(second_account["cash_end"]) == pytest.approx(0.0)
    assert float(second_account["gross_exposure_end"]) == pytest.approx(1.2)
    assert float(second_account["nav_end"]) == pytest.approx(1.2)
    assert float(second_account["top_turnover"]) == pytest.approx(0.0)

    second_day_holdings = result.holdings[
        result.holdings["signal_date"].astype(str) == "2024-01-02"
    ]
    assert second_day_holdings["instrument"].tolist() == ["AAA"]
    assert second_day_holdings["end_notional"].tolist() == pytest.approx([1.2])


def test_qlib_topk_drop_excludes_unfillable_sell_from_buy_budget() -> None:
    """A missing execution price must not be treated as available sell proceeds."""
    result = run_portfolio_backtest(
        prediction_df=_prediction_frame(
            [
                ("2024-01-01", {"AAA": 0.9, "BBB": 0.2, "CCC": 0.1}),
                ("2024-01-02", {"AAA": 0.1, "ZZZ": 0.9, "CCC": 0.8}),
            ]
        ),
        execution_panel_df=_execution_panel(
            [
                ("2024-01-01", {"AAA": 10.0, "BBB": 10.0, "CCC": 10.0, "ZZZ": 10.0}),
                ("2024-01-02", {"AAA": 10.0, "BBB": 10.0, "CCC": 10.0, "ZZZ": 10.0}),
                ("2024-01-03", {"AAA": float("nan"), "BBB": 10.0, "CCC": 10.0, "ZZZ": 10.0}),
            ],
            flags={("2024-01-02", "BBB"): {"is_limit_up_flag": True}},
        ),
        horizon="1d",
        construction_method="qlib_topk_drop",
        top_k=2,
        drop_n=1,
        risk_degree=0.95,
        trade_delay=1,
        entry_price="open",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
        missing_return_policy="zero",
    )

    second_fills = result.fills[result.fills["signal_date"].astype(str) == "2024-01-02"]
    fill_by_instrument = second_fills.set_index("instrument")
    assert fill_by_instrument.loc["AAA", "status"] == "no_market_data"
    assert float(fill_by_instrument.loc["AAA", "fill_notional"]) == pytest.approx(0.0)

    # AAA received half of the initial 95% budget because BBB was blocked, so
    # cash is 0.525. With no AAA sell proceeds, each of the two new buys gets
    # 0.525 * 0.95 / 2. They must not depend on instrument sorting.
    assert float(fill_by_instrument.loc["ZZZ", "fill_notional"]) == pytest.approx(0.249375)
    assert float(fill_by_instrument.loc["CCC", "fill_notional"]) == pytest.approx(0.249375)
    assert int(fill_by_instrument.loc["ZZZ", "execution_sequence"]) < int(
        fill_by_instrument.loc["CCC", "execution_sequence"]
    )

    second_orders = result.orders[result.orders["signal_date"].astype(str) == "2024-01-02"]
    order_by_instrument = second_orders.set_index("instrument")
    assert float(order_by_instrument.loc["ZZZ", "delta_notional"]) == pytest.approx(0.249375)
    assert float(order_by_instrument.loc["CCC", "delta_notional"]) == pytest.approx(0.249375)
    second_targets = result.target_weights[
        result.target_weights["signal_date"].astype(str) == "2024-01-02"
    ].set_index("instrument")
    assert float(second_targets.loc["ZZZ", "target_weight"]) == pytest.approx(0.249375)
    assert float(second_targets.loc["CCC", "target_weight"]) == pytest.approx(0.249375)


def test_qlib_daily_coordinator_uses_per_sell_minimum_cost() -> None:
    orders = pd.DataFrame(
        [
            {
                "signal_date": pd.Timestamp("2024-01-01"),
                "execution_date": pd.Timestamp("2024-01-02"),
                "instrument": instrument,
                "prev_weight": 0.03 if side == "sell" else 0.0,
                "target_weight": 0.0,
                "delta_weight": -0.03 if side == "sell" else 0.0,
                "prev_notional": 3.0 if side == "sell" else 0.0,
                "target_notional": 0.0,
                "delta_notional": -3.0 if side == "sell" else 0.0,
                "side": side,
                "execution_sequence": sequence,
            }
            for instrument, side, sequence in [
                ("AAA", "sell", 0),
                ("BBB", "sell", 1),
                ("ZZZ", "buy", 2),
                ("CCC", "buy", 3),
            ]
        ]
    )
    market = prepare_execution_panel(
        _execution_panel(
            [
                ("2024-01-02", {"AAA": 1.0, "BBB": 1.0, "CCC": 1.0, "ZZZ": 1.0}),
                ("2024-01-03", {"AAA": 1.0, "BBB": 1.0, "CCC": 1.0, "ZZZ": 1.0}),
            ]
        )
    )
    market = market.loc[market["datetime"].eq(pd.Timestamp("2024-01-02"))].copy()
    executed_orders, fills = execute_qlib_daily_orders(
        orders_df=orders,
        execution_market_df=market,
        entry_price_col="open",
        commission_bps=0.0,
        slippage_bps=0.0,
        min_cost=5.0,
        current_holdings_df=pd.DataFrame(
            [
                {"instrument": "AAA", "current_notional": 3.0},
                {"instrument": "BBB", "current_notional": 3.0},
            ]
        ),
        cash_before=100.0,
        risk_degree=1.0,
        nav=100.0,
    )

    fills_by_instrument = fills.set_index("instrument")
    assert float(fills_by_instrument.loc["AAA", "total_cost"]) == pytest.approx(5.0)
    assert float(fills_by_instrument.loc["BBB", "total_cost"]) == pytest.approx(5.0)

    # Available cash is 100 + (3 - 5) + (3 - 5) = 96.  The two Qlib buy
    # decisions each receive half of that amount; a one-off aggregate minimum
    # fee estimate would incorrectly produce 50.5 instead.
    executed_by_instrument = executed_orders.set_index("instrument")
    assert float(executed_by_instrument.loc["ZZZ", "delta_notional"]) == pytest.approx(48.0)
    assert float(executed_by_instrument.loc["CCC", "delta_notional"]) == pytest.approx(48.0)


def test_rebalance_carry_cancels_entire_rebalance_when_buy_is_blocked() -> None:
    result = run_portfolio_backtest(
        prediction_df=_two_signal_prediction_frame(),
        execution_panel_df=_four_day_execution_panel(
            flags={("2024-01-03", "BBB"): {"is_limit_up_flag": True}}
        ),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        non_tradable_action="rebalance_carry",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    second_fills = result.fills[result.fills["signal_date"].astype(str) == "2024-01-02"]
    fill_by_instrument = second_fills.set_index("instrument")
    assert fill_by_instrument.loc["AAA", "side"] == "sell"
    assert fill_by_instrument.loc["AAA", "status"] == "rebalance_carried"
    assert float(fill_by_instrument.loc["AAA", "fill_notional"]) == pytest.approx(0.0)
    assert fill_by_instrument.loc["BBB", "side"] == "buy"
    assert fill_by_instrument.loc["BBB", "status"] == "blocked_limit_up"
    assert float(fill_by_instrument.loc["BBB", "fill_notional"]) == pytest.approx(0.0)

    second_account = result.account.iloc[1]
    assert float(second_account["nav_before"]) == pytest.approx(1.0)
    assert float(second_account["cash_end"]) == pytest.approx(0.0)
    assert float(second_account["gross_exposure_end"]) == pytest.approx(1.2)
    assert float(second_account["nav_end"]) == pytest.approx(1.2)
    assert float(second_account["top_turnover"]) == pytest.approx(0.0)
    assert float(second_account["top_return"]) == pytest.approx(0.2)

    second_day_holdings = result.holdings[
        result.holdings["signal_date"].astype(str) == "2024-01-02"
    ]
    assert second_day_holdings["instrument"].tolist() == ["AAA"]
    assert second_day_holdings["end_notional"].tolist() == pytest.approx([1.2])


def test_partial_fill_updates_cash_holdings_and_nav_exactly() -> None:
    result = run_portfolio_backtest(
        prediction_df=_prediction_frame([("2024-01-01", {"AAA": 0.9, "BBB": 0.1})]),
        execution_panel_df=_execution_panel(
            [
                ("2024-01-01", {"AAA": 10.0, "BBB": 20.0}),
                ("2024-01-02", {"AAA": 10.0, "BBB": 20.0}),
                ("2024-01-03", {"AAA": 12.0, "BBB": 18.0}),
            ]
        ),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        fill_model="partial",
        max_fill_ratio=0.5,
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    fill = result.fills.iloc[0]
    assert fill["status"] == "partially_filled"
    assert fill["side"] == "buy"
    assert float(fill["delta_weight"]) == pytest.approx(1.0)
    assert float(fill["fill_weight"]) == pytest.approx(0.5)
    assert float(fill["fill_notional"]) == pytest.approx(0.5)

    account = result.account.iloc[0]
    assert float(account["nav_before"]) == pytest.approx(1.0)
    assert float(account["cash_end"]) == pytest.approx(0.5)
    assert float(account["gross_exposure_end"]) == pytest.approx(0.5)
    assert float(account["gross_nav_end"]) == pytest.approx(1.0)
    assert float(account["nav_end"]) == pytest.approx(1.0)
    assert float(account["top_turnover"]) == pytest.approx(0.5)
    assert float(account["top_return"]) == pytest.approx(0.0)

    holding = result.holdings.iloc[0]
    assert holding["instrument"] == "AAA"
    assert float(holding["realized_return"]) == pytest.approx(0.0)
    assert float(holding["end_notional"]) == pytest.approx(0.5)
    assert float(holding["end_weight"]) == pytest.approx(0.5)


def test_run_portfolio_backtest_tracks_costs_and_holdings() -> None:
    prediction_df = pd.DataFrame(
        [
            {
                "datetime": "2024-01-01",
                "instrument": "AAA",
                "split": "test",
                "horizon": "1d",
                "pred": 0.9,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-01",
                "instrument": "BBB",
                "split": "test",
                "horizon": "1d",
                "pred": 0.1,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-02",
                "instrument": "AAA",
                "split": "test",
                "horizon": "1d",
                "pred": 0.2,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-02",
                "instrument": "BBB",
                "split": "test",
                "horizon": "1d",
                "pred": 0.8,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
        ]
    )
    execution_panel_df = pd.DataFrame(
        [
            {
                "datetime": "2024-01-01",
                "instrument": "AAA",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-01",
                "instrument": "BBB",
                "open": 20.0,
                "close": 20.0,
                "volume": 1000.0,
                "amount": 20000.0,
            },
            {
                "datetime": "2024-01-02",
                "instrument": "AAA",
                "open": 10.0,
                "close": 11.0,
                "volume": 1000.0,
                "amount": 11000.0,
            },
            {
                "datetime": "2024-01-02",
                "instrument": "BBB",
                "open": 20.0,
                "close": 19.0,
                "volume": 1000.0,
                "amount": 19000.0,
            },
            {
                "datetime": "2024-01-03",
                "instrument": "AAA",
                "open": 11.0,
                "close": 12.0,
                "volume": 1000.0,
                "amount": 12000.0,
            },
            {
                "datetime": "2024-01-03",
                "instrument": "BBB",
                "open": 19.0,
                "close": 21.0,
                "volume": 1000.0,
                "amount": 21000.0,
            },
            {
                "datetime": "2024-01-04",
                "instrument": "AAA",
                "open": 12.0,
                "close": 12.0,
                "volume": 1000.0,
                "amount": 12000.0,
            },
            {
                "datetime": "2024-01-04",
                "instrument": "BBB",
                "open": 21.0,
                "close": 22.0,
                "volume": 1000.0,
                "amount": 22000.0,
            },
        ]
    )

    result = run_portfolio_backtest(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel_df,
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=10.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    cost_rate = 10.0 / 10000.0
    first_buy_notional = 1.0 / (1.0 + cost_rate)
    first_cost = first_buy_notional * cost_rate
    first_gross_nav_end = 1.0
    first_nav_end = first_buy_notional
    second_sell_notional = first_nav_end * (12.0 / 11.0)
    second_sell_cost = second_sell_notional * cost_rate
    second_cash_after_sells = second_sell_notional - second_sell_cost
    second_buy_notional = first_nav_end
    second_cash_end = second_cash_after_sells - second_buy_notional * (1.0 + cost_rate)
    second_buy_cost = second_buy_notional * cost_rate
    second_cost = second_sell_cost + second_buy_cost
    second_gross_nav_end = second_sell_notional
    second_nav_end = second_buy_notional + second_cash_end

    assert len(result.account) == 2
    first_account = result.account.iloc[0]
    assert float(first_account["gross_nav_end"]) == pytest.approx(first_gross_nav_end)
    assert float(first_account["nav_end"]) == pytest.approx(first_nav_end)
    assert float(first_account["cash_end"]) == pytest.approx(0.0, abs=1.0e-10)
    assert float(first_account["cash_end"]) >= 0.0
    assert float(first_account["trading_cost"]) == pytest.approx(first_cost)
    assert float(first_account["cost_drag"]) == pytest.approx(first_cost)
    assert float(first_account["top_turnover"]) == pytest.approx(first_buy_notional)

    second_account = result.account.iloc[1]
    assert float(second_account["gross_nav_end"]) == pytest.approx(second_gross_nav_end)
    assert float(second_account["nav_end"]) == pytest.approx(second_nav_end)
    assert float(second_account["cash_end"]) == pytest.approx(second_cash_end)
    assert float(second_account["cash_end"]) >= 0.0
    assert float(second_account["trading_cost"]) == pytest.approx(second_cost)
    assert float(second_account["cost_drag"]) == pytest.approx(second_cost / first_nav_end)
    assert float(second_account["top_turnover"]) == pytest.approx(
        (second_sell_notional + second_buy_notional) / first_nav_end
    )

    final_curve = result.portfolio_curve.iloc[-1]
    compounded_gross_return = first_gross_nav_end * (second_gross_nav_end / first_nav_end) - 1.0
    assert float(final_curve["cumulative_gross_return"]) == pytest.approx(compounded_gross_return)
    assert float(final_curve["cumulative_top_return"]) == pytest.approx(second_nav_end - 1.0)
    assert float(final_curve["cumulative_top_relative_return"]) == pytest.approx(
        second_nav_end / (1.0 + final_curve["cumulative_benchmark_return"]) - 1.0
    )
    assert "top_annualized_return" in result.metrics
    expected_gross_annualized = (1.0 + compounded_gross_return) ** (252.0 / 2.0) - 1.0
    assert result.diagnostics["top_gross_annualized_return"] == pytest.approx(
        expected_gross_annualized
    )
    assert result.diagnostics["top_annualized_cost_drag"] == pytest.approx(
        ((first_cost) + (second_cost / first_nav_end)) / 2.0 * 252.0
    )
    assert result.diagnostics["top_fill_rate"] == pytest.approx(
        (first_buy_notional + second_sell_notional / first_nav_end + 1.0)
        / (2.0 + second_sell_notional / first_nav_end)
    )
    assert result.diagnostics["top_blocked_order_ratio"] == 0.0
    assert result.diagnostics["top_average_invested_ratio"] == pytest.approx(
        (1.0 + second_buy_notional / second_nav_end) / 2.0
    )


def test_run_portfolio_backtest_respects_rebalance_frequency() -> None:
    prediction_df = pd.DataFrame(
        [
            {
                "datetime": "2024-01-01",
                "instrument": "AAA",
                "split": "test",
                "horizon": "1d",
                "pred": 0.9,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-01",
                "instrument": "BBB",
                "split": "test",
                "horizon": "1d",
                "pred": 0.1,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-02",
                "instrument": "AAA",
                "split": "test",
                "horizon": "1d",
                "pred": 0.2,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-02",
                "instrument": "BBB",
                "split": "test",
                "horizon": "1d",
                "pred": 0.8,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
        ]
    )
    execution_panel_df = pd.DataFrame(
        [
            {
                "datetime": "2024-01-01",
                "instrument": "AAA",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-01",
                "instrument": "BBB",
                "open": 20.0,
                "close": 20.0,
                "volume": 1000.0,
                "amount": 20000.0,
            },
            {
                "datetime": "2024-01-02",
                "instrument": "AAA",
                "open": 10.0,
                "close": 11.0,
                "volume": 1000.0,
                "amount": 11000.0,
            },
            {
                "datetime": "2024-01-02",
                "instrument": "BBB",
                "open": 20.0,
                "close": 19.0,
                "volume": 1000.0,
                "amount": 19000.0,
            },
            {
                "datetime": "2024-01-03",
                "instrument": "AAA",
                "open": 11.0,
                "close": 12.0,
                "volume": 1000.0,
                "amount": 12000.0,
            },
            {
                "datetime": "2024-01-03",
                "instrument": "BBB",
                "open": 19.0,
                "close": 21.0,
                "volume": 1000.0,
                "amount": 21000.0,
            },
            {
                "datetime": "2024-01-04",
                "instrument": "AAA",
                "open": 12.0,
                "close": 12.0,
                "volume": 1000.0,
                "amount": 12000.0,
            },
            {
                "datetime": "2024-01-04",
                "instrument": "BBB",
                "open": 21.0,
                "close": 22.0,
                "volume": 1000.0,
                "amount": 22000.0,
            },
        ]
    )

    result = run_portfolio_backtest(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel_df,
        horizon="1d",
        top_k=1,
        rebalance_every_n_days=2,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    assert len(result.account) == 2
    assert len(result.orders) == 1
    assert len(result.fills) == 1
    assert result.target_weights["instrument"].tolist() == ["AAA"]
    assert result.target_weights["target_weight"].tolist() == [1.0]
    assert result.orders["signal_date"].astype(str).tolist() == ["2024-01-01"]
    assert result.orders["instrument"].tolist() == ["AAA"]
    assert result.orders["side"].tolist() == ["buy"]
    assert result.orders["delta_notional"].tolist() == pytest.approx([1.0])

    first_account = result.account.iloc[0]
    assert float(first_account["nav_end"]) == pytest.approx(1.0)
    assert float(first_account["cash_end"]) == pytest.approx(0.0)
    assert float(first_account["gross_exposure_end"]) == pytest.approx(1.0)
    assert float(first_account["top_turnover"]) == pytest.approx(1.0)

    second_account = result.account.iloc[1]
    assert float(second_account["nav_before"]) == pytest.approx(1.0)
    assert float(second_account["nav_end"]) == pytest.approx(12.0 / 11.0)
    assert float(second_account["cash_end"]) == pytest.approx(0.0)
    assert float(second_account["gross_exposure_end"]) == pytest.approx(12.0 / 11.0)
    assert float(second_account["top_turnover"]) == pytest.approx(0.0)
    second_day_holdings = result.holdings[
        result.holdings["signal_date"].astype(str) == "2024-01-02"
    ]
    assert set(second_day_holdings["instrument"]) == {"AAA"}
    assert second_day_holdings["end_notional"].tolist() == pytest.approx([12.0 / 11.0])
    assert second_day_holdings["realized_return"].tolist() == pytest.approx([0.0])


def test_run_portfolio_backtest_topk_drop_reduces_turnover() -> None:
    prediction_df = pd.DataFrame(
        [
            {
                "datetime": "2024-01-01",
                "instrument": "AAA",
                "split": "test",
                "horizon": "1d",
                "pred": 0.90,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-01",
                "instrument": "BBB",
                "split": "test",
                "horizon": "1d",
                "pred": 0.80,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-01",
                "instrument": "CCC",
                "split": "test",
                "horizon": "1d",
                "pred": 0.70,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-01",
                "instrument": "DDD",
                "split": "test",
                "horizon": "1d",
                "pred": 0.60,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-02",
                "instrument": "AAA",
                "split": "test",
                "horizon": "1d",
                "pred": 0.40,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-02",
                "instrument": "BBB",
                "split": "test",
                "horizon": "1d",
                "pred": 0.30,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-02",
                "instrument": "CCC",
                "split": "test",
                "horizon": "1d",
                "pred": 0.95,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-02",
                "instrument": "DDD",
                "split": "test",
                "horizon": "1d",
                "pred": 0.94,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
        ]
    )
    execution_panel_df = pd.DataFrame(
        [
            {
                "datetime": "2024-01-01",
                "instrument": "AAA",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-01",
                "instrument": "BBB",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-01",
                "instrument": "CCC",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-01",
                "instrument": "DDD",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-02",
                "instrument": "AAA",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-02",
                "instrument": "BBB",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-02",
                "instrument": "CCC",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-02",
                "instrument": "DDD",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-03",
                "instrument": "AAA",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-03",
                "instrument": "BBB",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-03",
                "instrument": "CCC",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-03",
                "instrument": "DDD",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-04",
                "instrument": "AAA",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-04",
                "instrument": "BBB",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-04",
                "instrument": "CCC",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-04",
                "instrument": "DDD",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
        ]
    )

    topk_result = run_portfolio_backtest(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel_df,
        horizon="1d",
        construction_method="topk",
        top_k=2,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )
    topk_drop_result = run_portfolio_backtest(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel_df,
        horizon="1d",
        construction_method="topk_drop",
        top_k=2,
        drop_n=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    first_topk_targets = topk_result.target_weights[
        topk_result.target_weights["signal_date"].astype(str) == "2024-01-01"
    ].reset_index(drop=True)
    first_topk_drop_targets = topk_drop_result.target_weights[
        topk_drop_result.target_weights["signal_date"].astype(str) == "2024-01-01"
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(first_topk_targets, first_topk_drop_targets)

    second_topk_drop_targets = topk_drop_result.target_weights[
        topk_drop_result.target_weights["signal_date"].astype(str) == "2024-01-02"
    ]
    assert set(second_topk_drop_targets["instrument"]) == {"AAA", "CCC"}
    assert second_topk_drop_targets.sort_values("instrument")["target_weight"].tolist() == [
        0.5,
        0.5,
    ]
    second_topk_drop_orders = topk_drop_result.orders[
        topk_drop_result.orders["signal_date"].astype(str) == "2024-01-02"
    ].set_index("instrument")
    assert set(second_topk_drop_orders.index) == {"AAA", "BBB", "CCC"}
    assert second_topk_drop_orders.loc["AAA", "side"] == "hold"
    assert float(second_topk_drop_orders.loc["AAA", "delta_notional"]) == pytest.approx(0.0)
    assert second_topk_drop_orders.loc["BBB", "side"] == "sell"
    assert float(second_topk_drop_orders.loc["BBB", "delta_notional"]) == pytest.approx(-0.5)
    assert second_topk_drop_orders.loc["CCC", "side"] == "buy"
    assert float(second_topk_drop_orders.loc["CCC", "delta_notional"]) == pytest.approx(0.5)
    assert float(topk_result.account["top_turnover"].iloc[1]) == pytest.approx(2.0)
    assert float(topk_drop_result.account["top_turnover"].iloc[1]) == pytest.approx(1.0)
    second_topk_drop_holdings = topk_drop_result.holdings[
        topk_drop_result.holdings["signal_date"].astype(str) == "2024-01-02"
    ].sort_values("instrument")
    assert second_topk_drop_holdings["instrument"].tolist() == ["AAA", "CCC"]
    assert second_topk_drop_holdings["end_notional"].tolist() == pytest.approx([0.5, 0.5])


def test_run_portfolio_backtest_qlib_topk_drop_does_not_rebalance_kept_holdings() -> None:
    prediction_df = pd.DataFrame(
        [
            {
                "datetime": "2024-01-01",
                "instrument": instrument,
                "split": "test",
                "horizon": "1d",
                "pred": pred,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            }
            for instrument, pred in {"AAA": 0.9, "BBB": 0.8, "CCC": 0.1}.items()
        ]
        + [
            {
                "datetime": "2024-01-02",
                "instrument": instrument,
                "split": "test",
                "horizon": "1d",
                "pred": pred,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            }
            for instrument, pred in {"AAA": 0.9, "BBB": 0.1, "CCC": 0.8}.items()
        ]
    )
    execution_panel_df = pd.DataFrame(
        [
            {
                "datetime": dt,
                "instrument": instrument,
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            }
            for dt in ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
            for instrument in ["AAA", "BBB", "CCC"]
        ]
    )

    result = run_portfolio_backtest(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel_df,
        horizon="1d",
        construction_method="qlib_topk_drop",
        top_k=2,
        drop_n=1,
        risk_degree=0.95,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    first_orders = result.orders[
        result.orders["signal_date"].astype(str) == "2024-01-01"
    ].sort_values("instrument")
    assert first_orders["instrument"].tolist() == ["AAA", "BBB"]
    assert first_orders["side"].tolist() == ["buy", "buy"]
    assert first_orders["delta_notional"].tolist() == pytest.approx([0.475, 0.475])
    assert float(result.account["top_turnover"].iloc[0]) == pytest.approx(0.95)

    second_orders = result.orders[
        result.orders["signal_date"].astype(str) == "2024-01-02"
    ].set_index("instrument")
    assert set(second_orders.index) == {"BBB", "CCC"}
    assert "AAA" not in second_orders.index
    assert second_orders.loc["BBB", "side"] == "sell"
    assert second_orders.loc["BBB", "delta_notional"] == pytest.approx(-0.475)
    assert second_orders.loc["CCC", "side"] == "buy"
    assert second_orders.loc["CCC", "delta_notional"] == pytest.approx((0.05 + 0.475) * 0.95)

    second_holdings = result.holdings[
        result.holdings["signal_date"].astype(str) == "2024-01-02"
    ].sort_values("instrument")
    assert second_holdings["instrument"].tolist() == ["AAA", "CCC"]
    assert second_holdings["end_notional"].tolist() == pytest.approx([0.475, 0.49875])


def test_qlib_topk_drop_uses_shared_tie_break_before_construction() -> None:
    prediction_df = _prediction_frame(
        [
            ("2024-01-01", {"AAA": 2.0, "BBB": 1.0, "CCC": 0.0}),
            # Deliberately reverse the raw input order for an all-tied cross section.
            ("2024-01-02", {"CCC": 1.0, "BBB": 1.0, "AAA": 1.0}),
        ]
    )
    execution_panel_df = _execution_panel(
        [
            (date, {"AAA": 10.0, "BBB": 10.0, "CCC": 10.0})
            for date in ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
        ]
    )

    result = run_portfolio_backtest(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel_df,
        horizon="1d",
        construction_method="qlib_topk_drop",
        top_k=2,
        drop_n=1,
        risk_degree=0.95,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    second_orders = result.orders.loc[result.orders["signal_date"].eq(pd.Timestamp("2024-01-02"))]
    second_holdings = result.holdings.loc[
        result.holdings["signal_date"].eq(pd.Timestamp("2024-01-02"))
    ]
    assert second_orders.empty
    assert second_holdings["instrument"].tolist() == ["AAA", "BBB"]


def test_qlib_topk_drop_ranks_missing_current_scores_by_instrument_ascending() -> None:
    """Missing current scores use the same deterministic secondary order as signals."""
    prediction_slice = pd.DataFrame(
        {
            "instrument": ["AAA", "NEW1", "NEW2"],
            "selection_score": [10.0, 9.0, 8.0],
            "pred": [10.0, 9.0, 8.0],
        }
    )
    current_holdings_df = pd.DataFrame(
        {
            "instrument": ["AAA", "SH_A", "SH_B", "SZ_A", "SZ_B", "SZ_C"],
            "current_notional": [1.0] * 6,
            "prev_weight": [1.0 / 6.0] * 6,
        }
    )

    _, orders = build_qlib_topk_dropout_orders(
        prediction_slice=prediction_slice,
        current_holdings_df=current_holdings_df,
        signal_date=pd.Timestamp("2024-01-02"),
        execution_date=pd.Timestamp("2024-01-03"),
        top_k=6,
        drop_n=2,
        nav=6.0,
        score_col="selection_score",
    )

    assert orders.loc[orders["side"].eq("sell"), "instrument"].tolist() == ["SZ_B", "SZ_C"]
    assert orders.loc[orders["side"].eq("buy"), "instrument"].tolist() == ["NEW1", "NEW2"]


def test_run_portfolio_backtest_stable_mode_uses_buffer() -> None:
    prediction_df = pd.DataFrame(
        [
            {
                "datetime": "2024-01-01",
                "instrument": "AAA",
                "split": "test",
                "horizon": "1d",
                "pred": 0.9,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-01",
                "instrument": "BBB",
                "split": "test",
                "horizon": "1d",
                "pred": 0.1,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-02",
                "instrument": "AAA",
                "split": "test",
                "horizon": "1d",
                "pred": 0.8,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
            {
                "datetime": "2024-01-02",
                "instrument": "BBB",
                "split": "test",
                "horizon": "1d",
                "pred": 0.9,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
        ]
    )
    execution_panel_df = pd.DataFrame(
        [
            {
                "datetime": "2024-01-01",
                "instrument": "AAA",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-01",
                "instrument": "BBB",
                "open": 20.0,
                "close": 20.0,
                "volume": 1000.0,
                "amount": 20000.0,
            },
            {
                "datetime": "2024-01-02",
                "instrument": "AAA",
                "open": 10.0,
                "close": 11.0,
                "volume": 1000.0,
                "amount": 11000.0,
            },
            {
                "datetime": "2024-01-02",
                "instrument": "BBB",
                "open": 20.0,
                "close": 19.0,
                "volume": 1000.0,
                "amount": 19000.0,
            },
            {
                "datetime": "2024-01-03",
                "instrument": "AAA",
                "open": 11.0,
                "close": 12.0,
                "volume": 1000.0,
                "amount": 12000.0,
            },
            {
                "datetime": "2024-01-03",
                "instrument": "BBB",
                "open": 19.0,
                "close": 21.0,
                "volume": 1000.0,
                "amount": 21000.0,
            },
            {
                "datetime": "2024-01-04",
                "instrument": "AAA",
                "open": 12.0,
                "close": 12.0,
                "volume": 1000.0,
                "amount": 12000.0,
            },
            {
                "datetime": "2024-01-04",
                "instrument": "BBB",
                "open": 21.0,
                "close": 22.0,
                "volume": 1000.0,
                "amount": 22000.0,
            },
        ]
    )

    result = run_portfolio_backtest(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel_df,
        horizon="1d",
        construction_method="stable",
        top_k=1,
        drop_n=1,
        buffer=1,
        min_trade_threshold=0.1,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    assert result.target_weights["instrument"].tolist() == ["AAA", "AAA"]
    assert result.target_weights["target_weight"].tolist() == [1.0, 1.0]
    assert result.target_weights["execution_date"].astype(str).tolist() == [
        "2024-01-02",
        "2024-01-03",
    ]
    second_signal_orders = result.orders[result.orders["signal_date"].astype(str) == "2024-01-02"]
    assert not second_signal_orders.empty
    assert set(second_signal_orders["side"]) == {"hold"}
    assert set(second_signal_orders["instrument"]) == {"AAA"}
    second_order = second_signal_orders.iloc[0]
    assert float(second_order["prev_weight"]) == pytest.approx(12.0 / 11.0)
    assert float(second_order["target_weight"]) == pytest.approx(12.0 / 11.0)
    assert float(second_order["delta_notional"]) == pytest.approx(0.0)
    assert float(second_order["prev_notional"]) == pytest.approx(12.0 / 11.0)

    second_fill = result.fills[result.fills["signal_date"].astype(str) == "2024-01-02"].iloc[0]
    assert second_fill["status"] == "no_trade"
    assert float(second_fill["fill_notional"]) == pytest.approx(0.0)
    assert float(second_fill["total_cost"]) == pytest.approx(0.0)

    second_account = result.account.iloc[1]
    assert float(second_account["nav_before"]) == pytest.approx(1.0)
    assert float(second_account["nav_end"]) == pytest.approx(12.0 / 11.0)
    assert float(second_account["cash_end"]) == pytest.approx(0.0)
    assert float(second_account["gross_exposure_end"]) == pytest.approx(12.0 / 11.0)
    assert float(second_account["top_turnover"]) == pytest.approx(0.0)
    second_holding = result.holdings[result.holdings["signal_date"].astype(str) == "2024-01-02"]
    assert second_holding["instrument"].tolist() == ["AAA"]
    assert second_holding["end_notional"].tolist() == pytest.approx([12.0 / 11.0])


def test_run_portfolio_backtest_signal_stability_penalty_changes_selection() -> None:
    prediction_df = pd.DataFrame(
        [
            {
                "datetime": "2024-01-01",
                "instrument": instrument,
                "split": "test",
                "horizon": "1d",
                "pred": pred,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            }
            for instrument, pred in [
                ("AAA", 1.0),
                ("BBB", 0.9),
                ("CCC", 0.8),
                ("DDD", 0.7),
            ]
        ]
        + [
            {
                "datetime": "2024-01-02",
                "instrument": instrument,
                "split": "test",
                "horizon": "1d",
                "pred": pred,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            }
            for instrument, pred in [
                ("AAA", 0.98),
                ("BBB", 0.5),
                ("CCC", 0.4),
                ("DDD", 0.99),
            ]
        ]
    )
    execution_panel_df = pd.DataFrame(
        [
            {
                "datetime": dt,
                "instrument": instrument,
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            }
            for dt in ["2024-01-01", "2024-01-02", "2024-01-03"]
            for instrument in ["AAA", "BBB", "CCC", "DDD"]
        ]
    )

    baseline_result = run_portfolio_backtest(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel_df,
        horizon="1d",
        top_k=1,
        trade_delay=0,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )
    penalized_result = run_portfolio_backtest(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel_df,
        horizon="1d",
        top_k=1,
        trade_delay=0,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        signal_stability_enabled=True,
        signal_stability_penalty_strength=0.5,
        initial_cash=1.0,
    )

    baseline_second = baseline_result.target_weights[
        baseline_result.target_weights["signal_date"].astype(str) == "2024-01-02"
    ]
    penalized_second = penalized_result.target_weights[
        penalized_result.target_weights["signal_date"].astype(str) == "2024-01-02"
    ]
    assert set(baseline_second["instrument"]) == {"DDD"}
    assert set(penalized_second["instrument"]) == {"AAA"}
    assert baseline_second["target_weight"].tolist() == [1.0]
    assert penalized_second["target_weight"].tolist() == [1.0]

    baseline_second_orders = baseline_result.orders[
        baseline_result.orders["signal_date"].astype(str) == "2024-01-02"
    ].set_index("instrument")
    assert set(baseline_second_orders.index) == {"AAA", "DDD"}
    assert baseline_second_orders.loc["AAA", "side"] == "sell"
    assert float(baseline_second_orders.loc["AAA", "delta_notional"]) == pytest.approx(-1.0)
    assert baseline_second_orders.loc["DDD", "side"] == "buy"
    assert float(baseline_second_orders.loc["DDD", "delta_notional"]) == pytest.approx(1.0)

    penalized_second_orders = penalized_result.orders[
        penalized_result.orders["signal_date"].astype(str) == "2024-01-02"
    ].set_index("instrument")
    assert set(penalized_second_orders.index) == {"AAA"}
    assert penalized_second_orders.loc["AAA", "side"] == "hold"
    assert float(penalized_second_orders.loc["AAA", "delta_notional"]) == pytest.approx(0.0)

    assert float(baseline_result.account["top_turnover"].iloc[1]) == pytest.approx(2.0)
    assert float(penalized_result.account["top_turnover"].iloc[1]) == pytest.approx(0.0)
    assert baseline_result.holdings[
        baseline_result.holdings["signal_date"].astype(str) == "2024-01-02"
    ]["instrument"].tolist() == ["DDD"]
    assert penalized_result.holdings[
        penalized_result.holdings["signal_date"].astype(str) == "2024-01-02"
    ]["instrument"].tolist() == ["AAA"]
    assert float(baseline_result.portfolio_curve["trading_cost"].sum()) == 0.0
    assert baseline_result.diagnostics["top_annualized_cost_drag"] == 0.0
    assert "signal_rank_score_overlap_corr" in penalized_result.account.columns
    assert penalized_result.diagnostics["signal_rank_score_overlap_corr_mean"] == pytest.approx(
        -0.1
    )
    assert penalized_result.diagnostics["signal_rank_score_churn_mean"] == pytest.approx(0.25)


def test_score_signal_stability_tracks_rank_score_churn_across_universe_changes() -> None:
    previous_prediction_slice = pd.DataFrame(
        [{"instrument": "BBB", "pred": 0.9, "split": "test", "horizon": "1d"}]
    )
    prediction_slice = pd.DataFrame(
        [{"instrument": "AAA", "pred": 0.8, "split": "test", "horizon": "1d"}]
    )

    _, rank_score_overlap_corr, rank_score_churn = score_signal_stability(
        prediction_slice,
        previous_prediction_slice,
        penalty_strength=0.0,
    )

    assert rank_score_overlap_corr == 0.0
    assert rank_score_churn == 1.0


def test_select_rebalance_candidates_preserves_target_count_when_universe_is_small() -> None:
    prediction_slice = pd.DataFrame(
        [
            {"instrument": "AAA", "pred": 0.90},
            {"instrument": "BBB", "pred": 0.80},
        ]
    )
    current_holdings_df = pd.DataFrame(
        [
            {"instrument": "AAA", "current_notional": 0.5, "prev_weight": 0.5},
            {"instrument": "BBB", "current_notional": 0.5, "prev_weight": 0.5},
        ]
    )

    selected = select_rebalance_candidates(
        prediction_slice,
        current_holdings_df=current_holdings_df,
        method="topk_drop",
        top_k=2,
        drop_n=1,
    )

    expected = pd.DataFrame(
        [
            {"instrument": "AAA", "pred": 0.90, "rank": 1},
            {"instrument": "BBB", "pred": 0.80, "rank": 2},
        ]
    )
    pd.testing.assert_frame_equal(selected.reset_index(drop=True), expected)


def test_build_rebalance_orders_applies_min_trade_threshold() -> None:
    current_holdings_df = pd.DataFrame(
        [
            {"instrument": "AAA", "current_notional": 0.5, "prev_weight": 0.5},
            {"instrument": "BBB", "current_notional": 0.5, "prev_weight": 0.5},
        ]
    )
    target_weights_df = pd.DataFrame(
        [
            {"instrument": "AAA", "target_weight": 0.55},
            {"instrument": "BBB", "target_weight": 0.45},
        ]
    )
    orders = build_rebalance_orders(
        current_holdings_df=current_holdings_df,
        target_weights_df=target_weights_df,
        signal_date=pd.Timestamp("2024-01-02"),
        execution_date=pd.Timestamp("2024-01-03"),
        nav=1.0,
        min_trade_threshold=0.1,
    )
    expected = pd.DataFrame(
        [
            {
                "signal_date": pd.Timestamp("2024-01-02"),
                "execution_date": pd.Timestamp("2024-01-03"),
                "instrument": "AAA",
                "prev_weight": 0.5,
                "target_weight": 0.5,
                "delta_weight": 0.0,
                "prev_notional": 0.5,
                "target_notional": 0.5,
                "delta_notional": 0.0,
                "side": "hold",
                "buy_priority": -1,
                "execution_sequence": 0,
            },
            {
                "signal_date": pd.Timestamp("2024-01-02"),
                "execution_date": pd.Timestamp("2024-01-03"),
                "instrument": "BBB",
                "prev_weight": 0.5,
                "target_weight": 0.5,
                "delta_weight": 0.0,
                "prev_notional": 0.5,
                "target_notional": 0.5,
                "delta_notional": 0.0,
                "side": "hold",
                "buy_priority": -1,
                "execution_sequence": 1,
            },
        ]
    )
    pd.testing.assert_frame_equal(orders.reset_index(drop=True), expected, check_dtype=False)


def test_portfolio_interface_resolves_and_builds_input() -> None:
    raw_backtest_cfg = {
        "engine": "portfolio_v1",
        "layered_top_k": 2,
        "horizon": "1d",
        "strategy_mode": "long_only",
        "construction": {
            "method": "stable",
            "top_k": 5,
            "signal_stability": {"enabled": True, "penalty_strength": 0.5},
        },
    }
    resolved = resolve_portfolio_v1_backtest_defaults(raw_backtest_cfg)
    assert resolved["construction"]["rebalance_every_n_days"] == 1
    assert resolved["construction"]["drop_n"] == 5
    assert resolved["construction"]["buffer"] == 0
    assert resolved["construction"]["tie_break"] == "instrument_asc"
    assert resolved["construction"]["signal_diagnostics"]["enabled"] is True
    assert resolved["execution"]["fill_model"] == "full"
    assert float(resolved["execution"]["max_fill_ratio"]) == 1.0
    assert resolved["execution"]["missing_return_policy"] == "raise"
    assert "accounting_profile" not in resolved["execution"]
    assert resolved["execution"]["execution_backend"] == "pandas"
    assert resolved["execution"]["limit_trade_mode"] == "directional"
    assert float(resolved["costs"]["min_cost"]) == 0.0
    validate_portfolio_v1_eval_requirements(resolved, load_feature_panel=True)

    prediction_df = pd.DataFrame(
        [
            {
                "datetime": "2024-01-01",
                "instrument": "AAA",
                "split": "test",
                "horizon": "1d",
                "pred": 0.9,
                "target": 0.0,
                "model_name": "m",
                "run_id": "r",
            },
        ]
    )
    execution_panel_df = pd.DataFrame(
        [
            {
                "datetime": "2024-01-01",
                "instrument": "AAA",
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10000.0,
            },
            {
                "datetime": "2024-01-02",
                "instrument": "AAA",
                "open": 10.0,
                "close": 10.2,
                "volume": 1000.0,
                "amount": 10200.0,
            },
            {
                "datetime": "2024-01-03",
                "instrument": "AAA",
                "open": 10.2,
                "close": 10.4,
                "volume": 1000.0,
                "amount": 10400.0,
            },
        ]
    )
    built_input = build_portfolio_backtest_input(
        prediction_df=prediction_df,
        execution_panel_df=execution_panel_df,
        backtest_cfg=resolved,
        metric_names=["top_sharpe"],
    )
    assert built_input.construction_method == "stable"
    assert built_input.top_k == 5
    assert built_input.drop_n == 5
    assert built_input.tie_break == "instrument_asc"
    assert built_input.fill_model == "full"
    assert float(built_input.max_fill_ratio) == 1.0
    assert built_input.missing_return_policy == "raise"
    assert built_input.limit_trade_mode == "directional"
    assert built_input.buy_cost_bps is None
    assert built_input.sell_cost_bps is None
    assert float(built_input.min_cost) == 0.0
    assert built_input.signal_stability_enabled is True
    assert built_input.signal_stability_penalty_strength == 0.5
    assert built_input.signal_diagnostics_enabled is True
    assert built_input.metric_names == ["top_sharpe"]


def test_full_reference_config_disables_signal_diagnostics_through_effective_path() -> None:
    config_path = REPO_ROOT / "docs" / "reference" / "portfolio_backtest_v1_full_config.yaml"
    full_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    backtest_cfg = resolve_portfolio_v1_backtest_defaults(full_config["eval"]["backtest"])

    built_input = build_portfolio_backtest_input(
        prediction_df=pd.DataFrame(),
        execution_panel_df=pd.DataFrame(),
        backtest_cfg=backtest_cfg,
        metric_names=None,
    )

    assert built_input.signal_diagnostics_enabled is False


def test_portfolio_interface_passes_asymmetric_cost_overrides() -> None:
    resolved = resolve_portfolio_v1_backtest_defaults(
        {
            "horizon": "1d",
            "construction": {"method": "topk", "top_k": 1},
            "costs": {"buy_cost_bps": 5.0, "sell_cost_bps": 15.0, "min_cost": 5.0},
        }
    )
    validate_portfolio_v1_eval_requirements(resolved, load_feature_panel=True)

    built_input = build_portfolio_backtest_input(
        prediction_df=_prediction_frame([("2024-01-01", {"AAA": 1.0})]),
        execution_panel_df=_execution_panel(
            [
                ("2024-01-01", {"AAA": 10.0}),
                ("2024-01-02", {"AAA": 10.0}),
            ]
        ),
        backtest_cfg=resolved,
        metric_names=None,
    )

    assert built_input.buy_cost_bps == pytest.approx(5.0)
    assert built_input.sell_cost_bps == pytest.approx(15.0)
    assert built_input.min_cost == pytest.approx(5.0)


def test_portfolio_backtest_can_skip_signal_diagnostics_without_changing_returns() -> None:
    kwargs = {
        "prediction_df": _two_signal_prediction_frame(),
        "execution_panel_df": _four_day_execution_panel(),
        "horizon": "1d",
        "top_k": 1,
        "trade_delay": 1,
        "entry_price": "close",
        "commission_bps": 0.0,
        "slippage_bps": 0.0,
        "initial_cash": 1.0,
    }
    baseline = run_portfolio_backtest(**kwargs)
    optimized = run_portfolio_backtest(**kwargs, signal_diagnostics_enabled=False)

    pd.testing.assert_series_equal(
        baseline.portfolio_curve["top_return"],
        optimized.portfolio_curve["top_return"],
        check_names=False,
    )
    assert optimized.diagnostics["signal_rank_score_overlap_corr_mean"] == 0.0
    assert optimized.diagnostics["signal_rank_score_churn_mean"] == 0.0


def test_portfolio_interface_requires_explicit_construction_top_k() -> None:
    raw_backtest_cfg = {
        "engine": "portfolio_v1",
        "layered_top_k": 3,
        "horizon": "1d",
        "strategy_mode": "long_only",
        "construction": {"method": "topk"},
    }

    resolved = resolve_portfolio_v1_backtest_defaults(raw_backtest_cfg)
    assert "top_k" not in resolved["construction"]

    with pytest.raises(ValueError, match="construction.top_k.*layered diagnostics"):
        validate_portfolio_v1_eval_requirements(resolved, load_feature_panel=True)


def test_eval_config_normalizes_layered_top_k_field() -> None:
    resolved = resolve_eval_defaults(
        {
            "eval": {
                "enabled": True,
                "backtest": {
                    "enabled": True,
                    "engine": "layered",
                    "layers": 10,
                    "layered_top_k": 2,
                },
            }
        }
    )

    validate_eval_config(resolved)

    assert resolved["eval"]["backtest"]["layered_top_k"] == 2
    assert "top_k" not in resolved["eval"]["backtest"]


def test_eval_config_accepts_legacy_top_k_alias() -> None:
    resolved = resolve_eval_defaults(
        {
            "eval": {
                "enabled": True,
                "backtest": {
                    "enabled": True,
                    "engine": "layered",
                    "layers": 10,
                    "top_k": 3,
                },
            }
        }
    )

    validate_eval_config(resolved)

    assert resolved["eval"]["backtest"]["layered_top_k"] == 3
    assert "top_k" not in resolved["eval"]["backtest"]


def test_eval_config_accepts_matching_layered_top_k_and_legacy_alias() -> None:
    resolved = resolve_eval_defaults(
        {
            "eval": {
                "enabled": True,
                "backtest": {
                    "enabled": True,
                    "engine": "layered",
                    "layers": 10,
                    "layered_top_k": 4,
                    "top_k": 4,
                },
            }
        }
    )

    validate_eval_config(resolved)

    assert resolved["eval"]["backtest"]["layered_top_k"] == 4
    assert "top_k" not in resolved["eval"]["backtest"]


def test_eval_config_rejects_conflicting_layered_top_k_and_legacy_alias() -> None:
    with pytest.raises(ValueError, match="layered_top_k conflicts with legacy"):
        resolve_eval_defaults(
            {
                "eval": {
                    "enabled": True,
                    "backtest": {
                        "enabled": True,
                        "engine": "layered",
                        "layers": 10,
                        "layered_top_k": 2,
                        "top_k": 5,
                    },
                }
            }
        )


def test_numpy_account_path_does_not_treat_missing_market_flags_as_true() -> None:
    result = run_portfolio_backtest(
        prediction_df=_prediction_frame([("2024-01-01", {"AAA": 1.0, "BBB": 0.5})]),
        execution_panel_df=_execution_panel(
            [
                ("2024-01-01", {"AAA": 10.0, "BBB": 10.0}),
                ("2024-01-02", {"BBB": 10.0}),
                ("2024-01-03", {"AAA": 10.0, "BBB": 10.0}),
            ]
        ),
        horizon="1d",
        top_k=1,
        drop_st=True,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=1.0,
    )

    assert result.target_weights["instrument"].tolist() == ["AAA"]
    assert result.fills["instrument"].tolist() == ["AAA"]
    assert result.fills["status"].tolist() == ["no_market_data"]


def test_numpy_account_zero_partial_fill_does_not_charge_minimum_cost() -> None:
    result = run_portfolio_backtest(
        prediction_df=_prediction_frame([("2024-01-01", {"AAA": 1.0})]),
        execution_panel_df=_execution_panel(
            [
                ("2024-01-01", {"AAA": 10.0}),
                ("2024-01-02", {"AAA": 10.0}),
                ("2024-01-03", {"AAA": 10.0}),
            ]
        ),
        horizon="1d",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        fill_model="partial",
        max_fill_ratio=0.0,
        buy_cost_bps=10.0,
        min_cost=5.0,
        initial_cash=100.0,
    )

    fill = result.fills.iloc[0]
    assert fill["status"] == "partially_filled"
    assert float(fill["fill_notional"]) == 0.0
    assert float(fill["total_cost"]) == 0.0
    assert float(result.account["cash_end"].iloc[0]) == 100.0
