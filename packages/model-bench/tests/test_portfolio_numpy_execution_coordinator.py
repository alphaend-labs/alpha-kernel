from __future__ import annotations

import pandas as pd
import pytest

import factor_kernel.portfolio.execution_adapters as execution_adapters
from factor_kernel.portfolio.engine import run_portfolio_backtest


def _predictions(rows: list[tuple[str, dict[str, float]]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "datetime": date,
                "instrument": instrument,
                "split": "test",
                "horizon": "1d",
                "pred": score,
                "target": 0.0,
                "model_name": "test",
                "run_id": "test",
            }
            for date, scores in rows
            for instrument, score in scores.items()
        ]
    )


def _market(
    rows: list[tuple[str, dict[str, float]]],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "datetime": date,
                "instrument": instrument,
                "open": price,
                "close": price,
                "volume": 1_000.0,
                "amount": 10_000.0,
            }
            for date, prices in rows
            for instrument, price in prices.items()
        ]
    )


@pytest.mark.parametrize("construction_method", ["topk", "topk_drop", "stable", "qlib_topk_drop"])
def test_daily_account_routes_every_construction_through_shared_coordinator(
    monkeypatch: pytest.MonkeyPatch,
    construction_method: str,
) -> None:
    calls: list[str] = []
    shared_execute = execution_adapters.execute_daily_intents

    def recording_execute(intents, market, account, policy):  # type: ignore[no-untyped-def]
        calls.append(policy.budget_policy)
        return shared_execute(intents, market, account, policy)

    monkeypatch.setattr(execution_adapters, "execute_daily_intents", recording_execute)
    result = run_portfolio_backtest(
        prediction_df=_predictions(
            [
                ("2024-01-01", {"AAA": 0.9, "BBB": 0.8, "CCC": 0.1}),
                ("2024-01-02", {"AAA": 0.1, "BBB": 0.8, "CCC": 0.9}),
            ]
        ),
        execution_panel_df=_market(
            [
                (date, {"AAA": 10.0, "BBB": 10.0, "CCC": 10.0})
                for date in ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
            ]
        ),
        horizon="1d",
        construction_method=construction_method,
        top_k=2,
        drop_n=1,
        buffer=1,
        trade_delay=1,
        execution_backend="numpy",
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=100.0,
    )

    expected_policy = "qlib_equal" if construction_method == "qlib_topk_drop" else "target_notional"
    assert calls
    assert set(calls) == {expected_policy}
    assert {"buy_priority", "execution_sequence"}.issubset(result.orders.columns)
    assert result.orders["execution_sequence"].notna().all()
    assert (result.account["cash_end"] >= 0.0).all()


def test_numpy_qlib_budget_uses_only_realized_sell_cash() -> None:
    result = run_portfolio_backtest(
        prediction_df=_predictions(
            [
                ("2024-01-01", {"AAA": 0.9, "BBB": 0.8, "CCC": 0.1, "ZZZ": 0.0}),
                ("2024-01-02", {"ZZZ": 0.9, "BBB": 0.8, "AAA": 0.1, "CCC": 0.0}),
            ]
        ),
        execution_panel_df=_market(
            [
                ("2024-01-01", {"AAA": 10.0, "BBB": 10.0, "CCC": 10.0, "ZZZ": 10.0}),
                ("2024-01-02", {"AAA": 10.0, "BBB": 10.0, "CCC": 10.0, "ZZZ": 10.0}),
                ("2024-01-03", {"AAA": float("nan"), "BBB": 10.0, "CCC": 10.0, "ZZZ": 10.0}),
                ("2024-01-04", {"AAA": 10.0, "BBB": 10.0, "CCC": 10.0, "ZZZ": 10.0}),
            ]
        ),
        horizon="1d",
        construction_method="qlib_topk_drop",
        top_k=2,
        drop_n=1,
        risk_degree=0.95,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        initial_cash=100.0,
        missing_return_policy="zero",
    )

    second_fills = result.fills[result.fills["signal_date"].astype(str) == "2024-01-02"]
    fills = second_fills.set_index("instrument")
    assert fills.loc["AAA", "status"] == "no_market_data"
    assert float(fills.loc["AAA", "fill_notional"]) == pytest.approx(0.0)
    assert float(fills.loc["ZZZ", "fill_notional"]) == pytest.approx(4.75)

    second_orders = result.orders[result.orders["signal_date"].astype(str) == "2024-01-02"]
    orders = second_orders.set_index("instrument")
    assert float(orders.loc["ZZZ", "delta_notional"]) == pytest.approx(4.75)
    second_targets = result.target_weights[
        result.target_weights["signal_date"].astype(str) == "2024-01-02"
    ].set_index("instrument")
    assert float(second_targets.loc["ZZZ", "target_weight"]) == pytest.approx(4.75 / 100.0)
    assert float(result.account.iloc[1]["cash_end"]) == pytest.approx(0.25)
