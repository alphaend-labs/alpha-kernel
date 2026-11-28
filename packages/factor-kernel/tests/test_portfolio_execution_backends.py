from __future__ import annotations

import pandas as pd
import pytest

from factor_kernel.backtest_api import DailyExecutionSpec
from factor_kernel.portfolio import run_portfolio_backtest
from factor_kernel.portfolio.accounting import apply_fills, mark_holdings_to_qlib_bar_close
from factor_kernel.portfolio.accounting_numpy import mark_holdings_to_qlib_bar_close_numpy


def _frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    holdings = pd.DataFrame(
        {
            "instrument": ["AAA", "BBB"],
            "post_trade_notional": [100.0, 200.0],
        }
    )
    fills = pd.DataFrame(
        {
            "instrument": ["AAA", "BBB"],
            "fill_notional": [100.0, 0.0],
            "fill_price": [10.0, 20.0],
        }
    )
    market = pd.DataFrame(
        {
            "instrument": ["AAA", "BBB"],
            "close": [11.0, 18.0],
            "previous_close": [10.0, 20.0],
            "open": [10.0, 20.0],
        }
    )
    previous_mark = pd.Series({"BBB": 19.0}, dtype=float)
    return holdings, fills, market, previous_mark


def test_apply_fills_aligns_aggregated_holdings_without_changing_accounting() -> None:
    result = apply_fills(
        current_holdings_df=pd.DataFrame(
            {
                "instrument": ["A", "A", "B"],
                "current_notional": [2.0, 3.0, 10.0],
            }
        ),
        fills_df=pd.DataFrame(
            {
                "instrument": ["B", "C", "C"],
                "fill_notional": [-4.0, 1.0, 2.0],
                "total_cost": [0.4, 0.1, 0.2],
            }
        ),
        nav=10.0,
        cash=5.0,
    )

    assert result["post_trade_holdings"].to_dict("records") == [
        {"instrument": "A", "post_trade_notional": 5.0},
        {"instrument": "B", "post_trade_notional": 6.0},
        {"instrument": "C", "post_trade_notional": 3.0},
    ]
    assert result["cash_no_cost"] == pytest.approx(6.0)
    assert result["cash_post_cost"] == pytest.approx(5.3)
    assert result["total_cost"] == pytest.approx(0.7)
    assert result["turnover"] == pytest.approx(0.7)


def test_apply_fills_preserves_outer_merge_order_for_unsorted_inputs() -> None:
    result = apply_fills(
        current_holdings_df=pd.DataFrame(
            {
                "instrument": ["B", "A", "B"],
                "current_notional": [10.0, 2.0, 3.0],
            }
        ),
        fills_df=pd.DataFrame(
            {
                "instrument": ["C", "A", "C"],
                "fill_notional": [1.0, 4.0, 2.0],
                "total_cost": [0.1, 0.2, 0.3],
            }
        ),
        nav=20.0,
        cash=10.0,
    )

    assert result["post_trade_holdings"].to_dict("records") == [
        {"instrument": "A", "post_trade_notional": 6.0},
        {"instrument": "B", "post_trade_notional": 13.0},
        {"instrument": "C", "post_trade_notional": 3.0},
    ]


def test_numpy_qlib_daily_mark_matches_pandas_oracle() -> None:
    holdings, fills, market, previous_mark = _frames()
    expected = mark_holdings_to_qlib_bar_close(
        holdings_df=holdings,
        fills_df=fills,
        execution_market_df=market,
        entry_price_col="open",
        previous_mark_price=previous_mark,
    )
    actual = mark_holdings_to_qlib_bar_close_numpy(
        holdings_df=holdings,
        fills_df=fills,
        execution_market_df=market,
        entry_price_col="open",
        previous_mark_price=previous_mark,
    )
    for column in ["end_notional", "realized_return", "mark_price"]:
        assert actual[column].tolist() == pytest.approx(expected[column].tolist())
    assert actual["missing_return"].tolist() == expected["missing_return"].tolist()


def test_numpy_qlib_daily_mark_preserves_missing_policy() -> None:
    holdings, fills, market, previous_mark = _frames()
    market.loc[market["instrument"].eq("BBB"), "close"] = float("nan")
    expected = mark_holdings_to_qlib_bar_close(
        holdings_df=holdings,
        fills_df=fills,
        execution_market_df=market,
        entry_price_col="open",
        previous_mark_price=previous_mark,
    )
    actual = mark_holdings_to_qlib_bar_close_numpy(
        holdings_df=holdings,
        fills_df=fills,
        execution_market_df=market,
        entry_price_col="open",
        previous_mark_price=previous_mark,
    )
    assert actual["end_notional"].tolist() == pytest.approx(expected["end_notional"].tolist())


def test_qlib_daily_backends_match_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    prediction = pd.DataFrame(
        [
            {
                "datetime": "2024-01-01",
                "instrument": "AAA",
                "horizon": "1d",
                "pred": 1.0,
                "target": 0.0,
            },
            {
                "datetime": "2024-01-01",
                "instrument": "BBB",
                "horizon": "1d",
                "pred": 0.0,
                "target": 0.0,
            },
            {
                "datetime": "2024-01-02",
                "instrument": "AAA",
                "horizon": "1d",
                "pred": 0.0,
                "target": 0.0,
            },
            {
                "datetime": "2024-01-02",
                "instrument": "BBB",
                "horizon": "1d",
                "pred": 1.0,
                "target": 0.0,
            },
        ]
    )
    market = pd.DataFrame(
        [
            {
                "datetime": date,
                "instrument": instrument,
                "open": price,
                "close": price,
                "volume": 1000.0,
                "amount": price * 1000.0,
            }
            for date, prices in [
                ("2024-01-01", {"AAA": 10.0, "BBB": 20.0}),
                ("2024-01-02", {"AAA": 11.0, "BBB": 19.0}),
                ("2024-01-03", {"AAA": 12.0, "BBB": 21.0}),
                ("2024-01-04", {"AAA": 12.0, "BBB": 22.0}),
            ]
            for instrument, price in prices.items()
        ]
    )
    common = dict(
        prediction_df=prediction,
        execution_panel_df=market,
        horizon="1d",
        construction_method="topk",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        signal_diagnostics_enabled=False,
    )
    pandas_result = run_portfolio_backtest(**common, execution_backend="pandas")
    numpy_result = run_portfolio_backtest(**common, execution_backend="numpy")
    for column in ["nav_end", "cash_end", "top_return", "gross_nav_end"]:
        assert numpy_result.account[column].tolist() == pytest.approx(
            pandas_result.account[column].tolist()
        )
    assert numpy_result.backend_usage["mark_to_market"] == {"numpy": 2}
    assert pandas_result.backend_usage["mark_to_market"] == {"pandas": 2}

    calls = 0
    original_numpy_kernel = mark_holdings_to_qlib_bar_close_numpy

    def flaky_numpy_kernel(**kwargs: object) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise NotImplementedError
        return original_numpy_kernel(**kwargs)

    monkeypatch.setattr(
        "factor_kernel.portfolio.engine.mark_holdings_to_qlib_bar_close_numpy",
        flaky_numpy_kernel,
    )
    fallback_result = run_portfolio_backtest(**common, execution_backend="numpy")
    assert fallback_result.backend_usage["mark_to_market"] == {
        "numpy": 1,
        "pandas_fallback": 1,
    }
    assert fallback_result.account["nav_end"].tolist() == pytest.approx(
        pandas_result.account["nav_end"].tolist()
    )


def test_public_execution_backend_is_serialized_and_validated() -> None:
    assert DailyExecutionSpec(execution_backend="numpy").execution_backend == "numpy"
    with pytest.raises(ValueError, match="execution_backend"):
        DailyExecutionSpec(execution_backend="cuda")  # type: ignore[arg-type]


def test_numpy_mark_kernel_falls_back_for_duplicate_fill_keys() -> None:
    holdings, fills, market, previous_mark = _frames()
    fills = pd.concat([fills, fills.iloc[[0]]], ignore_index=True)
    with pytest.raises(NotImplementedError):
        mark_holdings_to_qlib_bar_close_numpy(
            holdings_df=holdings,
            fills_df=fills,
            execution_market_df=market,
            entry_price_col="open",
            previous_mark_price=previous_mark,
        )


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_engines_report_first_signal_execution_date_as_rebalance_anchor(
    execution_backend: str,
) -> None:
    prediction = pd.DataFrame(
        [
            {
                "datetime": date,
                "instrument": instrument,
                "horizon": "1d",
                "pred": pred,
                "target": 0.0,
            }
            for date, preds in [
                ("2024-01-02", {"AAA": 1.0, "BBB": 0.0}),
                ("2024-01-03", {"AAA": 0.0, "BBB": 1.0}),
            ]
            for instrument, pred in preds.items()
        ]
    )
    market = pd.DataFrame(
        [
            {
                "datetime": date,
                "instrument": instrument,
                "open": 10.0,
                "close": 10.0,
                "volume": 1000.0,
                "amount": 10_000.0,
            }
            for date in ("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05")
            for instrument in ("AAA", "BBB")
        ]
    )
    result = run_portfolio_backtest(
        prediction_df=prediction,
        execution_panel_df=market,
        horizon="1d",
        construction_method="topk",
        top_k=1,
        trade_delay=1,
        entry_price="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        signal_diagnostics_enabled=False,
        execution_backend=execution_backend,
    )
    # The panel starts one session before the first signal; the anchor is the execution
    # session of the first signal, not the first panel session.
    assert result.rebalance_anchor_date == pd.Timestamp("2024-01-03")
