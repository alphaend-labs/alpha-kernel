from __future__ import annotations

import pandas as pd

from factor_kernel.factors import qlib_backtest_cfg_to_portfolio_v1, run_factor_portfolio_backtest


def _factor_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "instrument": ["AAA", "BBB", "AAA", "BBB"],
            "factor_id": ["factor_001"] * 4,
            "factor_name": ["DemoFactor"] * 4,
            "factor_value": [0.9, 0.1, 0.2, 0.8],
        }
    )


def _execution_panel() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dt, closes in [
        ("2024-01-01", {"AAA": 10.0, "BBB": 20.0}),
        ("2024-01-02", {"AAA": 10.0, "BBB": 20.0}),
        ("2024-01-03", {"AAA": 12.0, "BBB": 18.0}),
        ("2024-01-04", {"AAA": 12.0, "BBB": 19.8}),
    ]:
        for instrument, close in closes.items():
            rows.append(
                {
                    "datetime": dt,
                    "instrument": instrument,
                    "open": close,
                    "close": close,
                    "volume": 1000.0,
                    "amount": close * 1000.0,
                    "label_1d": 0.0,
                    "split": "test",
                }
            )
    return pd.DataFrame(rows)


def test_run_factor_portfolio_backtest_delegates_to_portfolio_v1() -> None:
    result = run_factor_portfolio_backtest(
        _factor_frame(),
        _execution_panel(),
        {
            "horizon": "1d",
            "construction": {"top_k": 1},
            "execution": {"trade_delay": 1, "entry_price": "close"},
            "costs": {"commission_bps": 0.0, "slippage_bps": 0.0},
            "account": {"initial_cash": 1.0},
        },
    )

    assert result.signal_stats["output_rows"] == 4
    assert result.prediction_df["model_name"].unique().tolist() == ["DemoFactor"]
    assert result.backtest_result.target_weights["instrument"].tolist() == ["AAA", "BBB"]
    assert not result.backtest_result.portfolio_curve.empty
    assert result.backtest_result.diagnostics["top_fill_rate"] == 1.0
    assert result.backtest_result.qlib_compatible_metrics["metadata"]["std_ddof"] == 1
    assert (
        "information_ratio"
        in result.backtest_result.qlib_compatible_metrics["excess_return_with_cost"]
    )


def test_qlib_backtest_cfg_to_portfolio_v1_maps_supported_fields_and_records_gaps() -> None:
    cfg = qlib_backtest_cfg_to_portfolio_v1(
        {
            "account": 100000000,
            "benchmark": "SH000300",
            "provider_uri": "/tmp/qlib",
            "region": "cn",
            "exchange_kwargs": {
                "limit_threshold": 0.095,
                "deal_price": "open",
                "open_cost": 0.0005,
                "close_cost": 0.0015,
                "min_cost": 5,
                "trade_unit": 100,
            },
            "strategy": {"topk": 50, "n_drop": 5},
        }
    )

    assert cfg["construction"]["method"] == "qlib_topk_drop"
    assert cfg["construction"]["top_k"] == 50
    assert cfg["construction"]["drop_n"] == 5
    assert cfg["construction"]["risk_degree"] == 0.95
    assert cfg["execution"]["trade_delay"] == 1
    assert cfg["execution"]["entry_price"] == "open"
    assert "accounting_profile" not in cfg["execution"]
    assert cfg["execution"]["missing_return_policy"] == "zero"
    assert cfg["execution"]["trade_unit"] == 100
    assert cfg["execution"]["limit_trade_mode"] == "all_trades"
    assert cfg["costs"]["buy_cost_bps"] == 5.0
    assert cfg["costs"]["sell_cost_bps"] == 15.0
    assert cfg["costs"]["min_cost"] == 5.0
    assert cfg["benchmark"] == {
        "provider_uri": "/tmp/qlib",
        "region": "cn",
        "instrument": "SH000300",
    }
    assert cfg["account"]["initial_cash"] == 100000000.0
    assert cfg["qlib_unmapped"] == {"exchange_kwargs.limit_threshold": 0.095}
