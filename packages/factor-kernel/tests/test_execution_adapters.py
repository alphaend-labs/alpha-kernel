from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.portfolio.execution import execute_qlib_daily_orders
from factor_kernel.portfolio.execution_adapters import execute_pandas_daily_intents
from factor_kernel.portfolio.execution_coordinator import execute_daily_intents
from factor_kernel.portfolio.execution_schema import (
    AccountStateBatch,
    ExecutionPolicy,
    MarketStateBatch,
    OrderIntentBatch,
)


def test_pandas_adapter_matches_native_core_and_materializes_compatible_fills() -> None:
    orders = pd.DataFrame(
        [
            {
                "signal_date": pd.Timestamp("2024-01-01"),
                "execution_date": pd.Timestamp("2024-01-02"),
                "instrument": "BUY",
                "side": "buy",
                "prev_notional": 0.0,
                "target_notional": 1.0,
                "execution_sequence": 0,
                "priority": 2.0,
            },
            {
                "signal_date": pd.Timestamp("2024-01-01"),
                "execution_date": pd.Timestamp("2024-01-02"),
                "instrument": "SELL",
                "side": "sell",
                "prev_notional": 10.0,
                "target_notional": 0.0,
                "execution_sequence": 9,
                "priority": 1.0,
            },
        ]
    )
    market_frame = pd.DataFrame(
        {
            "instrument": ["BUY", "SELL"],
            "close": [2.0, 2.0],
            "is_suspended_flag": [False, False],
            "is_limit_up_flag": [False, False],
            "is_limit_down_flag": [False, False],
            "trade_factor": [1.0, 1.0],
        }
    )
    policy = ExecutionPolicy(budget_policy="qlib_equal", risk_degree=1.0)

    adapted = execute_pandas_daily_intents(
        orders_df=orders,
        execution_market_df=market_frame,
        current_holdings_df=pd.DataFrame([{"instrument": "SELL", "current_notional": 10.0}]),
        cash_before=0.0,
        nav=10.0,
        entry_price_col="close",
        policy=policy,
    )
    native = execute_daily_intents(
        OrderIntentBatch(
            instrument=np.array(["BUY", "SELL"]),
            side=np.array(["buy", "sell"]),
            requested_notional=np.array([1.0, 0.0]),
            previous_notional=np.array([0.0, 10.0]),
            priority=np.array([2.0, 1.0]),
            execution_sequence=np.array([0, 9]),
        ),
        MarketStateBatch(
            instrument=np.array(["BUY", "SELL"]),
            present=np.array([True, True]),
            price=np.array([2.0, 2.0]),
            suspended=np.array([False, False]),
            limit_up=np.array([False, False]),
            limit_down=np.array([False, False]),
            trade_factor=np.array([1.0, 1.0]),
        ),
        AccountStateBatch(
            instrument=np.array(["SELL"]),
            holding_notional=np.array([10.0]),
            cash=0.0,
        ),
        policy,
    )

    assert adapted.execution.fills.instrument.tolist() == native.fills.instrument.tolist()
    assert adapted.execution.fills.status.tolist() == native.fills.status.tolist()
    np.testing.assert_allclose(adapted.execution.fills.fill_notional, native.fills.fill_notional)
    assert adapted.orders.set_index("instrument").loc["BUY", "delta_notional"] == pytest.approx(
        10.0
    )
    assert adapted.fills["instrument"].tolist() == ["SELL", "BUY"]
    assert adapted.fills["fill_notional"].tolist() == pytest.approx([-10.0, 10.0])
    assert adapted.fills["fill_amount"].tolist() == pytest.approx([5.0, 5.0])
    assert adapted.fills["fill_weight"].tolist() == pytest.approx([-1.0, 1.0])


def test_adapter_handles_empty_orders_without_market_materialization() -> None:
    adapted = execute_pandas_daily_intents(
        orders_df=pd.DataFrame(columns=["instrument", "side", "prev_notional", "target_notional"]),
        execution_market_df=pd.DataFrame(),
        current_holdings_df=pd.DataFrame([{"instrument": "HELD", "current_notional": 4.0}]),
        cash_before=6.0,
        nav=10.0,
        entry_price_col="close",
        policy=ExecutionPolicy(),
    )

    assert adapted.orders.empty
    assert adapted.fills.empty
    assert adapted.execution.fills.intent_index.size == 0
    assert adapted.execution.account.instrument.tolist() == ["HELD"]
    assert adapted.execution.account.holding_notional.tolist() == pytest.approx([4.0])
    assert adapted.execution.account.cash_end == pytest.approx(6.0)


def test_adapter_handles_nonempty_orders_with_empty_market() -> None:
    adapted = execute_pandas_daily_intents(
        orders_df=pd.DataFrame(
            [
                {
                    "instrument": "MISSING",
                    "side": "buy",
                    "prev_notional": 0.0,
                    "target_notional": 10.0,
                }
            ]
        ),
        execution_market_df=pd.DataFrame(
            columns=[
                "instrument",
                "close",
                "is_suspended_flag",
                "is_limit_up_flag",
                "is_limit_down_flag",
            ]
        ),
        current_holdings_df=pd.DataFrame(columns=["instrument", "current_notional"]),
        cash_before=10.0,
        nav=10.0,
        entry_price_col="close",
        policy=ExecutionPolicy(),
    )

    assert adapted.execution.fills.status.tolist() == ["no_market_data"]
    assert adapted.fills["fill_notional"].tolist() == pytest.approx([0.0])


def test_adapter_zero_delta_fill_weight_is_warning_free() -> None:
    orders = pd.DataFrame(
        [
            {
                "instrument": "HELD",
                "side": "hold",
                "prev_notional": 10.0,
                "target_notional": 10.0,
            }
        ]
    )
    market = pd.DataFrame(
        {
            "instrument": ["HELD"],
            "close": [1.0],
            "is_suspended_flag": [False],
            "is_limit_up_flag": [False],
            "is_limit_down_flag": [False],
        }
    )

    adapted = execute_pandas_daily_intents(
        orders_df=orders,
        execution_market_df=market,
        current_holdings_df=pd.DataFrame([{"instrument": "HELD", "current_notional": 10.0}]),
        cash_before=0.0,
        nav=10.0,
        entry_price_col="close",
        policy=ExecutionPolicy(),
    )

    assert adapted.fills["status"].tolist() == ["no_trade"]
    assert adapted.fills["fill_weight"].tolist() == pytest.approx([0.0])


def test_compatible_fill_frame_preserves_special_date_dtypes() -> None:
    orders = pd.DataFrame(
        {
            "signal_date": pd.Series(
                pd.to_datetime(["2024-01-01"], utc=True), dtype="datetime64[ns, UTC]"
            ),
            "execution_date": pd.Series(pd.Categorical(["2024-01-02"])),
            "instrument": ["BUY"],
            "side": ["buy"],
            "prev_notional": [0.0],
            "target_notional": [10.0],
        }
    )
    market = pd.DataFrame(
        {
            "instrument": ["BUY"],
            "close": [2.0],
            "is_suspended_flag": [False],
            "is_limit_up_flag": [False],
            "is_limit_down_flag": [False],
        }
    )

    result = execute_pandas_daily_intents(
        orders_df=orders,
        execution_market_df=market,
        current_holdings_df=pd.DataFrame(columns=["instrument", "current_notional"]),
        cash_before=100.0,
        nav=100.0,
        entry_price_col="close",
        policy=ExecutionPolicy(budget_policy="target_notional"),
    )

    assert str(result.fills["signal_date"].dtype) == "datetime64[ns, UTC]"
    assert isinstance(result.fills["execution_date"].dtype, pd.CategoricalDtype)


def test_legacy_qlib_facade_uses_actual_sell_cash() -> None:
    orders = pd.DataFrame(
        [
            {
                "instrument": "MISSING_SELL",
                "side": "sell",
                "prev_notional": 10.0,
                "target_notional": 0.0,
                "execution_sequence": 0,
            },
            {
                "instrument": "BUY",
                "side": "buy",
                "prev_notional": 0.0,
                "target_notional": 0.0,
                "execution_sequence": 1,
            },
        ]
    )
    market = pd.DataFrame(
        {
            "instrument": ["BUY"],
            "close": [1.0],
            "is_suspended_flag": [False],
            "is_limit_up_flag": [False],
            "is_limit_down_flag": [False],
        }
    )

    resolved, fills = execute_qlib_daily_orders(
        orders_df=orders,
        execution_market_df=market,
        entry_price_col="close",
        commission_bps=0.0,
        slippage_bps=0.0,
        current_holdings_df=pd.DataFrame(
            [{"instrument": "MISSING_SELL", "current_notional": 10.0}]
        ),
        cash_before=0.0,
        risk_degree=1.0,
        nav=10.0,
    )

    assert resolved.set_index("instrument").loc["BUY", "delta_notional"] == pytest.approx(0.0)
    by_instrument = fills.set_index("instrument")
    assert by_instrument.loc["MISSING_SELL", "status"] == "no_market_data"
    assert by_instrument.loc["BUY", "fill_notional"] == pytest.approx(0.0)


def test_execution_contract_is_available_from_lazy_public_namespace() -> None:
    from factor_kernel.portfolio import EXECUTION_SCHEMA_VERSION
    from factor_kernel.portfolio import ExecutionPolicy as PublicPolicy
    from factor_kernel.portfolio import execute_daily_intents as public_execute
    from factor_kernel.portfolio import (
        execute_pandas_daily_intents as public_pandas_execute,
    )

    assert EXECUTION_SCHEMA_VERSION == "1.1.0"
    assert PublicPolicy is ExecutionPolicy
    assert public_execute is execute_daily_intents
    assert public_pandas_execute is execute_pandas_daily_intents
