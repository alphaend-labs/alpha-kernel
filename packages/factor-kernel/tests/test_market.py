"""Unit tests for market panel preparation and ADV calculation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.portfolio.market import compute_adv_notional, prepare_execution_panel


def test_compute_adv_notional_no_lookahead_and_initial_nan() -> None:
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    df = pd.DataFrame(
        {
            "datetime": dates,
            "instrument": ["A"] * 6,
            "amount": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
        }
    )
    # window = 3
    adv = compute_adv_notional(df, adv_window=3)
    # t=0 (2024-01-01): no prior history -> NaN
    # t=1 (2024-01-02): 1 prior day (100) < 3 -> NaN
    # t=2 (2024-01-03): 2 prior days (100, 200) < 3 -> NaN
    # t=3 (2024-01-04): 3 prior days (100, 200, 300) -> mean = 200
    # t=4 (2024-01-05): 3 prior days (200, 300, 400) -> mean = 300
    # t=5 (2024-01-06): 3 prior days (300, 400, 500) -> mean = 400
    assert np.isnan(adv.iloc[0])
    assert np.isnan(adv.iloc[1])
    assert np.isnan(adv.iloc[2])
    assert adv.iloc[3] == pytest.approx(200.0)
    assert adv.iloc[4] == pytest.approx(300.0)
    assert adv.iloc[5] == pytest.approx(400.0)


def test_compute_adv_notional_instrument_isolation() -> None:
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    df = pd.DataFrame(
        {
            "datetime": list(dates) * 2,
            "instrument": ["A"] * 4 + ["B"] * 4,
            "amount": [10.0, 20.0, 30.0, 40.0, 100.0, 200.0, 300.0, 400.0],
        }
    ).sort_values(["datetime", "instrument"], ignore_index=True)

    adv = compute_adv_notional(df, adv_window=2)
    df_result = df.copy()
    df_result["adv"] = adv

    a_rows = (
        df_result[df_result["instrument"] == "A"].sort_values("datetime").reset_index(drop=True)
    )
    b_rows = (
        df_result[df_result["instrument"] == "B"].sort_values("datetime").reset_index(drop=True)
    )

    assert np.isnan(a_rows.loc[0, "adv"])
    assert np.isnan(a_rows.loc[1, "adv"])
    assert a_rows.loc[2, "adv"] == pytest.approx(15.0)  # (10 + 20) / 2
    assert a_rows.loc[3, "adv"] == pytest.approx(25.0)  # (20 + 30) / 2

    assert np.isnan(b_rows.loc[0, "adv"])
    assert np.isnan(b_rows.loc[1, "adv"])
    assert b_rows.loc[2, "adv"] == pytest.approx(150.0)  # (100 + 200) / 2
    assert b_rows.loc[3, "adv"] == pytest.approx(250.0)  # (200 + 300) / 2


def test_compute_adv_notional_non_positive_and_nan_handling() -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    df = pd.DataFrame(
        {
            "datetime": dates,
            "instrument": ["A"] * 5,
            "amount": [100.0, 0.0, -50.0, np.nan, 200.0],
        }
    )
    adv = compute_adv_notional(df, adv_window=2)
    # Non-positive and NaN values are coerced to NaN and not counted as valid positive trading
    # t=0: nan
    # t=1: nan
    # t=2: prior: [100, 0(nan)] -> only 1 valid day -> nan
    # t=3: prior: [0(nan), -50(nan)] -> 0 valid -> nan
    # t=4: prior: [-50(nan), nan] -> 0 valid -> nan
    assert adv.isna().all()


def test_prepare_execution_panel_adv_window_and_column() -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    panel = pd.DataFrame(
        {
            "datetime": dates,
            "instrument": ["A"] * 5,
            "open": [10.0, 10.5, 11.0, 10.8, 11.2],
            "close": [10.2, 10.8, 10.9, 11.1, 11.5],
            "amount": [1000.0, 1200.0, 1100.0, 1300.0, 1400.0],
            "vwap": [10.1, 10.7, 10.95, 11.0, 11.35],
        }
    )
    result = prepare_execution_panel(panel, adv_window=2)
    assert "adv_notional" in result.columns
    assert np.isnan(result["adv_notional"].iloc[0])
    assert np.isnan(result["adv_notional"].iloc[1])
    assert result["adv_notional"].iloc[2] == pytest.approx(1100.0)
    assert result["adv_notional"].iloc[3] == pytest.approx(1150.0)
    assert result["adv_notional"].iloc[4] == pytest.approx(1200.0)

    # adv_window <= 0 raises ValueError
    with pytest.raises(ValueError, match="adv_window must be at least 1"):
        prepare_execution_panel(panel, adv_window=0)


def test_absent_asset_day_invalidates_adv_window() -> None:
    panel = pd.DataFrame(
        {
            "datetime": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-03"],
            "instrument": ["A", "B", "A", "B"],
            "amount": [100.0, 200.0, 300.0, 400.0],
        }
    )
    adv = compute_adv_notional(panel, adv_window=2)
    assert np.isnan(adv.iloc[2])


def test_duplicate_asset_day_cannot_enter_adv_window() -> None:
    panel = pd.DataFrame(
        {"datetime": ["2024-01-01"] * 2, "instrument": ["A"] * 2, "amount": [100.0, 200.0]}
    )
    with pytest.raises(ValueError, match="unique"):
        compute_adv_notional(panel, adv_window=1)


def test_adv_warmup_validation_exact_sufficient() -> None:
    from factor_kernel.portfolio import validate_portfolio_v1_adv_warmup

    # 2 warmup days: 2024-01-01, 2024-01-02
    # Signal on 2024-01-02, trade_delay=1 -> first execution on 2024-01-03
    # Exactly adv_window=2 days prior to first execution
    dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    exec_panel = pd.DataFrame(
        [
            {"datetime": d, "instrument": inst, "amount": 1000.0, "open": 10.0, "close": 10.0}
            for d in dates
            for inst in ["AAA", "BBB"]
        ]
    )
    predictions = pd.DataFrame(
        [
            {"datetime": "2024-01-02", "instrument": "AAA", "score": 1.0},
            {"datetime": "2024-01-02", "instrument": "BBB", "score": 0.5},
            {"datetime": "2024-01-03", "instrument": "AAA", "score": 1.0},
            {"datetime": "2024-01-03", "instrument": "BBB", "score": 0.5},
        ]
    )

    # Exactly 2 warmup days prior to first execution (2024-01-03) -> must pass
    validate_portfolio_v1_adv_warmup(
        prediction_df=predictions,
        execution_panel_df=exec_panel,
        adv_window=2,
        trade_delay=1,
        impact_model="sqrt",
    )


def test_adv_warmup_validation_insufficient_history() -> None:
    from factor_kernel.portfolio import validate_portfolio_v1_adv_warmup

    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    exec_panel = pd.DataFrame(
        [
            {"datetime": d, "instrument": inst, "amount": 1000.0, "open": 10.0, "close": 10.0}
            for d in dates
            for inst in ["AAA", "BBB"]
        ]
    )
    predictions = pd.DataFrame(
        [
            {"datetime": "2024-01-02", "instrument": "AAA", "score": 1.0},
            {"datetime": "2024-01-02", "instrument": "BBB", "score": 0.5},
        ]
    )

    # First execution is 2024-01-03. Prior trading days: only 1 (2024-01-02). Required: 2.
    with pytest.raises(ValueError) as exc_info:
        validate_portfolio_v1_adv_warmup(
            prediction_df=predictions,
            execution_panel_df=exec_panel,
            adv_window=2,
            trade_delay=1,
            impact_model="sqrt",
        )
    msg = str(exc_info.value)
    assert "2024-01-03" in msg  # first execution date
    assert "2" in msg  # required window
    assert "2024-01-02" in msg  # available date
    assert "AAA" in msg and "BBB" in msg  # instruments


def test_adv_warmup_validation_missing_instrument_day() -> None:
    from factor_kernel.portfolio import validate_portfolio_v1_adv_warmup

    dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    rows = []
    for d in dates:
        rows.append(
            {"datetime": d, "instrument": "AAA", "amount": 1000.0, "open": 10.0, "close": 10.0}
        )
        # BBB is missing on 2024-01-01 in the warmup window
        if d != "2024-01-01":
            rows.append(
                {"datetime": d, "instrument": "BBB", "amount": 1000.0, "open": 10.0, "close": 10.0}
            )
    exec_panel = pd.DataFrame(rows)

    predictions = pd.DataFrame(
        [
            {"datetime": "2024-01-02", "instrument": "AAA", "score": 1.0},
            {"datetime": "2024-01-02", "instrument": "BBB", "score": 0.5},
        ]
    )

    with pytest.raises(ValueError) as exc_info:
        validate_portfolio_v1_adv_warmup(
            prediction_df=predictions,
            execution_panel_df=exec_panel,
            adv_window=2,
            trade_delay=1,
            impact_model="sqrt",
        )
    msg = str(exc_info.value)
    assert "BBB" in msg
    assert "2024-01-01" in msg
    assert "2024-01-03" in msg


def test_adv_warmup_validation_disabled_impact_skips() -> None:
    from factor_kernel.portfolio import validate_portfolio_v1_adv_warmup

    dates = ["2024-01-02", "2024-01-03"]
    exec_panel = pd.DataFrame(
        [
            {"datetime": d, "instrument": "AAA", "amount": 1000.0, "open": 10.0, "close": 10.0}
            for d in dates
        ]
    )
    predictions = pd.DataFrame([{"datetime": "2024-01-02", "instrument": "AAA", "score": 1.0}])

    # With disabled impact, insufficient history does not raise
    validate_portfolio_v1_adv_warmup(
        prediction_df=predictions,
        execution_panel_df=exec_panel,
        adv_window=20,
        trade_delay=1,
        impact_model="disabled",
    )
