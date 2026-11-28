import pandas as pd
import pytest

from factor_kernel.portfolio import run_portfolio_backtest


@pytest.mark.spec("SPEC-0020")
def test_open_accounting_marks_each_price_move_once():
    # The former open-to-next-close path credited the 10 -> 20 move twice,
    # turning a 100% buy-and-hold gain into 300%.
    dates = pd.bdate_range("2024-01-02", periods=5)
    panel = pd.DataFrame(
        {
            "datetime": dates,
            "instrument": "AAA",
            "open": [10.0, 10.0, 10.0, 20.0, 20.0],
            "close": [10.0, 10.0, 20.0, 20.0, 20.0],
        }
    )
    signals = pd.DataFrame(
        {"datetime": dates[:2], "instrument": "AAA", "horizon": "1d", "pred": 1.0, "target": 0.0}
    )
    options = dict(entry_price="open", top_k=1, commission_bps=0, slippage_bps=0)
    with pytest.raises(TypeError, match="accounting_profile"):
        run_portfolio_backtest(signals, panel, accounting_profile="forward_return", **options)

    actual = run_portfolio_backtest(signals, panel, **options)
    assert actual.account["nav_end"].tolist() == pytest.approx([1.0, 2.0])
