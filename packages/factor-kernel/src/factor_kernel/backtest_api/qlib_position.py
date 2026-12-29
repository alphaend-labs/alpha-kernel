"""Position loaded by Qlib only when running the daily Qlib backend."""

from qlib.backtest.position import Position


class DeterministicPosition(Position):
    """Keep valuation and sell execution independent of set iteration order."""

    def get_stock_list(self) -> list[str]:
        return sorted(super().get_stock_list())
