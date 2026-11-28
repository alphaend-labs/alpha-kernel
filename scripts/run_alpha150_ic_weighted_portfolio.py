#!/usr/bin/env python3
"""Run the Alpha150 rolling Pearson IC-weighted factor-combination backtest."""

from pathlib import Path

from run_alpha150_equal_weight_portfolio import ROOT, parse_args, run

DEFAULT_CONFIG = (
    ROOT / "packages" / "model-bench" / "configs" / "factors" / "alpha150_rolling_ic_portfolio.yaml"
)


if __name__ == "__main__":
    run(parse_args(default_config=Path(DEFAULT_CONFIG), description=__doc__))
