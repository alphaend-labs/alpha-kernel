from __future__ import annotations

from pathlib import Path

import pandas as pd

from factor_kernel.factors.backtest.portfolio_analysis import compute_portfolio_period_metrics
from factor_kernel.factors.viz import (
    save_factor_portfolio_figures,
    save_single_factor_portfolio_figures_from_run,
)


def _portfolio_curve() -> pd.DataFrame:
    dates = pd.to_datetime(["2020-12-30", "2020-12-31", "2021-01-04", "2021-01-05"])
    top_return = [0.01, -0.005, 0.02, 0.0]
    benchmark_return = [0.005, -0.002, 0.01, 0.002]
    out = pd.DataFrame(
        {
            "datetime": dates,
            "top_return": top_return,
            "benchmark_return": benchmark_return,
            "top_excess_return": [
                top - benchmark for top, benchmark in zip(top_return, benchmark_return, strict=True)
            ],
            "top_turnover": [1.0, 0.2, 0.1, 0.0],
            "gross_return": [0.011, -0.004, 0.021, 0.001],
            "cost_drag": [0.001, 0.001, 0.001, 0.001],
            "gross_exposure_end": [1.0, 0.9, 1.0, 1.0],
            "nav_end": [1.01, 1.005, 1.025, 1.025],
        }
    )
    out["cumulative_top_return"] = (1.0 + out["top_return"]).cumprod() - 1.0
    return out


def test_compute_portfolio_period_metrics_outputs_global_and_yearly_rows() -> None:
    metrics = compute_portfolio_period_metrics(
        _portfolio_curve(),
        factor_id="factor_001",
        factor_name="Demo",
    )

    assert metrics["period"].tolist() == ["global", "2020", "2021"]
    assert metrics.loc[metrics["period"] == "global", "n_days"].item() == 4
    assert metrics.loc[metrics["period"] == "2020", "n_days"].item() == 2
    assert metrics.loc[metrics["period"] == "2021", "n_days"].item() == 2
    assert "top_information_ratio" in metrics.columns
    assert metrics["top_average_invested_ratio"].notna().all()


def test_save_factor_portfolio_figures_writes_standard_outputs(tmp_path: Path) -> None:
    performance = pd.DataFrame(
        {
            "factor_id": ["factor_001", "factor_002"],
            "factor_name": ["DemoA", "DemoB"],
            "portfolio_top_information_ratio": [1.2, 0.8],
            "portfolio_top_annualized_return": [0.3, 0.1],
            "portfolio_top_turnover": [0.2, 0.1],
        }
    )
    period_metrics = pd.concat(
        [
            compute_portfolio_period_metrics(
                _portfolio_curve(),
                factor_id="factor_001",
                factor_name="DemoA",
            ),
            compute_portfolio_period_metrics(
                _portfolio_curve(),
                factor_id="factor_002",
                factor_name="DemoB",
            ),
        ],
        ignore_index=True,
    )
    curve_dir = tmp_path / "portfolio"
    curve_dir.mkdir()
    _portfolio_curve().to_parquet(curve_dir / "factor_001_portfolio_curve.parquet", index=False)
    _portfolio_curve().to_parquet(curve_dir / "factor_002_portfolio_curve.parquet", index=False)

    paths = save_factor_portfolio_figures(
        performance_df=performance,
        period_metrics_df=period_metrics,
        curve_dir=curve_dir,
        output_dir=tmp_path / "figures",
        top_n=2,
    )

    assert set(paths) == {"return_ir_scatter", "yearly_return_heatmap", "top_factor_curves"}
    for path in paths.values():
        assert Path(path).exists()


def test_save_single_factor_portfolio_figures_from_run_selects_top_factors(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    curve_dir = run_dir / "portfolio"
    metrics_dir = run_dir / "metrics"
    curve_dir.mkdir(parents=True)
    metrics_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "factor_id": ["factor_001", "factor_002"],
            "factor_name": ["DemoA", "DemoB"],
            "portfolio_top_information_ratio": [0.2, 1.5],
        }
    ).to_csv(metrics_dir / "factor_performance_by_factor.csv", index=False)
    _portfolio_curve().to_parquet(curve_dir / "factor_001_portfolio_curve.parquet", index=False)
    _portfolio_curve().to_parquet(curve_dir / "factor_002_portfolio_curve.parquet", index=False)

    paths = save_single_factor_portfolio_figures_from_run(run_dir, top_n=1)

    assert list(paths) == ["factor_002"]
    assert Path(paths["factor_002"]).exists()


def test_save_single_factor_portfolio_figures_from_run_supports_explicit_factor_ids(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    curve_dir = run_dir / "portfolio"
    curve_dir.mkdir(parents=True)
    _portfolio_curve().to_parquet(curve_dir / "factor_001_portfolio_curve.parquet", index=False)
    _portfolio_curve().to_parquet(curve_dir / "factor_002_portfolio_curve.parquet", index=False)

    paths = save_single_factor_portfolio_figures_from_run(run_dir, factor_ids=["factor_001"])

    assert list(paths) == ["factor_001"]
    assert Path(paths["factor_001"]).exists()
