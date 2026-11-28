from __future__ import annotations

from pathlib import Path

import pandas as pd

from factor_kernel.factors.eval.reports import write_factor_performance_report


def test_write_factor_performance_report_outputs_tables(tmp_path: Path) -> None:
    records = [
        {
            "factor_id": "factor_001",
            "factor_name": "A",
            "window_name": "source",
            "layered_rankic_mean": 0.1,
            "portfolio_top_annualized_return": 0.2,
        },
        {
            "factor_id": "factor_002",
            "factor_name": "B",
            "window_name": "source",
            "layered_rankic_mean": 0.2,
            "portfolio_top_annualized_return": 0.4,
        },
    ]

    paths = write_factor_performance_report(
        records,
        tmp_path,
        correlation_group_cols=["window_name"],
    )

    performance = pd.read_csv(paths["performance_path"])
    correlation = pd.read_csv(paths["correlation_path"])
    assert performance["factor_id"].tolist() == ["factor_001", "factor_002"]
    assert not correlation.empty
    assert Path(paths["manifest_path"]).exists()
