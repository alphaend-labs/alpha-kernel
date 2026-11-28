from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from factor_kernel.factors import FactorRunSpec
from factor_kernel.factors.eval.reference_compare import (
    FactorCompareWindow,
    _parse_window_arg,
    run_factor_reference_compare,
)


def _fake_qlib_evaluator(expression: str, _: FactorRunSpec) -> pd.DataFrame:
    assert expression in {"$close", "$volume"}
    values = [1.0, 2.0, 3.0, 4.0] if expression == "$close" else [4.0, 3.0, 2.0, 1.0]
    return pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]),
            "instrument": ["AAA", "BBB", "AAA", "BBB"],
            "value": values,
        }
    )


def test_parse_window_arg_accepts_custom_cli_window() -> None:
    window = _parse_window_arg("portfolio_2020_2025,2020-01-01,2025-12-30,2025-12-31")

    assert window == FactorCompareWindow(
        "portfolio_2020_2025",
        "2020-01-01",
        "2025-12-30",
        "2025-12-31",
    )


def test_run_factor_reference_compare_writes_performance_report(tmp_path: Path) -> None:
    library_path = tmp_path / "factors.csv"
    library_path.write_text(
        "factor_name,factor_expression,Rank IC,Rank ICIR,"
        "1day.excess_return_with_cost.information_ratio,"
        "1day.excess_return_with_cost.annualized_return\n"
        "CloseRank,$close,0.1,0.2,0.3,0.4\n"
        "VolumeRank,$volume,-0.1,-0.2,-0.3,-0.4\n",
        encoding="utf-8",
    )
    execution_path = tmp_path / "execution.parquet"
    pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]),
            "instrument": ["AAA", "BBB", "AAA", "BBB"],
            "label_1d": [0.01, 0.02, 0.03, 0.04],
            "split": ["test"] * 4,
        }
    ).to_parquet(execution_path, index=False)

    result = run_factor_reference_compare(
        library_path=library_path,
        execution_panel_path=execution_path,
        provider_uri="/tmp/qlib",
        windows=[FactorCompareWindow("unit", "2024-01-01", "2024-01-02", "2024-01-02")],
        output_root=tmp_path / "runs",
        cache_root=tmp_path / "cache",
        run_name="unit",
        qlib_evaluator=_fake_qlib_evaluator,
    )

    performance = pd.read_csv(result["report_paths"]["performance_path"])
    assert performance["factor_id"].tolist() == ["factor_001", "factor_002"]
    assert set(performance["support_status"]) == {"success"}
    assert "reference_rank_ic" in performance.columns
    assert "layered_rankic_mean" in performance.columns
    assert Path(result["report_paths"]["correlation_path"]).exists()


def test_reference_compare_uses_execution_plan_to_block_planned_operators(tmp_path: Path) -> None:
    library_path = tmp_path / "factors.csv"
    library_path.write_text(
        'factor_name,factor_expression\nPlanned,"TS_QUANTILE_FULL_DOMAIN($close, 0.5)"\n',
        encoding="utf-8",
    )
    execution_path = tmp_path / "execution.parquet"
    pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-01", "2024-01-01"]),
            "instrument": ["AAA", "BBB"],
            "label_1d": [0.01, 0.02],
            "split": ["test", "test"],
        }
    ).to_parquet(execution_path, index=False)

    def _unexpected_backend(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        raise AssertionError(f"planned factor unexpectedly reached backend: {expression}")

    result = run_factor_reference_compare(
        library_path=library_path,
        execution_panel_path=execution_path,
        provider_uri="/tmp/qlib",
        windows=[FactorCompareWindow("unit", "2024-01-01", "2024-01-01", "2024-01-01")],
        output_root=tmp_path / "runs",
        cache_root=tmp_path / "cache",
        run_name="planned",
        qlib_evaluator=_unexpected_backend,
    )
    performance = pd.read_csv(result["report_paths"]["performance_path"])

    assert performance["support_status"].tolist() == ["planned_operator"]


def test_reference_compare_honors_factor_source_profile_and_records_manifest(
    tmp_path: Path,
) -> None:
    library_path = tmp_path / "factors.csv"
    library_path.write_text(
        "factor_name,factor_expression,expression_language,source_profile\n"
        'AlphaLoopStd,"STD($close) + $close",alphaloop,alphaloop_function_lib_v1\n',
        encoding="utf-8",
    )
    execution_path = tmp_path / "execution.parquet"
    pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]),
            "instrument": ["AAA", "BBB", "AAA", "BBB"],
            "label_1d": [0.01, 0.02, 0.03, 0.04],
            "split": ["test"] * 4,
        }
    ).to_parquet(execution_path, index=False)

    result = run_factor_reference_compare(
        library_path=library_path,
        execution_panel_path=execution_path,
        provider_uri="/tmp/qlib",
        windows=[FactorCompareWindow("unit", "2024-01-01", "2024-01-02", "2024-01-02")],
        output_root=tmp_path / "runs",
        cache_root=tmp_path / "cache",
        run_name="profile",
        qlib_evaluator=_fake_qlib_evaluator,
    )

    performance = pd.read_csv(result["report_paths"]["performance_path"])
    assert performance["support_status"].tolist() == ["success"]
    manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["source_profiles"] == [
        {
            "name": "alphaloop_function_lib_v1",
            "version": "1",
            "fingerprint": manifest["source_profiles"][0]["fingerprint"],
            "applied_mappings": ["STD/1->CS_STD_SAMPLE"],
        }
    ]
    assert len(manifest["source_profiles"][0]["fingerprint"]) == 64
