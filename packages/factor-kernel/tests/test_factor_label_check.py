from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from factor_kernel.factors import FactorRunSpec, run_label_alignment_check
from factor_kernel.factors.eval import label_check


def _fake_label_evaluator(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
    assert expression == "Ref($close, -2) / Ref($close, -1) - 1"
    assert run_spec.market == "csi300"
    return pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]),
            "instrument": ["AAA", "BBB", "AAA", "BBB"],
            "value": [0.01, 0.02, 0.03, 0.05],
        }
    )


def test_run_label_alignment_check_writes_pointwise_summary(tmp_path: Path) -> None:
    panel_path = tmp_path / "execution.parquet"
    pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]),
            "instrument": ["AAA", "BBB", "AAA", "BBB"],
            "label_1d": [0.01, 0.02, 0.03, 0.04],
        }
    ).to_parquet(panel_path, index=False)

    result = run_label_alignment_check(
        execution_panel_path=panel_path,
        provider_uri="/tmp/qlib",
        market="csi300",
        start_date="2024-01-01",
        end_date="2024-01-02",
        output_root=tmp_path / "runs",
        qlib_evaluator=_fake_label_evaluator,
    )

    summary = result["summary"]
    assert summary["local_rows"] == 4
    assert summary["qlib_rows"] == 4
    assert summary["overlap_rows"] == 4
    assert summary["valid_pairs"] == 4
    assert summary["pearson"] == pytest.approx(0.9827076298239906)
    assert summary["spearman"] == pytest.approx(1.0)
    assert summary["mean_abs_diff"] == pytest.approx(0.0025)
    assert summary["max_abs_diff"] == pytest.approx(0.01)
    assert summary["allclose_1e-12_ratio"] == pytest.approx(0.75)
    assert Path(result["comparison_path"]).exists()
    assert Path(result["summary_path"]).exists()


def test_run_label_alignment_check_rejects_empty_overlap(tmp_path: Path) -> None:
    panel_path = tmp_path / "execution.parquet"
    pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-03"]),
            "instrument": ["AAA"],
            "label_1d": [0.01],
        }
    ).to_parquet(panel_path, index=False)

    with pytest.raises(ValueError, match="no rows"):
        run_label_alignment_check(
            execution_panel_path=panel_path,
            provider_uri="/tmp/qlib",
            market="csi300",
            start_date="2024-01-01",
            end_date="2024-01-02",
            output_root=tmp_path / "runs",
            qlib_evaluator=_fake_label_evaluator,
        )


def test_label_check_uses_qlib_source_language_through_public_evaluator(monkeypatch) -> None:
    received: dict[str, object] = {}

    def _evaluate(expression: str, run_spec: FactorRunSpec, **kwargs: object) -> pd.DataFrame:
        received.update(expression=expression, run_spec=run_spec, **kwargs)
        return _fake_label_evaluator(expression, run_spec)

    monkeypatch.setattr(label_check, "evaluate_factor_expression", _evaluate)
    out = label_check._evaluate_qlib_label(
        "Ref($close, -2) / Ref($close, -1) - 1",
        FactorRunSpec("/tmp/qlib", "csi300", "2024-01-01", "2024-01-02"),
        cache_dir="/tmp/cache",
        qlib_evaluator=_fake_label_evaluator,
    )

    assert len(out) == 4
    assert received["expression_language"] == "qlib"
    assert received["qlib_evaluator"] is _fake_label_evaluator
