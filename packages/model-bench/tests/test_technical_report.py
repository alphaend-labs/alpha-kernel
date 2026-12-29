"""Check that the report matches its public results and fails on misaligned inputs."""

import json
import runpy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from repo_env import REPO_ROOT

RESULTS = REPO_ROOT / "docs/reports/technical_report"


def test_report_tables_match_results() -> None:
    report = RESULTS.with_suffix(".md").read_text()
    quick = json.loads((RESULTS / "quickstart.json").read_text())
    assert f"| Mean test RankIC | {quick['rankic_mean']:+.4f} |" in report
    assert (
        f"| Annualized net excess return, local compound | {quick['annualized_excess_return']:.2%} |"
        in report
    )
    assert f"| Annualized trading cost, arithmetic | {quick['annualized_cost']:.2%} |" in report
    assert f"| Elapsed time, one run | {quick['seconds']:.3f} s |" in report
    daily = json.loads((RESULTS / "backtests.json").read_text())
    for key, name in (
        ("qlib", "Qlib"),
        ("pandas", "Portfolio (pandas)"),
        ("numpy", "Portfolio (NumPy)"),
    ):
        row = daily[key]
        assert row["days"] == 935
        diffs = row["max_abs_vs_qlib"]
        values = " | ".join(
            f"{diffs[k] * 10000:.5f}" for k in ("return", "bench", "cost", "excess_return")
        )
        assert f"| {name} | {row['seconds']:.3f} | {values} |" in report
    batches = json.loads((RESULTS / "batch.json").read_text())["ablations"]
    assert [x["factor_count"] for x in batches] == [158, 82]
    for batch, name in zip(batches, ("Alpha158 (158)", "WQ101 (82)"), strict=True):
        for field in ("consistency_baseline_vs_fusion", "consistency_baseline_vs_full"):
            assert batch[field] == {
                "common_success": batch["factor_count"],
                "nan_mismatches": 0,
                "max_abs_diff": 0,
            }
        for mode, label in zip(
            batch["modes"],
            ("Independent", "Merged reads", "Merged reads + shared graph"),
            strict=True,
        ):
            calls = mode["stats"]["provider_physical_calls"]
            assert (
                f"| {name} | {label} | {len(mode['samples_s'])} | {calls} | {mode['p50_s']:.2f} | {mode['speedup_vs_baseline']:.2f}× |"
                in report
            )


@pytest.mark.parametrize(
    ("driver", "function"), [("batch", "compare_panels"), ("catalog", "compare_panels_detailed")]
)
def test_report_comparisons_require_matching_keys(driver, function) -> None:
    compare = runpy.run_path(str(REPO_ROOT / "scripts" / f"benchmark_report_{driver}.py"))[function]
    panel = pd.DataFrame(
        {"datetime": [1, 2], "instrument": ["A", "A"], "factor_value": [0.2, np.nan]}
    )

    def factor(frame):
        return SimpleNamespace(spec=SimpleNamespace(factor_id="x"), status="success", panel=frame)

    original = [factor(panel)]
    assert compare(original, [factor(panel.iloc[::-1])])["common_success"] == 1
    with pytest.raises(ValueError):
        compare(original, [factor(panel.assign(instrument="B"))])
    with pytest.raises(ValueError):
        compare(original, [])
    with pytest.raises(ValueError):
        compare(original, original * 2)
