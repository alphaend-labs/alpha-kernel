from __future__ import annotations

import importlib.util
import sys

import pytest

from repo_env import REPO_ROOT

SCRIPT_PATH = REPO_ROOT / "scripts" / "benchmark_portfolio_v1_numpy.py"
SPEC = importlib.util.spec_from_file_location("benchmark_portfolio_v1_numpy", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
benchmark_module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark_module
SPEC.loader.exec_module(benchmark_module)


@pytest.mark.parametrize(
    ("improvement", "outcome"),
    [
        (30.0001, "continue_l2"),
        (30.0, "reestimate_l2"),
        (10.0, "reestimate_l2"),
        (9.9999, "abandon_l2"),
    ],
)
def test_decide_l2_preserves_issue_threshold_boundaries(
    improvement: float,
    outcome: str,
) -> None:
    assert benchmark_module.decide_l2(improvement).outcome == outcome


def test_decide_l2_rejects_nonfinite_measurement() -> None:
    with pytest.raises(ValueError, match="must be finite"):
        benchmark_module.decide_l2(float("nan"))


def test_synthetic_case_has_requested_shared_market_domain() -> None:
    signal, market = benchmark_module.build_synthetic_case(
        universe_size=4,
        calendar_days=8,
        signal_days=3,
    )

    assert signal["instrument"].nunique() == 4
    assert signal["datetime"].nunique() == 3
    assert market["instrument"].nunique() == 4
    assert market["datetime"].nunique() == 8
    assert {
        "previous_close",
        "bar_return_close_1d",
    }.issubset(market.columns)


def test_benchmark_report_includes_auditable_decision() -> None:
    report = benchmark_module.run_benchmark(
        universe_size=4,
        calendar_days=8,
        signal_days=2,
        warmup_runs=0,
        timed_runs=1,
        baseline_ms_per_day=1_000.0,
    )

    assert report.measured_account_days > 0
    assert len(report.samples_ms_per_day) == 1
    assert report.p50_ms_per_day > 0.0
    assert report.decision is not None
    assert report.decision.outcome == "continue_l2"
