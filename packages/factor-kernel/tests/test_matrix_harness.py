from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_kernel.conformance import NumpyFactorAdapter, PandasFactorAdapter
from factor_kernel.conformance.matrix_harness import (
    FactorCase,
    HarnessConfig,
    OperatorCase,
    _safe_speedup,
    compare_matrices,
    compare_value_frames,
    run_factor_harness,
    run_multi_backend_factor_harness,
    run_multi_backend_operator_harness,
    run_operator_harness,
    write_harness_reports,
)
from factor_kernel.factors import FactorRunSpec

_EXPECTED_VARIANCE_CASE_SPELLINGS = (
    "STD",
    "TS_CORR",
    "TS_CORR_SEQUENCE",
    "TS_COVARIANCE",
    "TS_COVARIANCE_SEQUENCE",
    "TS_STD",
    "TS_VAR",
    "TS_ZSCORE",
    "VAR",
)


def test_compare_matrices_requires_numeric_and_missing_value_agreement() -> None:
    comparison = compare_matrices(
        np.array([[1.0, np.nan, np.inf], [2.0, 3.0, 4.0]]),
        np.array([[1.0 + 1e-13, np.nan, np.inf], [2.0, np.nan, 4.0]]),
    )

    assert not comparison.passed
    assert comparison.nan_mismatch_count == 1
    assert comparison.numeric_mismatch_count == 0
    assert comparison.compared_values == 3
    assert comparison.max_tolerance_ratio is not None


def test_compare_matrices_rejects_shape_drift() -> None:
    comparison = compare_matrices(np.ones((2, 2)), np.ones((1, 4)))

    assert not comparison.passed
    assert comparison.reference_shape == (2, 2)
    assert comparison.candidate_shape == (1, 4)


def test_compare_value_frames_uses_keys_not_input_order() -> None:
    reference = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "instrument": ["AAA", "AAA"],
            "value": [1.0, np.nan],
        }
    )
    candidate = reference.iloc[::-1].copy()

    comparison = compare_value_frames(reference, candidate)

    assert comparison.passed
    assert comparison.common_rows == 2
    assert comparison.reference_only_keys == 0


def test_compare_value_frames_reports_key_drift() -> None:
    reference = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02"]),
            "instrument": ["AAA"],
            "value": [1.0],
        }
    )
    candidate = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02"]),
            "instrument": ["BBB"],
            "value": [1.0],
        }
    )

    comparison = compare_value_frames(reference, candidate)

    assert not comparison.passed
    assert comparison.reference_only_keys == 1
    assert comparison.candidate_only_keys == 1


@dataclass
class _OperatorAdapter:
    name: str
    offset: float = 0.0

    def evaluate_operator(self, case: OperatorCase) -> np.ndarray:
        return np.asarray(case.args[0], dtype=np.float64) + self.offset


@dataclass
class _FactorAdapter:
    name: str
    offset: float = 0.0

    def evaluate_factor(self, case: FactorCase) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02"]),
                "instrument": ["AAA"],
                "value": [float(case.context["value"]) + self.offset],
            }
        )


@dataclass
class _MutatingOperatorAdapter:
    name: str

    def evaluate_operator(self, case: OperatorCase) -> np.ndarray:
        values = case.args[0]
        values += 1.0
        return values


@dataclass
class _FailAfterComparisonAdapter:
    name: str
    calls: int = 0

    def evaluate_operator(self, case: OperatorCase) -> np.ndarray:
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError("only the timed call fails")
        return np.asarray(case.args[0], dtype=np.float64)


@dataclass
class _CallOrderAdapter:
    name: str
    calls: list[str]

    def evaluate_operator(self, case: OperatorCase) -> np.ndarray:
        self.calls.append(self.name)
        return np.asarray(case.args[0], dtype=np.float64)


@dataclass
class _DuplicateKeyFactorAdapter:
    name: str

    def evaluate_factor(self, case: FactorCase) -> pd.DataFrame:
        frame = _FactorAdapter(self.name).evaluate_factor(case)
        return pd.concat([frame, frame], ignore_index=True) if case.factor_id == "bad" else frame


@dataclass
class _SizedFactorAdapter:
    name: str
    rows: int

    def evaluate_factor(self, case: FactorCase) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-02", periods=self.rows),
                "instrument": ["AAA"] * self.rows,
                "value": np.arange(self.rows, dtype=np.float64),
            }
        )


@dataclass
class _NonNumericOperatorAdapter:
    name: str

    def evaluate_operator(self, case: OperatorCase) -> np.ndarray | dict[str, str]:
        if case.case_id == "bad":
            return {"not": "a matrix"}
        return np.asarray(case.args[0], dtype=np.float64)


@dataclass
class _TimedOperatorAdapter:
    name: str
    delay: float = 0.0
    fail_case: str | None = None

    def evaluate_operator(self, case: OperatorCase) -> np.ndarray:
        if self.fail_case == case.case_id:
            raise RuntimeError(f"backend {self.name} failed")
        if self.delay:
            time.sleep(self.delay)
        return np.asarray(case.args[0], dtype=np.float64)


class _UncopyableDataHandle:
    def __deepcopy__(self, memo):
        raise TypeError("data handle must remain shared")


def test_operator_harness_records_conformance_and_speed() -> None:
    records = run_operator_harness(
        [OperatorCase("mean_nan", "TS_MEAN", args=(np.array([[1.0, np.nan]]),))],
        reference=_OperatorAdapter("reference"),
        candidate=_OperatorAdapter("matrix"),
        config=HarnessConfig(warmup_runs=0, timed_runs=2),
    )

    assert len(records) == 1
    assert records[0].status == "success"
    assert records[0].speed is not None
    assert records[0].speed.p50_speedup > 0.0
    assert records[0].comparison_status == "passed"
    assert records[0].timing_status == "success"


def test_operator_harness_clones_input_for_comparison_warmup_and_timing() -> None:
    values = np.zeros((2, 2), dtype=np.float64)

    records = run_operator_harness(
        [OperatorCase("mutating", "ADD", args=(values,))],
        reference=_MutatingOperatorAdapter("reference"),
        candidate=_MutatingOperatorAdapter("candidate"),
        config=HarnessConfig(warmup_runs=1, timed_runs=2),
    )

    assert records[0].status == "success"
    assert np.array_equal(values, np.zeros((2, 2)))


def test_operator_harness_retains_comparison_when_timing_fails() -> None:
    records = run_operator_harness(
        [OperatorCase("timing_failure", "ADD", args=(np.array([[1.0]]),))],
        reference=_OperatorAdapter("reference"),
        candidate=_FailAfterComparisonAdapter("candidate"),
        config=HarnessConfig(warmup_runs=0, timed_runs=2),
    )

    assert records[0].status == "error"
    assert records[0].comparison_status == "passed"
    assert records[0].timing_status == "error"
    assert records[0].comparison is not None
    assert records[0].error == "timing[0]/candidate: RuntimeError: only the timed call fails"


def test_operator_harness_alternates_reference_and_candidate_timing_order() -> None:
    calls: list[str] = []
    records = run_operator_harness(
        [OperatorCase("order", "ADD", args=(np.array([[1.0]]),))],
        reference=_CallOrderAdapter("reference", calls),
        candidate=_CallOrderAdapter("candidate", calls),
        config=HarnessConfig(warmup_runs=0, timed_runs=4),
    )

    assert records[0].status == "success"
    assert calls == [
        "reference",
        "candidate",
        "reference",
        "candidate",
        "candidate",
        "reference",
        "reference",
        "candidate",
        "candidate",
        "reference",
    ]


def test_factor_harness_retains_per_factor_mismatch_and_writes_reports(tmp_path) -> None:
    records = run_factor_harness(
        [FactorCase("factor_001", "TS_MEAN($close, 20)", {"value": 1.0})],
        reference=_FactorAdapter("legacy"),
        candidate=_FactorAdapter("matrix", offset=0.5),
        config=HarnessConfig(warmup_runs=0, timed_runs=2),
    )

    assert records[0].status == "mismatch"
    paths = write_harness_reports(tmp_path, factor_records=records)

    report = pd.read_csv(paths["factor_differential"])
    assert report["status"].tolist() == ["mismatch"]
    assert report["comparison_value_numeric_mismatch_count"].tolist() == [1]
    assert "mismatch" in (tmp_path / "summary.json").read_text(encoding="utf-8")


def test_harness_config_requires_balanced_timed_pairs() -> None:
    with pytest.raises(ValueError, match="even integer"):
        HarnessConfig(timed_runs=1)
    with pytest.raises(ValueError, match="even integer"):
        HarnessConfig(timed_runs=3)


def test_safe_speedup_preserves_clock_resolution_edge_cases() -> None:
    assert _safe_speedup(0.0, 0.0) == 1.0
    assert _safe_speedup(1.0, 0.0) == float("inf")
    assert _safe_speedup(0.0, 1.0) == float("-inf")


def test_factor_harness_accepts_shared_noncopyable_data_handle() -> None:
    records = run_factor_harness(
        [
            FactorCase(
                "factor_with_handle",
                "TS_MEAN($close, 20)",
                {"value": 1.0, "data_handle": _UncopyableDataHandle()},
            )
        ],
        reference=_FactorAdapter("reference"),
        candidate=_FactorAdapter("candidate"),
        config=HarnessConfig(warmup_runs=0, timed_runs=2),
    )

    assert records[0].status == "success"


def test_factor_harness_keeps_comparison_errors_per_case() -> None:
    records = run_factor_harness(
        [
            FactorCase("good_before", "TS_MEAN($close, 20)", {"value": 1.0}),
            FactorCase("bad", "TS_MEAN($close, 20)", {"value": 1.0}),
            FactorCase("good_after", "TS_MEAN($close, 20)", {"value": 1.0}),
        ],
        reference=_FactorAdapter("reference"),
        candidate=_DuplicateKeyFactorAdapter("candidate"),
        config=HarnessConfig(warmup_runs=0, timed_runs=2),
    )

    assert [record.status for record in records] == ["success", "error", "success"]
    assert records[1].comparison_status == "error"
    assert records[1].timing_status == "skipped"
    assert records[1].error is not None
    assert records[1].error.startswith("comparison/compare/harness: ValueError:")


def test_operator_harness_keeps_comparison_errors_per_case() -> None:
    records = run_operator_harness(
        [
            OperatorCase("good_before", "ADD", args=(np.array([[1.0]]),)),
            OperatorCase("bad", "ADD", args=(np.array([[1.0]]),)),
            OperatorCase("good_after", "ADD", args=(np.array([[1.0]]),)),
        ],
        reference=_OperatorAdapter("reference"),
        candidate=_NonNumericOperatorAdapter("candidate"),
        config=HarnessConfig(warmup_runs=0, timed_runs=2),
    )

    assert [record.status for record in records] == ["success", "error", "success"]
    assert records[1].comparison_status == "error"
    assert records[1].timing_status == "skipped"
    assert records[1].error is not None
    assert records[1].error.startswith("comparison/compare/harness: TypeError:")


def test_multi_backend_operator_harness_reports_pairwise_results_and_rank() -> None:
    records = run_multi_backend_operator_harness(
        [OperatorCase("three_way", "ADD", args=(np.array([[1.0]]),))],
        adapters={
            "stable_oracle": _TimedOperatorAdapter("stable_oracle", delay=0.003),
            "numpy": _TimedOperatorAdapter("numpy", delay=0.0005),
            "torch": _TimedOperatorAdapter("torch", delay=0.0015),
        },
        oracle="stable_oracle",
        config=HarnessConfig(warmup_runs=0, timed_runs=2),
    )

    record = records[0]
    assert record.status == "success"
    assert [item.left_backend for item in record.speed] == [
        "stable_oracle",
        "stable_oracle",
        "numpy",
    ]
    assert {item.right_backend for item in record.speed} == {"numpy", "torch"}
    assert [item.rank for item in record.timing if item.rank is not None] == [3, 1, 2]
    assert set(record.pairwise_comparisons) == {
        "stable_oracle__vs__numpy",
        "stable_oracle__vs__torch",
        "numpy__vs__torch",
    }
    assert set(record.oracle_comparisons) == {"numpy", "torch"}
    assert all(comparison.passed for comparison in record.pairwise_comparisons.values())


def test_multi_backend_operator_harness_isolates_backend_failure() -> None:
    records = run_multi_backend_operator_harness(
        [OperatorCase("bad", "ADD", args=(np.array([[1.0]]),))],
        adapters={
            "good_a": _TimedOperatorAdapter("good_a"),
            "bad": _TimedOperatorAdapter("bad", fail_case="bad"),
            "good_b": _TimedOperatorAdapter("good_b"),
        },
        config=HarnessConfig(warmup_runs=0, timed_runs=2),
    )

    record = records[0]
    assert record.status == "error"
    assert record.backend_status == {"good_a": "success", "bad": "error", "good_b": "success"}
    assert set(record.pairwise_comparisons) == {"good_a__vs__good_b"}
    assert record.timing[0].status == "success"
    assert record.timing[1].status == "error"
    assert record.timing[2].status == "success"


def test_multi_backend_factor_harness_compares_keyed_frames() -> None:
    records = run_multi_backend_factor_harness(
        [FactorCase("factor_001", "TS_MEAN($close, 20)", {"value": 1.0})],
        adapters={
            "stable_oracle": _FactorAdapter("stable_oracle"),
            "numpy": _FactorAdapter("numpy"),
            "pandas": _FactorAdapter("pandas", offset=0.25),
        },
        oracle="stable_oracle",
        config=HarnessConfig(warmup_runs=0, timed_runs=2),
    )

    record = records[0]
    assert record.status == "mismatch"
    assert record.pairwise_comparisons["stable_oracle__vs__numpy"].passed
    assert not record.oracle_comparisons["pandas"].passed


def test_multi_backend_oracle_comparison_keeps_oracle_first_orientation() -> None:
    records = run_multi_backend_factor_harness(
        [FactorCase("oracle_second", "TS_MEAN($close, 20)")],
        adapters={
            "candidate": _SizedFactorAdapter("candidate", rows=2),
            "oracle": _SizedFactorAdapter("oracle", rows=1),
        },
        oracle="oracle",
        config=HarnessConfig(warmup_runs=0, timed_runs=2),
    )

    record = records[0]
    pairwise = record.pairwise_comparisons["candidate__vs__oracle"]
    oracle_comparison = record.oracle_comparisons["candidate"]
    assert pairwise.reference_rows == 2
    assert pairwise.candidate_rows == 1
    assert oracle_comparison.reference_rows == 1
    assert oracle_comparison.candidate_rows == 2


def test_multi_backend_requires_two_unique_named_adapters() -> None:
    with pytest.raises(ValueError, match="at least two"):
        run_multi_backend_operator_harness(
            [OperatorCase("one", "ADD", args=(np.ones((1, 1)),))],
            adapters={"only": _TimedOperatorAdapter("only")},
        )
    with pytest.raises(ValueError, match="unique"):
        run_multi_backend_operator_harness(
            [OperatorCase("duplicate", "ADD", args=(np.ones((1, 1)),))],
            adapters={
                "a": _TimedOperatorAdapter("same"),
                "b": _TimedOperatorAdapter("same"),
            },
        )


def test_multi_backend_reports_write_separate_tables(tmp_path) -> None:
    records = run_multi_backend_operator_harness(
        [
            OperatorCase(
                "report_shallow",
                "ADD",
                args=(np.ones((1, 1)),),
                metadata={"expression_depth": 1, "node_count": 2},
            ),
            OperatorCase(
                "report_deep",
                "ADD",
                args=(np.ones((1, 1)),),
                metadata={"expression_depth": 4, "node_count": 8},
            ),
        ],
        adapters={
            "stable_oracle": _TimedOperatorAdapter("stable_oracle"),
            "numpy": _TimedOperatorAdapter("numpy"),
        },
        oracle="stable_oracle",
        config=HarnessConfig(warmup_runs=0, timed_runs=2),
    )

    paths = write_harness_reports(tmp_path, multi_operator_records=records)
    performance = pd.read_csv(paths["backend_performance"])
    speed = pd.read_csv(paths["backend_pairwise_speed"])
    backend_summary = pd.read_csv(paths["backend_summary"])
    speed_summary = pd.read_csv(paths["backend_pairwise_speed_summary"])
    correlation = pd.read_csv(paths["backend_speed_correlation"])
    precision = pd.read_csv(paths["backend_pairwise_precision"])
    oracle = pd.read_csv(paths["backend_oracle_precision"])
    assert set(performance["backend"]) == {"stable_oracle", "numpy"}
    assert set(performance["workload_expression_depth"]) == {1, 4}
    assert len(speed) == 2
    assert not backend_summary.empty
    assert not speed_summary.empty
    assert set(correlation["workload_metric"]) == {"expression_depth", "node_count"}
    assert set(correlation["sample_count"]) == {2}
    assert len(precision) == 2
    assert len(oracle) == 2


def test_reports_group_variance_family_separately(tmp_path) -> None:
    records = run_multi_backend_operator_harness(
        [
            OperatorCase("variance", "TS_VAR", args=(np.ones((1, 2)), 2)),
            OperatorCase("mean", "TS_MEAN", args=(np.ones((1, 2)), 2)),
        ],
        adapters={
            "pandas": _TimedOperatorAdapter("pandas"),
            "numpy": _TimedOperatorAdapter("numpy"),
        },
        allow_unadjudicated=True,
        config=HarnessConfig(warmup_runs=0, timed_runs=2),
    )

    paths = write_harness_reports(tmp_path, multi_operator_records=records)
    summary = pd.read_csv(paths["backend_summary"])
    speed_summary = pd.read_csv(paths["backend_pairwise_speed_summary"])
    assert set(summary["operator_family"]) == {"variance_family", "TS_MEAN"}
    assert set(speed_summary["operator_family"]) == {"variance_family", "TS_MEAN"}


def test_variance_pairwise_report_is_unadjudicated_without_oracle(tmp_path) -> None:
    records = run_multi_backend_operator_harness(
        [OperatorCase("variance", "TS_VAR", args=(np.ones((1, 3)), 2))],
        adapters={
            "pandas": _TimedOperatorAdapter("pandas"),
            "numpy": _TimedOperatorAdapter("numpy"),
        },
        allow_unadjudicated=True,
        config=HarnessConfig(warmup_runs=0, timed_runs=2),
    )

    paths = write_harness_reports(tmp_path, multi_operator_records=records)
    precision = pd.read_csv(paths["backend_pairwise_precision"])

    assert records[0].status == "unadjudicated"
    assert precision["adjudicated"].tolist() == [False]
    assert precision["decision"].tolist() == ["unadjudicated"]
    assert pd.isna(precision["passed"].iloc[0])


def test_factor_variance_family_is_inferred_without_metadata_tag(tmp_path) -> None:
    records = run_multi_backend_factor_harness(
        [FactorCase("variance_factor", "TS_VAR($close, 20)", {"value": 1.0})],
        adapters={
            "pandas": _FactorAdapter("pandas"),
            "numpy": _FactorAdapter("numpy", offset=0.5),
        },
        allow_unadjudicated=True,
        config=HarnessConfig(warmup_runs=0, timed_runs=2),
    )

    paths = write_harness_reports(tmp_path, multi_factor_records=records)
    precision = pd.read_csv(paths["backend_pairwise_precision"])

    assert records[0].status == "unadjudicated"
    assert precision["operator_family"].tolist() == ["variance_family"]
    assert precision["adjudicated"].tolist() == [False]
    assert precision["decision"].tolist() == ["unadjudicated"]
    assert pd.isna(precision["passed"].iloc[0])


@pytest.mark.parametrize(
    "operator",
    _EXPECTED_VARIANCE_CASE_SPELLINGS,
)
def test_each_variance_operator_spelling_requires_an_oracle_by_default(operator: str) -> None:
    with pytest.raises(ValueError, match="require an explicit oracle"):
        run_multi_backend_operator_harness(
            [
                OperatorCase("mean", "TS_MEAN", args=(np.ones((1, 3)), 2)),
                OperatorCase("variance", operator, args=(np.ones((1, 3)), 2)),
            ],
            adapters={
                "pandas": _TimedOperatorAdapter("pandas"),
                "numpy": _TimedOperatorAdapter("numpy"),
            },
            config=HarnessConfig(warmup_runs=0, timed_runs=2),
        )


@pytest.mark.parametrize(
    "operator",
    _EXPECTED_VARIANCE_CASE_SPELLINGS,
)
def test_each_variance_factor_spelling_overrides_nonvariance_metadata(operator: str) -> None:
    with pytest.raises(ValueError, match="allow_unadjudicated=True"):
        run_multi_backend_factor_harness(
            [
                FactorCase(
                    "variance_factor",
                    f"{operator}($close, 20)",
                    metadata={"operator_family": "custom"},
                )
            ],
            adapters={
                "pandas": _FactorAdapter("pandas"),
                "numpy": _FactorAdapter("numpy"),
            },
            config=HarnessConfig(warmup_runs=0, timed_runs=2),
        )


def test_public_factor_backend_adapters_select_backend_and_forward_fixture() -> None:
    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-02",
    )
    seen: list[tuple[str, str, object]] = []

    def evaluator(expression, spec, **kwargs):
        seen.append((expression, spec.execution_backend, kwargs["fixture"]))
        return pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02"]),
                "instrument": ["AAA"],
                "value": [1.0],
            }
        )

    case = FactorCase(
        "adapter_case",
        "TS_MEAN($close, 2)",
        context={"run_spec": run_spec, "evaluator_kwargs": {"fixture": "shared"}},
    )

    pandas = PandasFactorAdapter(evaluator=evaluator)
    numpy = NumpyFactorAdapter(evaluator=evaluator)
    pandas.evaluate_factor(case)
    numpy.evaluate_factor(case)

    assert seen == [
        ("TS_MEAN($close, 2)", "pandas", "shared"),
        ("TS_MEAN($close, 2)", "numpy", "shared"),
    ]


def test_empty_harness_reports_are_readable_csvs(tmp_path) -> None:
    paths = write_harness_reports(tmp_path)

    assert pd.read_csv(paths["operator_conformance"]).empty
    assert pd.read_csv(paths["factor_differential"]).empty


def test_production_modules_do_not_depend_on_the_conformance_harness() -> None:
    package_root = Path(__file__).parents[1] / "src" / "factor_kernel"
    offenders = [
        path
        for path in package_root.rglob("*.py")
        if "conformance" not in path.parts
        and (
            "factor_kernel.conformance" in path.read_text(encoding="utf-8")
            or "from .conformance" in path.read_text(encoding="utf-8")
            or "from ..conformance" in path.read_text(encoding="utf-8")
        )
    ]

    assert offenders == []
