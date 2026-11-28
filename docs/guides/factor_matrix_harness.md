English | [简体中文](factor_matrix_harness.zh-CN.md)

# Factor Matrix Harness

`factor_kernel.conformance.matrix_harness` is a standalone conformance and
benchmark consumer.  Production code in `factors/expr/`, `ExecutionPlan`, and
the materializers must not import it.

Each matrixization PR supplies backend adapters.  The legacy two-adapter API
remains available, while new comparisons should use the N-way API when more
than one candidate implementation is under review:

- a fp64 reference adapter, deliberately simple and independently readable;
- the candidate adapter, such as a numpy matrix materializer or a future torch
  backend.

For N-way comparison, pass a mapping such as
`{"stable_oracle": ..., "numpy": ..., "torch": ...}` to
`run_multi_backend_operator_harness` or `run_multi_backend_factor_harness`.
The harness evaluates each backend independently, rotates backend order across
warm-up/timed rounds, ranks successful backends by p50 latency, and retains
all unordered pairwise speedups.  It also records every pairwise precision
comparison.  `oracle="stable_oracle"` adds a convenient oracle-relative view;
the oracle is a conformance reference only and is not used as a performance
baseline by assumption.

Variance-family cases (`TS_VAR`/`VAR`, `TS_STD`/`STD`, `TS_ZSCORE`,
`TS_COVARIANCE`/`TS_COVARIANCE_SEQUENCE`, and
`TS_CORR`/`TS_CORR_SEQUENCE`, including factor expressions that contain them)
require an explicit oracle by default. The sequence forms are included because
normalization can lower the corresponding pair operator with `SEQUENCE(...)`
to that spelling. A pairwise diagnostic or throughput run that intentionally
does not make a correctness decision must pass `allow_unadjudicated=True`; its
status and report decision remain `unadjudicated`.

Attach numeric workload descriptors to a case to study how backend advantage
changes with expression complexity:

```python
FactorCase(
    "alpha_001_depth_4",
    "RANK(TS_MEAN(REF($close, 1), 20))",
    context=run_context,
    metadata={"expression_depth": 4, "node_count": 6, "rolling_count": 1},
)
```

The metadata is carried into the multi-backend reports.  The harness computes
per-backend timing statistics, pairwise speedup statistics, and Pearson and
Spearman correlations between numeric workload descriptors and p50 speedup.
These statistics describe the supplied workload; they do not claim that one
backend is universally faster.

The repository includes reusable factor adapters for the two execution paths:

```python
from factor_kernel.conformance import NumpyFactorAdapter, PandasFactorAdapter

adapters = {
    "pandas": PandasFactorAdapter(),
    "numpy": NumpyFactorAdapter(),
}
case = FactorCase(
    "alpha_001",
    "RANK(TS_MEAN($close, 20))",
    context={
        "run_spec": run_spec,
        # Optional: inject a deterministic in-memory provider for a fixture.
        "evaluator_kwargs": {"qlib_evaluator": fixture_provider},
    },
)
```

The adapters only select `FactorRunSpec.execution_backend` and forward the
expression evaluator arguments.  They do not own data loading or caching,
which keeps a benchmark run's provider, history policy, and fixture domain
explicit and reproducible.  A factor case must use a read-only shared context.

For rolling moment conformance, use the explicit
`StableRollingReferenceAdapter` from `factor_kernel.conformance`.  It is a slow,
independent `math.fsum` oracle for `TS_MEAN`, `TS_SUM`, `TS_VAR`, `TS_STD`, and
`TS_ZSCORE`, plus the pair reductions `TS_COVARIANCE` and `TS_CORR`. Unary
cases use `args=(values, window)`; pair cases use
`args=(left, right, window)`. It is intended for small pathological fixtures,
not full-market benchmark timing. In particular, do not use pandas rolling
variance or covariance as the sole oracle for low-variation, large-baseline
windows: cancellation can make the reference less accurate than a stable
matrix implementation.

For final small-fixture arbitration, use
`RationalRollingReferenceAdapter`.  It keeps finite input values as exact
`Fraction` values through sums and centered univariate or paired moments, then
converts only at the fp64 output boundary. `TS_STD`, `TS_ZSCORE`, and `TS_CORR`
necessarily take a final floating-point square root. This adapter is a
conformance oracle only and is too slow for performance measurement; pandas
and numpy should be compared to it directly rather than treating either
implementation as the truth.

Adapter evaluation is timed as a cold computation.  For an `OperatorCase`, the
harness deep-copies `args` and `kwargs` before **every** comparison, warm-up,
and timed call, so an in-place matrix kernel cannot contaminate a later sample.
This copy is deliberately outside the timed interval.  A `FactorCase.context`
is deliberately shared rather than copied: it may hold a large panel or a
non-copyable backend/data handle, so factor adapters must treat it and its
referenced objects as read-only.  Adapters must still disable or clear
persistent result caches: a cache hit is not a compute benchmark, and the
generic harness cannot safely reset a backend-specific cache or data handle.

The harness compares operator fixtures as matrices and full factors as keyed
`datetime` / `instrument` value frames.  A successful comparison requires all
of the following: equal shape or key set, matching NaN/non-finite positions,
and finite values within the configured tolerance.  It therefore cannot hide a
warm-up, stopped-instrument, or missing-key regression behind a high IC or
correlation.

The generic comparison defaults remain `atol=1e-12` and `rtol=1e-10`, with one
shared definition used by `HarnessConfig`, `compare_matrices`, and
`compare_value_frames`. They describe a numerical acceptance band after a
truth source has been selected; changing them cannot make an unreliable
reference implementation into an oracle.

```python
from factor_kernel.conformance import (
    FactorCase,
    HarnessConfig,
    OperatorCase,
    run_factor_harness,
    run_operator_harness,
    StableRollingReferenceAdapter,
    write_harness_reports,
)

operator_records = run_operator_harness(
    [OperatorCase("mean_20_with_gap", "TS_MEAN", args=(values, 20))],
    reference=slow_reference_adapter,
    candidate=matrix_adapter,
    config=HarnessConfig(atol=1e-12, rtol=1e-10, timed_runs=6),
)

# For variance-family fixtures, make the oracle choice explicit:
variance_records = run_operator_harness(
    [OperatorCase("var_20_ill_conditioned", "TS_VAR", args=(values, 20))],
    reference=StableRollingReferenceAdapter(),
    candidate=matrix_adapter,
    config=HarnessConfig(timed_runs=2),
)
factor_records = run_factor_harness(
    [FactorCase("alpha_001", "RANK(TS_MEAN($close, 20))", context=run_context)],
    reference=legacy_factor_adapter,
    candidate=matrix_factor_adapter,
)
paths = write_harness_reports(
    "artifacts/matrix_harness",
    operator_records=operator_records,
    factor_records=factor_records,
)
```

Multi-backend reports add `backend_performance.csv`,
`backend_pairwise_speed.csv`, `backend_pairwise_precision.csv`, and
`backend_oracle_precision.csv`.  They also add `backend_summary.csv`,
`backend_pairwise_speed_summary.csv`, and `backend_speed_correlation.csv`.
The first table is sorted by rank per case;
the pairwise tables preserve the backend names and comparison direction.
Summary tables include `operator_family`; variance-related operators
(`TS_VAR`/`VAR`, `TS_STD`/`STD`, `TS_ZSCORE`, `TS_COVARIANCE`, and `TS_CORR`)
(including the covariance/correlation `*_SEQUENCE` lowerings) are reported
under `variance_family` so their precision and speed statistics can be read
separately from ordinary rolling operators.
For variance-family pairwise results, `backend_pairwise_precision.csv` marks
`adjudicated=false` and `decision=unadjudicated` only when the caller explicitly
used `allow_unadjudicated=True` without an oracle.
For factor cases, the family is inferred from the expression, so omitting a
manual `operator_family` metadata tag cannot turn a variance expression into
a normal expression report.  Such a pandas/numpy comparison is diagnostic
only; it is not a correctness verdict, and its raw `passed` field is blank.
Supply `RationalRollingReferenceAdapter` or
`StableRollingReferenceAdapter` as the explicit oracle and use
`backend_oracle_precision.csv` for the conformance decision.
When one backend fails, the remaining backends still produce comparison and
timing rows for that case, while the case status is explicitly `error`.

The report directory contains `operator_conformance.csv`,
`factor_differential.csv`, and `summary.json`.  Each success row includes p50
and maximum wall-clock time for both adapters plus their speedup ratio
(`reference / candidate`).  Samples are interleaved and their order alternates
between runs to reduce one-sided machine-load drift; `timed_runs` is always
even so each adapter starts exactly half the measured pairs.  A zero-duration
reference versus a non-zero candidate is encoded as `-inf`, and the inverse as
`inf`, preserving clock-resolution edge cases instead of reporting them as an
ordinary zero speedup.  A row separately reports
`comparison_status` and `timing_status`: a timed failure retains the completed
value comparison and identifies its phase and adapter side.
Comparison rows also include maximum and p99 `tolerance_ratio`, computed with
the same `atol + rtol * abs(candidate)` bound used for the pass/fail decision;
values no greater than one are within tolerance.

Timing is a regression signal rather than a CI threshold: CI runs compact
semantic fixtures only.  Full AlphaLoop corpus comparisons and throughput
benchmarks should run as reproducible scripts on the target CPU/GPU machine.

For every P0/P1 operator, add fixtures covering ordinary values, NaN gaps,
strict and partial warm-up, and any observed-history or source-profile policy
that changes its result.  Factor-level adapters that use disk caches must use
a fresh cache namespace or disable reads/writes for both comparison and timing
runs.
