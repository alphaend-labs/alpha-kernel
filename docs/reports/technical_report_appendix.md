# Reproducing the Alpha-Kernel technical report

The [technical report](technical_report.md) uses the library and example code at
[`616fb440441bd8685fa07451e3d085a6462c77d2`](https://github.com/alphaend-labs/alpha-kernel/commit/616fb440441bd8685fa07451e3d085a6462c77d2).
Use the checkout containing this appendix for the four report drivers. They were
added after the library revision. For exact version control, copy just those
four files into a clean checkout at the pinned revision before running them.

## Environment and public input

The measurements used a Linux host with two AMD EPYC 7763 processors, 256 logical
CPUs and 1 TiB RAM. The environment used Python 3.11.16, pyqlib 0.9.7,
pandas 2.3.3 and NumPy 2.4.6. Wall times depend on system load and cache state.
The tabulated runs used the same host and ran sequentially. The separate
concurrent check in Section 6.2 is excluded from the table and JSON.

Start in the repository root with uv, wget and sha256sum installed.
Use a fresh directory for each run. The community-maintained
[investment_data snapshot](https://github.com/chenditc/investment_data/releases/tag/2026-11-22)
is dated 2026-11-22. The checksum below applies to the compressed archive.

```bash
set -eu
uv sync --frozen
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
export ALPHA_KERNEL_DATA_ROOT="$work/data" ALPHA_KERNEL_FACTOR_ROOT="$work/factors"
wget -O "$work/qlib_bin.tar.gz" https://github.com/chenditc/investment_data/releases/download/2026-11-22/qlib_bin.tar.gz
echo "9a1e920e23151949cf08b93fa84341bf39f05d6dfa1fb6c085bd62a22482d878  $work/qlib_bin.tar.gz" | sha256sum -c -
tar -xzf "$work/qlib_bin.tar.gz" -C "$work"
provider="$work/qlib_bin"
```

Keep the shell variables for the commands below. Only aggregate results are
included here. The data archive, raw logs and market panels stay outside Git.

## Tables 1 and 2

Table 1 summarizes the [workspace](../../README.md), the [Qlib project](https://github.com/microsoft/qlib)
and the [contract registry](../../specs/README.md). It has no measured outputs.
See also the [operator registry](../generated/operator_registry.md) and
[formula sources](../../packages/factor-kernel/src/factor_kernel/data/factor_sources/THIRD_PARTY_NOTICES.md).

Table 2 draws on the [operator semantic mappings](../reference/operator_semantic_mappings.md)
for EMA and biased moments. The EMA audit used CSI300 close prices from
2018 onward and reported 2019–2025. The changing membership panel checked
output availability. The fixed panel checked decay values after warm-up
against an independent reference rounded to float32. The original EMA, moment and industry
aggregation runs have no per-run public artifacts here. The [neutralization
study](factor_neutralization_reconciliation.md) records the OLS comparison.
Recreating it requires industry and capitalization data beyond the public price
snapshot. These synthetic regression tests check related behavior without
reconstructing the historical sample sizes or timings.

```bash
uv run --frozen pytest -q packages/factor-kernel/tests/test_qlib_ema_missing_semantics.py packages/factor-kernel/tests/test_rolling_moment_conformance.py packages/factor-kernel/tests/test_factor_neutralization.py
```

## Table 3 — Batch evaluation

Build the bundled factor definitions and select executable formulas without
external fields. The [driver](../../scripts/benchmark_report_batch.py) uses
the NumPy backend and continuous instrument histories beginning 2022-01-01.
It warms the cache with a full batch, times one independent pass and three
passes per optimized mode. The first pass of each optimized mode must match
the baseline by factor, date, instrument, missing location and value. Only
the timing intervals contribute to the reported speedups. The merged-read
variant disables shared graph evaluation using revision-specific evaluator
internals.

```bash
uv run --frozen python scripts/build_factor_library.py --config packages/model-bench/configs/data/factor_library_public.yaml
uv run --frozen python scripts/build_unified_factor_catalog.py --library-root "$ALPHA_KERNEL_DATA_ROOT/factor_library"
catalog="$ALPHA_KERNEL_DATA_ROOT/factor_library/unified_factor_catalog.json"
uv run --frozen python scripts/benchmark_report_batch.py "$provider" "$catalog" "$work/batch.json"
```

Compare with [batch results](technical_report/batch.json). For a short check,
append `2` to the last command to use only two Alpha158 factors with one timed
pass per mode. The reduced run cannot establish the full speedups.

The separate [catalog archive](technical_report/catalog_archive.json) comes
from `52f3d28f2d4c6d65f98ac77bba41bedf082f2714` on the same dated snapshot.
Of 958 distinct expressions, 745 ran on price and volume data, 22 needed
external fields and 191 were blocked. The two local implementations had
identical missing positions across 155,950,105 observations. Their maximum
absolute difference was 6.10e−6. The hybrid path had one timed run and the
local paths had two each. The [catalog driver](../../scripts/benchmark_report_catalog.py) adapts the archived
procedure for a standalone run. It uses separate source profiles, two alternating
local passes, a separate NumPy memory pass and one hybrid pass using extended
provider history. The hybrid and local history policies differ. The agreement
check compares only the two local paths. Values in the archive have not been
remeasured at the newer revision. For a small check use `--smoke` to run one
expression per profile. The full run can take over half an hour and needs tens
of GB of available RAM.

```bash
uv run --frozen python scripts/benchmark_report_catalog.py "$provider" "$catalog" "$work/catalog.json"
```

## Table 4 — Daily backtests

The [driver](../../scripts/benchmark_report_backtests.py) requests closes from
2022-01-01 through 2025-11-20, takes the negative percentage change over five
observations within each instrument and drops missing scores. All three paths
use the same score series, daily rebalancing, 95% risk degree, default execution
settings and disabled signal diagnostics. Each timer surrounds one
`run_daily_backtest` call. Signal construction and comparison are excluded.

```bash
uv run --frozen python scripts/benchmark_report_backtests.py "$provider" "$work/backtests.json"
```

The [daily comparison](technical_report/backtests.json) stores maxima in
fractional units. Multiply by 10,000 for basis points. The driver rejects
duplicate dates, date mismatches and non-finite values. The JSON summarizes daily reports.

To check the sell cutoff, retain each run's `positions` before the next
iteration. Compare the sets of instruments by Qlib `datetime` and portfolio
`execution_date`. The portfolio holdings table uses `datetime` for the signal
date. The first report day has no holdings, leaving 934 dates with positions.
Rank the 2023-11-14 holdings and five highest-scoring non-held candidates by
that day's signal. The two zero scores straddle the cutoff for selling five
names. Compare the next day's holdings to see which stock each engine sold.
The comparison checks membership only. It does not establish identical
position sizes or order fills. Apply the local formula in Section 5.3 to
each full daily excess series to reproduce the annualized figures.

## Section 6.4 — Public quickstart

```bash
uv run --frozen python packages/factor-kernel/examples/quickstart.py --provider-uri "$provider"
uv run --frozen python scripts/benchmark_report_quickstart.py "$provider" "$work/quickstart.json"
```

The first command prints the baseline and signal hash. The [timing driver](../../scripts/benchmark_report_quickstart.py)
uses the same example functions and records annualized cost as well. It times
initialization, factor calculation, label construction, ranking, fitting and
the backtest after imports. The [reference result](technical_report/quickstart.json)
covers 243 daily reports in 2025. Compare the signal hash before interpreting
return differences. The signal hash identifies scores, not fills or returns.
