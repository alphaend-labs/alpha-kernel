English | [简体中文](https://github.com/alphaend-labs/alpha-kernel/blob/main/packages/factor-kernel/README.zh-CN.md)

# factor-kernel

The shared kernel for factor computation, evaluation and backtesting. It is the single source of truth for model-bench (time-series model evaluation) and AlphaLoop (LLM factor mining):

- `factor_kernel.factors` — operator registry / qlib expression translator / native operators / factor evaluator (batch IC, layered) / factor panel and factor library tools
- `factor_kernel.portfolio` — the portfolio_v1 holdings-driven backtest engine (the heavy tier, the official scoreboard)
- `factor_kernel.backtest` / `metrics` / `schemas` — layered backtest (the light tier, fitness in the mining inner loop), RankIC-family metrics, artifact validators
- `factor_kernel.data` — qlib session setup, factor library bundles, the factor panel data layer, generic `config`/`io`
- `factor_kernel.backtest_api` — the versioned daily backtest call contract (`DailyBacktestRequest` / `DailyBacktestResult`)
- `factor_kernel.semantics` — the run-level, versioned `FactorEvaluationPolicy` (the source of truth for evaluation conventions; it enters cache keys and manifests)
- `factor_kernel.kernel_capabilities` — `get_kernel_capabilities()`: whether each operator can run on each execution backend and under which conditions, plus content fingerprints of the registry, source profiles and capabilities (`kernel_capabilities/v1`, SPEC-0019)
- `factor_kernel.conformance` — conformance and performance harness: reference oracles, the multi-backend matrix harness, backend adapters (production factor modules may not import it; formerly `factor_kernel.benchmarks`)
- `factor_kernel.config_tree` — the generic YAML `extends` + deep-merge loader (re-exported by `model_bench.core.config`)
- `factor_kernel.registry` — `field_registry.yaml` (the packaged source of truth for fields) and `operator_registry.yaml` (an empty marker that points at `DEFAULT_OPERATOR_REGISTRY`), accessed through `registry_path()`
- `factor_kernel.artifact_schemas` — JSON Schemas for factor-library artifacts (accessed through `schema_path()`)

The dependency is one-way: upper layers (model-bench, AlphaLoop) depend on this package; this package never imports them.

## Installation

Inside this repository it is a uv workspace member, installed (editable) by `uv sync`.

External projects (such as AlphaLoop) depend on it as a git subdirectory:

```toml
[project]
dependencies = [
    "alphaend-factor-kernel @ git+https://github.com/alphaend-labs/alpha-kernel#subdirectory=packages/factor-kernel",
]
```

## Quickstart: a full run on public data

[`examples/quickstart.py`](https://github.com/alphaend-labs/alpha-kernel/blob/main/packages/factor-kernel/examples/quickstart.py) uses only Qlib public data and imports only `factor_kernel.api`. It does four things in turn: computes a small set of factors (reporting success or failure per factor), scores them by RankIC, fits a ridge-regression baseline on the factors' cross-sectional ranks, and backtests that baseline with Qlib's built-in TopkDropout strategy.

```bash
wget https://github.com/chenditc/investment_data/releases/download/2026-11-22/qlib_bin.tar.gz
echo "9a1e920e23151949cf08b93fa84341bf39f05d6dfa1fb6c085bd62a22482d878  qlib_bin.tar.gz" | sha256sum -c -
mkdir -p ~/.qlib/qlib_data/cn_data
tar -zxf qlib_bin.tar.gz -C ~/.qlib/qlib_data/cn_data --strip-components=1
uv run python packages/factor-kernel/examples/quickstart.py --provider-uri ~/.qlib/qlib_data/cn_data
```

The data is the community-maintained Qlib CN mirror ([chenditc/investment_data](https://github.com/chenditc/investment_data)). The mirror is rebuilt daily, but every dated release is kept; the command pins the 2026-11-22 release and checks it against the sha256 GitHub publishes, so the same command reproduces the same result. Replace the URL with `releases/latest/download/qlib_bin.tar.gz` to get the latest data; the results change with it. The default window is CSI300 from 2023-01 to 2025-12, with training up to the end of 2024. On macOS without `sha256sum`, use `shasum -a 256 -c -`. The official Qlib CN data (`uv run python -m qlib.run.get_data qlib_data ...`) ends on 2020-09-25; with it, pass an earlier window, for example `--start 2018-01-01 --train-end 2019-06-30 --end 2020-06-30`.

Training uses only returns whose final close is available by the cutoff for that instrument. Test signals start after the cutoff.

The example shows how data flows through the kernel; it is not a profitable strategy: just five price-volume factors and a linear combination.

Every step of the script is run on synthetic data by a test (`tests/test_kernel_quickstart.py`), which also checks that the script imports only the facade.

## Public API: `factor_kernel.api`

Downstream code imports only from `factor_kernel.api`. The names exported there are covered by a compatibility promise: they are not renamed or removed without a deprecation cycle, and their contracts are written in the corresponding SPECs (the capability declaration and the facade itself are in SPEC-0019). Every other module path (`factor_kernel.factors`, `factors.specs`, `factors.expr`, `data`, `portfolio` and so on) and every name starting with `_` is an implementation detail and may change in any release.

One round of "capability query → validation → batch computation → evaluation and backtest" through the facade alone, with no qlib data:

```python
import factor_kernel.api as fk

# market: long frame with datetime, instrument, open, close, volume, ...
# labels / execution_panel / benchmark_panel: built in the full test mentioned below
run_spec = fk.FactorRunSpec(
    provider_uri="unused",
    market="mine",
    start_time="2024-02-01",
    end_time="2024-03-29",
    # every runnable operator is computed in the kernel; only raw fields go to the evaluator
    history_policy="instrument_observation_continuity",
    history_start_time="2024-01-02",
)

caps = fk.get_kernel_capabilities(run_spec=run_spec)  # 1. what can run
plan = fk.build_execution_plan("RANK($close / DELAY($close, 5))").resolve(run_spec)
assert plan.runtime_status == "ready"  # 2. can this expression run

batch = fk.evaluate_factor_batch(  # 3. batch compute, one status per factor
    [fk.FactorSpec(factor_id="mom5", factor_name="mom5", expression=plan.raw_expression)],
    run_spec,
    qlib_evaluator=fk.field_frame_evaluator(market),
)
panel = batch.results[0].panel

prediction, _ = fk.build_prediction_frame_from_factor(panel, labels)  # 4. evaluate
rankic = fk.summarize_rankic(fk.compute_daily_rankic(prediction))

# request: fk.DailyBacktestRequest(..., backend=fk.PORTFOLIO_V1_BACKEND)
signal = prediction.set_index(["datetime", "instrument"])["pred"]
result = fk.run_daily_backtest(  #    backtest
    request,
    signal,
    execution_panel=execution_panel,
    benchmark_panel=benchmark_panel,
)
assert result.manifest["signal_hash"] == fk.score_hash(fk.scope_score_frame(signal, request))
```

Before matching, both daily backends check the selected buy and sell prices across the execution universe and the inclusive request window. A zero or negative price raises `ValueError` with the date, instrument, field and value. Each backend retains its existing handling of NaN.

Each daily manifest records the row count and earliest date for missing deal prices with a finite, positive close in `missing_deal_price`, keyed by price field. From that date Qlib may fill at the close while `portfolio_v1` skips the quote. The count includes rows without orders. Portfolio evaluation through `run_portfolio_backtest_e2e` also rejects zero and negative entry prices for the selected horizon’s instruments from the first prediction through the last delayed execution day, including suspended rows. Use NaN for missing quotes.

The `stats` on factor results (single-factor and batch alike) are diagnostics (cache hits, timings and so on); their keys are not covered by the compatibility promise. Judge success by `status` / `error` only.

The complete runnable version is `tests/test_public_api_closed_loop.py`. It imports only `factor_kernel.api` (a test guards this) and runs as-is from a wheel installed into a clean venv.

## Operator registry

Which operators an expression may use is decided by the packaged registry (`DEFAULT_OPERATOR_REGISTRY` in `factor_kernel.factors.expr.operators`, the single source of truth; the packaged `registry/operator_registry.yaml` lists no operators). There are currently 99 operators: 67 `native`, 27 `pandas_post` (post-processed inside the kernel), and 5 `planned` (registered but not executable yet). The readable full table is the generated document [`docs/generated/operator_registry.md`](https://github.com/alphaend-labs/alpha-kernel/blob/main/docs/generated/operator_registry.md), guarded by a drift test.

The registry only says what an operator is (argument count and kinds, window semantics, missing-value semantics). **It does not say whether the operator can run under your run conditions.** Ask `get_kernel_capabilities(run_spec=...)` for that: the same operator can get a different answer under another `history_policy` or execution backend.

<!-- readme-example -->
```python
import factor_kernel.api as fk

ts_mean = fk.DEFAULT_OPERATOR_REGISTRY.require("TS_MEAN")  # an unregistered name raises
assert ts_mean.argument_kinds == ("series", "window")

run_spec = fk.FactorRunSpec(
    provider_uri="unused",
    market="mine",
    start_time="2024-02-01",
    end_time="2024-03-29",
    history_policy="instrument_observation_continuity",
    history_start_time="2024-01-02",
)
caps = fk.get_kernel_capabilities(run_spec=run_spec, include_environment=False)


def runs_without_qlib(op: dict, backend: str = "numpy") -> bool:
    verdict = op["backends"][backend]
    return verdict["executable"] and not verdict["conditions"]


usable = {op["name"] for op in caps["operators"] if runs_without_qlib(op)}
assert "TS_MEAN" in usable

# Under the default history_policy, rolling operators go to the qlib expression engine,
# and the conditions say requires_qlib_expression_engine
default_caps = fk.get_kernel_capabilities(include_environment=False)
ts_mean_default = next(op for op in default_caps["operators"] if op["name"] == "TS_MEAN")
assert not runs_without_qlib(ts_mean_default)

# The capability table carries content fingerprints: any change to the registry or the capabilities changes them
assert caps["registry_fingerprint"] == fk.registry_fingerprint()
assert fk.capabilities_fingerprint_of(caps) == caps["capabilities_fingerprint"]
```

For each operator on each backend the verdict has three parts: `executable` (whether it can run), `conditions` (what must hold for it to run; empty means unconditional), and `reason_code` (why it cannot run, for example `operator_planned`). The structure of the capability table and the fingerprint rules are in SPEC-0019.

## Neutralization

`neutralize_factor_matrix` neutralizes every factor in a wide frame at once with a daily cross-sectional OLS: on each trading day it fits one design matrix on that day's exposures (industry dummies, log market cap and so on) and returns the residuals. The contract is SPEC-0007.

<!-- readme-example -->
```python
import numpy as np
import pandas as pd

import factor_kernel.api as fk

rng = np.random.default_rng(0)
dates = pd.bdate_range("2024-01-02", periods=5)
instruments = [f"SH6{i:05d}" for i in range(60)]
keys = pd.MultiIndex.from_product([dates, instruments], names=["datetime", "instrument"])

# Exposure panel: one row per (datetime, instrument), each value known on that day (point-in-time)
exposures = keys.to_frame(index=False).assign(
    industry=np.tile(np.repeat(["bank", "tech", "energy"], 20), len(dates)),
    market_cap=rng.lognormal(23, 1, len(keys)),
)
# Wide factor frame: datetime, instrument, one column per factor
factors = keys.to_frame(index=False).assign(
    mom5=rng.normal(size=len(keys)),
    rev=rng.normal(size=len(keys)),
)

spec = fk.NeutralizationSpec.from_config(
    {
        "exposures": [
            {"name": "industry", "column": "industry", "kind": "categorical"},
            {"name": "size", "column": "market_cap", "kind": "continuous", "transform": "log"},
        ],
        # the defaults
        "min_observations": 30,
        "min_residual_dof": 10,
        "missing_exposure_policy": "drop",
        "insufficient_policy": "raise",
    }
)
result = fk.neutralize_factor_matrix(factors, exposures, spec=spec)

residuals = result.values  # datetime, instrument, mom5, rev
assert list(residuals.columns) == ["datetime", "instrument", "mom5", "rev"]
assert (result.row_status == "ok").all()
assert result.summary["successful_groups"] == len(dates)
assert (
    result.summary["max_abs_orthogonality_moment"] < 1e-8
)  # residuals are orthogonal to the exposures

# Content identity of the exposure slice used: record it in the manifest so a rerun can check the exposures did not change
digest = fk.exposure_panel_digest(exposures, columns=["industry", "market_cap"])
assert digest.startswith("sha256:")
```

Rules that are easy to trip over:

- **Rows without exposures never fall back to their raw values.** With `missing_exposure_policy="drop"` their residuals are NaN (`row_status` says why); with `"raise"` they raise.
- **Days with too few observations** (fewer than `min_observations` rows, or residual degrees of freedom below `min_residual_dof`): `insufficient_policy="raise"` raises; `"nan"` sets the whole day to NaN.
- Daily diagnostics (design-matrix rank, residual degrees of freedom, the R² of the exposures on each factor) are in `result.daily_diagnostics`.
- `exposure_panel_digest` hashes only the rows and columns passed in and ignores row order. Pass only the slice you actually use, and appending other years to the panel does not change it.
- The IC retention ratio before and after neutralization (`evaluate_neutralization_matrix`) is not in the facade yet. When judging a gate, look at the neutralized RankIC t-statistic, not at the retention ratio.

## Stable factor evaluation interface

> `FactorEvaluationSpec` and the other names in this section are not in the `factor_kernel.api` facade yet and are not covered by the compatibility promise.

External management systems should call layered factor evaluation or the Qlib-native holdings backtest through versioned specs,
not by passing loose low-level parameters straight through:

```python
from factor_kernel.factors import (
    FactorEvaluationSpec,
    FactorPortfolioEvaluationSpec,
    evaluate_factor_performance,
    evaluate_factor_portfolio_performance,
    summarize_factor_performance,
    summarize_factor_portfolio_performance,
)

spec = FactorEvaluationSpec(layers=10, top_k=1)
result = evaluate_factor_performance(factor_df, execution_panel_df, spec)
metrics = summarize_factor_performance(result)

# DailyBacktestRequest carries provider, universe, benchmark, strategy,
# exchange costs and China-market execution assumptions.
portfolio_spec = FactorPortfolioEvaluationSpec(
    backtest_request=daily_backtest_request,
    factor_sign=1.0,
    preprocess={"method": "qlib_cs_rank"},
)
portfolio_result = evaluate_factor_portfolio_performance(factor_df, portfolio_spec)
portfolio_metrics = summarize_factor_portfolio_performance(portfolio_result)
```

The full serialization, fingerprint, input artifacts and metric naming contract of the spec are in
[Factor performance API v1](https://github.com/alphaend-labs/alpha-kernel/blob/main/docs/guides/factor_performance_api_v1.md).

## Third-party sources and attribution

`factor_kernel.data` ships two public factor sets, WorldQuant 101 and Guotai Junan 191 (`wq101_factors`, `gtja191_factors`). Their source files `factor_sources/*.dos` are DolphinDB implementations taken from [dolphindb/DolphinDBModules](https://github.com/dolphindb/DolphinDBModules) and distributed with the package under the Apache License 2.0. The full licence text, the upstream commit and the changes made here are in [`factor_sources/THIRD_PARTY_NOTICES.md`](https://github.com/alphaend-labs/alpha-kernel/blob/main/packages/factor-kernel/src/factor_kernel/data/factor_sources/THIRD_PARTY_NOTICES.md).

Formula sources:

- WQ101: Zura Kakushadze, "101 Formulaic Alphas", *Wilmott* 2016(84), 72-81, arXiv:1601.00991
- GTJA191: Guotai Junan Securities research report, "A multi-factor stock selection system based on short-horizon price-volume features" (基于短周期价量特征的多因子选股体系, 2017)

These formulas are for research use only. AlphaEnd Labs is not affiliated with WorldQuant, Guotai Junan Securities or DolphinDB.
