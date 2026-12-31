# Alpha-Kernel: An Open Infrastructure for Reproducible Factor Research and Model Evaluation

> **Scope.** This report describes Alpha-Kernel at [616fb44](https://github.com/alphaend-labs/alpha-kernel/commit/616fb440441bd8685fa07451e3d085a6462c77d2). The [reproduction appendix](technical_report_appendix.md) identifies the public data snapshot, measurement procedures and earlier results. The code is available under the Apache License 2.0. These examples illustrate research methods and do not constitute investment advice.

## Abstract

As automated factor mining and machine learning become common in quantitative research, research infrastructure must support high-throughput factor computation, reproducible experiments, and consistent evaluation across methods. Alpha-Kernel is an open infrastructure built on Microsoft Qlib for daily stock research. It provides a controlled factor-expression engine, a configuration-driven model evaluation bench, audited portfolio backtesting, and reconciliation against Qlib's native daily backtest.

Alpha-Kernel batches factor evaluation and records the conditions used to compare models. We measure how much time shared market-data reads save and compare two daily backtest engines on one public reversal signal. A tie at the sell cutoff led the engines to sell different stocks. Their holdings differed in composition for seven trading days. A separate ridge baseline illustrates how a positive mean rank correlation can coexist with negative net excess return.

## 1. Background and Motivation

### 1.1 Infrastructure requirements for automated factor research

With large language models, symbolic regression, and evolutionary search, factor research is moving from manually designed features to workflows that generate and screen hundreds or thousands of candidate expressions per round. This creates three infrastructure requirements. First, batch computation must eliminate repeated data access and redundant work while respecting memory limits. Second, a mining system should be able to query the operators supported under the current configuration before generating candidates. Third, invalid parameters, degenerate cross-sections, and missing exposures should produce deterministic diagnostics instead of silent fallback or unexplained numerical output.

### 1.2 Hidden semantic differences across frameworks and evaluation stages

Cross-method comparisons are often affected by assumptions that remain implicit. Operators with the same name may have different mathematical definitions or missing-value rules. A constituent that enters an index can receive a different rolling history if the underlying data are truncated to the constituent interval before evaluation. Multi-day forward-return labels can cross train, validation, and test boundaries when the split is applied without an explicit leakage check. At the backtest stage, execution timing and performance formulas can also be mixed together, making identical signals appear to have different outcomes.

### 1.3 Reproducibility, comparison, and performance attribution

A script that runs successfully does not guarantee a rigorous comparison. A misspelled command-line override, an unannounced change to a data range, or a different transaction-cost setting can invalidate an ablation while leaving the output superficially plausible. Hidden leakage can inflate out-of-sample results. Low-frequency rebalancing can make a noise signal look attractive by reducing turnover, and unadjusted industry or size exposures can be mistaken for stock-selection skill. Research infrastructure therefore needs explicit contracts for semantics, leakage checks, null baselines, and style attribution.

### 1.4 Positioning relative to Microsoft Qlib

Alpha-Kernel is an open experiment-contract layer, factor computation kernel, and daily model evaluation bench built on top of [Microsoft Qlib](https://github.com/microsoft/qlib). It reuses Qlib's data format, market-data access, expression engine, classic factor sources, and native daily backtest as a reference path. Alpha-Kernel adds controlled operator semantics, batch execution, configuration locking, data provenance, a portfolio-state engine, and audit-oriented evaluation.

**Table 1. Responsibilities of Alpha-Kernel and Microsoft Qlib**

| Capability | Qlib foundation | Alpha-Kernel additions |
| :--- | :--- | :--- |
| Data and market data | Qlib binary daily format, trading calendar, base fields, and classic factor sources | Dataset catalog, provenance metadata, and frozen Parquet materialization |
| Factor computation | Native expression engine and push-down execution | Controlled operator registry, capability queries, source-language mapping, explicit history semantics, batch scheduling, and matrix-based local execution |
| Model training and experiment management | Qlib model library and online services | Stage-based adapters, layered configuration locking, strict out-of-sample splitting, and declarative ablations |
| Portfolio backtesting and attribution | Native strategy and backtest engine used as a reconciliation reference | Portfolio-state engine, dual-backend reconciliation, exchange-level reference states, causal opening gate, cross-sectional OLS neutralization, and null baselines |

## 2. System Architecture

![Data and contracts flow through data-connector, factor-kernel and model-bench into backtest reports](technical_report/architecture.svg)

### 2.1 Three packages with one-way dependencies

Alpha-Kernel separates its core capabilities into three independently testable packages with one-way dependencies. Continuous integration checks that lower layers do not import the upper-level evaluation bench.

`data-connector` separates logical datasets from physical storage. Its catalog declares column types, row keys, temporal semantics, half-open validity intervals, and missing-data conventions, while connectors hide the differences between an upstream data warehouse and offline Parquet files. `factor-kernel` handles expression parsing, source-language mapping, execution planning, batch matrix evaluation, cross-sectional neutralization, and two daily backtest paths. `model-bench` organizes the pipeline of data preparation, model training, and evaluation, with each stage communicating through validated files on disk.

External mining systems and research scripts enter through the public factor-kernel API. They can use the capability query to discover which operators are executable under the current run conditions and submit a standard prediction frame to the common evaluation and backtesting contract.

### 2.2 Research workflow and artifact boundaries

The research workflow is split by explicit intermediate artifacts. Expressions are parsed, mapped across source languages, expanded into equivalent primitives, and planned before batch evaluation produces a standard factor panel. The panel can feed single-factor diagnostics and linear baselines or enter a machine-learning and deep-learning training pipeline. Predictions from all model families are normalized into one prediction-frame format and then evaluated through a versioned backtest request that produces audit summaries, reconciliation status, and performance metrics under both accounting conventions.

A public Qlib daily-data installation is sufficient for the standalone factor-kernel quickstart, including batch factor computation, RankIC evaluation, a ridge baseline, and a Qlib daily backtest. Industry, size, and exchange-level trading-state constraints require additional exposure or reference data supplied through the data connector or the public input interface.

### 2.3 External integration

External automated factor-mining systems interact through stable public interfaces. They can query the supported operators and constraints under the active configuration, generate compatible candidate expressions, and submit standardized prediction frames. The evaluation stack then applies the same metrics, portfolio construction, trading constraints, and audit rules used for internal experiments.

## 3. Factor Computation Engine

The factor engine aims to combine high-throughput evaluation with deterministic semantics across data sources, batches, and numerical backends.

### 3.1 Controlled operator registry and source-language mapping

The operator registry is the single source of operator capability. Each entry declares argument types, minimum window requirements, missing-value behavior, execution backends, and version information. Registry changes therefore produce a new semantic identity instead of silently changing the meaning of an existing experiment.

Expressions go through syntax normalization, source-language mapping, equivalent expansion, and execution planning. Source mappings use parsed operator names and arity to distinguish historical dialects, such as two-argument and three-argument SMA definitions. Mathematical differences such as biased and unbiased rolling moments are registered as separate operators. Composite operators can be lowered to equivalent primitives before planning, exposing reusable subexpressions and reducing duplicated kernel logic.

### 3.2 Batch fusion, shared computation, and matrix execution

Evaluating candidate expressions one by one causes repeated market-data access and redundant computation. The batch evaluator merges ready expressions into a joint directed acyclic graph. At the data layer, common leaf fields and push-down expressions are grouped into a small number of multi-field reads. At the computation layer, shared intermediate nodes are cached within the process, while index and mask structures are reused across the observation grid.

The local engine packs valid observations for each instrument into compact two-dimensional float64 matrices and uses prefix sums, sliding-window views, and shared group counts for vectorized reductions. Operators that would otherwise create large three-dimensional window tensors are processed in instrument-wise blocks under a fixed memory budget. When external exposures or custom constituent masks are present, disk expression caching is disabled to avoid cross-context contamination.

### 3.3 Continuous history, missing-value semantics, and numerical stability

Three semantic boundaries are particularly important. First, constituent membership is separated from observation existence and node definedness. The engine can load a full historical observation window before applying daily constituent filtering, so newly added or re-added constituents receive continuous rolling history. Second, missing-value rules are split between run-level panel alignment and operator-level window behavior. Third, rolling higher moments use block-wise central-moment merging rather than unstable cumulative power sums, and exact rational references are used as conformance oracles for difficult cases.

## 4. Reproducible Experiment Management

Alpha-Kernel treats data preparation, label construction, split logic, configuration locking, and ablation scheduling as explicit contracts shared by `data-connector` and `model-bench`.

### 4.1 Data boundaries and cross-split label cleaning

Reference tables such as trading status, limit prices, industry membership, index membership, float market capitalization, and instrument master data are accessed through a logical dataset catalog. The data stage applies symbol normalization, listing-age filters, suspension and ST filters, winsorization, and cross-sectional standardization before writing the feature panel.

For multi-horizon forward-return labels, the strict out-of-sample protocol checks each signal date against its target dates on the complete trading calendar. Labels that cross a train-validation or validation-test boundary are cleared and counted. Strict out-of-sample runs receive a separate comparison-group identity so they cannot be silently mixed with non-strict experiments.

### 4.2 Layered configuration and locked comparison conditions

The evaluation bench composes configurations from a stable semantic base, a locked comparison profile, and a concrete model-and-runtime experiment. The comparison profile fixes the data range, features, preprocessing, labels, filters, splits, and accounting convention. Complete run settings, including model parameters, random seed, device, and physical paths, are recorded separately. Attempts to override a locked semantic condition fail immediately.

Data preparation, training, and evaluation communicate only through validated artifacts on disk. Model adapters may vary, but every model must emit the same prediction-frame schema before evaluation and backtesting.

### 4.3 Declarative ablation and controlled comparisons

Ablation plans support one-factor comparisons and Cartesian combinations. The command first validates all child configurations and writes a plan manifest before starting training. Each child experiment runs in an isolated process with explicit device and concurrency limits. This allows a team to vary a factor set while holding the data period, labels, model settings, and backtest convention fixed.

## 5. Portfolio Backtesting and Reconciliation

### 5.1 Dual backends and an auditable state chain

A versioned daily backtest request drives two isolated paths. The Qlib daily path serves as the community-aligned numerical reference. The portfolio-state path is designed for A-share execution constraints and auditability, with both pandas and NumPy implementations sharing the same execution coordinator.

The state chain is explicit:

`prediction signal → target weights → order intent → execution fill → holdings → cash ledger → return curve and metrics`

The portfolio engine enforces cash-after-sale constraints, end-of-day balance checks, turnover conservation, and dust-position cleanup. Accounting conventions are part of the comparison conditions, so a fast forward-return approximation and a cash-account simulation do not enter the same comparison group. When Qlib cannot support an extension such as multi-day rebalancing or exchange-level reference states, the Qlib path rejects the request explicitly.

### 5.2 A-share trading constraints and the opening-time boundary

The portfolio path supports exchange-level reference states for suspension, bar availability, ST status, official limit prices, and exemption reasons. It provides a next-open limit gate that does not read the same day's close, supports multi-day rebalancing, separates commissions, minimum fees, and bilateral slippage, and evaluates a square-root market-impact model with capital-capacity scans.

The opening-price decision is causal with respect to the fields it reads. The availability of historical reference data before the market opens remains an explicitly reported boundary rather than an assumed fact.

### 5.3 Reconciliation boundaries, dual metric blocks, and attribution

A reconciliation flag means that the request satisfies the stated comparison conditions. It does not guarantee identical daily holdings for every signal. If two scores tie at the top-k boundary, different stable-sort choices can produce a different holding. When available, the selection summary gives the number of days with a boundary tie (`boundary_tie_days`) and the first such date (`first_boundary_tie_date`).

Let `e[t] = return[t] − cost[t] − bench[t]` for each of T trading days in a daily API report. Three fields use different annualization conventions.

| Output | Annualized excess return | Implementation |
| --- | --- | --- |
| Daily API, local (`annualized_excess_return`) | `(∏(1 + e[t]))^(252/T) − 1`, floored at −1 for nonpositive final wealth | [runner.py](../../packages/factor-kernel/src/factor_kernel/backtest_api/runner.py) |
| Portfolio summary (`top_annualized_excess_return`) | `252 × mean(top_excess_return)` using the supplied portfolio series | [metrics.py](../../packages/factor-kernel/src/factor_kernel/portfolio/metrics.py) |
| Qlib compatibility block, net excess | `238 × mean(e)` by default | [metrics.py](../../packages/factor-kernel/src/factor_kernel/portfolio/metrics.py) |

Section 6.4 uses the local compound formula. Annualized cost is `252 × mean(cost)`. The excess series `e` already deducts daily costs, so subtracting annualized cost again would double count it.

## 6. System Evaluation

We separate archived numerical checks from measurements on the pinned public snapshot. Table 3 times factor computation, Table 4 times backtesting after signal construction, and Section 6.4 times the complete example after imports. The timings cover different workloads.

### 6.1 Operator correctness and numerical agreement

The [neutralization study](factor_neutralization_reconciliation.md) measured 37 s for 300 synthetic columns on CSI300 exposures. Its 1,369 s estimate for sequential evaluation scales up a 20-column measurement. On the first 20 columns the largest absolute difference between implementations was 7.1e−14.

**Table 2. Archived numerical checks on selected inputs**

| Object | Reference and input | Scale | Maximum error | Conclusion |
| :--- | :--- | :--- | ---: | :--- |
| `EMA(x, 20)` output on missing inputs | CSI300 with changing membership | 509,509 rows, including 675 gaps | — | All 675 gaps retained an output |
| `EMA(x, 20)` decay after gaps | Independent decay reference at Qlib's float32 output precision | 32 fixed instruments, 49,177 output rows in total | `0` | Pointwise comparison excludes warm-up |
| Rolling and cross-sectional biased moments | Public CSI300 vs. SciPy reference | About 10k–18k common keys | `8.88e-16`–`3.55e-15` | Agreement across both backends |
| Industry-mean neutralization | CSI300 and full-market data plus industry labels vs. grouped reference | Up to 288k common keys | `0` | Shared grouped kernel |
| Rolling higher-moment stability | Pathological synthetic sequences and public data vs. exact rational reference | Four moment operators | About `1e-14` | Stable under near-constant and spike cases |
| Cross-sectional OLS neutralization | Matrix vs. long format on CSI300 exposures | First 20 of 300 synthetic columns | `7.1e-14` | Comparison covers the measured subset |

The fixed panel selects the 32 instruments with the most missing inputs. See the [operator checks](../reference/operator_semantic_mappings.md) for the EMA and biased moment comparisons. The [appendix](technical_report_appendix.md) distinguishes the archived observations from executable regression tests.

### 6.2 Batch factor speed and large-scale evaluation

**Table 3. CSI300 batch evaluation, 2023-01-01 through 2025-11-20**

| Factor family | Execution | Timed runs | Provider calls | Elapsed (s) | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| Alpha158 (158) | Independent | 1 | 158 | 372.40 | 1.00× |
| Alpha158 (158) | Merged reads | 3 | 1 | 19.71 | 18.89× |
| Alpha158 (158) | Merged reads + shared graph | 3 | 1 | 18.44 | 20.20× |
| WQ101 (82) | Independent | 1 | 82 | 207.14 | 1.00× |
| WQ101 (82) | Merged reads | 3 | 1 | 21.78 | 9.51× |
| WQ101 (82) | Merged reads + shared graph | 3 | 1 | 21.53 | 9.62× |

The independent pass runs once after warm-up. Each optimized time is the median of three runs. Both variants matched the baseline values and missing positions on the first timed run. Most of the observed speedup came from merging reads. For Alpha158, merged reads alone took 125.957, 19.713 and 19.561 seconds in order. The median hides a slow first pass whose cause remains unresolved.

The [recorded timings](technical_report/batch.json) come from running the two families sequentially. In a separate check with both families running concurrently on a shared host, the full batch speedups were 13.12× for Alpha158 and 6.62× for WQ101. The runs differed in scheduling and load, so these ratios illustrate variability without isolating its cause.

The [WQ101 formulas](https://arxiv.org/abs/1601.00991) are restricted to the 82 executable price-volume expressions. A separate [archived catalog measurement](technical_report/catalog_archive.json) covers 745 executable factors. The appendix provides a replay driver and describes the original measurement limits.

### 6.3 Daily reports on a public reversal signal

**Table 4. Maximum absolute daily differences relative to Qlib over 935 sessions**

| Engine | Time (s) | Gross return (bp) | Benchmark (bp) | Cost (bp) | Net excess (bp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qlib | 14.785 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| Portfolio (pandas) | 38.450 | 5.56922 | 0.00060 | 0.06175 | 5.58429 |
| Portfolio (NumPy) | 34.247 | 5.56922 | 0.00060 | 0.06175 | 5.58429 |

Each engine receives the same negative five-session close return for CSI300 constituents, with TopkDropout (50, 5) and SH000300 as the benchmark. We compare finite daily observations on identical dates. Each column reports its own maximum, which may occur on a different day.

On 2023-11-14, four holdings had negative scores. SZ000425 and SZ001979 both scored zero at the fifth sell slot. On 2023-11-15, Qlib sold SZ000425 and both portfolio implementations sold SZ001979. This was the day of the largest absolute difference in daily net excess return, 5.58 basis points.

Over the preceding 446 sessions, the absolute daily gross return gap stayed below 0.001 basis points. The sets of stocks held differed only on the seven trading days from 2023-11-15 through 2023-11-23. Over all 935 sessions, annualized net excess return under the local compound convention was −6.249% for Qlib and −6.254% for both portfolio implementations.

The two portfolio implementations have the same reported maxima. Each timing is a single run in the order shown, so cache effects may affect the comparison.

### 6.4 Public quickstart

The [public quickstart](../../packages/factor-kernel/examples/quickstart.py) ranks five price-volume features within each day and fits a ridge regression. Training includes only labels whose final close was available by 2024-12-31. In 2025, the strategy trades at the next open using Qlib TopkDropout (30, 3). The Qlib position adapter traverses holdings in instrument order.

| CSI300 baseline | Result |
| --- | ---: |
| Mean test RankIC | +0.0250 |
| Annualized net excess return, local compound | -15.14% |
| Annualized trading cost, arithmetic | 4.90% |
| Elapsed time, one run | 15.602 s |

RankIC describes the ordering of the full cross-section. The trading result depends on which names enter a concentrated portfolio, the benchmark and trading costs. This example illustrates the distinction on one test window.

## 7. Limitations and Future Work

### 7.1 Market, frequency, and execution boundaries

The public release focuses on long-only daily A-share research. It does not yet cover tick-level matching or short selling. Exact trading states and style-neutralization exposures require additional reference data. The opening-gate implementation avoids the same day's close, but the pre-open availability of historical reference data still needs independent time-stamped evidence. The custom portfolio backend remains slower than Qlib's native path in single daily runs, and returning a very large factor universe in memory can create high memory pressure.

### 7.2 Open questions in representation and training protocols

Cross-seed variation, style-exposure drift, and the gap between full-cross-section prediction metrics and top-portfolio net excess returns remain open research questions. Long windows versus short windows for already aggregated cross-sectional factor libraries need controlled evidence. Training on industry- and size-neutralized residual returns is a research option rather than a default. Multi-seed ensembles, checkpoint averaging, and rolling refits also require further validation across market regimes.

### 7.3 A future focus on marginal factor contribution and statistical power

The next major research direction is reliable statistical evaluation of marginal factor contribution and calibration of the evaluation system's detection power. When the judge model has high seed variance or style drift, a weak but real incremental signal can be hidden by model noise, causing false positives and false negatives in the mining loop.

The immediate goal is to calibrate how small a genuine increment the evaluation system can detect before changing a default factor library or training protocol. Future work will combine low-variance reference models with controlled synthetic-signal injection to study three questions. How can a new factor's independent information be distinguished from a re-expression of existing style exposure? How can prediction improvement be separated from net portfolio improvement after turnover, impact, and trading constraints? What size of true increment can be ruled out when a controlled experiment is inconclusive?

### 7.4 Open distribution and ecosystem evolution

Planned engineering work includes standard distribution of the independent packages, stronger command-line tools for external batch consumers, clearer formula-language documentation, and support for additional markets and frequencies after the public data contracts and synthetic tests are mature.

## Reproduction and implementation appendix

See the [reproduction appendix](technical_report_appendix.md) for code, data, commands and machine-readable results. The [third-party notices](../../THIRD_PARTY_NOTICES.md) document the formula sources and implementation licenses.
