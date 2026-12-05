English | [简体中文](factor_library.zh-CN.md)

# Factor Library Preparation

This repository keeps factor **definitions** separate from computed factor values. This preparation layer standardizes public factor formulas and metadata only. It does not compute factor panels, evaluate IC/RankIC, run portfolio backtests, or train models.

## Workflow

```text
factor definition -> field/operator normalization -> canonical expression -> factor computation -> factor panel
```

This stage stops at canonical definitions, static support analysis, validation, and export.

## Unified Public Catalog

The five source bundles remain immutable provenance records. Build a normalized,
one-output-column-per-factor view without overwriting them:

```bash
PYTHONPATH=packages/factor-kernel/src python scripts/build_unified_factor_catalog.py \
  --library-root $ALPHA_KERNEL_DATA_ROOT/factor_library
```

The default output is `unified_factor_catalog.json` in the library root. Every entry
has a stable `factor_id`, source-qualified `factor_name`, explicit source family,
formula and formula language, canonical input fields, named trading-day windows, and
an `output` contract. TA-Lib functions with multiple outputs are represented by one
entry per output; `source_column`, `selector`, and `sibling_outputs` make the selected
column explicit. The JSON contract is documented in
`unified_factor_catalog.schema.json` in `factor_kernel.artifact_schemas`.

Catalog schema `2.0.0` renamed the formula language to `alphaend_formula/v1` and the
catalog ID to `alphaend.public_factors`. Catalogs written before that do not validate
against the current schema; rebuild them from the source bundles. Formula hashes cover
only the expression text, so the rename itself changes no hash or deduplication group;
a rebuild also picks up any other normalizer changes made since the old catalog was built.

### Formula-level Deduplication

Since catalog schema `1.3.0`, records are grouped by the SHA-256 hash of their exact
normalized canonical expression (the language has been named `alphaend_formula/v1` since
schema `2.0.0`; `1.x` catalogs used the previous name). Formula hashes are also checked against the
actual expression to reject a theoretical hash collision. Names, factor IDs, source
libraries, and output-column aliases do not affect formula identity.

The stable primary-source order is:

```text
Alpha158 -> Alpha360 -> WorldQuant Alpha101 -> GTJA Alpha191 -> TA-Lib
```

Within one source, `source_index` and then `factor_id` break ties. `factors` contains
only the primary records. Every primary record includes `formula_deduplication` with
all original IDs, names, sources, bundles, selectors, and output columns in
`source_mappings`. The catalog-level `formula_deduplication_summary.duplicate_groups`
provides the reverse mapping for every removed alias. The five `public/*` source
bundles remain unchanged.

Current result (catalog `2.0.0` rebuilt from the public bundles with the current code,
2026-11-23):

| Metric | Count |
|---|---:|
| Source records | 990 |
| Unique normalized formulas | 958 |
| Duplicate groups | 32 |
| Removed duplicate aliases | 32 |

Eight groups are Alpha158/Alpha360 duplicates; 24 are WorldQuant/GTJA duplicates.

### Canonical Formula Contract

`canonical_formula` uses `alphaend_formula/v1` for every source dialect:

- physical fields use lowercase `$` names such as `$close`, `$volume`,
  `$market_cap`, `$industry_sector`, and `$benchmark_close`;
- time-series operators use explicit `TS_` names, while cross-sectional operators
  use `CS_` names, removing Qlib/WorldQuant `Rank` ambiguity;
- arguments retain the canonical `series[, series], window` order; omitted one-day
  `DELAY` lags are materialized as `DELAY(series, 1)`;
- TA-Lib calls use `TALIB(function, inputs=[...], <sorted parameters>, output=...)`,
  so inputs precede sorted keyword parameters and the selected output is always last;
- source formulas and implementation expressions remain alongside the canonical form
  for provenance and backend compilation.

All factors reference the `canonical_daily_v1` missing-value policy: missing inputs
and arithmetic results propagate, division by zero and non-finite outputs become
NaN, rolling operators use `min_periods=1`, cross-sectional operations exclude
missing observations and restore their NaNs, missing conditions are false, multi-input
expressions use outer-union alignment, and final NaNs are preserved.

Canonicalization never silently guesses unresolved semantics. The catalog records
`canonicalization_status` and `canonicalization_issues`; known upstream spelling and
documented shorthand repairs are explicit adapter rules. The WQ101 adapter follows
the bundled DolphinDB implementation by rounding positive fractional trading-day
windows to the nearest integer (half up), while leaving ordinary numeric weights
unchanged. DolphinDB `^`, `.*`, and `./` syntax lowers to the existing canonical
power, multiplication, and division primitives. GTJA191 transcription repairs are
stored as `normalization_formula` on the affected source records, alongside the
unchanged paper formula and DolphinDB body, rather than hidden in the evaluator.
Each repair also records its basis: `faithful_to_dolphindb_body` when it follows
the implemented body, or `paper_intent_corrects_dolphindb_body` when the upstream
body itself contains a documented transcription/implementation error (currently
GTJA127 and GTJA190).

With these source-only rewrites, the definition audit reports 83/101 WQ101 formulas
and 183/191 GTJA191 formulas ready. The remaining factors require registered external
fields, industry neutralization, cross-sectional extrema, recursive state, or an
implemented upstream definition; they are not treated as syntax-rewrite candidates.

### Static Executability Audit

Catalog schema `1.1.0` adds a non-executing audit for every canonical formula. It
checks registered fields, operator capability, argument count and literal type,
integer versus fractional trading-day windows, balanced `()[]{}`, bare variables,
tuple expressions, assignments and statement separators. It also verifies the
one-column output contract and matches TA-Lib's named parameters and explicit output
selector against source metadata.

Each factor has one `static_executability.classification`:

- `direct_executable` (label `直接可执行`): already accepted by the current Qlib daily path;
- `syntax_rewrite_required` (label `需要语法改写`): semantics are identifiable, but source
  syntax, a typo, fractional window, or metadata declaration needs a deterministic
  rewrite;
- `custom_implementation_required` (label `需要自定义实现`): parsing is clear but the factor
  needs a cross-sectional/recursive/TA-Lib operator or an external field loader;
- `unparseable` (label `无法明确解析`): malformed structure, invalid arity/type, unresolved
  variable, missing recursive seed, or ambiguous source semantics prevents a safe
  implementation.

`static_executability_summary` contains totals, per-primary-source totals, the field
capability table, and operator signatures. After formula deduplication, the audit of the
958 primary formulas in the same `2.0.0` rebuild is:

| Classification | Count |
|---|---:|
| `direct_executable` | 495 |
| `syntax_rewrite_required` | 91 |
| `custom_implementation_required` | 346 |
| `unparseable` | 26 |

This is a static readiness result, not a numerical correctness claim. Direct factors
still require provider availability and later panel/reconciliation tests.

## Factor Schema

Prepared `factors.json` entries preserve provenance and include `raw_expression`, `canonical_expression`, `required_fields`, `required_operators`, `parser_status`, `compute_status`, `validation_status`, `unsupported_reason`, and `expression_hash`. They also carry the static execution-readiness audit (`execution_status`, `execution_reason_code`, `execution_reason_detail`) produced by `build_execution_plan`, so `formula_status` and `operator_coverage.json` aggregate real readiness instead of `parser_status` alone. Bundle-level `formula_status` stays `ready`/`partial`/`failed` for canonical-path bundles and reports `not_applicable` for TA-Lib sets, whose home is the Python TA-Lib backend rather than the canonical evaluator. The schema is documented in `factor.schema.json` in `factor_kernel.artifact_schemas`.

## Bundle Schema

Each bundle writes the same folder contract under the configured output root:

```text
public/<bundle>/
  factors.json
  bundle.json
  operator_coverage.json
  field_coverage.json
  panels/
```

`panels/` is created but remains empty in this stage. Bundle manifests are documented in `bundle.schema.json` in `factor_kernel.artifact_schemas`.

## Registries

Operator metadata lives only in the Python registry `DEFAULT_OPERATOR_REGISTRY` in `factor_kernel.factors.expr.operators`; `packages/factor-kernel/src/factor_kernel/registry/operator_registry.yaml` lists no operators and only points there. Field metadata is tracked in `packages/factor-kernel/src/factor_kernel/registry/field_registry.yaml`. Ambiguous fields or operators are not guessed silently; the raw expression is preserved and the factor is marked unresolved with an explicit reason.

When a source framework intentionally assigns different semantics to a same-spelled
operator, its import mapping and any explicit compatibility variant are recorded in
[`operator_semantic_mappings.md`](../reference/operator_semantic_mappings.md). This keeps source
compatibility out of the canonical normalizer and makes its selection auditable in a
run manifest.

The generated human-readable operator table is `docs/generated/operator_registry.md`.

## External Fields: Industry And Benchmark

Fields marked `provider: external` in `field_registry.yaml` have no Qlib source: the
three industry levels (`$industry_sector`, `$industry`, `$industry_subindustry`), the
benchmark index levels (`$benchmark_open`, `$benchmark_close`) and the market cap
(`$market_cap`, WorldQuant `cap`). The kernel never reads
them from the data layer; the caller supplies them (SPEC-0005, section "外部字段", external fields). Factor panels
get them through `scripts/build_factor_panel.py`, which runs
`model_bench.data.factor_panel_inputs`:

- industry levels come from the `industry_membership` dataset, expanded as-of onto the
  evaluation universe's Qlib keys. Default mapping: WorldQuant sector / industry /
  subindustry → Shenwan `sw_l1` / `sw_l2` / `sw_l3`, overridable with
  `factor_panel.industry_taxonomies`;
- benchmark levels come from the Qlib index series of `factor_panel.benchmark_instrument`;
  when unset, the output universe's index is used (`csi500` → `SH000905`). ClickHouse has
  no index bars yet; once it does, only `factor_panel_inputs` changes;
- market cap comes from the `float_market_cap` dataset on the same keys. The shares basis is
  `factor_panel.market_cap_column` (`total_mv` by default, as WorldQuant's `cap` is the total
  market value; `circ_mv` / `free_mv` are available). Neutralization (SPEC-0007) reads the
  cap separately and keeps its own `free_mv` default.

A factor whose external field cannot be supplied is reported as blocked
(`external_field_not_supplied`), never computed with a guessed value.

**Evaluate industry factors on the whole market.** `INDUSTRY_NEUTRALIZE` demeans within
each date's industry groups over the evaluation universe. Inside CSI300 a Shenwan level-3
group has a median of one stock, and 21.8% of the outputs are exactly 0; on `csiall` the
median is nine stocks and 0.28% are 0 (2025 Q1). Set
`factor_panel.category_evaluation_market: csiall` so that factors reading a category field
are evaluated on the whole market and then cut to the output universe's keys; every other
factor is still evaluated on the output universe.

The wider universe applies to the **whole expression** of such a factor, not only to its
`INDUSTRY_NEUTRALIZE` subtree: every `RANK` / `CS_SCALE` in it ranks or scales over the
wider universe too, which matches how WorldQuant defines these alphas (over the whole
traded universe). 14 of the 18 WQ101 industry factors contain such an operator, often on a
sub-expression with no industry field at all (e.g. `RANK(DELTA($vwap, 1))` in alpha 70), so
the same sub-expression ranks over the output universe in the other WQ101 factors and over
the wider universe in these. Keep this in mind when comparing the two groups.

The wider universe must cover the output universe's keys in the window: the covered share
must reach `factor_panel.category_min_key_coverage` (default 1.0), otherwise the build fails
instead of leaving keys silently missing. `csiall` (CSI All Share) does not cover CSI500
completely, because its semi-annual review takes effect about two weeks after CSI500's:
over 2022-01..2025-06 it misses 515 of 421,201 CSI500 keys (0.12%, 40 instruments). The
example config therefore sets 0.995; the build report lists the uncovered instruments, and
those keys stay missing for the industry factors. `all` is not a substitute: it also lists
index instruments (`SH000300`, `SH000905`, ...), which would enter every `RANK`. See
`packages/model-bench/configs/data/build_factor_panel_wq101_gtja191_csi500.yaml`. The build report (`artifact_spec:
factor_panel_build_report/v1`, SPEC-0006) records, per bundle, the external field digests
and coverage, one `external_field_requests` entry per evaluation universe (fields, universe,
history-inclusive window) and which factors used the wider universe.

## Rolling Warmup Semantics

The local hybrid evaluator follows the qlib `0.9.7` rolling warmup behavior used in the project environments: `Rolling` and `PairRolling` use `min_periods=1` for fixed-window calculations. Local frame-rolling fallbacks and native pair-rolling helpers intentionally keep the same warmup behavior instead of requiring a full window.

## CLI

Run the definition-only preparation CLI with:

```bash
python -m factor_kernel.factors.library.prepare --config packages/model-bench/configs/factors/factor_library_config.yaml --stage all
```

`--config` is required: the preparation configs extend the benchmark's config tree and live with it, not inside factor-kernel. The same holds for `python -m factor_kernel.data.factor_library --config packages/model-bench/configs/data/factor_library_public.yaml`.

Filter bundles for convenience:

```bash
python -m factor_kernel.factors.library.prepare --config packages/model-bench/configs/factors/factor_library_config.yaml --bundle wq101 --bundle alpha158 --stage all
```

Supported stage names are `load`, `normalize`, `analyze`, `validate`, `export`, and `all`. They currently share the existing definition-only sync path in `factor_kernel.data.factor_library` so there is one implementation path.

## Adding A Bundle

1. Add an extractor that returns raw factor records and source metadata.
2. Add the bundle name to `factor_library.public_sets` or pass `--bundle`.
3. Preserve original expressions in extractor output.
4. Run the preparation CLI and inspect `operator_coverage.json`, `field_coverage.json`, and `bundle.json`.

## Known Limitations

- Canonical expression formatting is deterministic but not a full semantic parser.
- Numerical/correlation deduplication is intentionally out of scope.
- DolphinDB and TA-Lib definitions may remain static-only until compute adapters are added.
- Field units, adjustment methods, and source semantics must be reviewed before production computation.
