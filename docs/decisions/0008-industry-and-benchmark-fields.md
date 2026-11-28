# 0008: Industry and benchmark fields are supplied by the caller; industry factors are evaluated on the whole market

Status: accepted (2026-11-12). Origin: internal #396, internal #400.

## Context

In the public factor libraries, 18 WorldQuant 101 factors were blocked on
`INDUSTRY_NEUTRALIZE` (registered but not implemented) and on industry fields the
registry did not know, and three GTJA 191 factors needed a benchmark index's open and
close. The kernel routed every `$field` to Qlib, and the Qlib mirror has no industry
data.

## Options considered

- **Let the kernel read industry data.** Rejected: the kernel does not fetch data
  ([0001](0001-dataset-connector.md)) and must not depend on the benchmark package.
- **Neutralize within the output universe (for example CSI500).** Rejected by measurement:
  inside CSI500 a Shenwan level-3 group has a median of two stocks and 89 of 200 groups
  have one, so demeaning within groups erases the factor. Across the whole market the
  median group has about ten stocks.
- **External fields supplied by the caller, and a separate evaluation universe for
  factors that read them.** Chosen.

## Decision

- `INDUSTRY_NEUTRALIZE(x, g)` subtracts the group mean of finite `x` within each date;
  a missing group label gives NaN, a single-member group gives 0 (the definition's
  result; the operator sets no minimum group size). The group field may appear only as
  the second argument.
- Fields marked `provider: external` (`$industry_sector`, `$industry`,
  `$industry_subindustry`, `$benchmark_open`, `$benchmark_close`, `$market_cap`) are
  supplied by the caller as panels; without them the factor is blocked
  (`external_field_not_supplied`), never computed with a guess. Panel digests enter the
  result manifest and the batch cache key.
- The benchmark application builds industry panels from the `industry_membership`
  dataset (WorldQuant sector / industry / subindustry → Shenwan levels 1/2/3 by default,
  configurable) and benchmark fields from the Qlib index series of the output universe
  unless configured.
- Factors that read a category field are evaluated on the whole market (`csiall`) and then
  cut to the output universe's keys; the wider universe applies to the whole expression,
  so `RANK` and `CS_SCALE` inside it rank over the whole market too. Coverage of the output
  keys must reach a configured threshold, or the build fails.
- Five GTJA 191 factors stay blocked with recorded reasons: one needs a Fama-French factor
  without book-value data, one is self-recursive and depends on its start, two have
  single-argument `MAX` whose paper semantics are unclear, and one has no upstream
  implementation and a broken formula.

## Consequences

- Single-factor RankIC of the 18 unlocked WorldQuant factors was comparable to the
  other WorldQuant factors; a later in-sample selection with out-of-sample check showed no reliable
  increment, so they were not added to the factor-mining vocabulary.
- The whole-market universe does not cover CSI500 completely around index reviews (515 of
  421,201 keys over 2022-01..2025-06); those keys stay missing for industry factors.

## Contract

SPEC-0005 (external fields), SPEC-0006 (the build report). Code:
`factor_kernel.factors.expr` (`INDUSTRY_NEUTRALIZE`, external fields),
`model_bench.data.factor_panel_inputs`. See [the factor library](../guides/factor_library.md) and
[operator semantic mappings](../reference/operator_semantic_mappings.md).
