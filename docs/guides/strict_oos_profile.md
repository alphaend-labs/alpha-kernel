English | [简体中文](strict_oos_profile.zh-CN.md)

# Strict out-of-sample dataset profile

The `strict_oos` profile provides split-purged future-return supervision for leakage-sensitive evaluation. The maintained example is the template `packages/model-bench/configs/templates/experiment/strict_oos_flat_csi300_1d.yaml`; fill in its cache sources, their sha256 and its output name as described in [the AlphaLoop-compatible profile](alphaloop_compatible_profile.md).

## Label contract

For each sample date, horizon, and `trade_delay`, the label uses positions on the configured Qlib provider trading calendar within the source panel’s date range. When the provider URI is unset, it uses the sorted union of dates present in the source panel. A configured provider path that does not exist, or a provider path that Qlib cannot read, stops the strict build. If the panel omits an entire trading day, the panel fallback can shift the label endpoints. The delayed base date is `trade_delay` calendar positions ahead and the end date is `trade_delay + horizon` positions ahead. A missing close on either target date yields an unavailable label. The implementation does not shift over a missing instrument row.

The sample date, delayed base date, and horizon end date must belong to the same train, valid, or test split. This removes supervision that would cross a split boundary. Labels whose target end is beyond the available calendar are unavailable, which covers the test tail. Weekend and long-holiday gaps are represented by the calendar positions rather than natural-day arithmetic.

## Audit output

The pipeline summary records `feature_stats.strict_label_audit.calendar_source` as `provider` or `panel`. Its `calendar_fallback_reason` is `null` for the provider calendar or `provider_uri_not_configured` when no URI is set. A configured path that is missing stops the strict build instead of producing a fallback audit.

Data-check recomputes the audit from the saved panel and current provider configuration, then compares every recomputed label with the persisted label column. Its `strict_label_calendar_source` and `strict_label_calendar_fallback_reason` describe that recomputation, with `none` for the provider calendar. Use the pipeline summary to identify the calendar source at build time. Both audits report crossing, cleared, and retained sample counts and target date ranges by split boundary and horizon. Missing target rows are split into rows missing after an instrument’s last observed panel date, rows missing with later observations, missing close values, and zero delayed-base prices. The row-missing categories describe panel availability and do not identify the economic cause as suspension or constituent removal.

The profile uses `strict_oos_flat_csi300_1d` as its comparison group. Its resolved `contract_digest` is distinct from `alphaloop_compatible_flat_csi300_1d`. Comparison outputs expose both `dataset_profile` and `comparison_group`.
