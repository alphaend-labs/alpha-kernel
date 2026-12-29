English | [简体中文](factor_neutralization.zh-CN.md)

# Factor industry / market-cap neutralization (alpha150 runner and eval stage)

After the final factor signal is generated and before `portfolio_v1` selects stocks, the combination runner can run a daily cross-sectional OLS:

```text
factor_value ~ intercept + industry dummies + zscore(log(market_cap))
```

The backtest uses the OLS residual. The transform never reads return labels; IC/RankIC before and after neutralization are computed independently on the same finite-value sample. This does not turn the TopK holdings into a strictly industry-constrained portfolio; holding risk constraints must be implemented separately in the construction
layer.

## Exposure panel

`--exposure-panel` must point at a parquet or CSV containing at least:

```text
datetime, instrument, industry, market_cap
```

Industry must be a point-in-time classification; back-filling history with the latest classification is forbidden. Market cap must use one fixed convention, total or float market cap,
and be strictly greater than zero. Production data is best kept under:

```text
$ALPHA_KERNEL_DATA_ROOT/factors/exposures/
```

The field registry only describes field semantics; it does not mean the current Qlib or execution panel already provides real exposure data.

### Building industry exposures from the upstream warehouse

Point-in-time industry data is in ClickHouse `quant_ods.industry_membership_current` (dataset `industry_membership`,
Shenwan levels 1/2/3 `sw_l1 / sw_l2 / sw_l3`, sourced from Tushare, half-open intervals, history unified to the Shenwan 2021 codes).
`scripts/build_neutralization_exposure_panel.py` expands it as-of over a given panel's `datetime × instrument` and
writes `datetime, instrument, industry, industry_name`:

```bash
uv run python scripts/build_neutralization_exposure_panel.py \
  --config packages/model-bench/configs/config.yaml \
  --from-panel $ALPHA_KERNEL_DATA_ROOT/features/alpha158_csi300_portfolio_v1_rebuild.parquet \
  --taxonomy sw_l1 \
  --out $ALPHA_KERNEL_DATA_ROOT/factors/exposures/csi300_sw_l1_pit.parquet
```

- Dates before an interval are never back-filled with a later classification; they become NaN and are handled by `missing_exposure_policy`; the output prints the coverage and the uncovered securities.
- `market_cap` defaults to the warehouse's `instrument_daily_basic_current.free_mv` (free-float market cap in RMB, Tushare free-float shares × close;
  dataset `float_market_cap`); `--market-cap circ_mv|total_mv` switches the convention, and `--market-cap none` produces only the industry column;
  for industry-only neutralization use `packages/model-bench/configs/factors/alpha150_equal_weight_industry_neutralized_portfolio.yaml`.
- Library functions: `model_bench.data.industry.fetch_industry_membership / expand_membership_as_of / build_industry_exposure_panel`,
  `model_bench.data.market_cap.fetch_market_cap / attach_market_cap`.

## Equal-weight baseline command

```bash
.venv/bin/python scripts/run_alpha150_equal_weight_portfolio.py \
  --config packages/model-bench/configs/factors/alpha150_equal_weight_neutralized_portfolio.yaml \
  --alpha150-json /path/to/AlphaLoop/data/factorlib/alpha150.json \
  --cache-dir $ALPHA_KERNEL_DATA_ROOT/factors/cache \
  --execution-panel $ALPHA_KERNEL_DATA_ROOT/features/alpha158_csi300_portfolio_v1_rebuild.parquet \
  --exposure-panel $ALPHA_KERNEL_DATA_ROOT/factors/exposures/csi300_industry_market_cap_pit.parquet
```

Lasso, XGBoost and iTransformer use the same `--exposure-panel` argument. Add the same
`factor_combination.neutralization` section to their configs, or enable it through a new overlay config.

## Outputs

- `data/combined_factor_raw.parquet`: the signal before neutralization;
- `data/combined_factor.parquet`: the residual signal that actually enters the backtest;
- `data/neutralization_coefficients.parquet`: daily OLS coefficients;
- `metrics/neutralization_daily.parquet`: rank, degrees of freedom, R², orthogonality error and missing coverage;
- `metrics/neutralization_ic_daily.parquet`: raw/neutralized IC and RankIC on the common sample;
- `metrics/metrics.json`: the neutralization summary, IC differences and retention ratio.

When the raw mean IC is close to zero, the retention ratio is written as `null` rather than an unstable huge ratio. Missing exposures and insufficient cross-sectional
degrees of freedom never fall back silently to the raw signal.

## eval stage: `eval.neutralization`

The unified CLI's eval stage can do the same thing (SPEC-0007). When enabled, each split's `pred` is replaced, before any metric / backtest,
by the residual of that day's regression on the exposures, and the whole stage (the IC family, layered, portfolio_v1, capacity analysis) consumes the residual:

```yaml
eval:
  neutralization:
    enabled: true
    exposure_panel_path: ${data_root}/factors/exposures/csi300_sw_l1_freemv_2015_2025.parquet
    exposure_digest: null             # pin the panel content: the sha256:… from the last run log / neutralization_metrics.json
    exposures:
      - {name: sw_l1, column: industry, kind: categorical}
      - {name: free_mv, column: market_cap, kind: continuous, transform: log}
    min_observations: 30
    min_residual_dof: 10
    missing_exposure_policy: drop     # rows without exposures become NaN and leave the prediction frame; no fallback to raw
    insufficient_policy: raise        # a day with too few observations / degrees of freedom raises
```

- A multi-horizon prediction frame is regressed horizon by horizon (each horizon's `target` is its own label).
- Artifacts go to `metrics/`: `<split>_neutralized_predictions.parquet` (`pred_raw` / `pred` / `neutralization_status`),
  `<split>_neutralization_daily.parquet` (rank, degrees of freedom, R², orthogonality error), `<split>_neutralization_coefficients.parquet`,
  `<split>_neutralization_ic_daily.parquet` (raw / neutralized IC and RankIC daily series on the common sample),
  `neutralization_metrics.json` (with retention ratios, `dropped_by_status`, and the Top-k active share of categorical exposures raw / neutralized /
  random-basket baseline). `eval_metrics.json` and `manifests/eval_stage_summary.json` carry the same `neutralization` summary.
- The section enters `contract_digest` only when `enabled: true`, and `exposure_panel_path` never does; the exposure `name` identifies the convention
  (switching to `sw_l2` or `total_mv` means changing the name). Under an enforced profile it is a locked path; to turn it on, create a new profile.
- `uv run model-bench validate <cfg> --deep` checks that the exposure panel file exists, has a parquet / CSV suffix, and that `exposures` is non-empty.
- **Panel content identity**: the path is not semantic; the content is. Every run digests the slice "keys that appear in the prediction frame × declared exposure columns"
  (`exposure_panel_digest`) and writes it into `neutralization_metrics.json` and the stage manifest. Putting it into `exposure_digest`
  pins it into the contract: any later change to the panel within that slice fails the stage and reports the new digest; appending later years or extra stocks to the panel is unaffected.
  An enforced profile with neutralization on must pin it.
- **Gate on t; the retention ratio is for reading only**: `raw_rankic_t` / `neutralized_rankic_t` in the summary are ordinary t-statistics of the daily series, the same statistic as alpha-loop's
  strict gate; `rankic_retention_ratio` is unstable when the raw RankIC is close to zero and is only fit for reporting.
- **Random-basket baseline**: the `*_random_baseline` / `_p05` / `_p95` next to the industry active share come from 200 daily draws without replacement from the real industry composition,
  and `*_neutralized_below_random_share` is the fraction of draws the neutralized share does not exceed.

## Batch interface: `neutralize_factor_matrix`

Calling the long-format entry column by column for a whole factor library (several hundred candidates per alpha-loop round) is too slow: the daily design matrix is the same for every factor, so
`factor_kernel.factors.neutralize_factor_matrix` solves one multi-right-hand-side least squares per day on a wide frame `datetime, instrument, <one column per factor>`;
columns are grouped by their finite-value pattern, and the residuals agree column by column with the long-format entry (reconciliation in `docs/reports/factor_neutralization_reconciliation.md`).
`evaluate_neutralization_matrix` returns, for each column, raw / neutralized IC, RankIC, the retention ratio and four t-statistics (`summary["by_factor"]`),
the interface provided to alpha-loop. Use `neutralized_rankic_t` for a strict gate; the retention ratio is only a report column.

```python
from factor_kernel.factors import (
    NeutralizationExposure,
    NeutralizationSpec,
    neutralize_factor_matrix,
    evaluate_neutralization_matrix,
    exposure_panel_digest,
)

spec = NeutralizationSpec(
    exposures=(
        NeutralizationExposure("sw_l1", "industry", "categorical"),
        NeutralizationExposure("free_mv", "market_cap", "continuous", "log"),
    ),
    insufficient_policy="nan",
)
result = neutralize_factor_matrix(wide_factor_frame, exposure_panel, spec=spec)
retention = evaluate_neutralization_matrix(result, label_panel, target_col="label_1d")
retention.summary["by_factor"]["<factor_id>"]["neutralized_rankic_t"]  # gate
retention.summary["by_factor"]["<factor_id>"]["rankic_retention_ratio"]  # report
exposure_panel_digest(exposure_slice, columns=["industry", "market_cap"])  # exposures used
```

On CSI300 data for 2022–2025, the matrix implementation took 37 s for 300 columns. The long-format estimate of 1,369 s for 300 columns extrapolates from a 20-column measurement. The full-window exposure panel (2015-04 → 2025-12,
industry coverage 99.2%, free-float market cap 98.1%, market-cap gaps of 4–8% in 2015–2018) is generated by the same script on the CSI300 execution panel.
