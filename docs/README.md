English | [简体中文](README.zh-CN.md)

# docs/

Documentation is grouped by what you come to it for. The CI-enforced contracts for configs, artifacts and stages are in [specs/](../specs/); the stable config base is in [packages/model-bench/configs/](../packages/model-bench/configs/README.md).

| Directory | What it holds |
|---|---|
| [guides/](#guides) | How to use it: task-oriented instructions |
| [reference/](#reference) | What to look up: config references, full example configs, semantic mappings, generated catalogs |
| [decisions/](decisions/README.md) | Why it is this way: the decision behind each contract |
| [reports/](#reports) | What was measured: reconciliations and experiment results |

Documents under `guides/` and `reference/` come in English and Simplified Chinese, with a language switch link on the first line. The generated references under `generated/`, the decision pages and the records under `reports/` other than `null_baselines` are in English only.

## Guides

Getting started and configuration

- [usage.md](guides/usage.md): end-to-end usage, from config resolution to the data, train, eval and pipeline stages
- [data_usage.md](guides/data_usage.md): data inputs, window construction, splits and tradability filters
- [config_ablation.md](guides/config_ablation.md): orchestrating declarative config ablations and checking their comparisons
- [model_default_configs.md](guides/model_default_configs.md): how model default configs are organized

Models and data contracts

- [tabular_baselines.md](guides/tabular_baselines.md): Ridge, XGBoost, LightGBM and AlphaLoop-compatible models
- [cross_section_family.md](guides/cross_section_family.md): the cross-section model family
- [multi_task_family.md](guides/multi_task_family.md): the multi-task and multi-horizon family
- [checkpoint_trajectory_audit.md](guides/checkpoint_trajectory_audit.md): whether validation metrics stay informative across a training trajectory
- [alphaloop_compatible_profile.md](guides/alphaloop_compatible_profile.md): the AlphaLoop-compatible flat data contract (`dataset.profile`, **not split-safe**), for cross-repository reconciliation
- [alphaloop_preprocessing_switches.md](guides/alphaloop_preprocessing_switches.md): AlphaLoop feature preprocessing switches (`train.tabular.feature_preprocess`)
- [strict_oos_profile.md](guides/strict_oos_profile.md): the strict out-of-sample label contract, which purges cross-split labels on the full trading calendar

Factors

- [factor_library.md](guides/factor_library.md): factor library artifacts and how they are managed
- [factor_performance_api_v1.md](guides/factor_performance_api_v1.md): the factor evaluation API
- [factor_matrix_harness.md](guides/factor_matrix_harness.md): batch factor computation and the matrix harness
- [factor_neutralization.md](guides/factor_neutralization.md): industry and market-cap neutralization in the eval stage and for whole factor libraries

Backtest

- [portfolio_backtest_v1.md](guides/portfolio_backtest_v1.md): holdings backtest architecture, trading constraints and outputs
- [daily_independent_slippage.md](guides/daily_independent_slippage.md): daily fee modes and independent slippage
- [portfolio_impact_capacity.md](guides/portfolio_impact_capacity.md): impact cost and capacity analysis
- [post_open_execution.md](guides/post_open_execution.md): observe-then-trade delayed execution
- [post_open_bundle.md](guides/post_open_bundle.md): building an observe-then-trade execution bundle from offline evidence

## Reference

- [portfolio_backtest_v1_config_reference.md](reference/portfolio_backtest_v1_config_reference.md): holdings backtest config reference
- [portfolio_backtest_v1_full_config.yaml](reference/portfolio_backtest_v1_full_config.yaml), [portfolio_independent_slippage.yaml](reference/portfolio_independent_slippage.yaml): full example configs
- [operator_semantic_mappings.md](reference/operator_semantic_mappings.md): cross-source operator semantic mappings
- [data_root_layout.md](reference/data_root_layout.md): what lives under the data root
- [generated/dataset_catalog.md](generated/dataset_catalog.md): the generated dataset catalog
- [generated/operator_registry.md](generated/operator_registry.md): the generated operator registry

## Reports

- [Technical report](reports/technical_report.md) and [reproduction appendix](reports/technical_report_appendix.md)
- [null_baselines.md](reports/null_baselines.md): random and null-model baselines
- [qlib_daily_csi300_2021_reconciliation.md](reports/qlib_daily_csi300_2021_reconciliation.md): comparison of two code revisions using 2021 CSI300 backtest outputs
- [factor_neutralization_reconciliation.md](reports/factor_neutralization_reconciliation.md): the SPEC-0007 neutralization baseline

Each document can be read on its own; when you need to confirm a long-lived invariant, go back to the corresponding file in specs/ and its implementation tests.
