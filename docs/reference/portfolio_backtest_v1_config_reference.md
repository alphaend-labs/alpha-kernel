English | [简体中文](portfolio_backtest_v1_config_reference.zh-CN.md)

# Portfolio V1 config reference

This document goes with [portfolio_backtest_v1_full_config.yaml](portfolio_backtest_v1_full_config.yaml).

Suggested division of labor:

- to copy a config directly, start from the YAML
- to confirm whether a parameter really takes effect now and which values it supports, start from this MD

## 1. Recommended usage

Keep these layers in experiment configs:

- `eval.load_feature_panel`
- `eval.feature_panel_path`
- `eval.metrics`
- `eval.backtest`
- `eval.plots`

Of these:

- what `portfolio_v1` really depends on is `feature_panel + backtest`
- `metrics` and `plots` decide which scalars and charts are output

## 2. Parameter overview

| Parameter path | Purpose | Currently recommended / supported values | Notes |
| --- | --- | --- | --- |
| `eval.enabled` | whether to run the evaluation stage | `true` / `false` | master switch |
| `eval.input_run_dir` | read predictions from an existing run directory | `null` or an absolute path | optional |
| `eval.prediction_paths` | explicit prediction file paths | `{}` or a split->path map | optional |
| `eval.prediction_splits` | splits to evaluate | `[valid, test]` | must not be empty |
| `eval.load_feature_panel` | whether to load the execution panel | `true` / `false` | must be `true` for `portfolio_v1` |
| `eval.feature_panel_path` | execution panel path | an absolute path | can be inherited from `outputs.feature_panel_path` |
| `eval.horizons` | horizon filter | `null`, `[1d]`, `[1d, 5d]` | `portfolio_v1` actually supports only `1d` |
| `eval.metrics.error` | error metrics | `mse` `mae` `rmse` | the structured form is recommended |
| `eval.metrics.factor` | predictive metrics | `ic_mean` `ic_std` `ic_ir` `ic_positive_ratio` `cumulative_ic_final` `rankic_mean` `rankic_std` `rankic_ir` `rankic_positive_ratio` `cumulative_rankic_final` | the old field `icir` still normalizes to `rankic_ir` |
| `eval.metrics.backtest` | backtest scalar metrics | see the next section | subset selection supported |
| `eval.backtest.enabled` | whether to run the backtest | `true` / `false` | backtest switch |
| `eval.backtest.engine` | backtest engine | `portfolio_v1`, `layered` | prefer `portfolio_v1` |
| `eval.backtest.layers` | number of layers | a positive integer, commonly `10` | used for the layered diagnostic chart under `portfolio_v1` |
| `eval.backtest.layered_top_k` | number of top layers for the layered engine | `1..layers` | not the same meaning as `construction.top_k`; the old field `eval.backtest.top_k` is kept only for compatibility |
| `eval.backtest.horizon` | backtest horizon | `1d` | `portfolio_v1` currently supports only `1d` |
| `eval.backtest.long_only` | long switch of the layered engine | `true` | mostly ignored under `portfolio_v1` |
| `eval.backtest.strategy_mode` | strategy mode of the holdings engine | `long_only` | only this one is supported |
| `eval.backtest.construction.method` | portfolio construction method | `topk`, `topk_drop`, `stable`, `qlib_topk_drop` | realistic backtests should start from `topk_drop` or `stable`; `qlib_topk_drop` reproduces the selection and elimination order of Qlib's `TopkDropoutStrategy` |
| `eval.backtest.construction.top_k` | number of stocks held | a positive integer | core `portfolio_v1` parameter |
| `eval.backtest.construction.drop_n` | maximum replacements per rebalance | a positive integer `<= top_k` | effective for `topk_drop` / `stable`; when omitted, it currently falls back to `construction.top_k` |
| `eval.backtest.construction.rebalance_every_n_days` | rebalance frequency | a positive integer | `1` means daily rebalancing |
| `eval.backtest.construction.weighting` | weighting scheme | `equal` | only equal weight is supported for now |
| `eval.backtest.construction.buffer` | holding protection band | a non-negative integer | effective only for `stable` |
| `eval.backtest.construction.min_trade_threshold` | minimum rebalance threshold | a non-negative number | filters small weight perturbations |
| `eval.backtest.construction.risk_degree` | share of cash available for buying | `[0, 1]`, default `1.0` | on each rebalance day, cash after sells times this ratio is allocated to buy orders; Qlib commonly uses `0.95` |
| `eval.backtest.construction.drop_st` | drop ST stocks before selection | `true` / `false`, default `false` | depends on the execution panel's `is_st_flag` |
| `eval.backtest.construction.signal_stability.enabled` | signal stability penalty switch | `true` / `false`, default `false` | hysteresis at the prediction ranking level, to suppress turnover; does not duplicate the holdings-level `stable/topk_drop`, see `portfolio_backtest_v1.md` |
| `eval.backtest.construction.signal_stability.penalty_strength` | penalty strength | a non-negative number, default `0.0` | effective only with `enabled=true` |
| `eval.backtest.construction.tie_break` | tie-breaking rule for tied factor scores | `instrument_asc`, `none` | `instrument_asc` is recommended to guarantee fully deterministic ordering across environments |
| `eval.backtest.construction.signal_diagnostics.enabled` | whether to compute and output signal diagnostics | `true` / `false` | e2e evaluation (`interface.py`) defaults to `true`; the production API's separate request field `signal_diagnostics_enabled` defaults to `false` |
| `eval.backtest.accounting_contract_version` | account contract version | required integer `1` | Marks the Model Bench evaluation contract. Equivalent settings retain the historical explicit `qlib_daily` contract digest. |
| `eval.backtest.execution.execution_backend` | close mark-to-market implementation | `pandas` (default), `numpy` | Selects the kernel used to value holdings at each close. `backend_usage` records the actual marks. Excluded from `contract_digest` and profile locks. |
| `eval.backtest.execution.trade_delay` | trading delay | a non-negative integer | commonly `1` |
| `eval.backtest.execution.entry_price` | execution price | `open`, `close` | Sets the deal price. Holdings are marked to the same bar's close. |
| `eval.backtest.execution.non_tradable_action` | handling when untradable | `carry` (default), `rebalance_carry` | `carry`: blocked orders are skipped individually and existing holdings carry over; `rebalance_carry`: if any order is blocked that day, the whole rebalance is cancelled |
| `eval.backtest.execution.limit_trade_mode` | limit up/down blocking convention | `directional` (default), `all_trades` | `directional`: limit up blocks only buys, limit down blocks only sells; `all_trades`: on a limit day both buys and sells are blocked |
| `eval.backtest.execution.limit_gate_mode` | observation field of the limit gate | `legacy_close` (default), `causal_open` | `legacy_close` judges with the execution day's daily `close_raw`, keeping the historical reconciliation baseline; `causal_open` judges the open gate only with `open_raw` and `high_limit/low_limit`, forces `entry_price=open` and `reference_mode=required`, and is supported only by `portfolio_v1`. eval default resolution first strips surrounding whitespace from the mode name and lowercases it, and reference reading and execution use the same normalized value; synonymous spellings have the same `contract_digest`. Neither mode changes the directional assumption of `limit_trade_mode` |
| `eval.backtest.execution.fill_model` | fill model | `full`, `partial` | `partial` for proportional fills |
| `eval.backtest.execution.max_fill_ratio` | maximum fill ratio per order | `[0, 1]` | effective only for `partial` |
| `eval.backtest.execution.trade_unit` | trading unit (rounding to lots) | `null` (default, no rounding) or a positive number | commonly `100` shares for A-shares; converted with the adjustment factor |
| `eval.backtest.execution.missing_return_policy` | handling of held stocks without market data | `raise` (default), `zero` | `raise` fails and lists sample instruments; `zero` treats it as a zero return, and the miss count must be checked in `diagnostic_metrics` |
| `eval.backtest.execution.impact_model` | impact cost model | `disabled` (default), `sqrt` | square-root impact on ADV, see `portfolio_impact_capacity.md` |
| `eval.backtest.execution.impact_coefficient` | impact coefficient | a non-negative number, default `0.0` | effective only with `impact_model=sqrt` |
| `eval.backtest.execution.impact_exponent` | impact exponent | a positive number, default `0.5` | `0.5` is the square-root law |
| `eval.backtest.execution.adv_window` | ADV lookback window | a positive integer, default `20` | with the impact model enabled, the execution panel needs enough history before the first execution date |
| `eval.backtest.execution.impact_max_bps` | impact cost cap | `null` (default, uncapped) or a non-negative number | in bps; uncapped by default |
| `eval.backtest.costs.commission_bps` | commission | a non-negative number | in bps |
| `eval.backtest.costs.cost_mode` | fee mode | `legacy` (default) or `separate_slippage` | the new mode is portfolio_v1 only; the minimum fee bounds only the base fee |
| `eval.backtest.costs.slippage_bps` | slippage | a non-negative number | in bps. separate_slippage defaults to 0, legacy to 2. Under legacy, an explicit non-zero slippage together with any one-side rate raises. |
| `eval.backtest.costs.buy_cost_bps` / `sell_cost_bps` | per-direction rates | `null` (default) or a non-negative number | in legacy mode, once set, that direction uses this rate instead of `commission_bps + slippage_bps`; setting only one side leaves the other on the symmetric convention. separate_slippage mode treats them as the base fee, with independent slippage added. Used to reproduce Qlib's asymmetric buy/sell rates (such as buy 5 / sell 15 bps) |
| `eval.backtest.costs.min_cost` | minimum fee per order | a non-negative number, default `0.0` | legacy bounds the sum of base fee and slippage, separate_slippage only the base fee; in the same currency scale as `account.initial_cash`; with normalized capital `1.0`, a RMB 5 minimum is meaningless |
| `eval.backtest.account.initial_cash` | initial capital / NAV | a positive number, commonly `1.0` | mainly the accounting scale |
| `eval.plots.enabled` | whether to output charts | `true` / `false` | chart master switch |
| `eval.plots.save_rankic_curve` | whether to output the RankIC curve | `true` / `false` | |
| `eval.plots.save_layered_backtest` | whether to output the layered / portfolio diagnostic chart | `true` / `false` | |
| `eval.plots.save_error_plot` | whether to output the error chart | `true` / `false` | |

### 2.1 IC / RankIC conventions

- IC is the cross-sectional Pearson correlation between `pred` and `target` on each trading day and horizon.
- RankIC is the Spearman correlation on the same cross-section, with ties given average ranks.
- Both use only samples where `pred` and `target` are both finite; cross-sections with fewer than 2 valid samples, or constant on either side, do not enter the time-series summary.
- `ic_ir` / `rankic_ir` are defined as `mean / std` of the daily correlations, with `std` using `ddof=0` and no `sqrt(252)` annualization.
- MASTER / Qlib's common implementations use pandas' default `ddof=1`; for the same daily series of length $n$,
  this repository's `ddof=0` IR is `sqrt(n/(n-1))` times theirs. The difference is usually small, but must be unified before exact reconciliation.
- Daily details are saved as `metrics/<split>_ic.parquet` and `metrics/<split>_rankic.parquet`.
- New configs should use `ic_ir` or `rankic_ir` explicitly; `icir` in old list configs still means RankICIR, to keep historical experiments reproducible.
- When `eval.metrics` is not set explicitly, both IC and RankIC are produced by default; an explicit old list or structured list produces only
  the metric families declared. Adding `ic` to an old list changes the config/contract digests; the locked h123 experiments should create a separate comparison profile for the IC
  comparison rather than modify locked fields with an override.

## 2.2 Daily reference status and limit conventions (Python API)

Public Qlib daily fields do not include the full trading status. To reproduce exchange status, `portfolio_v1` can take a reference panel unique on `(datetime, instrument)` through `run_daily_backtest(..., reference_panel=...)` or `run_portfolio_backtest(..., reference_frame=...)`. The reference panel may use `trade_date/wind_code` as column-name aliases for `datetime/instrument`; code values only have surrounding whitespace stripped, with no automatic code format conversion. Both sides must use the same code system: with a Qlib execution panel, use formats such as `SH600000`, and `600000.SH` will not match automatically; a custom execution panel may also use custom codes as long as both sides agree. Price limit fields must use the same raw price convention as `close_raw`; an adjusted `close` cannot be compared with them directly.

- `paused=true` or `has_bar=false` blocks execution; `is_st` enters the status flags; `limit_exempt=true` suppresses the limit up/down judgment.
- When `high_limit/low_limit` and `close_raw` are finite positive numbers with `high_limit >= low_limit`, they jointly determine limit up/down and override the limit flags in the old panel; suspended or exempt rows need no such price fields.
- `reference_mode=required` requires `paused/has_bar/is_st/limit_exempt` all to be recognizable booleans, and active rows must provide complete, valid `high_limit/low_limit/close_raw`; existing limit flags cannot substitute for these reference fields. Statuses accept booleans, numeric 0/1, and strings true/false, t/f, yes/no, y/n, 1/0; empty values or illegal encodings raise.
- `reference_mode=optional` allows partial reference input: missing rows or fields keep the existing execution flags, a valid complete price group replaces the old limit flags, and known suspended or exempt states take precedence. Clearing an existing suspension requires explicit `paused=false` and `has_bar=true`. Fields missing from an explicit reference panel are not borrowed from same-named old columns of the execution panel; `close_raw` may be provided by the execution panel as the raw close observation, with its source marked in the manifest.
- `reference_mode=legacy` keeps the old execution flags when there is no reference input, suited to replaying historical baselines; with a reference panel or inline reference columns, the reference fields still apply, and the result is no longer marked as directly reconcilable with native Qlib.
- `reference_min_match_ratio` checks the match ratio only in `required` mode. `causal_open` additionally requires it to be exactly `1.0`, failing closed at `DailyExecutionSpec`, eval config validation, reference panel preparation and the portfolio engine entry; this does not change the threshold semantics of other `required` modes. Under `optional/legacy`, an explicit reference panel with a match ratio of 0 or below the threshold still falls back as missing input, with no extra warning or error; callers should check the manifest's `matched_rows/matched_ratio/missing_rows` to tell unmatched rows apart from missing fields on matched rows.
- The result manifest records the source, coverage, derived flags and the row-deduplicated `unknown_status_rows/unknown_limit_rows/fallback_rows`, and in `coverage` records source, missing, invalid and fallback row counts field by field; when the reference input is incomplete, the public manifest's `capability_gaps` records the fallback explicitly.
- In every mode an explicit reference panel is the sole source of status and limit fields, never borrowing same-named columns from the execution panel. Only when the reference panel has no `close_raw` column at all may the execution panel's `close_raw/raw_close` serve as the raw market observation; when the reference column exists but a cell is empty or invalid, it is not filled cell by cell, nor borrowed from the adjusted `close` or `reference_close`. Callers are responsible for making the raw observations consistent with the reference limit convention; the manifest's `price_basis=raw` is a declaration of the input contract, not proof of reconciliation with official data.
- `coverage` lists every supported field (including missing columns), keeps `non_null_rows/coverage_ratio`, and adds `valid_rows/missing_rows/invalid_rows/required_rows/fallback_rows` and `source`. Field fallback counts only values needed for execution that are missing or invalid; suspended/exempt rows need no limit prices, and `pre_close/adj_factor` currently take no part in gating, so their absence does not count as an execution fallback. Row-level `fallback_rows` is still the deduplicated count of rows where "any required status is unknown or the needed price group is invalid", not that the whole row fell back. `flag_fallback_rows` separately records rows that kept the old execution flags (or the old defaults when absent), distinct from the unknown-field row counts. `field_sources` marks `reference_frame/inline_execution_panel/execution_panel` or `null`; the top-level `source` describes only the reference source, and execution panel metadata is kept separately in `execution_panel_source`.
- The native `qlib_daily_v1` does not consume reference panels; passing `reference_panel` raises in every mode. `run_backend_comparison` also cannot silently pass explicit reference input to the native backend.

| Python API parameter | Values and effect |
| --- | --- |
| `DailyExecutionSpec.reference_mode` / `run_portfolio_backtest(reference_mode=...)` | `legacy` (default), `optional`, `required` |
| `DailyExecutionSpec.reference_min_match_ratio` / `run_portfolio_backtest(reference_min_match_ratio=...)` | `[0, 1]` for `legacy_close`, must be `1.0` for `causal_open`, default `1.0`; `required` checks row match coverage, and lowering the threshold still cannot bypass the strict row-by-row validation |
| `run_daily_backtest(reference_panel=...)` / `run_portfolio_backtest(reference_frame=...)` | a reference DataFrame joined by date and instrument, or same-named reference columns provided inside the execution panel |

`DailyBacktestRequest.to_dict()` and the result's `resolved_request.execution` gain `reference_mode` and `reference_min_match_ratio`; the defaults `legacy` and `1.0` are output too, including for requests that do not use the reference feature. The `backtest_request/v1` version stays the same; downstream code that hashes the full request serialization will see its fingerprint change after the upgrade and must update caches or deduplication baselines according to its actual strategy.

### Separate reference sources and eval YAML

`eval.backtest.execution.reference_mode/reference_min_match_ratio` reach the executor through default resolution, validation, typed input and the e2e call; `required` refuses to run without separate or inline reference input, with insufficient coverage, or when a required field is unknown. Missing-row fallback under `optional/legacy` is unchanged. A missing file, a hash mismatch or a data source access failure is a loading error and never disguised as a missing-row fallback.

```yaml
eval:
  backtest:
    engine: portfolio_v1
    accounting_contract_version: 1
    execution:
      reference_mode: required
      reference_min_match_ratio: 1.0
    reference:
      path: snapshots/daily_reference.parquet
      # sha256: <64-hex file content digest; required when contract.enforce=true>
      price_basis: raw
      version: vendor-snapshot-label
```

Separate files support parquet/CSV, with the canonical `datetime/instrument` or `trade_date/wind_code` column names. Dates accept ISO strings and `YYYYMMDD` calendar labels (including integers inferred from CSV); numeric epoch timestamps are not accepted, and illegal dates are rejected at load time. The source side converts code formats and resolves existing historical aliases; the execution panel's stock codes are never modified. Historical mappings such as those for the Beijing Stock Exchange can be configured explicitly with `instrument_code_map_path`. File reads without an explicit mapping config never access the network because of a global ClickHouse config. All relative paths resolve against the directory of the current entry config file (runtime.config_path), including inherited relative paths.

With `eval.backtest.reference` unset or explicitly `null`, the original inline/legacy behavior is kept; only `reference: {}` enables the separate reader and inherits the applicable data source and mapping settings from the top-level `reference`. Only reader fields are inherited; the data stage's `enabled/columns/join_*` are not passed in. Local source settings override inherited ones: an explicit file inherits no materialized store or live connection; an explicit ClickHouse/highfreq source clears the inherited materialized store (`clickhouse: {}` also means switching and reusing the existing connection settings); an explicit materialized store clears conflicting inherited sources. Files do not load the live code mapping automatically by default, unless enabled explicitly locally. Boolean overrides keep `false`; when clearing an inherited value with `null`, required boolean fields must still satisfy the boolean type constraint. The final effective settings are saved in `eval_resolved_config.json`.

In comparisons with `contract.enforce=true`, a separate file must declare `sha256`; when a code mapping file is used, `instrument_code_map_sha256` must be declared as well. Both digests are checked against the very bytes actually read and parsed, and a mismatch refuses to run. A file reference cannot enable an unlocked automatic mapping source under an enforced contract; provide a mapping file with a digest, or declare mapping records directly in a fully JSON-serializable form; an enforced contract does not accept runtime objects such as DataFrames that would only produce a truncated text identity. Only eval file paths with a declared content digest stay out of `runtime.contract_digest` and may move within a locked profile; a change of content digest still changes the group and is subject to the profile lock. Files of non-enforced contracts whose content is not locked remain path-sensitive. The existing path contract of the top-level data-stage `reference` is unchanged: even with a digest, moving the global path may still change the fingerprint or be rejected by the profile; to migrate, override the path in the eval section.

An explicit `eval.backtest.reference: null` and omitting it both leave the reader disabled, but each keeps its own historical contract representation; identical runtime behavior is not taken as proof of identical fingerprints.

The shared default YAML does not write the three no-op reference defaults `legacy/1.0/null` explicitly, while the runtime still uses those defaults; the comparison fingerprints of historical experiments that do not enable a separate reference stay stable. This is a different boundary from the change in the full serialization fingerprint of `DailyBacktestRequest` above.

A data-connector materialized directory can also be read with `reference: {dataset_store: /path/to/frozen/reference, load_instrument_code_map: false}`; it needs `reference_status/v1/data.parquet`, `daily_bar/v1/data.parquet` and `adjustment_factor/v1/data.parquet`. With historical code mapping enabled by default, the corresponding `instrument_code_map` dataset is needed too; turning mapping off does not suit panels that rely on historical aliases. Dataset stamps and directory versions are validated by ParquetConnector, and missing files never fall back to live tables. Exploratory live reads can configure `reference.highfreq_config_path` or `reference.clickhouse`, with credentials from the existing environment config. A file `path` and a dataset source are mutually exclusive.

When `highfreq_config_path` is actually consumed, an enforced contract also requires `highfreq_connection_sha256`. It is not a digest of the YAML file's bytes, but a digest of the final effective connection settings defined by `clickhouse-source/v1`: first resolve the whole `extends` chain, then merge the local `reference.clickhouse`, normalize host, port, database and query settings (including connector defaults), and take the SHA-256 of sorted, compact JSON. Authentication fields and credential environment values do not enter the identity; changes to credential permissions or to live table contents still need a separate audit. When a materialized store takes precedence and the connection file is not consumed, the digest is not required.

It can be computed once before binding the digest (passing the same connection overrides as the actual read):

```python
from model_bench.data.connector import highfreq_connection_sha256, resolve_clickhouse_config

source = {"reference": {"highfreq_config_path": "packages/model-bench/configs/highfreq.yaml"}}
pin = highfreq_connection_sha256(resolve_clickhouse_config(source))
# write pin into eval.backtest.reference.highfreq_connection_sha256, then freeze the profile.
```

At run time it is checked against the same resolved settings object the connector will use, and a mismatch is rejected before the query; changes to consumed source settings in a parent YAML are detected too. eval connection config paths with this digest can be moved; it binds the choice of connection and does not mean a cross-table data snapshot is locked. Byte checks of a single reference file / mapping file do not provide atomic consistency across files either.

The common contract of an ablation resolves the full reference settings first, then removes the declared semantic dimensions, so deleting a local path never re-inherits another source. Only moving a file whose digest is pinned does not change the content contract; to replace reference content, declare the digest as a dimension (usually in the same coupled dimension as the path). Path/digest validity checks of the full config still run, and under an enforced contract inline mappings must be a non-empty sequence of records, each with non-empty `vendor_code` and `instrument` strings.

The public Python interface can plug in the same reader through an application-layer adapter:

```python
from model_bench.data.execution_reference import make_reference_panel_loader
from factor_kernel.backtest_api import run_daily_backtest

loader = make_reference_panel_loader({"reference": {"dataset_store": "/path/to/frozen/reference"}})
result = run_daily_backtest(request, scores, reference_panel_loader=loader)
```

The default `reference_scope="reference"` keeps the direct reader convention: it consumes only the read settings of the top-level `config.reference` and ignores the eval section, which must not mix in the data stage's `enabled/columns/join_*`. When passing a full application config, explicitly use `make_reference_panel_loader(resolved_config, reference_scope="eval")` or `load_execution_reference(panel, resolved_config, reference_scope="eval")`; it shares inheritance and identity checks with the eval pipeline, the eval section must opt in with a mapping, and missing or null never falls back implicitly to the top-level reader. The factory fixes a copy of the config at creation, so later changes the caller makes to the config do not swap its reference source.

`reference_panel` and `reference_panel_loader` are mutually exclusive, and the native `qlib_daily_v1` rejects both. The reader receives the actual execution panel, including the history/ADV warm-up rows Qlib loaded; those rows enter the coverage denominator too. The data source does not define the stock pool and never deletes execution rows; the mere existence of a bar or factor does not count as a status row match.

The public result's `manifest.reference`, eval's `metrics/<split>_reference_manifest.json` and `eval_stage_summary.json.reference` persist the same consumption audit. `input_manifest` adds each table's source, catalog dataset version, query range, content digest, materialization provenance or file SHA-256, and the code mapping digest. A file's real data version is its content SHA-256; `version` is an optional informational label and does not claim to bind a catalog schema version. `price_basis_validation` separates the raw price contract declared by the catalog from the unverified declaration of a separate file, and a hash does not prove the file uses the right convention. Callers must provide raw limit prices and `close_raw` in the same convention; adjusted execution market data may differ, and comparing an adjusted `close` directly with raw limit prices is forbidden.

Materialized stores and live canonical datasets currently record, in the runtime manifest, each table's content digest, version and provenance over the actual query range; these post-run digests are not part of the content lock of the pre-run comparison contract. The underlying content for the same source config can still change over time, so the same `contract_digest` alone cannot establish that inputs are identical; check the manifest, or freeze and verify a snapshot separately. This interface does not claim to have implemented pre-run snapshot locking for materialized stores or live sources.

The result manifest adds `supported_limit_gate_modes`; downstream code that compares or hashes the full JSON serialization of the manifest (such as the `summary.json` produced by comparison scripts) will change because of it and needs a new baseline after the upgrade. `timing` records the actual fill price choice and the observation field of the limit gate: `legacy_close` uses the daily `close_raw`, `causal_open` uses `open_raw` and `high_limit/low_limit`. `causal_open` only allows fills at the open, requires complete reference input, and needs `portfolio_v1` to provide the execution panel explicitly; `qlib_daily_v1` rejects the mode. `market_open_causal=true` only means the gate field has switched to `open_raw`; on the current daily path `availability_verified` is fixed at `false`, and the caller's attrs cannot raise it; strict field timing validation uses the [standalone observe-then-trade execution protocol](../guides/post_open_execution.md), and the operator must still audit source authenticity. `input_manifest.availability` distinguishes effectiveness on the trading day, end-of-day market data existence, fetch time and unverified market availability time; neither the current view, file hashes, the catalog's `point_in_time` nor complete coverage can by itself prove availability at the open. This fix does not change `all_trades/directional` or legacy fill semantics.

`causal_open + required` requires the actual execution keys to have a legal `limit_exempt_basis / limit_exempt` combination: `vendor_sentinel` and `listing_rule` must be `true`; `none_unchecked` and `none_bar_checked` must be `false`. `none_bar_checked` is still a post-hoc daily-bar check label, but may be consumed when it does not change the ordinary limit decision; it cannot be treated as pre-open evidence. `bar_breach / true` is a posterior exemption and is rejected; contradictory combinations, missing, empty or unknown bases and illegal booleans are rejected likewise. Ordinary active non-exempt rows still require valid `open_raw/high_limit/low_limit`. A legitimate exemption or suspension does not mask an unknown status. The basis is kept through the reference left join, and an explicit reference source overrides old inline values; structure / duplicate key checks are kept, and the combination guard checks only rows actually consumed, so unrelated reference rows do not change the execution scope. `legacy_close` keeps the old field projection and trading rules.

`CausalReferenceValidationError` (a `ValueError` subclass) keeps all rejected execution rows in `issues`, and `summary` records the full denominator of execution rows, usable/rejected row counts and one primary reason per row; reasons include `missing_basis`, `unknown_basis`, `invalid_boolean`, `inconsistent_pair` and `posterior_exemption`. Reference coverage / status / price gaps are still rejected explicitly by their own checks. A successful manifest's `limit_basis_validation` uses `causal_limit_basis_pairs/v1`; the basis field audit separately counts rows with known enums, consistent combinations and usability in the current mode. This policy only fixes the daily gate and does not raise `availability_verified`. Rejections based on posterior labels may still change whether a whole window can run; do not filter out rejected keys or call this result a complete historical PIT acceptance.

The config and execution entry points of `causal_open` first require `reference_min_match_ratio == 1.0`; an illegal ratio raises a plain `ValueError` without `issues/summary`. Once the ratio is legal, validation proceeds in order: coverage, basis combination, status, limit prices; the first causal validation stage keeps the full denominator of execution keys and all keys failing that stage through `CausalReferenceValidationError.issues/summary`, with reasons `missing_reference`, the basis combination reasons, `invalid_status` and `invalid_limit_price` respectively. Each row counts only one primary reason in that stage; later stages have not been evaluated yet. `legacy_close` keeps the original match threshold semantics. Calling `engine.run_portfolio_backtest` directly still bypasses the backend capability table check, but enforces the same ratio contract.

Suspension is still judged with the daily `paused/has_bar`, where `has_bar` is the existence of market data for the whole day; temporary intraday halts are not replayed at event time. So `causal_open`'s open limit gate does not mean the suspension status is strictly causal too, and production use still needs historical versions of the open status and evidence of availability time.

**Fill assumption statement (for open mode)**: the engine fills at the `open` chosen by `entry_price=open` in the execution panel, corresponding to `deal_price=open` in the public API; the adjustment convention of the execution price is decided by the input pipeline, and the interface itself does not guarantee every explicit panel is adjusted. `open_raw` is used for the limit gate and must share the raw price convention of `high_limit/low_limit`; the execution price and the gate price play different field roles and may have the same value, and callers should be explicit about the price convention; adjusted prices cannot be compared directly with raw limit prices. `backtest_api` fixes `fill_model=full`; the eval path can lower the ratio with `execution.fill_model=partial`, which further weakens the "fully filled" part of the assumption, but leaves the price assumption "the fill price is the open price" unaffected. Under this fill convention the assumption is "after seeing the open price, one can still fill at the same call auction price". This is an idealized fill assumption, not proof of executability, and it guarantees no direction of bias; in particular, a `full` fill has not verified the open volume constraint or the queue position. Daily data cannot prove queue position, fill probability or fill direction; a strategy that needs to observe the open before ordering should declare an order cutoff time and the subsequent tradable prices separately. Touching a limit also does not mean no queued order could possibly fill; `limit_trade_mode` describes only a directional assumption and is not a fill probability model. Closing valuation still uses the day's close, but does not retroactively change open orders and fills already determined.

The public `reference_panel_loader` takes `limit_gate_mode` from the request, and eval takes it from the effective config. When `load_execution_reference` is called directly it defaults to `limit_gate_mode="legacy_close"`, and canonical datasets read only `close`, restoring the close-only content digest convention from before the open gate was introduced; using the open gate requires passing `limit_gate_mode="causal_open"` explicitly, which reads `open/close`. Old close-only materialized stores are recognized by their parquet schema, and active rows missing `open_raw` are still rejected by the required validation. Separate files keep their existing raw open price columns. The manifest uses `not_requested_for_legacy_close` to distinguish "the open price was not requested in the old mode" from "the open price is actually missing in the source", so a read projection is not misreported as a missing data source. If a legacy_close input digest was previously generated from open+close, it changes after the upgrade; trading semantics are unchanged, and when checking audit identity also check requested_fields, keeping the original historical manifests.

### Cross-checking historical opening events

Beyond the current daily bars, existing historical L1 snapshots, call auction results or trade print archives can supplement evidence of opening events. Check them by the actual execution keys, recording separately opening price consistency, the availability of pre-open status / limit versions, and the system's historical reception; do not assert other archives do not exist just because the current table lacks a publication time, and do not substitute event time or after-the-fact ingestion time for historical reception time.

`scripts/audit_wind_opening_snapshots.py` can cross-check a frozen execution panel and reference panel offline against an aggregated file of Wind opening snapshots:

```bash
python scripts/audit_wind_opening_snapshots.py \
  --execution-panel execution_panel.parquet \
  --reference-panel reference_panel.parquet \
  --observations opening_observations.parquet \
  --output-dir opening_audit
```

The aggregated file has one row per `wind_code/trade_date`, containing, for all positive `open_price` values from 09:15 to 09:30 (excluding the 09:30 boundary), `open_prices=groupUniqArray(open_price)`, `pre_closes=groupUniqArray(pre_close)`, `first_raw_time=min(raw_time)`, `last_raw_time=max(raw_time)`, `observations=count()`, `source_batches/source_files=groupUniqArray(...)` and `first_ingested_at/last_ingested_at=min/max(ingested_at)`. Prices stay raw integers (scaled by 10000), and times are the source file's HHMMSSmmm. Wind snapshots are truncated to the second, and a 09:30:00 row may already include continuous-auction trades, so both the earliest and latest times must be strictly before 09:30:00; an old aggregate missing the latest time is refused, and the input must be regenerated. The audit spec is `wind_opening_crosscheck/v2`. This tool targets this opening window for Shanghai and Shenzhen A-shares; later first trades or other trading sessions should be audited separately, and evidence gaps cannot be removed by relaxing the cutoff time.

The tool keeps all execution keys and suspended rows, rejects duplicate keys, records missing, conflicting, invalid and price-mismatched cases separately, saves the SHA-256 of the bytes actually read, and refuses to overwrite an existing output directory. A positive open earlier than 09:25 or later than 09:30 does not count as a valid observation for this window; the comparison tolerance covers only floating-point representation error. The result only says whether the daily open price agrees with the opening event value in the archive; it cannot prove collection completeness, historical publication/reception time, pre-open status/limit versions, or that one could still fill at the same price after observing the open. The output is not wired into production `availability_verified` and never sets it to true. Report rows clear the attrs inherited from the input; source and identity are kept in explicit columns and summaries, and availability booleans declared in the input cannot propagate with the report output. A missing source does not mean suspension; a normal daily quality flag does not replace coverage checks per execution key.


## 3. `metrics.backtest` options

The backtest scalars `portfolio_v1` currently supports:

| Name | Meaning |
| --- | --- |
| `benchmark_annualized_return` | benchmark annualized return |
| `top_annualized_return` | portfolio annualized return |
| `top_annualized_volatility` | portfolio annualized volatility |
| `top_sharpe` | portfolio Sharpe |
| `top_max_drawdown` | portfolio maximum drawdown |
| `top_annualized_excess_return` | annualized excess return over the benchmark |
| `top_tracking_error` | tracking error against the benchmark |
| `top_information_ratio` | information ratio against the benchmark |
| `top_win_rate` | portfolio daily win rate |
| `top_turnover` | average turnover |
| `spread_annualized_return` | placeholder for now; the current implementation returns 0 |
| `spread_annualized_volatility` | placeholder for now; the current implementation returns 0 |
| `spread_sharpe` | placeholder for now; the current implementation returns 0 |
| `spread_max_drawdown` | placeholder for now; the current implementation returns 0 |
| `spread_win_rate` | placeholder for now; the current implementation returns 0 |

Notes:

- `top_*` are the main metrics that really mean something in the current holdings-based backtest
- `spread_*` are still compatibility fields; do not read too much into them for now
- `portfolio_v1` additionally outputs `metrics/diagnostic_metrics.json` with supplementary diagnostics, unaffected by the subset selection of `eval.metrics.backtest`
- evaluation artifacts also include `metrics/qlib_compatible_metrics.json`, whose `return`, `bench` and `excess_return_with_cost` sub-blocks use the field names and default convention of Qlib's `risk_analysis(freq="day")`, specifically for reconciliation with Qlib

The convention of `qlib_compatible_metrics.json` is fixed: daily, `mode="sum"`, annualization factor `238`, standard deviation `ddof=1`; `return` is already net of trading costs, and `excess_return_with_cost = return - bench`, so costs should not be deducted again. The block only aligns with Qlib's default daily implementation and does not claim to be a convention proven by any paper; nor does it change the historical `top_*` metrics, which keep their original `252` and `ddof=0` convention.

The default supplementary diagnostics:

| Name | Meaning |
| --- | --- |
| `top_gross_annualized_return` | portfolio annualized return without trading costs |
| `top_annualized_cost_drag` | annualized cost drag |
| `top_fill_rate` | share of the target rebalance weight actually filled |
| `top_blocked_order_ratio` | share of trade orders blocked by suspension / limit up/down |
| `top_average_invested_ratio` | average actual invested ratio (position utilization) |

## 4. The three most common configurations

### 4.1 The most basic `topk`

Good for a first look at the strategy's gross and net performance:

```yaml
eval:
  load_feature_panel: true
  feature_panel_path: /abs/path/to/feature_panel.parquet
  backtest:
    enabled: true
    engine: portfolio_v1
    accounting_contract_version: 1
    horizon: 1d
    strategy_mode: long_only
    construction:
      method: topk
      top_k: 30
      rebalance_every_n_days: 1
      weighting: equal
    execution:
      trade_delay: 1
      entry_price: close
      non_tradable_action: carry
    costs:
      commission_bps: 3.0
      slippage_bps: 2.0
    account:
      initial_cash: 1.0
```

### 4.2 Lower-turnover `topk_drop`

Good when the signal is decent but costs eat a lot:

```yaml
eval:
  load_feature_panel: true
  feature_panel_path: /abs/path/to/feature_panel.parquet
  backtest:
    enabled: true
    engine: portfolio_v1
    accounting_contract_version: 1
    horizon: 1d
    strategy_mode: long_only
    construction:
      method: topk_drop
      top_k: 30
      drop_n: 5
      rebalance_every_n_days: 1
      weighting: equal
```

In practice:

- the smaller `drop_n`, the lower the turnover usually is
- the larger `drop_n`, the closer the behavior is to pure `topk`

### 4.3 The more stable `stable`

Good for controlling turnover with both holding protection and a replacement cap:

```yaml
eval:
  backtest:
    construction:
      method: stable
      top_k: 30
      drop_n: 5
      buffer: 3
      rebalance_every_n_days: 1
      weighting: equal
      min_trade_threshold: 0.001
```

Semantics:

- `buffer` protects old holdings still within `top_k + buffer`
- `drop_n` caps how many stocks are replaced per rebalance
- `min_trade_threshold` filters very small rebalance noise

### 4.4 Lowering the rebalance frequency further

Good for controlling turnover with minimal complexity first:

```yaml
eval:
  backtest:
    construction:
      method: stable
      top_k: 30
      drop_n: 5
      buffer: 3
      rebalance_every_n_days: 2
      weighting: equal
```

Semantics:

- `1`: rebalance every day
- `2`: rebalance every 2 signal dates
- `5`: rebalance every 5 signal dates

## 5. What is easiest to confuse right now

### 5.1 `layered_top_k` and `construction.top_k` are not the same thing

- `eval.backtest.layered_top_k`
  - used by the layered engine, meaning "take the top few layers"
  - with `engine=portfolio_v1`, it only affects the accompanying layered diagnostic view, not the actual holdings backtest metrics
- `eval.backtest.construction.top_k`
  - used by portfolio_v1, meaning "how many stocks to hold"
  - `portfolio_v1`'s `top_*` backtest metrics, turnover, drawdown, excess return and so on are all decided by this layer

Compatibility notes:

- the old field `eval.backtest.top_k` can still be read
- if both `layered_top_k` and `top_k` are written, they must be equal
- migrating to `layered_top_k` uniformly is recommended

### 5.2 `layers` is not a holdings parameter in `portfolio_v1`

With `engine=portfolio_v1`:

- what really affects portfolio construction is `construction.*`
- `layers` only affects the accompanying layered diagnostic chart

### 5.3 Not every field has been extended into a "real trading system" yet

The realism mechanisms supported so far are mainly:

- continuous holdings
- commission / slippage
- rebalance frequency
- `topk_drop`
- `stable`
- `buffer`
- `min_trade_threshold`
- `partial fill`
- blocking by suspension / limit up/down (`limit_trade_mode` offers two conventions)
- rounding to lots (`trade_unit`), minimum fee (`min_cost`), per-direction rates
- ADV square-root impact cost and capacity analysis (`impact_*`, see `portfolio_impact_capacity.md`)

Not yet fully supported:

- holding rolling multi-day sub-portfolios
- more complex fill models (the impact model currently has only `sqrt`)
- finer order execution rules

### 5.4 Default conventions of `signal_diagnostics` and `tie_break`

1. **Path and default differences of `signal_diagnostics` across entry points**:
   - the experiment evaluation path (`interface.py` e2e): defaults to `true`, so offline research produces complete signal diagnostics (including `signal_rank_score_overlap_corr`, `signal_rank_score_churn` and other metrics) and diagnostic charts.
   - the production API path (`backtest_api` / AlphaLoop): defaults to `false`. Production batches and parameter sweeps care only about final backtest performance and the equity curve, so turning off the signal diagnostic series removes redundant daily correlation and change-rate computation and raises batch throughput.
   - e2e YAML uses `eval.backtest.construction.signal_diagnostics.enabled`; the Python API uses `DailyBacktestRequest.signal_diagnostics_enabled`. They are separate config surfaces of different entry points, and their paths are not interchangeable.

2. **The `tie_break` rule**:
   - supports `instrument_asc` (ascending by instrument code, the recommended default) and `none` (keep the original slice order).
   - when cross-sectional scores have many ties (for example discrete quantile scores or weakly discriminating signals), configuring `tie_break: instrument_asc` explicitly guarantees that stock selection and buy/sell order are fully deterministic and bit-for-bit reproducible across processes and platforms.

## 6. Recommended collaboration habits

- new experiments should write `construction.method` explicitly
- with `topk_drop` or `stable`, always write `drop_n` explicitly
- with `stable`, also write `buffer` explicitly
- when results look wrong, check first:
  - `construction.top_k`
  - `construction.drop_n`
  - `construction.buffer`
  - `construction.min_trade_threshold`
  - `construction.rebalance_every_n_days`
  - `trade_delay`
  - `fill_model`
  - `max_fill_ratio`
  - `commission_bps`
  - `slippage_bps`
  - `entry_price`

## Independent slippage mode

eval.backtest.costs.cost_mode is added, with the default legacy keeping the one-side override rules in the table above. An explicit separate_slippage treats one-side rates as the base fee, an unconfigured direction falls back only to commission_bps, the minimum fee applies only to the base fee, and independent slippage_bps and impact are added on top; the new mode defaults slippage to 0 when omitted. Public API fields live under execution and research YAML fields under costs, and fee fields at the wrong level raise. Detailed rules, persistent audit and a runnable config are in [Daily independent slippage](../guides/daily_independent_slippage.md).

After copying the full YAML example into the directory with the input files, run in that directory: `model-bench --config portfolio_independent_slippage.yaml --stage eval`.
