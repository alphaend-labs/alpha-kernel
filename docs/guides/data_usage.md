English | [简体中文](data_usage.zh-CN.md)

# model-bench Data Module Usage

## 1) Purpose

`model_bench.data` (source at `packages/model-bench/src/model_bench/data`) turns Qlib data into standard datasets models can read directly, outputting `X/y/meta` and keeping the `instrument/datetime/split` metadata for later RankIC and layered backtests.

Two kinds of input are supported:

- `features.input_type=alpha158`: the default factor path, outputting Alpha158 factor windows
- `features.input_type=raw_kline`: the raw market data path, outputting raw K-line channel windows

## 2) Current experiment settings

- Default input: Alpha158 factors
- Optional input: raw K-lines `open, low, high, close, volume, amount`
- Stock pool: CSI500
- Frequency: day
- Input window: `lookback=40`
- Labels: `label_1d`, `label_5d`, `label_10d`
- Tradability filters: ST, suspension, new listings, limit up/down (each switchable)

## 3) Shared paths

Historical configs can still run from `packages/model-bench/configs/config.yaml`; new experiments should compose `packages/model-bench/configs/defaults/`, `packages/model-bench/configs/profiles/` and `packages/model-bench/configs/experiment/`. The path base is in `packages/model-bench/configs/defaults/paths/`, data windows in `packages/model-bench/configs/defaults/data/`, and splits in `packages/model-bench/configs/defaults/splits/`. The resolved config is what a run actually uses.

Shared data root:

- `$ALPHA_KERNEL_DATA_ROOT` (checked-in configs carry no default; set it before running with the environment variable, `--set paths.data_root=...` or a local overlay, see SPEC-0001)

Output files to watch:

- `outputs.feature_panel_path` (parquet)
- `outputs.feature_mapping_path` (the map from input fields to standard feature column names: from raw factor names to `alpha_001...` for Alpha158, from Qlib fields to standard raw K-line column names for raw K-lines)
- `outputs.dataset_path` (npz)
- `outputs.report_path` (the data check report)

To feed the `portfolio_v1` holdings backtest later, use directly:

- `packages/model-bench/configs/experiment/daily_alpha158_data_portfolio_v1.yaml`

Its outputs carry a `_portfolio_v1` suffix, kept apart from the older lightweight data artifacts so they are not mixed up.

Qlib's `instruments/<market>.txt` is a static list. The data stage compares the list's latest end date with the last day of `calendars/day.txt`: for `csi300`, `csi500` and `sz50`, whose lists the upstream data warehouse maintains, a request window past the list's end date fails immediately; other lists only warn. After refreshing the shared calendar, re-export these three lists from the warehouse into `qlib_data/cn_data/instruments` as well.

The result is written to `feature_stats.instrument_coverage` in the data pipeline summary, including `instruments_file_max_end`, `calendar_last_day` and the check status.

## 4) Changing the config

New experiments should pick a semantic base in the relevant `packages/model-bench/configs/defaults/` or `packages/model-bench/configs/profiles/`, then compose the model and run parameters in `packages/model-bench/configs/experiment/`; edit `packages/model-bench/configs/config.yaml` directly only when maintaining historical experiments.

Common fields:

- `data.provider_uri`: the Qlib data directory
- `data.start_time / end_time`: the time range
- `data.rebuild_from_feature_panel_cache`: whether to rebuild split-safe labels directly from an existing `feature_panel`
- `data.source_feature_panel_path`: the input `feature_panel` path for the cache rebuild, falling back to `outputs.feature_panel_path`
- `data.source_feature_mapping_path`: the input mapping path for the cache rebuild, falling back to `outputs.feature_mapping_path`
- `data.source_feature_panel_sha256 / source_feature_mapping_sha256`: optional; pins the content of the two input files above (the sha256 of the file bytes). Once pinned, the paths leave `contract_digest`, so changing machine or directory does not affect the comparison group; different content fails the data stage. The values actually read are written to `feature_stats.source_artifacts` in `manifests/data_stage_summary.json`; required when an enforced profile sets source paths explicitly (SPEC-0001)
- `data.debug_small_sample`: whether to enable small-sample debug mode
- `data.debug_start_time / debug_end_time`: the time range in debug mode
- `data.debug_max_instruments`: the maximum number of stocks in debug mode
- `features.input_type`: `alpha158` or `raw_kline`
- `features.raw_kline_cols`: the output channel order for raw K-lines, default `[open, low, high, close, volume, amount]`
- `features.raw_kline_fields`: the map from raw K-line channels to Qlib field expressions
- `preprocess.raw_kline_enabled`: whether to apply the default cross-sectional preprocessing to raw K-line channels, default `false`
- `labels.horizons`: prediction horizons
- `trading_filter.*`: tradability filter parameters (ST / suspension / new listing / limit up/down)
- `reference.*`: reference data config (a ClickHouse connection or a materialized parquet store); required when `trading_filter.flag_source=reference`
- `reference.dataset_store`: empty means reading the warehouse's ClickHouse directly; a directory means reading **only** the parquet materialized there by `model-bench dataset materialize` (see "Materialized datasets" below)
- `dataset.lookback`: window length
- `dataset.profile`: the data contract, `default` (the split-safe path described here) or `alphaloop_compatible` (see below)
- `dataset.drop_nan_window`: drop a sample when its window contains NaN (the old switch, still effective)
- `dataset.drop_nan_features` / `dataset.drop_nan_labels`: split the switch above into separate feature-side and label-side controls; when omitted both fall back to `drop_nan_window`, so existing configs need no migration. An artifact that keeps missing features must be written to its own path and must not overwrite a shared benchmark dataset
- `split.*`: train/valid/test time splits

### `dataset.profile: alphaloop_compatible`

**A separate data contract** for cross-repository reconciliation with AlphaLoop, differing from the default path in three essential ways:

- tradability filters are skipped, and the raw panel universe is used directly
- features go through `fillna(0) → inf to 0 → daily rank(pct=True) - 0.5` instead of the default winsorize + z-score
- the label is `Ref($close, -2) / Ref($close, -1) - 1`, computed on the **full series**: the last two days of train/valid read prices from the next segment, so it is **not split-safe by design** and cannot share a comparison group with the default profile

The artifact is a flat `[N, 1, F]` dataset and currently supports only `layout: single_asset`. The full contract and reconciliation results are in
[alphaloop_compatible_profile.md](alphaloop_compatible_profile.md), with the example config
`packages/model-bench/configs/templates/experiment/alphaloop_compatible_flat_csi300_1d.yaml`.

## 5) Running the data pipeline

```bash
python -m model_bench.data.dataset --config packages/model-bench/configs/config.yaml
```

It then:

1. loads Alpha158 factors or raw K-line fields according to `features.input_type`
2. filters untradable samples (ST, suspension, new listing, limit up/down)
   - the default config currently prefers the ClickHouse `reference` tables
3. generates the time split
4. generates forward-return labels within each `instrument x split`
5. preprocesses the input features: Alpha158 is processed per date cross-section by default; raw K-lines keep their raw values by default
6. saves `feature_panel.parquet`
7. saves `feature_mapping.json`
8. builds sliding windows and saves the `npz`

With `data.rebuild_from_feature_panel_cache=true`, steps 1, 2 and 5 reuse the existing `feature_panel`, and only
`split + label + dataset` are rebuilt, which fixes split-boundary label problems without going back to Qlib.

## 6) Running the data check

```bash
python -m model_bench.data.data_check --config packages/model-bench/configs/config.yaml
```

Checks include:

- feature panel shape, time range, number of stocks and features
- the share of missing labels
- X/y shape and per-split sample counts
- NaN/inf checks
- **label split safety**, in two layers:
  - panel layer (`split_safe_label_*`): recomputes forward returns label column by label column and checks that no price is taken across a split. With row-level tradability filtering enabled it is `NOT_APPLICABLE` (labels are generated before filtering, so the panel layer cannot reconstruct them)
  - dataset layer (`dataset_split_safe_*`, `single_asset` only): checks directly whether the horizon of every finite target in the npz crosses a split boundary. Even when windows are dropped for NaN, cross-segment labels near the boundary are still caught

Each item outputs `PASS` / `FAIL` / `INCOMPLETE` / `NOT_APPLICABLE`, summarized as `overall_status`.
Process exit codes: `PASS=0`, `FAIL=1`, `INCOMPLETE=2`, usable directly in scripts or CI.

The `alphaloop_compatible` profile's labels cross segments by contract, so both layers are `NOT_APPLICABLE`;
the dataset layer still outputs `dataset_split_safe_crossing_row_count` and cross-segment examples for audit.

## 7) Output files

### Feature panel (parquet)

Standard columns:

- `datetime`
- `instrument`
- input feature columns:
  - Alpha158: `alpha_001 ... alpha_158`
  - raw K-lines: `open, low, high, close, volume, amount`
- market / execution columns:
  - `open`
  - `close`
  - `volume`
  - `amount`
- trading constraint flags:
  - `is_st_flag`
  - `is_suspended_flag`
  - `is_limit_up_flag`
  - `is_limit_down_flag`
  - `is_limit_up_down_flag`
- `label_1d / label_5d / label_10d`
- `split`

Notes:
- Alpha158 feature columns get missing-value handling, cross-sectional winsorization and cross-sectional standardization by default.
- raw K-line feature columns keep the raw market values by default; to apply the same preprocessing, set `preprocess.raw_kline_enabled=true` explicitly.
- The panel has already filtered untradable samples per the config (`trading_filter`) while keeping the trading constraint flags, so the later `portfolio_v1` execution simulation can reuse them directly.

### Window dataset (npz)

With `dataset.layout=single_asset` (the default) it contains:

- `X`: `[N, lookback, F]` (Alpha158) or `[N, lookback, C]` (raw K-lines)
- `y`: `[N, 3]`
- `instrument`: `[N]`
- `datetime`: `[N]` (the window end date)
- `split`: `[N]`
- `feature_cols`: `[F]` or `[C]`
- `label_cols`: `[3]`
- `dataset_layout`: `single_asset`
- `artifact_spec`: the artifact version stamp (SPEC-0004)
- `dataset_nan_policy`: a JSON string recording the effective `drop_nan_window` / `drop_nan_features` / `drop_nan_labels`, from which downstream code judges whether the artifact may contain non-finite features (PyTorch training rejects artifacts with non-finite features by default)

With `dataset.profile=alphaloop_compatible` it is a flat dataset: `X` is `[N, 1, F]` (no lookback history),
plus an extra `dataset_profile: alphaloop_compatible` member.

With `dataset.layout=cross_section` it contains:

- `X`: `[D, S, lookback, F]`
- `y`: `[D, S, 3]`
- `valid_mask`: `[D, S]`, `true` only for stock slots with a fully aligned lookback and a valid label
- `instrument`: `[S]`, the fixed stock slot order
- `datetime`: `[D]` (the window end date)
- `split`: `[D]`
- `feature_cols`: `[F]`
- `label_cols`: `[3]`
- `dataset_layout`: `cross_section`

Here `D` is the number of valid window end dates and `S` the size of the fixed stock universe. Invalid slots are filled with
`dataset.cross_section.pad_value` and excluded from the loss,
metrics and prediction parquet through `valid_mask` in the training adapter.

## 8) Reading X/y/meta

```python
import os

import numpy as np

data_root = os.environ["ALPHA_KERNEL_DATA_ROOT"]
data = np.load(
    f"{data_root}/datasets/alpha158_csi500_lookback40.npz",
    allow_pickle=True,
)

X = data["X"]
y = data["y"]
instrument = data["instrument"]
datetime = data["datetime"]
split = data["split"]

X_train = X[split == "train"]
y_train = y[split == "train"]
```

Reading a cross-section dataset:

```python
data = np.load(
    f"{data_root}/datasets/alpha158_csi500_cross_section_lookback40.npz",
    allow_pickle=True,
)

X = data["X"]  # [D, S, lookback, F]
y = data["y"]  # [D, S, K]
valid_mask = data["valid_mask"]  # [D, S]
instrument = data["instrument"]  # [S]
datetime = data["datetime"]  # [D]
```

## 9) Recommended order

Step 1:

```bash
python -m model_bench.data.dataset --config packages/model-bench/configs/config.yaml
```

Step 2:

```bash
python -m model_bench.data.data_check --config packages/model-bench/configs/config.yaml
```

## 10) trading_filter recommendations

With `trading_filter.enabled=true`, the pipeline picks the source of the filter fields by `trading_filter.flag_source`.

### `flag_source = qlib`

The pipeline tries to read the filter fields from Qlib and applies:
- `drop_st`: drop ST samples
- `drop_suspended`: drop suspended samples (prefers the suspension field, falling back to zero or missing volume when it is missing)
- `drop_new_listing` drops rows with a known listing age below `min_listed_days`. Age counts from the first trading session on or after the listing date, inclusive. Qlib reads the start date in `instruments/all.txt` and the reference path reads `instrument_master.list_date`. Both require a listing date for every panel instrument and use the provider's daily calendar. Listing history is left-censored when the reference date precedes the calendar or the Qlib start is at or before its first session. The filter keeps these rows when the observed sessions reach the threshold and raises an error when the available history cannot establish eligibility. The filter report counts left-censored rows. The defaults declare `trading_filter.listing_age_basis: listing_date_trading_sessions_lower_bound_v1`, which enters the comparison digest at every stage for source builds. Cache rebuilds identify the existing panel through the cache source. A source build that applies new-listing filtering requires this field before it reads from the provider. Add it to a standalone config or inherit the filter defaults.
- `drop_limit_up_down`: drop limit up/down samples. The limit fields are read as raw (unadjusted) exchange prices, the same basis as the reference path. Qlib's `$close` is adjusted, so it is divided by the adjustment factor (`factor_field_candidates`, default `$factor`) first, and both sides are rounded to the cent before the `limit_epsilon` comparison, because Qlib stores prices as float32. With `drop_limit_up_down` on, limit fields without a factor field raise, and so does a panel row whose close and at least one limit are present but whose factor is NaN, zero or infinite; with it off, the factor is not read.

If your Qlib field names differ from the default candidates, add them to `*_field_candidates`; set
`strict_field_check=true` to fail when a field is missing.

### `flag_source = reference`

The pipeline reads from the ClickHouse reference tables and decides on:

- `paused`
- `is_st`
- `high_limit`
- `low_limit`

The default config has already switched to:

```yaml
trading_filter:
  enabled: true
  flag_source: "reference"

reference:
  enabled: true
```

This requires:

1. `reference.enabled=true`
2. `reference.clickhouse` or `reference.highfreq_config_path` to be usable, **or** `reference.dataset_store` to point at a materialized parquet store
3. when connecting directly, `CH_HOST` / `CH_USERNAME` / `CH_PASSWORD` (the same key names the upstream warehouse uses) from the repository root `.env` (template `.env.example`) or the environment; checked-in YAML holds neither the server address nor credentials. A `clickhouse.host` given with `--set` or in a local overlay still wins over `CH_HOST`. The address is a location, not semantics: an address taken from `CH_HOST` is deployment state, like the credentials, and enters neither digest; a `clickhouse.host` written into the config enters `config_digest` but not `contract_digest`

All reference data (daily status / raw close / adjustment factors / industry membership / market cap / index membership / code mapping / security master) is read through `data_connector.get_dataset()`, and the datasets' columns and semantics are declared in [`docs/generated/dataset_catalog.md`](../generated/dataset_catalog.md). Each table's pull provenance (dataset version, source, query digest, fetch time) is written into `reference.tables.*.provenance` in the data stage manifest.

#### Materialized datasets (the recommended path for reproducible backtests)

The warehouse's `*_current` views update daily, so a direct connection means the same config can read different data on different days. Materialize the window to the shared disk, then have runs read only that:

```bash
uv run model-bench dataset materialize --config packages/model-bench/configs/config.yaml \
    --dataset reference_status --root $ALPHA_KERNEL_DATA_ROOT/datasets \
    --start 2018-01-01 --end 2024-12-31
# likewise for daily_bar / adjustment_factor / float_market_cap; interval datasets can be materialized whole, without a window:
uv run model-bench dataset materialize --dataset industry_membership --root $ALPHA_KERNEL_DATA_ROOT/datasets --filter taxonomy=sw_l1
uv run model-bench dataset materialize --dataset instrument_code_map --root $ALPHA_KERNEL_DATA_ROOT/datasets
uv run model-bench dataset materialize --dataset instrument_master --root $ALPHA_KERNEL_DATA_ROOT/datasets
uv run model-bench dataset inspect --dataset reference_status --root $ALPHA_KERNEL_DATA_ROOT/datasets
```

Then set `--set reference.dataset_store=$ALPHA_KERNEL_DATA_ROOT/datasets` in the run config. Materializing again upserts by row identity (`--replace` overwrites everything); the file schema metadata carries `artifact_spec = "<dataset>/v<version>"` and each materialization's provenance. **The read side never falls back to ClickHouse**: a dataset missing from the store raises and names the materialize command.

The business meaning of the current reference filters:

- `drop_st`: based on `is_st`
- `drop_suspended`: based on `paused OR has_bar = false` (a NULL `has_bar` counts as unknown and is not marked suspended)
- `drop_limit_up_down`: compares `high_limit / low_limit` with the **raw price** `close_raw` (on `limit_exempt` days the limit prices are NULL and no limit lock is judged)

**The reference path is fail-closed**, because rows without reference data would otherwise pass silently as "tradable". So:

- a reference table that **returns zero rows** in the requested window raises (`reference.allow_empty_tables=true` downgrades this to a warning);
- a panel row "matches" when **its daily_status row exists**, anchored on the catalog's non-null `paused / is_st / limit_exempt`, not when "any reference column is non-null" (when a key has only `close_raw / adj_factor` and no status row, the tradability flags are all NULL, which cannot count as a match); only when joining adjustment factors and such without joining the status table at all does it fall back to "any column non-null", and `stats.matched_on` says which;
- a match ratio below `reference.min_match_ratio` (default `1.0`: the warehouse's status table is a complete "listed securities × trading days" grid, so a daily panel should match fully) raises and lists the unmatched securities and date ranges; lower it explicitly when there is a real reason to relax it;
- a column requested but absent from the source is filled with NULL only when the catalog declares it nullable (`has_bar / high_limit / low_limit / pre_close`); a missing non-null column (`paused / is_st / limit_exempt / close_raw / adj_factor`) raises, and local bundles follow the same rule;
- a `trading_filter.drop_*` turned on without its reference column in `reference.columns` raises; `trading_filter.strict_field_check` only applies to the field candidate search of `flag_source=qlib` and does not relax this rule.

### Known data source caveats

The reference tables have two confirmed missing days:

- `2025-03-28`
- `2025-05-30`

On these two days:

- `joinquant_daily_status_df`
- `joinquant_is_st_status_df`

are missing entirely; `fq_factors` still has partial data.

> Since 2026-09 the reference source has switched to the warehouse's `instrument_daily_status_current` (whole market from 2007-01-04, complete grid), `instrument_daily_bar_current` (raw close `close_raw`) and `instrument_adj_factor_current` (backward adjustment factors), so the two missing days above no longer exist. Semantics: tradable = `has_bar AND NOT paused`; limit prices are raw prices, and limit locks are compared with `close_raw`; on `limit_exempt` days the limit prices are NULL; `factor_pre / factor_post` are no longer provided.

The reconciliation done when switching tables (`paused / is_st` compared row by row with the old JoinQuant tables on the keys both cover) was run against a snapshot of real reference rows. That snapshot and its replay test are kept internally, since vendor data may not be redistributed.
