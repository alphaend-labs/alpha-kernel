English | [简体中文](usage.zh-CN.md)

# model-bench Usage Guide

This document describes the usage the repository currently implements.
For details of the `data module`, see [data_usage.md](data_usage.md).

## 1. Current status

- `packages/model-bench/src/model_bench/data/` is usable
- `packages/model-bench/src/model_bench/training/` is usable
- `packages/model-bench/src/model_bench/evaluation/` is usable
- `packages/model-bench/src/model_bench/core/` provides the unified config, run context, path management and stage dispatch
- `packages/model-bench/src/model_bench/cli.py` is the unified entry point

The project's logical structure:

- `data` produces `feature_panel.parquet` and `dataset.npz`
- `training` consumes `dataset.npz` and outputs `checkpoint + predictions + train metrics`
- `evaluation` consumes `predictions.parquet` and outputs metrics, backtests and figures

If the evaluation target is the current `portfolio_v1` holdings backtest, think of the data artifacts as two sets:

- the older generic data artifacts: suited to training and lightweight analysis
- the `portfolio_v1` data artifacts: additionally keep the execution fields and trading constraint flags, for the holdings-based backtest to reuse directly

## 2. Environment

Dependencies are managed by [uv](https://docs.astral.sh/uv/):

```bash
uv sync                     # create .venv, install runtime + dev deps from uv.lock
uv sync --extra highfreq    # add when reading the live ClickHouse tables
uv run pre-commit install
```

Afterwards prefix every command with `uv run`, or `source .venv/bin/activate` first and run directly.
The examples below are written as `python -m model_bench.cli ...`; without an activated venv, prepend
`uv run`. `uv run model-bench ...` is the console script form of the same entry point.

## 3. Config structure

New experiments use three config layers; the historical two-layer configs remain for reproducing old experiments.

Stable default base:

```text
packages/model-bench/configs/defaults/
```

Scenario profile:

```text
packages/model-bench/configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml
```

Model / experiment config:

```text
packages/model-bench/configs/experiment/daily_alpha158_profile_informer_h123.yaml
```

Resolution order is `defaults -> profile -> experiment`:

- `packages/model-bench/configs/defaults/` holds data, label, split, preprocessing, training and evaluation defaults reusable across experiments;
- `packages/model-bench/configs/profiles/` fixes a set of comparable data and evaluation semantics and can declare a `contract`;
- `packages/model-bench/configs/experiment/` picks the profile and model and adds the device, random seed, output paths and model-specific parameters.

`packages/model-bench/configs/config.yaml` is still the base entry of the historical configs. New experiments should not copy parameters from it by hand; compose defaults and a profile instead.

## 4. Run directories

The unified CLI creates a separate directory for every run.

Format:

```text
artifacts.root_dir / experiment.name / <run_id>/
```

`run_id` consists of a timestamp and the config digest, with `run_name` appended when needed.

A directory usually contains:

- `resolved_config.yaml`
- `resolved_config.json`
- `runtime_info.json` (run environment and entry point information)
- `runtime.contract_digest` / `runtime.config_digest` (identifying the comparison semantics digest and the full config digest respectively, written into `resolved_config.yaml` / `resolved_config.json`)
- `logs/run.log`
- `manifests/*.json`
- `metrics/*.json`
- `metrics/*.parquet`
- `predictions/*.parquet`
- `checkpoints/*.pt`
- `figures/*.png`

Wherever this document writes `<artifacts.root_dir>`, it means the actual value of `artifacts.root_dir` in the config used.
The repository's experiment configs use `${data_root}/checkpoints` (for the root's value see "路径根占位符" (path root placeholders) in SPEC-0001); for local runs use your own overlay under `packages/model-bench/configs/local/` (not checked in, see `packages/model-bench/configs/local/README.md`).
The run directory printed in the run log is authoritative.

## 5. Config overrides

The unified CLI supports `--set` overrides.

For example:

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml \
  --stage data \
  --set data.debug_small_sample=true \
  --set data.debug_max_instruments=20
```

Rules:

- use dotted paths, for example `train.enabled=true`
- values are parsed with YAML semantics
- `true`, `false`, numbers and lists can be written directly
- if the config inherits a profile with `contract.enforce: true`, the semantic fields the profile locks cannot be overridden with `--set`; create or pick a new profile. See "Profile lock boundary" in [packages/model-bench/configs/README.md](../../packages/model-bench/configs/README.md).

## 6. Data

Run the data module directly:

```bash
python -m model_bench.data.dataset --config packages/model-bench/configs/config.yaml
```

Check the data:

```bash
python -m model_bench.data.data_check --config packages/model-bench/configs/config.yaml
```

Run the data stage through the unified entry point:

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml \
  --stage data
```

To prepare the data artifacts recommended for the current main backtest path, you can also run directly:

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_data_portfolio_v1.yaml \
  --stage data
```

The data stage's main outputs:

- `outputs.feature_panel_path`
- `outputs.feature_mapping_path`
- `outputs.dataset_path`
- `outputs.report_path`

For `portfolio_v1`, the currently recommended outputs are usually:

- `features/alpha158_csi500_portfolio_v1.parquet`
- `features/alpha158_feature_mapping_portfolio_v1.json`
- `datasets/alpha158_csi500_lookback40_portfolio_v1.npz`
- `reports/alpha158_data_check_report_portfolio_v1.txt`

The data stage now supports two kinds of input:

- `features.input_type=alpha158`: the default path, producing `alpha_001...alpha_158` factor windows, suited to `window_seq`
- `features.input_type=raw_kline`: produces raw K-line windows, with default channels `open, low, high, close, volume, amount`, suited to `raw_kline_seq`

Raw K-line config example:

```yaml
features:
  input_type: raw_kline
  raw_kline_cols: [open, low, high, close, volume, amount]
  raw_kline_fields:
    open: "$open"
    low: "$low"
    high: "$high"
    close: "$close"
    volume: "$volume"
    amount: "$amount"

preprocess:
  enabled: true
  raw_kline_enabled: false
```

Note: `raw_kline_enabled=false` keeps the raw market values and applies no default cross-sectional winsorization/standardization to the raw K-line channels; numeric stabilization is the job of the specific raw model wrapper.

The data stage also supports two training data layouts:

- `dataset.layout=single_asset` (default): produces `X [N, T, F]`, `y [N, K]`; one sample is one sliding window of one stock.
- `dataset.layout=cross_section`: produces `X [D, S, T, F]`, `y [D, S, K]`, `valid_mask [D, S]`; one sample is the aligned cross-section of a fixed universe on one trading day. Invalid stock slots are masked with `valid_mask=false`.

Cross-section data config example:

```yaml
dataset:
  layout: cross_section
  lookback: 40
  drop_nan_window: true
  cross_section:
    max_stocks: null
    pad_value: 0.0
```

Field details are in [data_usage.md](data_usage.md).

## 7. Training

Training is controlled by `train.enabled`.

Three backends are implemented (dispatched by `training/pipeline.py`, each validated by its own branch of
`training/config.py:validate_train_config`):

| `train.backend` | Execution layer | Typical config |
| --- | --- | --- |
| `pytorch` (default) | the `TorchTrainer` loop described below | `packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml` |
| `kronos` | a separate Kronos pipeline, with `train.kronos` as an opaque config section | `packages/model-bench/configs/experiment/daily_raw_ohlcva_kronos_1d.yaml` |
| `tabular` | estimator baselines (Ridge / random forest / XGBoost / LightGBM), no loss / optimizer / epoch fields | `packages/model-bench/configs/experiment/daily_alpha158_xgboost_csi500_1d.yaml`, see [tabular_baselines.md](tabular_baselines.md) |

All three backends write the same prediction table, so the eval stage does not branch on backend.

The rest of this section (loss, `batch_mode`, adapters, trainer constraints) describes the `backend=pytorch` path;
all three backends must set the `family` field.

Notes:

- `backend` is the training execution layer
- `family` is the model's input/output contract, deciding how the adapter takes batches and parses outputs
- `model.name` is the specific model implementation's name and takes no part in branching the training logic

Losses implemented so far (only for `backend=pytorch`, see `training/losses.py:build_loss`):

- `mse`
- `mae`
- `huber`
- `ic`
- `ic_mse`
- `cross_entropy` (alias `ce`), paired with the `classification_seq` family

Model family adapters implemented so far (`training/adapters.py:build_adapter`):

- `window_seq`
- `classification_seq`
- `raw_kline_seq`
- `multi_task`
- `cross_section`

`backend=tabular` does not go through an adapter, but requires `train.model.family=tabular`.

### 7.1 Model families

`window_seq` is the family used by factor sequence models. It is the "single stock, single window, single forward pass" time-series input.

- Input: `[B, T, F]`
- Output: `[B, K]`
- Models: PatchTST, iTransformer, Informer, Autoformer, Crossformer, Vanilla Transformer, MLP baseline and so on

`raw_kline_seq` targets raw K-line sequences (default channels `open, low, high, close, volume, amount`), for time-series models that consume market channels directly. To stay compatible with the current trainer's batch checks, the input is still a three-dimensional tensor `X`, but the last dimension `C` is the raw market channels rather than alpha factors `F`.

- Input: `[B, T, C]`
- Output: `[B, K]`
- Default channel order: `open, low, high, close, volume, amount`
- Models: Transformer variants such as Kronos that consume raw K-line channels directly
- Adapter behavior: only keeps the trainer contract and checks the three-dimensional input; the data stage guarantees the selection and order of raw market columns, and the model wrapper handles normalization

The families at a glance:


| family          | Meaning                         | Typical input                | Typical output         | Status |
| --------------- | ------------------------------- | ---------------------------- | ---------------------- | ---- |
| `window_seq`    | single-stock sliding-window time-series modeling | `[B, T, F]` | `[B, K]` | supported |
| `raw_kline_seq` | single-stock raw K-line sequence modeling, channels are raw market fields | `[B, T, C]` | `[B, K]` | supported |
| `classification_seq` | single-stock sliding-window sequence classification, outputs class logits | `[B, T, F]` | `[B, C]` logits | supported |
| `multi_task`    | one backbone predicting several tasks / horizons at once | `[B, T, F]` | `dict` or multi-head tensor | supported |
| `cross_section` | explicit modeling of relationships between stocks, time-aligned | `[B, S, T, F]` | `[B, S, K]` or `[B, S]` | supported |
| `ranking`       | outputs cross-sectional ranking scores directly, optimizing a ranking objective | `[B, T, F]` or `[B, S, T, F]` | `score` | reserved interface |
| `tabular`       | for `backend=tabular` only, no adapter | flattened / last-step cross-section | estimator predictions | supported |


Notes:

- `family` here is the training-side contract, not a model repository name
- `classification_seq` inherits `window_seq`'s batch handling, but `forward` must return `[B, C]` logits,
  labels are taken as `long`, paired with `loss.name=cross_entropy`
- `raw_kline_seq` must be paired with a data artifact built with `features.input_type=raw_kline`, so `alpha_*` factors are never mistaken for market channels
- `cross_section` must be paired with a data artifact built with `dataset.layout=cross_section`; the adapter flattens the valid stock slots into the standard prediction frame by `valid_mask`
- `qlib` is not a family; if Qlib is hooked up later, it should usually be a backend or an adapter compatibility layer
- when a new family is introduced, change the adapter first, not the trainer's main loop

Models are integrated like this:

- implement and export `build_model(config)` under `packages/model-bench/src/model_bench/models/<model_name>/`, returning a `torch.nn.Module`
- put the new model's default config in `packages/model-bench/configs/defaults/models/<model_name>.yaml`, usually inheriting `sequence_regression.yaml` or another model family base and overriding only the `train.model` section
- experiment configs compose a profile and the model default through `extends`, then add the experiment name, device, random seed and artifact paths
- a new adapter is needed only when the input/output contract differs from the existing families

For example `packages/model-bench/configs/defaults/models/informer.yaml` and `packages/model-bench/configs/experiment/daily_alpha158_profile_informer_h123.yaml`. This keeps model parameters apart from the comparison basis, so data, labels and splits are not redeclared in every experiment file.

`train.model.output_dim` usually need not be written in a model default config: the training defaults derive it from `labels.label_cols` at resolution. Set it explicitly only to override the default behavior, and it must match the number of label columns. With `contract.enforce: true`, a mismatch is rejected at contract validation; ordinary configs have the model loading stage check that `model.output_dim` equals `dataset_meta.output_dim`.

A typical training config needs these fields:

```yaml
train:
  enabled: true
  backend: pytorch
  model:
    name: patchtst_small
    module_path: model_bench.models.patchtst
    family: window_seq
    build_fn: build_model
    output_dim: 3
    params: {}
  loss:
    name: ic
  metric:
    names: [ic, mse, mae, rmse]
  batch_mode: by_datetime
```

Raw K-line family config example:

```yaml
train:
  enabled: true
  backend: pytorch
  model:
    name: kronos
    module_path: model_bench.models.kronos
    family: raw_kline_seq
    build_fn: build_model
    output_dim: 3
    params: {}
  loss:
    name: ic
  metric:
    names: [ic, mse, mae, rmse]
```

The full example is `packages/model-bench/configs/experiment/daily_raw_ohlcva_kronos_1d.yaml`.

Cross-section family config example:

```yaml
dataset:
  layout: cross_section
  cross_section:
    max_stocks: null
    pad_value: 0.0

train:
  model:
    name: cross_section_transformer
    module_path: model_bench.models.cross_section_transformer
    family: cross_section
    build_fn: build_model
    output_dim: 3
    params:
      d_model: 128
      n_heads: 8
      temporal_layers: 2
      stock_layers: 2
      d_ff: 256
      dropout: 0.1
  loss:
    name: ic
  metric:
    names: [ic, mse, mae, rmse]
  batch_mode: sample
```

The full example is `packages/model-bench/configs/experiment/daily_alpha158_cross_section_1d.yaml`.

Constraints:

- with `loss.name=ic`, `window_seq` / `raw_kline_seq` / `multi_task` must use `train.batch_mode=by_datetime`; each `cross_section` sample is already a date cross-section and can use `batch_mode=sample`
- `train.primary_metric` is inferred from the config by default
- under `backend=pytorch`, `train.primary_metric=ic` is not allowed (the trainer minimizes the monitored metric);
  under `backend=tabular` it is allowed as long as it appears in `train.metric.names`, in which case IC is only a reported validation metric
  and takes no part in checkpoint / estimator selection
- `train.backend` can be `pytorch` / `kronos` / `tabular`

### 7.2 Adding a model

To bring in a vendored model, usually only three things are needed:

1. implement `build_model(config)` under `packages/model-bench/src/model_bench/models/<model_name>/`
2. declare `module_path`, `name` and `family` in `train.model`
3. if the input/output signature differs from `window_seq` or `raw_kline_seq`, add a matching adapter

Swapping in a different implementation within the same family usually needs no trainer change.

Example of the Vanilla Transformer added under `window_seq`:

```yaml
train:
  model:
    name: vanilla_transformer_small
    module_path: model_bench.models.vanilla_transformer
    family: window_seq
    build_fn: build_model
    output_dim: 3
    params:
      d_model: 128
      n_heads: 8
      e_layers: 3
      d_ff: 256
      dropout: 0.1
      activation: gelu
      norm_first: false
      head_dropout: 0.0
```

The full example is `packages/model-bench/configs/experiment/daily_alpha158_vanilla_transformer_1d.yaml`.

The Crossformer example config for `window_seq` is `packages/model-bench/configs/experiment/daily_alpha158_crossformer_1d.yaml`.

### 7.3 Planned family extensions

Future work will add:

- `ranking`: outputs ranking scores, suited to optimizing IC / ranking losses directly

These extensions should still land in the adapter and data-view layers first, rather than turning the training loop into special-case branches.

Training run:

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml \
  --stage train \
  --set train.enabled=true
```

Training check:

```bash
python -m model_bench.training.train_check --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml
```

Training outputs:

- `checkpoints/best.pt`
- `checkpoints/last.pt`
- `predictions/val_predictions.parquet`
- `predictions/test_predictions.parquet`
- `metrics/train_metrics.json`
- `metrics/val_metrics.json`
- `manifests/train_stage_summary.json`
- `figures/loss_curve.png`
- `figures/validation_metrics.png`

Standard prediction table columns:

- `datetime`
- `instrument`
- `split`
- `horizon`
- `pred`
- `target`
- `model_name`
- `run_id`

## 8. Evaluation

Evaluation is controlled by `eval.enabled`.

By default evaluation consumes the prediction tables saved by the training stage and does not reload the model to re-infer.

With `eval.backtest.engine=portfolio_v1`, a feature panel with execution fields is needed besides the prediction files; the recommendation is to use the artifacts of `daily_alpha158_data_portfolio_v1.yaml` directly, or `daily_alpha158_patchtst_1d.yaml`, which has already switched to the same path.

`portfolio_v1` marks the account to the close of each trading bar and enforces cash and position limits. `execution.execution_backend: pandas | numpy` selects the close mark-to-market implementation. When migrating Model Bench evaluation configs, remove `execution.accounting_profile` and set `eval.backtest.accounting_contract_version: 1`.
Fields are described in [portfolio_backtest_v1_config_reference.md](../reference/portfolio_backtest_v1_config_reference.md).

Two input modes are supported:

- `eval.input_run_dir`
- `eval.prediction_paths`

By default it reads:

- `valid -> predictions/val_predictions.parquet`
- `test -> predictions/test_predictions.parquet`

Recommended evaluation config:

```yaml
eval:
  enabled: true
  prediction_splits: [valid, test]
  metrics:
    error: [mse, mae, rmse]
    factor:
      - ic_mean
      - ic_std
      - ic_ir
      - ic_positive_ratio
      - cumulative_ic_final
      - rankic_mean
      - rankic_std
      - rankic_ir
      - rankic_positive_ratio
      - cumulative_rankic_final
    backtest:
      - benchmark_annualized_return
      - top_annualized_return
      - top_annualized_volatility
      - top_sharpe
      - top_max_drawdown
      - top_annualized_excess_return
      - top_tracking_error
      - top_information_ratio
      - top_win_rate
      - top_turnover
```

`eval.metrics` also accepts the old list form, but new configs should use the structured dict. Only configs that do not set
`eval.metrics` explicitly get the full defaults above; configs that already inherit an old list (such as
`[mse, mae, rmse, rankic, icir]`) or declare only RankIC metrics do not gain IC automatically.
An old list needs `ic` added explicitly to expand the Pearson IC metrics. Since `eval.metrics` is part of the experiment contract,
this changes `config_digest` and `contract_digest`; the contract-locked h123 experiments should create a separate
comparison profile / comparison group, and cannot bypass the lock with a runtime override.

Compatibility note: `ic` in an old list used to be silently ignored; it now expands formally into
`ic_mean`, `ic_std`, `ic_ir`, `ic_positive_ratio` and `cumulative_ic_final`.
So a local overlay that already wrote that token gains a set of evaluation artifacts after merging, even though its config text and digest are unchanged;
record the code version when reproducing experiments.

Evaluation currently outputs:

- error metrics: `mse`, `mae`, `rmse`
- predictive metrics: Pearson IC's `ic_mean`, `ic_std`, `ic_ir`, `ic_positive_ratio`, `cumulative_ic_final`, and the corresponding RankIC metrics
- backtest metrics: `benchmark_*`, `top_*`, `spread_*`

ICIR and RankICIR are both computed as `mean / std` of the daily series; to keep the two metric families consistent, this repository uses
the population standard deviation `ddof=0` and does not multiply by `sqrt(252)`. MASTER / Qlib commonly use pandas' default
sample standard deviation `ddof=1`; for the same series of length $n$, the two IRs differ by a factor of
`sqrt(n/(n-1))`, so unify the convention before reconciling to four decimal places.

Evaluation run:

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml \
  --stage eval \
  --set eval.enabled=true \
  --set eval.input_run_dir=<artifacts.root_dir>/daily_alpha158_patchtst_1d/<run_id>
```

Evaluation check:

```bash
python -m model_bench.evaluation.eval_check \
  --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml \
  --set eval.input_run_dir=<artifacts.root_dir>/daily_alpha158_patchtst_1d/<run_id>
```

Evaluation outputs:

- `metrics/error_metrics.json`
- `metrics/factor_metrics.json`
- `metrics/backtest_metrics.json`
- `metrics/diagnostic_metrics.json`
- `metrics/eval_metrics.json`
- `metrics/*_ic.parquet`
- `metrics/*_rankic.parquet`
- `metrics/*_layer_returns.parquet`
- `metrics/*_portfolio_curve.parquet`
- `metrics/*_target_weights.parquet`
- `metrics/*_orders.parquet`
- `metrics/*_fills.parquet`
- `metrics/*_daily_holdings.parquet`
- `metrics/*_daily_account.parquet`
- `figures/prediction_error_curves.png`
- `figures/rankic_curve.png`
- `figures/layered_backtest.png`
- `manifests/eval_stage_summary.json`

The architecture, mechanisms, parameters and output changes of `portfolio_v1` are described in:

- [portfolio_backtest_v1.md](portfolio_backtest_v1.md)

## 9. Stage entry points

The unified CLI supports four stages:

- `data`
- `train`
- `eval`
- `pipeline`

Examples:

```bash
python -m model_bench.cli --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml --stage data
python -m model_bench.cli --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml --stage train
python -m model_bench.cli --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml --stage eval
python -m model_bench.cli --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml --stage pipeline
```

Current behavior:

- with `train.enabled=false`, the train stage is skipped
- with `eval.enabled=false`, the eval stage is skipped
- `pipeline` runs `data -> train -> eval` in order
- `runtime.stage` records the run's target stage; the default is `pipeline`, and the CLI's `--stage` overrides it

## 10. Recommended workflow

Verify the data only:

```bash
python -m model_bench.data.dataset --config packages/model-bench/configs/config.yaml
python -m model_bench.data.data_check --config packages/model-bench/configs/config.yaml
```

Train a model:

```bash
python -m model_bench.cli --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml --stage train --set train.enabled=true
```

Evaluate an existing run:

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml \
  --stage eval \
  --set eval.enabled=true \
  --set eval.input_run_dir=<artifacts.root_dir>/daily_alpha158_patchtst_1d/<run_id>
```

Full pipeline:

```bash
python -m model_bench.cli --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml --stage pipeline
```

cross_section (`packages/model-bench/configs/experiment/daily_alpha158_cross_section_1d.yaml`):

Run the data module:

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_cross_section_1d.yaml \
  --stage data
```

Run the training module:

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_cross_section_1d.yaml \
  --stage train \
  --set train.enabled=true
```

Run the evaluation module (replace `<run_id>` with the training run's directory name):

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_cross_section_1d.yaml \
  --stage eval \
  --set eval.enabled=true \
  --set eval.input_run_dir=<artifacts.root_dir>/daily_alpha158_cross_section_1d/<run_id>
```

Full pipeline:

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_cross_section_1d.yaml \
  --stage pipeline \
  --set train.enabled=true \
  --set eval.enabled=true
```

## 11. Current constraints

- `training` implements three backends: `pytorch`, `kronos` and `tabular`; all three write the same prediction table
- `evaluation` currently consumes the standardized prediction artifact and does not re-infer
- the usable model families are `window_seq`, `classification_seq`, `raw_kline_seq`, `multi_task` and `cross_section`; `backend=tabular` uses `family=tabular` separately and has no adapter
- `window_seq` uses factor windows with `features.input_type=alpha158` by default; `raw_kline_seq` should use raw K-line windows with `features.input_type=raw_kline`
- `cross_section` should use the masked aligned panel built with `dataset.layout=cross_section`
- an `IC loss` needs date-aligned batches; `cross_section` samples are naturally date-aligned
- `eval`'s main input is `predictions/*.parquet`

## 12. Implementation plan

The current implementation already supports:

- a unified config and a unified entry point
- training single-stock time-series models
- standard prediction table output
- evaluation with basic errors, RankIC and layered backtests

Suggested next priorities:

1. extend the `training` families and adapters
  - `raw_kline_seq` already works with the raw K-line data path
  - `multi_task` and `cross_section` are supported
  - `ranking` comes later
2. extend the model collection
  - vendor commonly used time-series models into `packages/model-bench/src/model_bench/models/`
  - `kronos` already provides a raw K-line supervised wrapper; it can later be replaced by the upstream tokenizer/checkpoint
  - keep a separate directory and `VENDOR.md` for each model
3. extend evaluation
  - add cost-aware backtests
  - add group / industry analysis
  - add multi-run comparison
4. if Qlib is to be hooked up
  - make it compatible at the backend/adapter layer, without changing the structure of the training loop

## 13. References

- [data_usage.md](data_usage.md)
- [tabular_baselines.md](tabular_baselines.md)
- [config_ablation.md](config_ablation.md)
- [packages/model-bench/configs/README.md](../../packages/model-bench/configs/README.md): layered configs, profile locking and the comparison contract
- [portfolio_backtest_v1.md](portfolio_backtest_v1.md)
- [portfolio_backtest_v1_full_config.yaml](../reference/portfolio_backtest_v1_full_config.yaml)
- [portfolio_backtest_v1_config_reference.md](../reference/portfolio_backtest_v1_config_reference.md)
- `packages/model-bench/src/model_bench/training/train_check.py`
- `packages/model-bench/src/model_bench/evaluation/eval_check.py`
