English | [简体中文](config_ablation.zh-CN.md)

# Config ablation plans

`AblationPlan` is the config-layer foundation for batch ablations: declare the config dimensions to compare first, then generate structurally validated resolved configs and a manifest. Materializing a plan does not start any training or backtest by itself; an executor plugs in the actual pipeline through a callback.

## Basic usage

```python
from model_bench.core.ablation import AblationDimension, AblationPlan

plan = AblationPlan(
    name="lookback",
    base_config="packages/model-bench/configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml",
    dimensions=(
        AblationDimension(
            name="lookback",
            values=(
                {"dataset.lookback": 20},
                {"dataset.lookback": 60},
            ),
        ),
    ),
)

manifest = plan.materialize("artifacts/ablations/lookback")
```

Once the manifest is written, the `run.resolved_config_file` the executor reads back is an absolute path; the
`resolved_config` field inside the manifest stays relative so the whole directory can be moved.

## Declarative plans and the command line

A plan can also be written as a standalone YAML or JSON file, suitable for generation and caching by the repository's experiment scripts, runners or batch tools. The current plan schema_version is `1`; unknown fields at the top level and in dimensions, required fields and field types are all validated before materialization. A relative
`base_config` path in a plan file resolves against the plan file's directory, not the shell's working directory:

```yaml
schema_version: "1"
name: lookback
base_config: ../configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml
mode: one_factor_at_a_time
dimensions:
  - name: lookback
    values:
      - dataset.lookback: 20
      - dataset.lookback: 60
```

Materialize the plan with the unified CLI:

```bash
model-bench ablation materialize plans/lookback.yaml \
  --output-dir artifacts/ablations/lookback
```

The command only resolves, locks and writes `manifest.json` and each run's resolved config; it never starts training implicitly,
so a later runner in the repository can inspect the manifest before deciding resources, concurrency and execution order. Python callers can also use
`AblationPlan.from_file(path)` directly.

If the target directory already holds a `manifest.json` with a different `plan_digest`, the command refuses to overwrite it by default; add `--force` explicitly to replace it. `--force` archives the old `execution.json` (with the old digest prefixed to the file name) and overwrites the current manifest, but never deletes old run directories implicitly; using a separate output directory per plan is usually better.

The default `one_factor_at_a_time` mode generates one baseline plus a variant for each dimension. For the full cross product, set it explicitly:

```python
plan = AblationPlan(
    name="lookback_batch_size",
    base_config="packages/model-bench/configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml",
    mode="cartesian",
    dimensions=(
        AblationDimension(
            name="lookback",
            values=(
                {"dataset.lookback": 20},
                {"dataset.lookback": 60},
            ),
        ),
        AblationDimension(
            name="batch_size",
            values=(
                {"train.batch_size": 128},
                {"train.batch_size": 512},
            ),
        ),
    ),
)
```

One dimension can bind several paths that must change together:

```python
AblationDimension(
    name="window_batch_size",
    values=(
        {"dataset.lookback": 20, "train.batch_size": 128},
        {"dataset.lookback": 60, "train.batch_size": 512},
    ),
)
```

## Consistency rules

- Every config resolves from the same `base_config`.
- Ablation paths are passed to the profile lock as `contract_variation_paths`, so only explicitly declared semantic fields may vary.
- Differences in any other field are caught by `validate_ablation_group`.
- `experiment`, `runtime`, `artifacts` and `contract` are treated only as run metadata and cannot be declared as ablation dimensions.
- All values of one dimension must use the same set of paths; different dimensions cannot share a path.
- Every ablation path must exist in the resolved base config; a typo fails immediately instead of creating an unknown field.
- A dimension value equal to the base config's value folds into the baseline, avoiding duplicate runs.
- Every run records its full `config_digest` and its actual `contract_digest`, plus a `common_contract_digest` with the allowed-to-vary fields removed.

## Execution lifecycle

A materialized plan can be handed to the generic executor; the executor plugs in the actual training, evaluation or backtest logic through a callback and is not tied to any one pipeline:

```python
from model_bench.core.ablation_executor import AblationExecutor

executor = AblationExecutor("artifacts/ablations/lookback/manifest.json")
report = executor.execute(
    lambda run: {"status": "succeeded", "metrics": evaluate(run.resolved_config)}
)
```

The `status` in the callback's return value may only be `succeeded`, `skipped` or `failed`; when returning
`failed`, an error summary can go in the `error` field. NumPy scalars and arrays in the result are converted to native JSON
values.

Execution state is written separately to `execution.json` in the same directory; for every run it persists `planned`, `running`, `succeeded`, `failed` or `skipped`, the attempt count, timings and a result summary. Runs that already succeeded or were skipped are skipped by default; failed runs can resume on the next call, and `fail_fast=True` stops the remaining items after the first failure. The executor currently runs serially; hooking up the actual pipeline and aggregating results is done by `ablation execute` below, and resource concurrency belongs to a later scheduling layer.

## Running actual training and backtests

To feed a materialized plan into the repository's existing data/train/eval pipeline, use
`ablation execute`. The command reads each run's `resolved_config.yaml` in turn, builds an ordinary
`RunContext`, calls the `pipeline` stage, and reuses the existing training, prediction, factor metric and backtest implementations:

```bash
model-bench ablation execute artifacts/ablations/lookback/manifest.json \
  --table-metric factor_metrics.ic_mean \
  --table-metric factor_metrics.ic_ir \
  --table-metric factor_metrics.rankic_mean \
  --table-metric backtest_metrics.top_annualized_excess_return \
  --table-metric backtest_metrics.top_sharpe \
  --table-metric backtest_metrics.top_information_ratio \
  --table-metric backtest_metrics.top_max_drawdown
```

The results sit in the same directory as the manifest:

- `execution.json`: each run's state, attempt count, error summary and artifact paths;
- `comparison.json`: the full set of comparable metrics;
- `comparison.csv`: for further analysis in pandas / spreadsheet tools;
- `comparison.tex`: a booktabs LaTeX table with the columns chosen by `--table-metric`.

Without `--table-metric`, the LaTeX table defaults to the IC, ICIR, RankIC,
RankICIR and strategy return, Sharpe, information ratio and maximum drawdown fields present in the `test` split; fields missing from older runs are skipped,
never fabricated.

By default the command reuses runs that already succeeded or were skipped and retries only failures; `--no-resume` reruns every
run explicitly, and `--fail-fast` stops scheduling after the first failure. To run devices concurrently, pass a device pool explicitly:

```bash
model-bench ablation execute artifacts/ablations/lookback/manifest.json \
  --devices cuda:1,cuda:5 \
  --max-workers 2
```

Each device runs only one subprocess at a time; `--max-workers` can only be used together with an explicit `--devices`.
CUDA entries in the device pool are device numbers visible to the scheduling process; if the parent process already set
`CUDA_VISIBLE_DEVICES`, `cuda:N` here is interpreted by that visible numbering, not the absolute physical number on the machine.
`runtime.device: cuda:N`, `cuda` and `auto` all express a CUDA preference and are actually assigned a free slot from the CUDA pool;
the worker maps its assigned slot to `CUDA_VISIBLE_DEVICES=<N>` and uses the logical device `cuda:0` inside the process.
CPU/MPS preferences still match only slots of their own kind. Device assignment, worker exit code and stdout/stderr paths are written into the run's result.
The parent cleans up children through a separate worker process group and a parent-exit signal, and is the single owner of `execution.json`,
so multiple workers never race to write state. Closing the scheduler first marks it closed and wakes every thread waiting for a device slot, then terminates active workers, so nothing is resubmitted during shutdown. Before concurrent execution it checks whether the data stage's writable outputs (such as the dataset, feature panel, mapping and report) are reused by several runs at the same path; on a collision it refuses to start and asks for separate output paths per run. Without `--devices` the original serial in-process execution is kept.

## Artifacts

With `output_dir` set, it writes:

```text
<output_dir>/
├── manifest.json
└── runs/
    ├── <run_id>/
    │   └── resolved_config.yaml
    └── ...
```

`manifest.json` records the plan summary, the dimension definitions, a stable `plan_digest`, and each run's assignments, run id, config digests and state. Training, evaluation, failure retries and resumption are the job of `AblationExecutor`; the materialization CLI and the executor keep their boundary and are not tied to a specific training or backtest implementation.

When the plan provides an `output_dir`, the materializer automatically places each run's writable data artifacts under
`<output_dir>/runs/<run_id>/outputs/`, keeping the original file names. By default it isolates
`outputs.dataset_path`, `outputs.feature_panel_path`,
`outputs.feature_mapping_path` and `outputs.report_path`, so concurrent cartesian execution
never has runs overwriting each other through a shared path. Paths with templates such as `{date}` are expanded by their own stage
and are not rewritten. Output paths are artifact metadata and are not treated as ablation
semantic differences; data, labels, splits and model config are still compared under the normal contract rules.
