English | [简体中文](README.zh-CN.md)

# Config layers

Configs are organized as "stable semantic base → scenario profile → model/experiment overrides". Historical experiment files are not migrated and still reproduce from their original paths; new experiments should use these layers.

## Layers

- `packages/model-bench/configs/defaults/runtime.yaml`: runtime and artifact defaults.
- `packages/model-bench/configs/defaults/paths/`: shared data, feature, dataset, report and output directories.
- `packages/model-bench/configs/defaults/data/`: market, frequency and data time range.
- `packages/model-bench/configs/defaults/factors/`: factor sets and input column conventions.
- `packages/model-bench/configs/defaults/labels/`: label horizons, label columns and trading delay; the daily baselines default to 1d/5d/10d.
- `packages/model-bench/configs/defaults/filters/`: tradability fields and filtering policy.
- `packages/model-bench/configs/defaults/reference/`: external state data such as reference prices, suspensions, ST status and adjustment.
- `packages/model-bench/configs/defaults/preprocess/`: missing values, winsorization and standardization.
- `packages/model-bench/configs/defaults/dataset/`: lookback, sample layout and window missing-value policy.
- `packages/model-bench/configs/defaults/splits/`: reusable train/validation/test time splits.
- `packages/model-bench/configs/defaults/training/`: training window, optimizer, loss and metric defaults.
- `packages/model-bench/configs/defaults/models/`: the generic model envelope and per-family hyperparameters; these files may override only the model section.
- `packages/model-bench/configs/defaults/evaluation/`: evaluation metrics, portfolio backtest engine and execution costs.
- `packages/model-bench/configs/profiles/`: scenario compositions that fix a comparison basis, for example CSI500 Alpha158 multi-horizon.
- `packages/model-bench/configs/experiment/`: concrete runs that compose exactly one profile and one model default, then set the experiment name, device and artifact paths.
- `packages/model-bench/configs/templates/`: profiles and experiments whose inputs you supply, such as the cache-source profiles that rebuild a dataset from your own factor library run. Placeholders (source paths with `<your-run>`, all-zero digests, output names and paths with `<your-set>`) mark what to fill in; they validate as they are, but the data stage refuses the placeholder digests.

`extends` deep-merges in file order; a list at the same level is replaced as a whole, never concatenated. YAML files in these directories hold only stable fields reusable across experiments. Environment paths and data connection details are concentrated in `paths/`, `data/` and `reference/`; model files must not redeclare data, label, split or backtest fields. A sequence model's `output_dim` is no longer fixed by the model file: the training defaults derive it from the profile's `labels.label_cols` at resolution time, and an explicit value is still checked by the contract.

## Profile lock boundary

A profile with `contract.enforce: true` is a semantic lock boundary. By default it locks the same fields as `contract_digest`: data, factors, preprocessing, labels, trading filters, reference data, data window, splits and the evaluation/backtest config. Downstream experiments may still override run fields such as model parameters, device, seed and artifact paths, but not the locked fields; command-line `--set` follows the same rule.

If a comparison scenario really needs different semantics, create a new profile instead of overriding inside a model experiment config. A profile can widen or narrow the locked paths explicitly with `contract.locked_paths`; leaving it out or setting it to `null` uses the standard semantic boundary. Historical configs have no enforced contract and keep their original behavior. `eval.backtest.execution.execution_backend` is an implementation switch: it is not part of `contract_digest` and not restricted by the profile lock, but it does enter the full `config_digest` to record which implementation actually ran. `qlib_daily` can choose `pandas` or `numpy`; `forward_return` must stay on `pandas` (it uses its own fast path).

## Checking batch ablations

A batch runner should resolve every experiment first, then declare which paths may vary:

```python
from model_bench.core.config import resolve_config
from model_bench.core.config_contract import AblationSpec, validate_ablation_group

spec = AblationSpec(name="lookback", varied_paths=("dataset.lookback",))
configs = [
    resolve_config(path, contract_variation_paths=spec.varied_paths) for path in experiment_paths
]
validate_ablation_group(configs, spec)
```

First pass `AblationSpec.varied_paths` to `resolve_config` as a controlled exception, so the profile lock lets through only the declared semantic changes; then call the validator on all the resolved configs. The validator ignores the `experiment`, `runtime`, `artifacts` and `contract` metadata by default; every other difference must fall under `varied_paths`, and every declared path must actually differ. This turns a combination of several ablation dimensions into one explicit declaration instead of relying on file names or manual checks.

## Comparison contract

A profile with `contract.enforce: true` fixes the data, factor, preprocessing, label, filter, split and backtest semantics. Resolution produces:

- `runtime.contract_digest`: tells whether different models use the same evaluation basis;
- `runtime.config_digest`: the full config digest, including model and run parameters.

The resolver checks that the number of horizons matches the number of label columns, that the model's `output_dim` matches the number of labels, and that the filtering policy agrees with the reference data switches. A new model only needs to inherit the right profile and make sure its output dimension matches; do not redefine these semantics in the model config.

Multi-horizon is the new daily comparison baseline. If a single-horizon experiment is really needed, create a clearly named profile of its own and record the reason in the results.
