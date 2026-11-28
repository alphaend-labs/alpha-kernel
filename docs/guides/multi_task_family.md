English | [简体中文](multi_task_family.zh-CN.md)

# The multi_task model family

## Overview

`multi_task` is a model family added to model-bench for **shared backbone + one prediction head per horizon** multi-task architectures. Unlike `window_seq` (a single head returning `[B, K]`), a `multi_task` model's `forward()` returns a dict:

```python
{"1d": [B, 1], "5d": [B, 1], "10d": [B, 1]}
```

The adapter normalizes the dict to `{"pred": [B, K]}`, so the downstream loss, metrics and prediction frame are exactly the same as for `window_seq`, and the training/evaluation pipelines need no changes.

**Current status**: supported, through `train.model.family: multi_task`. Heads are now built dynamically from `label_cols`, with no hard-coded horizon keys (see the "Dynamic head construction" section).

## Scope of changes

### Modified files

| File | Change |
|------|------|
| `packages/model-bench/src/model_bench/training/adapters.py` | adds the `MultiTaskAdapter` class and the `_stack_multi_task_dict()` helper; `build_adapter()` gains a `label_cols` parameter and `multi_task` dispatch |
| `packages/model-bench/src/model_bench/training/pipeline.py` | passes `label_cols` to `build_adapter()` |
| `packages/model-bench/src/model_bench/training/train_check.py` | the `build_adapter()` call adds `label_cols=dataset_meta["label_cols"]` (fixes train_check failing on multi_task) |
| `packages/model-bench/src/model_bench/models/multi_task_baseline/wrapper.py` | heads go from hard-coded `["1d", "5d", "10d"]` to derived dynamically from `label_cols` |

### New files

| File | Description |
|------|------|
| `packages/model-bench/src/model_bench/models/multi_task_baseline/__init__.py` | model entry point, exports `build_model` |
| `packages/model-bench/src/model_bench/models/multi_task_baseline/wrapper.py` | example model: shared Transformer encoder + dynamic per-horizon linear heads |
| `packages/model-bench/configs/experiment/daily_alpha158_multi_task_1d.yaml` | example experiment config |
| `packages/model-bench/tests/test_multi_task_baseline.py` | 15 model-level unit tests (dynamic heads, forward, shape checks, integration) |
| `docs/guides/multi_task_family.md` | this document |

### Unchanged modules

These modules are **unchanged**: once the adapter normalizes the dict output to `[B, K]`, nothing downstream notices:

- `training/trainer.py` — the main training loop
- `training/losses.py` — loss functions
- `training/metrics.py` — validation metrics
- `training/predictor.py` — inference and prediction frame generation
- `training/schemas.py` — batch / prediction validation
- `training/datasets.py` — data loading and batch sampling
- `training/config.py` — training config validation (`multi_task` is naturally accepted as a family value)
- `evaluation/` — the evaluation pipeline (consumes the standard prediction frame)
- `data/` — the data pipeline

## Architecture

### Data flow

```
model.forward(x)              adapter.forward()            loss / metrics
     │                              │                          │
     ▼                              ▼                          ▼
dict[str, Tensor]    →    _stack_multi_task_dict()    →    {"pred": [B, K]}
{"1d": [B,1],             stacked into [B, K] by
 "5d": [B,1],             the label_cols→horizon map
 "10d": [B,1]}
```

### How the stacking order is decided

`_stack_multi_task_dict()` decides the column order of each task in `[B, K]` by this priority:

1. **`label_cols` (highest priority)**: walk `label_cols`, map `label_1d` → `"1d"`, `label_5d` → `"5d"` and so on with `label_col_to_horizon()`, and look up the matching key in the model's output dict
2. **`model.task_order`**: when no `label_cols` is passed, use the task order the model declares
3. **`sorted(dict.keys())`**: the last fallback

### Compared with window_seq

| | `window_seq` | `multi_task` |
|---|---|---|
| Model output | `[B, K]` tensor | `dict[str, Tensor]` |
| Prediction heads | one head, outputs K dimensions directly | one head per horizon |
| Stacking order | controlled inside the model | controlled by the adapter via `label_cols` |
| Downstream compatibility | — | fully equivalent after normalization |

### Error handling

| Case | Behavior |
|------|------|
| the model returns a dict missing a horizon key | raises `KeyError`, listing the missing and available keys |
| the model returns a tensor (not a dict) | takes the fallback path, behaving like `window_seq` |
| `multi_task` family without `label_cols` | `build_adapter()` raises `ValueError` |
| `model.task_order` is not a list/tuple | `validate_model()` raises `TypeError` |
| the model's output dict has extra tasks (not in label_cols) | ignored, not stacked |

## Dynamic head construction

`MultiTaskTransformerModel` in `multi_task_baseline` has moved from hard-coded heads to dynamic construction:

- **Driven by**: `label_cols` (such as `["label_1d", "label_5d", "label_10d"]`), injected by `model_loader.py` from the dataset metadata into `build_model`'s config argument
- **Horizon derivation**: `label_col_to_horizon()` maps `"label_5d"` → `"5d"` and `"label_20d"` → `"20d"`
- **Head construction**: an `nn.ModuleDict` generated dynamically from `task_order`; every head keeps the same structure (Linear → Act → Dropout → Linear → 1)
- **`task_order` generated automatically**: derived from `label_cols`, no longer set by hand
- **Fallback**: when `label_cols` is `None` or an empty list, falls back to `["1d", "5d", "10d"]`

So you can change only `labels.label_cols` in `packages/model-bench/configs/config.yaml` (for example add `label_20d`), and after the config merge the model creates 4 heads automatically, with no change to the model code.

## Tests

| File | Tests | Coverage |
|------|:------:|----------|
| `packages/model-bench/tests/test_multi_task_baseline.py` | 15 | task_order derivation / forward output / shape checks / build_model integration / adapter integration |
| `packages/model-bench/tests/test_cross_section_family.py` | 4 | mask flattening and prediction frame generation in the `cross_section` adapter |

Run:

```bash
uv run pytest packages/model-bench/tests/test_multi_task_baseline.py packages/model-bench/tests/test_cross_section_family.py -v
```

train_check supports the multi_task family too:

```bash
python -m model_bench.training.train_check \
  --config packages/model-bench/configs/experiment/daily_alpha158_multi_task_1d.yaml \
  --set paths.shared_data_root=<your_writable_path> \
  --set outputs.feature_panel_path=<your_panel> ...
```

## Model integration contract

A model joining the `multi_task` family must meet this contract:

### 1. `forward(x: [B, T, F]) -> dict[str, Tensor]`

- keys are **horizon strings**, matched to the dataset's label_cols through `label_col_to_horizon()`
- common keys: `"1d"`, `"5d"`, `"10d"`
- values are `[B, 1]` (or `[B, task_dim]`) tensors

### 2. Build heads dynamically (recommended)

Derive the horizon keys from `label_cols` and build the heads, with nothing hard-coded:

```python
from model_bench.training.schemas import label_col_to_horizon


class MyMultiTaskModel(nn.Module):
    def __init__(self, input_dim, d_model, label_cols=None):
        super().__init__()
        self.backbone = nn.Linear(input_dim, d_model)
        if label_cols:
            self.task_order = [label_col_to_horizon(c, i) for i, c in enumerate(label_cols)]
        else:
            self.task_order = ["1d", "5d", "10d"]  # fallback
        self.heads = nn.ModuleDict({k: nn.Linear(d_model, 1) for k in self.task_order})

    def forward(self, x):
        shared = self.backbone(x[:, -1, :])
        return {k: head(shared) for k, head in self.heads.items()}
```

### 3. The `build_model(config)` entry point

As with every model-bench model, `config` already has `seq_len`, `input_dim`, `output_dim`, `feature_cols` and `label_cols` injected. `build_model` should pass `label_cols` through to the model constructor.

### Minimal example (simplified, without dynamic heads)

```python
class MyMultiTaskModel(nn.Module):
    def __init__(self, input_dim, d_model, label_cols=None):
        super().__init__()
        self.backbone = nn.Linear(input_dim, d_model)  # shared backbone
        self.heads = nn.ModuleDict(
            {
                "1d": nn.Linear(d_model, 1),  # one head per horizon
                "5d": nn.Linear(d_model, 1),
                "10d": nn.Linear(d_model, 1),
            }
        )
        self.task_order = ["1d", "5d", "10d"]

    def forward(self, x):
        shared = self.backbone(x[:, -1, :])  # [B, D]
        return {k: head(shared) for k, head in self.heads.items()}
```

## Config example

```yaml
train:
  enabled: true
  backend: pytorch
  model:
    name: multi_task_baseline
    module_path: model_bench.models.multi_task_baseline
    family: multi_task           # key point: use the multi_task family
    build_fn: build_model
    output_dim: 3
    params:
      d_model: 128
      n_heads: 8
      e_layers: 3
      d_ff: 256
      dropout: 0.1
      head_dropout: 0.0
  loss:
    name: ic
  metric:
    names: [ic, mse, mae, rmse]
  batch_mode: by_datetime
```

The full example is `packages/model-bench/configs/experiment/daily_alpha158_multi_task_1d.yaml`.

## Possible extensions

The current `multi_task` implementation focuses on joint multi-horizon prediction. The adapter architecture leaves room for:

1. **Heterogeneous tasks**: the model dict can contain tasks of different kinds (such as predicting returns and volatility together), as long as the keys match label_cols through the horizon map; keys not in label_cols are ignored
2. **Per-task loss weighting**: to give different tasks different loss weights, extend the `loss` config with a `task_weights` field and pass the task-level `_task_outputs` through at the adapter layer
3. **Auxiliary tasks**: predictions of purely auxiliary tasks (with no matching label) are not stacked into `pred`, but the model can still produce them for internal regularization; consuming them in the loss requires extending the loss module to receive the extra fields in `outputs`
