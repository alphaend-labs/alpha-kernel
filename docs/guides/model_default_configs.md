English | [简体中文](model_default_configs.zh-CN.md)

# Model Default Configurations

`packages/model-bench/configs/defaults/models/` stores reusable model definitions for daily
window-sequence experiments. Each model layer extends `sequence_regression.yaml`
and only owns the model family, module entry point, and architecture parameters.

Shared training policy remains in the runtime/training defaults and experiment
profiles. In particular, a model default does not set the label horizons or
hard-code `output_dim`; the resolved training config derives the output width
from `labels.label_cols`. A profile using `label_1d`, `label_5d`, and `label_10d`
therefore resolves sequence models to three outputs without duplicating that
fact in every model file.

The default layers cover the models used by the existing daily comparisons:

- `informer.yaml`
- `patchtst_small.yaml`
- `timebridge.yaml`
- `itransformer_small.yaml`
- `crossformer_small.yaml`
- `fedformer_small.yaml`
- `vanilla_transformer_small.yaml`
- `autoformer.yaml`
- `mlp_baseline.yaml`
- `multi_task_baseline.yaml`

Historical experiment files remain unchanged. New experiments should extend a
semantic data/profile layer and one model layer, then override only deliberate
experiment metadata or runtime settings.

## PatchTST compressed head

Extend the PatchTST model layer and add this override to use the A3 architecture
from the four-seed ablation. The head applies a shared linear projection and GELU
to reduce each feature's patch representation to `projection_compression_dim`
values, then feeds their concatenation to the existing MLP. The width must be a
positive integer and defaults to 8, the width used in A3. It applies to
`compressed_mlp` only. The `revin` switch is independent of the head. Load a
compressed-head checkpoint with the same width used during training.

```yaml
train:
  model:
    params:
      revin: false
      projection_type: compressed_mlp
      projection_compression_dim: 8
```
