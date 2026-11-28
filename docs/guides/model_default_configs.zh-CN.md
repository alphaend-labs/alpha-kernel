[English](model_default_configs.md) | 简体中文

# 模型默认配置

`packages/model-bench/configs/defaults/models/` 存放日频窗口序列实验可复用的模型定义。每个模型层都继承
`sequence_regression.yaml`，只负责模型族、模块入口和结构参数。

共享的训练策略仍放在运行时 / 训练默认配置和实验 profile 里。特别是，模型默认配置不设置标签 horizon，也不写死
`output_dim`；解析后的训练配置会从 `labels.label_cols` 推导输出宽度。所以一个使用 `label_1d`、`label_5d` 和 `label_10d`
的 profile，会把序列模型解析成三个输出，而不必在每个模型文件里重复这件事。

默认层覆盖了现有日频对比用到的模型：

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

历史实验文件保持不变。新实验应当继承一个语义数据 / profile 层和一个模型层，然后只覆盖有意设置的实验元数据或运行时设置。
