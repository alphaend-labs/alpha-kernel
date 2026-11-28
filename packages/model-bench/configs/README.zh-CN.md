[English](README.md) | 简体中文

# 配置分层

配置按“稳定语义基座 -> 场景 profile -> 模型/实验覆盖”组织。历史实验文件暂不迁移，仍按原路径复现；新实验优先使用这套分层。

## 层级

- `packages/model-bench/configs/defaults/runtime.yaml`: 运行时和 artifact 默认值。
- `packages/model-bench/configs/defaults/paths/`: 共享数据、特征、数据集、报告和输出目录。
- `packages/model-bench/configs/defaults/data/`: 市场、频率和数据时间范围。
- `packages/model-bench/configs/defaults/factors/`: 因子集与输入列约定。
- `packages/model-bench/configs/defaults/labels/`: 标签 horizon、标签列和交易延迟；日频基线默认使用 1d/5d/10d。
- `packages/model-bench/configs/defaults/filters/`: 可交易性字段和过滤策略。
- `packages/model-bench/configs/defaults/reference/`: 参考行情、停牌、ST、复权等外部状态数据。
- `packages/model-bench/configs/defaults/preprocess/`: 缺失值、去极值和标准化策略。
- `packages/model-bench/configs/defaults/dataset/`: lookback、样本布局和窗口缺失策略。
- `packages/model-bench/configs/defaults/splits/`: 可复用的训练/验证/测试时间切分。
- `packages/model-bench/configs/defaults/training/`: 训练窗口、优化器、loss 和指标默认值。
- `packages/model-bench/configs/defaults/models/`: 通用模型 envelope 和模型族超参数，只允许覆盖模型段。
- `packages/model-bench/configs/defaults/evaluation/`: 评测指标、组合回测引擎和执行成本。
- `packages/model-bench/configs/profiles/`: 固定比较口径的场景组合，例如 CSI500 Alpha158 多 horizon。
- `packages/model-bench/configs/experiment/`: 具体运行，仅组合一个 profile 和一个模型默认值，再写实验名、设备和 artifact 路径。
- `packages/model-bench/configs/templates/`: 需要你自己提供输入的 profile 和 experiment，例如从你自己的因子库 run 重建数据集的缓存源 profile。占位值（含 `<your-run>` 的来源路径、全 0 的摘要、含 `<your-set>` 的输出名和输出路径）标出要填的地方；模板原样能通过校验，但数据阶段会拒绝占位摘要。

`extends` 按文件顺序深度合并；同一层的列表会整体替换，不会自动拼接。目录内的 YAML 只放可跨实验复用的稳定字段，环境路径和数据连接信息集中在 `paths/`、`data/`、`reference/`，模型文件不应重复声明数据、标签、切分或回测字段。序列模型的 `output_dim` 不再由模型文件固定；训练默认解析阶段会根据 profile 的 `labels.label_cols` 自动推导，显式指定值仍会被契约校验。

## Profile 锁定边界

`contract.enforce: true` 的 profile 是语义锁定边界。默认锁定与 `contract_digest` 相同的字段：数据、因子、预处理、标签、交易过滤、参考数据、数据窗口、切分和评测/回测配置。下游 experiment 仍可以覆盖模型参数、设备、seed、artifact 路径等运行字段，但不能改变这些锁定字段；命令行 `--set` 也遵循同一规则。

如果某个比较场景确实需要不同的语义，应建立新的 profile，而不是在模型实验配置里覆盖。可以在 profile 的 `contract.locked_paths` 中显式扩展或收窄锁定路径；省略或设为 `null` 时使用标准语义边界。历史配置没有 enforced contract，因此保持原有行为。`eval.backtest.execution.execution_backend` 是实现开关，不参与 `contract_digest`，也不受 profile lock 限制；它会进入完整 `config_digest`，用于记录实际执行实现。`qlib_daily` 可选择 `pandas` 或 `numpy`，`forward_return` 必须保留 `pandas`（其自身使用专用快路径）。

## 批量 ablation 校验

批量运行工具应先解析全部 experiment，再声明允许变化的路径：

```python
from model_bench.core.config import resolve_config
from model_bench.core.config_contract import AblationSpec, validate_ablation_group

spec = AblationSpec(name="lookback", varied_paths=("dataset.lookback",))
configs = [
    resolve_config(path, contract_variation_paths=spec.varied_paths) for path in experiment_paths
]
validate_ablation_group(configs, spec)
```

先将 `AblationSpec.varied_paths` 作为受控例外传给 `resolve_config`，让 profile 锁定机制只放行已声明的语义变化；随后再对全部 resolved config 调用校验器。校验默认忽略 `experiment`、`runtime`、`artifacts` 和 `contract` 元数据；除此之外的任何差异都必须落在 `varied_paths` 中，并且声明的路径必须实际产生差异。这样可以把多个 ablation 维度组合成一个明确的声明，而不是依赖文件名或人工检查。

## 比较契约

带 `contract.enforce: true` 的 profile 固定数据、因子、预处理、标签、过滤、切分和回测语义。解析后会生成：

- `runtime.contract_digest`: 可用于判断不同模型是否使用同一评价口径；
- `runtime.config_digest`: 包含模型和运行参数的完整配置摘要。

解析器会检查 horizon 与标签列数量一致、模型 `output_dim` 与标签数量一致，以及过滤策略与参考数据开关一致。新增模型时只需继承相应 profile，并保证模型输出维度匹配，不要在模型配置里重新定义这些语义。

多 horizon 是新的日频比较基线；若确实需要单 horizon 实验，应建立名称明确的独立 profile，并在结果中记录原因。
