[English](config_ablation.md) | 简体中文

# 配置消融计划

`AblationPlan` 是配置层的批量消融编排底座：先声明要比较的配置维度，再生成经过结构校验的 resolved config 和 manifest。计划物化本身不启动训练或回测；执行器通过 callback 接入具体 pipeline。

## 基本用法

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

写入 manifest 后，执行器回读的 `run.resolved_config_file` 是绝对路径；manifest 内的
`resolved_config` 字段仍保持相对路径，便于整体搬迁。

## 声明式计划与命令行入口

计划也可以独立写成 YAML 或 JSON 文件，适合由仓库内的实验脚本、runner 或批量实验工具生成和缓存。当前计划 schema_version 为 `1`；顶层和 dimension 的未知字段、必填字段及字段类型都会在物化前校验。计划文件中的
`base_config` 相对路径以计划文件所在目录为基准解析，不依赖当前 shell 的工作目录：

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

使用统一 CLI 物化计划：

```bash
model-bench ablation materialize plans/lookback.yaml \
  --output-dir artifacts/ablations/lookback
```

命令只负责解析、锁定并写出 `manifest.json` 与每个 run 的 resolved config；它不会隐式启动训练，
因此仓库内后续 runner 可以在检查 manifest 后再决定资源、并发和执行顺序。Python 调用方也可以直接使用
`AblationPlan.from_file(path)`。

如果目标目录已经存在不同 `plan_digest` 的 `manifest.json`，命令默认拒绝覆盖；确认要替换时显式加 `--force`。`--force` 会归档旧的 `execution.json`（文件名带旧 digest 前缀）并覆盖当前 manifest，但不会隐式删除旧的 run 目录，通常建议为不同计划使用不同输出目录。

默认 `one_factor_at_a_time` 会生成一个 baseline 和每个 dimension 的变体。需要全组合时显式设置：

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

同一个 dimension 可以绑定多个必须同步变化的路径：

```python
AblationDimension(
    name="window_batch_size",
    values=(
        {"dataset.lookback": 20, "train.batch_size": 128},
        {"dataset.lookback": 60, "train.batch_size": 512},
    ),
)
```

## 一致性规则

- 所有配置都从同一个 `base_config` 解析。
- ablation 路径会作为 `contract_variation_paths` 传给 profile lock，只有显式声明的语义字段可以变化。
- 其他字段的差异由 `validate_ablation_group` 拦截。
- `experiment`、`runtime`、`artifacts` 和 `contract` 只作为运行元数据处理，不能声明为消融维度。
- 每个 dimension 的所有值必须使用相同的路径集合；不同 dimension 不能共享路径。
- 每个消融路径必须存在于解析后的 base config；拼写错误会直接失败，不会创建未知字段。
- 与 base config 取值相同的 dimension value 会折叠到 baseline，避免重复运行。
- 每个 run 都记录完整 `config_digest`、实际 `contract_digest`，并额外记录剔除允许变化字段后的 `common_contract_digest`。

## 执行生命周期

计划物化后可以交给通用执行器；执行器通过 callback 接入具体训练、评测或回测逻辑，不绑定某一种 pipeline：

```python
from model_bench.core.ablation_executor import AblationExecutor

executor = AblationExecutor("artifacts/ablations/lookback/manifest.json")
report = executor.execute(
    lambda run: {"status": "succeeded", "metrics": evaluate(run.resolved_config)}
)
```

callback 返回值中的 `status` 只允许 `succeeded`、`skipped` 或 `failed`；返回
`failed` 时可在 `error` 字段提供错误摘要。结果中的 NumPy 标量和数组会转换为 JSON
原生值。

执行状态单独写入同目录的 `execution.json`，每个 run 持久化 `planned`、`running`、`succeeded`、`failed` 或 `skipped`、尝试次数、时间和结果摘要。默认会跳过已经成功或跳过的 run；失败 run 可以在下一次调用中继续，`fail_fast=True` 可在首个失败后停止后续项目。执行器当前串行运行；实际 pipeline 接入与结果汇总由下方的 `ablation execute` 完成，资源并发属于后续调度层。

## 接入实际训练与回测

需要把物化的计划送入仓库现有的 data/train/eval pipeline 时，使用
`ablation execute`。该命令逐个读取 run 的 `resolved_config.yaml`，构造普通
`RunContext`，调用 `pipeline` stage，并复用现有的训练、预测、因子指标和回测实现：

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

执行结果会和 manifest 放在同一目录：

- `execution.json`：每个 run 的状态、尝试次数、错误摘要和产物路径；
- `comparison.json`：保留完整的可比较指标；
- `comparison.csv`：便于 pandas/表格工具继续分析；
- `comparison.tex`：按 `--table-metric` 选择列的 booktabs LaTeX 表格。

不传 `--table-metric` 时，LaTeX 默认选取 `test` split 中已有的 IC、ICIR、RankIC、
RankICIR 与策略收益、Sharpe、信息比率和最大回撤字段；旧 run 缺少的字段会自动略过，
不会伪造。

命令默认复用已经成功或跳过的 run，只重试失败项；`--no-resume` 可显式重跑全部
run，`--fail-fast` 可在首个失败后停止后续调度。需要启用设备并发时显式传入设备池：

```bash
model-bench ablation execute artifacts/ablations/lookback/manifest.json \
  --devices cuda:1,cuda:5 \
  --max-workers 2
```

每个设备同一时间只运行一个子进程；`--max-workers` 只能和显式 `--devices` 一起使用。
设备池中的 CUDA 项是调度进程当前可见的设备编号；如果父进程已经设置
`CUDA_VISIBLE_DEVICES`，这里的 `cuda:N` 按该可见编号解释，而不是机器上的绝对物理编号。
`runtime.device: cuda:N`、`cuda` 和 `auto` 都表示 CUDA 偏好，实际会从 CUDA 池中分配一个空闲槽位；
worker 将分配槽位映射为 `CUDA_VISIBLE_DEVICES=<N>`，并在进程内使用逻辑设备 `cuda:0`。
CPU/MPS 偏好仍只匹配同类槽位。设备分配、worker 退出码和 stdout/stderr 路径会写入该 run 的结果。
父进程通过独立 worker 进程组和父进程退出信号清理子进程，并由父进程单点维护 `execution.json`，
避免多个 worker 竞争写状态。关闭调度器时会先标记为 closed、唤醒所有等待设备槽位的线程，再终止活动 worker，避免关闭过程中重新提交任务。并发执行前会检查 data-stage 的可写输出（如 dataset、feature panel、mapping 和 report）是否在多个 run 间复用同一路径；发现碰撞时直接拒绝启动，并提示先为 run 配置独立输出路径。未传 `--devices` 时保持原有的串行进程内执行。

## 产物

指定 `output_dir` 后会写出：

```text
<output_dir>/
├── manifest.json
└── runs/
    ├── <run_id>/
    │   └── resolved_config.yaml
    └── ...
```

`manifest.json` 记录计划摘要、维度定义、稳定的 `plan_digest`、每个 run 的 assignments、run id、配置摘要和状态。训练、评测、失败重试和断点续跑由 `AblationExecutor` 负责；物化 CLI 与执行器保持边界，不绑定具体训练或回测实现。

当计划提供 `output_dir` 时，物化器会自动把每个 run 的可写数据产物放到
`<output_dir>/runs/<run_id>/outputs/` 下，并保留原文件名。默认隔离
`outputs.dataset_path`、`outputs.feature_panel_path`、
`outputs.feature_mapping_path` 和 `outputs.report_path`，因此笛卡尔并发执行
不会因多个 run 共享这些路径而互相覆盖。带 `{date}` 等模板的路径由对应阶段
自行展开，不会被改写。输出路径属于 artifact metadata，不会被当作 ablation
语义差异；数据、标签、切分和模型配置仍按正常 contract 规则比较。
