[English](usage.md) | 简体中文

# model-bench 使用指南

本文档描述当前仓库已经实现的使用方式。
`data module` 的细节请继续参考 [data_usage.zh-CN.md](data_usage.zh-CN.md)。

## 1. 当前状态

- `packages/model-bench/src/model_bench/data/` 已可用
- `packages/model-bench/src/model_bench/training/` 已可用
- `packages/model-bench/src/model_bench/evaluation/` 已可用
- `packages/model-bench/src/model_bench/core/` 提供统一配置、运行上下文、路径管理和 stage 调度
- `packages/model-bench/src/model_bench/cli.py` 作为统一入口

当前项目逻辑结构：

- `data` 负责生成 `feature_panel.parquet` 和 `dataset.npz`
- `training` 负责消费 `dataset.npz`，输出 `checkpoint + predictions + train metrics`
- `evaluation` 负责消费 `predictions.parquet`，输出指标、回测和图像

如果评测目标是当前的 `portfolio_v1` 持仓回测，建议把数据产物理解为两套：

- 旧版通用数据产物：适合训练和轻量分析
- `portfolio_v1` 数据产物：额外保留执行字段和交易约束标记，供 holdings-based backtest 直接复用

## 2. 环境

依赖由 [uv](https://docs.astral.sh/uv/) 管理：

```bash
uv sync                     # create .venv, install runtime + dev deps from uv.lock
uv sync --extra highfreq    # add when reading the live ClickHouse tables
uv run pre-commit install
```

之后每条命令加 `uv run` 前缀，或先 `source .venv/bin/activate` 再直接运行。
本文档后续示例写作 `python -m model_bench.cli ...`；未激活 venv 时在前面补
`uv run`，`uv run model-bench ...` 是同一个入口的 console script 形式。

## 3. 配置结构

当前新实验采用三层配置，历史两层配置仍保留用于复现旧实验。

稳定默认基座：

```text
packages/model-bench/configs/defaults/
```

场景 profile：

```text
packages/model-bench/configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml
```

模型/实验配置：

```text
packages/model-bench/configs/experiment/daily_alpha158_profile_informer_h123.yaml
```

解析顺序是 `defaults -> profile -> experiment`：

- `packages/model-bench/configs/defaults/` 放可跨实验复用的数据、标签、切分、预处理、训练和评测默认值；
- `packages/model-bench/configs/profiles/` 固定一组可比较的数据与评测语义，并可声明 `contract`；
- `packages/model-bench/configs/experiment/` 选择 profile 和模型，补充设备、随机种子、输出路径及模型专属参数。

`packages/model-bench/configs/config.yaml` 仍是历史配置的基础入口。新实验不应从它手动复制参数，而应优先组合 defaults 和 profile。

## 4. 运行目录

统一 CLI 会为每次运行创建独立目录。

目录格式：

```text
artifacts.root_dir / experiment.name / <run_id>/
```

`run_id` 由时间戳和配置摘要组成，必要时再附加 `run_name`。

目录内通常包含：

- `resolved_config.yaml`
- `resolved_config.json`
- `runtime_info.json`（运行环境和入口信息）
- `runtime.contract_digest` / `runtime.config_digest`（分别标识比较语义摘要和完整配置摘要，写入 `resolved_config.yaml` / `resolved_config.json`）
- `logs/run.log`
- `manifests/*.json`
- `metrics/*.json`
- `metrics/*.parquet`
- `predictions/*.parquet`
- `checkpoints/*.pt`
- `figures/*.png`

本文档后面凡是写 `<artifacts.root_dir>` 的地方，都指所用配置里 `artifacts.root_dir` 的实际取值。
仓库内的实验配置是 `${data_root}/checkpoints`（根目录的取值见 SPEC-0001「路径根占位符」）；本机跑用自己在 `packages/model-bench/configs/local/` 下的 overlay（不入库，见 `packages/model-bench/configs/local/README.md`）。
以运行日志打印的 run 目录为准。

## 5. 配置覆盖

统一 CLI 支持 `--set` 覆盖配置。

例如：

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml \
  --stage data \
  --set data.debug_small_sample=true \
  --set data.debug_max_instruments=20
```

规则：

- 使用点路径，例如 `train.enabled=true`
- 值按 YAML 语义解析
- `true`、`false`、数字、列表都可以直接写
- 如果配置继承了 `contract.enforce: true` 的 profile，profile 锁定的语义字段不能通过 `--set` 覆盖；需要建立或选择新的 profile。详见 [packages/model-bench/configs/README.md](../../packages/model-bench/configs/README.zh-CN.md) 的「Profile 锁定边界」。

## 6. Data 使用

直接运行 data module：

```bash
python -m model_bench.data.dataset --config packages/model-bench/configs/config.yaml
```

检查数据：

```bash
python -m model_bench.data.data_check --config packages/model-bench/configs/config.yaml
```

统一入口运行 data stage：

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml \
  --stage data
```

如果目标是准备当前回测主链路更推荐的数据产物，也可以直接运行：

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_data_portfolio_v1.yaml \
  --stage data
```

data stage 的主要输出：

- `outputs.feature_panel_path`
- `outputs.feature_mapping_path`
- `outputs.dataset_path`
- `outputs.report_path`

对于 `portfolio_v1`，当前推荐输出通常是：

- `features/alpha158_csi500_portfolio_v1.parquet`
- `features/alpha158_feature_mapping_portfolio_v1.json`
- `datasets/alpha158_csi500_lookback40_portfolio_v1.npz`
- `reports/alpha158_data_check_report_portfolio_v1.txt`

data stage 现在支持两类输入源：

- `features.input_type=alpha158`：默认路径，生成 `alpha_001...alpha_158` 因子窗口，适合 `window_seq`
- `features.input_type=raw_kline`：生成原始 K 线窗口，默认通道为 `open, low, high, close, volume, amount`，适合 `raw_kline_seq`

原始 K 线配置示例：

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

说明：`raw_kline_enabled=false` 表示保留原始行情数值，不对原始 K 线通道做默认的截面去极值/标准化；数值稳定化由具体 raw 模型 wrapper 负责。

data stage 还支持两种训练数据 layout：

- `dataset.layout=single_asset`（默认）：生成 `X [N, T, F]`、`y [N, K]`，一条样本是一只股票的一个滑动窗口。
- `dataset.layout=cross_section`：生成 `X [D, S, T, F]`、`y [D, S, K]`、`valid_mask [D, S]`，一条样本是一个交易日下固定 universe 的对齐截面。无效股票 slot 用 `valid_mask=false` 屏蔽。

cross-section 数据配置示例：

```yaml
dataset:
  layout: cross_section
  lookback: 40
  drop_nan_window: true
  cross_section:
    max_stocks: null
    pad_value: 0.0
```

详细字段说明见 [data_usage.zh-CN.md](data_usage.zh-CN.md)。

## 7. Training 使用

训练通过 `train.enabled` 控制。

当前实现三个 backend（`training/pipeline.py` 分派，各自由
`training/config.py:validate_train_config` 的独立分支校验）：

| `train.backend` | 执行层 | 典型配置 |
| --- | --- | --- |
| `pytorch`（默认） | 下面描述的 `TorchTrainer` 循环 | `packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml` |
| `kronos` | Kronos 独立管线，`train.kronos` 作为不透明配置段 | `packages/model-bench/configs/experiment/daily_raw_ohlcva_kronos_1d.yaml` |
| `tabular` | estimator 基线（Ridge / 随机森林 / XGBoost / LightGBM），无 loss / optimizer / epoch 字段 | `packages/model-bench/configs/experiment/daily_alpha158_xgboost_csi500_1d.yaml`，详见 [tabular_baselines.zh-CN.md](tabular_baselines.zh-CN.md) |

三个 backend 写出同一份预测表，所以 eval 阶段不按 backend 分支。

本节其余部分（loss、`batch_mode`、adapter、trainer 约束）描述的是 `backend=pytorch` 这条路径；
`family` 字段三个 backend 都要写。

说明：

- `backend` 表示训练执行层
- `family` 表示模型输入输出契约，决定 adapter 如何接 batch 和解析输出
- `model.name` 表示具体模型实现名，不参与训练主逻辑分支

当前已实现的 loss（仅 `backend=pytorch`，见 `training/losses.py:build_loss`）：

- `mse`
- `mae`
- `huber`
- `ic`
- `ic_mse`
- `cross_entropy`（别名 `ce`），配合 `classification_seq` family

当前已实现的模型家族适配器（`training/adapters.py:build_adapter`）：

- `window_seq`
- `classification_seq`
- `raw_kline_seq`
- `multi_task`
- `cross_section`

`backend=tabular` 不走 adapter，但要求 `train.model.family=tabular`。

### 7.1 模型家族说明

`window_seq` 是因子序列模型使用的 family。它表示“单股票、单窗口、单模型前向”的时序输入方式。

- 输入：`[B, T, F]`
- 输出：`[B, K]`
- 适用模型：PatchTST、iTransformer、Informer、Autoformer、Crossformer、Vanilla Transformer、MLP baseline 等

`raw_kline_seq` 面向原始 K 线序列（默认通道为 `open, low, high, close, volume, amount`），供直接消费行情通道的时序模型使用。为兼容当前 trainer 的 batch 校验，输入仍使用三维张量 `X`，但最后一维 `C` 表示原始行情通道，而非 alpha 因子 `F`。

- 输入：`[B, T, C]`
- 输出：`[B, K]`
- 默认通道顺序：`open, low, high, close, volume, amount`
- 适用模型：Kronos 等直接消费原始 K 线通道的 Transformer 变体
- adapter 行为：只保持 trainer 契约并校验三维输入；原始行情列选择和顺序由 data stage 保证，归一化由模型 wrapper 负责

family 一览如下：


| family          | 含义                              | 典型输入                         | 典型输出                   | 当前状态 |
| --------------- | ------------------------------- | ---------------------------- | ---------------------- | ---- |
| `window_seq`    | 单股票滑动窗口时序建模                     | `[B, T, F]`                  | `[B, K]`               | 已支持  |
| `raw_kline_seq` | 单股票原始 K 线序列建模，通道为原始行情字段  | `[B, T, C]`                  | `[B, K]`               | 已支持  |
| `classification_seq` | 单股票滑动窗口序列分类，输出类别 logits | `[B, T, F]`                  | `[B, C]` logits        | 已支持 |
| `multi_task`    | 同一 backbone 同时预测多个任务/多个 horizon | `[B, T, F]`                  | `dict` 或多头张量           | 已支持 |
| `cross_section` | 显式建模多股关系，时间轴对齐                  | `[B, S, T, F]`               | `[B, S, K]` 或 `[B, S]` | 已支持 |
| `ranking`       | 直接输出截面排序分数，优化排序目标               | `[B, T, F]` 或 `[B, S, T, F]` | `score`                | 预留接口 |
| `tabular`       | `backend=tabular` 专用，不经 adapter          | 展平/末步截面                 | estimator 预测           | 已支持 |


说明：

- 这里的 `family` 是训练侧契约，不是模型仓库名
- `classification_seq` 继承 `window_seq` 的 batch 处理，但 `forward` 要求模型返回 `[B, C]` logits，
  标签按 `long` 取用，配 `loss.name=cross_entropy`
- `raw_kline_seq` 必须搭配 `features.input_type=raw_kline` 的数据产物，避免把 `alpha_*` 因子误当作行情通道
- `cross_section` 必须搭配 `dataset.layout=cross_section` 的数据产物；adapter 会根据 `valid_mask` 将有效股票 slot 展平成标准 prediction frame
- `qlib` 不是 family；如果后面接 Qlib，通常应作为 backend 或 adapter 兼容层处理
- 新 family 引入后，优先改 adapter，不要先改 trainer 主循环

模型接入方式是：

- 在 `packages/model-bench/src/model_bench/models/<model_name>/` 下实现并导出 `build_model(config)`，返回 `torch.nn.Module`
- 新模型默认配置放在 `packages/model-bench/configs/defaults/models/<model_name>.yaml`，通常继承 `sequence_regression.yaml` 或其他模型族基座，只覆盖 `train.model` 段
- 实验配置通过 `extends` 组合 profile 与模型默认值，再补实验名、设备、随机种子和 artifact 路径
- 只有输入输出契约不同于已有 family 时，才需要新增 adapter

例如 `packages/model-bench/configs/defaults/models/informer.yaml` 与 `packages/model-bench/configs/experiment/daily_alpha158_profile_informer_h123.yaml`。这样模型参数与比较口径分离，避免在每个实验文件重复声明数据、标签和切分。

`train.model.output_dim` 通常不需要在模型默认配置中显式填写：训练默认解析会根据 `labels.label_cols` 自动推导。只有需要覆盖默认行为时才显式设置，并且必须与标签列数量一致。启用 `contract.enforce: true` 时，不一致会在契约校验阶段拒绝；普通配置则由模型加载阶段校验 `model.output_dim` 与 `dataset_meta.output_dim` 一致。

一个典型训练配置需要这些字段：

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

原始 K 线 family 的配置示例：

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

完整示例见 `packages/model-bench/configs/experiment/daily_raw_ohlcva_kronos_1d.yaml`。

cross-section family 的配置示例：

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

完整示例见 `packages/model-bench/configs/experiment/daily_alpha158_cross_section_1d.yaml`。

约束：

- `loss.name=ic` 时，`window_seq` / `raw_kline_seq` / `multi_task` 必须使用 `train.batch_mode=by_datetime`；`cross_section` 的每个样本已经是日期截面，可使用 `batch_mode=sample`
- `train.primary_metric` 默认会按配置自动推断
- `backend=pytorch` 下 `train.primary_metric=ic` 不允许（trainer 最小化被监控指标）；
  `backend=tabular` 允许，只要它出现在 `train.metric.names` 里，此时 IC 只是被报告的验证指标，
  不参与 checkpoint / estimator 选择
- `train.backend` 可取 `pytorch` / `kronos` / `tabular`

### 7.2 如何新增一个模型

如果要把一个 vendored 模型接进来，通常只需要做三件事：

1. 在 `packages/model-bench/src/model_bench/models/<model_name>/` 下实现 `build_model(config)`
2. 在 `train.model` 里声明 `module_path`、`name`、`family`
3. 如果输入输出签名不等于 `window_seq` 或 `raw_kline_seq`，补一个对应 adapter

如果只是替换同 family 下的不同实现，通常不需要改 trainer。

`window_seq` 新增的 Vanilla Transformer 示例：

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

完整示例见 `packages/model-bench/configs/experiment/daily_alpha158_vanilla_transformer_1d.yaml`。

`window_seq` 的 Crossformer 示例配置见 `packages/model-bench/configs/experiment/daily_alpha158_crossformer_1d.yaml`。

### 7.3 后续 family 扩展方向

后续实现会继续扩展：

- `ranking`：输出排序分数，适合直接优化 IC / ranking loss

这些扩展仍应优先落在 adapter 和数据视图层，而不是把训练循环写成特例分支。

训练运行：

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml \
  --stage train \
  --set train.enabled=true
```

训练检查：

```bash
python -m model_bench.training.train_check --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml
```

训练输出：

- `checkpoints/best.pt`
- `checkpoints/last.pt`
- `predictions/val_predictions.parquet`
- `predictions/test_predictions.parquet`
- `metrics/train_metrics.json`
- `metrics/val_metrics.json`
- `manifests/train_stage_summary.json`
- `figures/loss_curve.png`
- `figures/validation_metrics.png`

预测表标准列：

- `datetime`
- `instrument`
- `split`
- `horizon`
- `pred`
- `target`
- `model_name`
- `run_id`

## 8. Evaluation 使用

评测通过 `eval.enabled` 控制。

当前评测默认消费训练阶段保存的预测表，不重新加载模型做推理。

如果 `eval.backtest.engine=portfolio_v1`，除了预测文件，还需要一份带执行字段的 feature panel；当前推荐直接使用 `daily_alpha158_data_portfolio_v1.yaml` 对应产物，或使用已经切换到同路径的 `daily_alpha158_patchtst_1d.yaml`。

`portfolio_v1` 在每个交易 bar 收盘盯市，并执行现金和持仓约束。`execution.execution_backend: pandas | numpy` 选择收盘盯市的实现。迁移 Model Bench 评测配置时，删除 `execution.accounting_profile` 并设置 `eval.backtest.accounting_contract_version: 1`。
字段说明见 [portfolio_backtest_v1_config_reference.zh-CN.md](../reference/portfolio_backtest_v1_config_reference.zh-CN.md)。

支持两种输入方式：

- `eval.input_run_dir`
- `eval.prediction_paths`

默认会读取：

- `valid -> predictions/val_predictions.parquet`
- `test -> predictions/test_predictions.parquet`

评测配置推荐写法：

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

`eval.metrics` 也兼容旧式列表写法，但新配置建议使用结构化字典。只有未显式设置
`eval.metrics` 的配置会采用上面的完整默认值；已经继承旧列表（如
`[mse, mae, rmse, rankic, icir]`）或只声明 RankIC 指标的配置不会自动增加 IC。
旧列表需要显式加入 `ic` 才会展开 Pearson IC 指标。由于 `eval.metrics` 属于实验契约，
这会改变 `config_digest` 和 `contract_digest`；启用契约锁的 h123 实验应新建独立的
comparison profile / comparison group，不能通过运行时 override 绕过锁定。

兼容性说明：旧列表中的 `ic` 过去会被静默忽略，现在会正式展开为
`ic_mean`、`ic_std`、`ic_ir`、`ic_positive_ratio` 和 `cumulative_ic_final`。
因此本地 overlay 若已经写过该 token，即使配置文本及 digest 不变，合并后也会新增一组
评测产物；复现实验时应记录代码版本。

当前评测会输出：

- 误差指标：`mse`、`mae`、`rmse`
- 预测能力指标：Pearson IC 的 `ic_mean`、`ic_std`、`ic_ir`、`ic_positive_ratio`、`cumulative_ic_final`，以及对应的 RankIC 指标
- 回测指标：`benchmark_*`、`top_*`、`spread_*`

ICIR 与 RankICIR 均按日度序列的 `mean / std` 计算，本仓为保持两族指标一致使用
总体标准差 `ddof=0`，且不乘 `sqrt(252)`。MASTER / Qlib 常见写法使用 pandas 默认的
样本标准差 `ddof=1`；长度为 $n$ 的同一序列，两种 IR 相差因子
`sqrt(n/(n-1))`，对账到小数点后四位时需先统一该口径。

评测运行：

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml \
  --stage eval \
  --set eval.enabled=true \
  --set eval.input_run_dir=<artifacts.root_dir>/daily_alpha158_patchtst_1d/<run_id>
```

评测检查：

```bash
python -m model_bench.evaluation.eval_check \
  --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml \
  --set eval.input_run_dir=<artifacts.root_dir>/daily_alpha158_patchtst_1d/<run_id>
```

评测输出：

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

`portfolio_v1` 的架构、机制、参数和输出变更说明见：

- [portfolio_backtest_v1.zh-CN.md](portfolio_backtest_v1.zh-CN.md)

## 9. Stage 入口

统一 CLI 支持四个 stage：

- `data`
- `train`
- `eval`
- `pipeline`

运行示例：

```bash
python -m model_bench.cli --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml --stage data
python -m model_bench.cli --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml --stage train
python -m model_bench.cli --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml --stage eval
python -m model_bench.cli --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml --stage pipeline
```

当前行为：

- `train.enabled=false` 时，train stage 直接跳过
- `eval.enabled=false` 时，eval stage 直接跳过
- `pipeline` 会顺序执行 `data -> train -> eval`
- `runtime.stage` 记录本次运行的目标 stage；默认值为 `pipeline`，CLI 的 `--stage` 会覆盖它

## 10. 推荐工作流

只验证数据：

```bash
python -m model_bench.data.dataset --config packages/model-bench/configs/config.yaml
python -m model_bench.data.data_check --config packages/model-bench/configs/config.yaml
```

训练一个模型：

```bash
python -m model_bench.cli --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml --stage train --set train.enabled=true
```

评测已有 run：

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml \
  --stage eval \
  --set eval.enabled=true \
  --set eval.input_run_dir=<artifacts.root_dir>/daily_alpha158_patchtst_1d/<run_id>
```

全流程：

```bash
python -m model_bench.cli --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml --stage pipeline
```

cross_section（`packages/model-bench/configs/experiment/daily_alpha158_cross_section_1d.yaml`）：

跑 data 模块：

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_cross_section_1d.yaml \
  --stage data
```

跑训练模块：

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_cross_section_1d.yaml \
  --stage train \
  --set train.enabled=true
```

跑评测模块（把 `<run_id>` 换成训练 run 目录名）：

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_cross_section_1d.yaml \
  --stage eval \
  --set eval.enabled=true \
  --set eval.input_run_dir=<artifacts.root_dir>/daily_alpha158_cross_section_1d/<run_id>
```

全流程：

```bash
python -m model_bench.cli \
  --config packages/model-bench/configs/experiment/daily_alpha158_cross_section_1d.yaml \
  --stage pipeline \
  --set train.enabled=true \
  --set eval.enabled=true
```

## 11. 当前约束

- `training` 实现三个 backend：`pytorch`、`kronos`、`tabular`；三者写出同一份预测表
- `evaluation` 当前消费标准化 prediction artifact，不重新推理
- 当前可用的模型 family 为 `window_seq`、`classification_seq`、`raw_kline_seq`、`multi_task` 与 `cross_section`；`backend=tabular` 另用 `family=tabular` 且不经 adapter
- `window_seq` 默认使用 `features.input_type=alpha158` 的因子窗口；`raw_kline_seq` 应使用 `features.input_type=raw_kline` 的原始 K 线窗口
- `cross_section` 应使用 `dataset.layout=cross_section` 的 masked 对齐面板
- `IC loss` 需要按日期对齐的 batch；`cross_section` 样本天然按日期对齐
- `eval` 的主要输入是 `predictions/*.parquet`

## 12. 后续实现规划

当前实现已经能支撑：

- 统一配置与统一入口
- 单股票时序模型训练
- 标准预测表输出
- 基础误差、RankIC、分层回测评测

下一步实现优先级建议如下：

1. 扩充 `training` 的 family 和 adapter
  - `raw_kline_seq` 已可配合原始 K 线 data path 使用
  - `multi_task`、`cross_section` 已支持
  - 后续再补 `ranking`
2. 扩充模型仓库
  - 将常用时序模型 vendor 到 `packages/model-bench/src/model_bench/models/`
  - `kronos` 已提供 raw K-line supervised wrapper；后续可替换为上游 tokenizer/checkpoint 接入
  - 每个模型保留独立目录和 `VENDOR.md`
3. 扩充 evaluation
  - 增加 cost-aware 回测
  - 增加分组/行业维度分析
  - 增加多 run 对比
4. 如需接入 Qlib
  - 作为 backend/adapter 层兼容，不改变训练主循环的结构

## 13. 参考

- [data_usage.zh-CN.md](data_usage.zh-CN.md)
- [tabular_baselines.zh-CN.md](tabular_baselines.zh-CN.md)
- [config_ablation.zh-CN.md](config_ablation.zh-CN.md)
- [packages/model-bench/configs/README.md](../../packages/model-bench/configs/README.zh-CN.md)：分层配置、profile 锁定和比较契约
- [portfolio_backtest_v1.zh-CN.md](portfolio_backtest_v1.zh-CN.md)
- [portfolio_backtest_v1_full_config.yaml](../reference/portfolio_backtest_v1_full_config.yaml)
- [portfolio_backtest_v1_config_reference.zh-CN.md](../reference/portfolio_backtest_v1_config_reference.zh-CN.md)
- `packages/model-bench/src/model_bench/training/train_check.py`
- `packages/model-bench/src/model_bench/evaluation/eval_check.py`
