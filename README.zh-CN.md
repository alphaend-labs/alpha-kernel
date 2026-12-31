[English](README.md) | 简体中文

# alpha-kernel

[![CI](https://github.com/alphaend-labs/alpha-kernel/actions/workflows/ci.yml/badge.svg)](https://github.com/alphaend-labs/alpha-kernel/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11-blue)](https://github.com/alphaend-labs/alpha-kernel)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**AlphaEnd alpha-kernel** 是建在 [Qlib](https://github.com/microsoft/qlib) 之上的契约层和模型评测台。它让在 A 股数据上做的因子实验和模型实验可比较、可审计、可复现，并让回测结果能和 Qlib 自己的回测对账。

它不是 Qlib 的替代品。Qlib 的数据格式、Alpha158/Alpha360 handler、表达式引擎与数据 provider、日频回测都直接使用；Qlib 的模型库和在线服务继续由 Qlib 提供，alpha-kernel 不替代它们。这里的模型由 alpha-kernel 自己的 PyTorch、tabular 和 Kronos 后端训练。alpha-kernel 补的是让结果能在不同模型、不同 run、不同机器之间比较的那部分。

## 相对 Qlib 补了什么

1. **可比性由结构保证。** profile 锁定一组对比所用的数据、标签、切分和评估；每个解析后的配置都带两个摘要：`contract_digest` 标识这些语义，`config_digest` 标识完整的运行配置；覆盖被锁定的字段会抛 `ConfigLockError`。契约本身写在 [`specs/`](specs/README.zh-CN.md) 里，由测试强制执行。见[配置分层](packages/model-bench/configs/README.zh-CN.md)。
2. **能和 Qlib 对账的回测，再加上账户需要的东西。** 同一份带版本的请求可以在两个后端上运行：Qlib 原生的日频回测，以及本地的 `portfolio_v1` 引擎。在一次固定配置的对账中（CSI300 日频、966 个交易日、Top50 Drop5、固定费用、开盘成交），选股截断处没有并列分数时，同一指标口径下的对应字段相差约 1e-15（[核对方式与适用范围](docs/decisions/0002-qlib-reconciliation-metrics.md)）。结果会标明这次请求能否与 Qlib 对账（`qlib_reconcilable`），并附带 Qlib 口径的指标。`portfolio_v1` 另外提供交易所级的 ST、停牌和涨跌停状态、可配置的交易延迟、周期调仓、平方根冲击模型，以及两种记账口径；口径属于 `contract_digest`，两种口径的结果会落进不同的对比组。见[持仓回测](docs/guides/portfolio_backtest_v1.zh-CN.md)和[因子表现 API](docs/guides/factor_performance_api_v1.zh-CN.md)。
3. **前视偏差防护按 fail-closed 设计。** 开盘价涨跌停门控（`causal_open`）、拒绝未知交易状态的 `required` 参考模式，以及把每一项可得性声明分开记录的审计记录。开盘数据在开盘时是否已经可得，目前只做记录，还没有做到按时点验证。见[配置参考](docs/reference/portfolio_backtest_v1_config_reference.zh-CN.md)。
4. **为机器写因子设计的内核。** 一份算子注册表（[99 个算子](docs/generated/operator_registry.zh-CN.md)），配一个能力查询，回答每个算子在哪个后端、什么条件下能执行；五个公开因子库统一到一种公式语言（990 条记录、958 条唯一公式），并能编译回 Qlib 表达式。下游代码只导入 [`factor_kernel.api` 门面](packages/factor-kernel/README.zh-CN.md)。
5. **以数据集目录作为数据边界。** [8 个声明的数据集](docs/generated/dataset_catalog.zh-CN.md)，各自有带类型的列、行键和时间语义；每次读取都盖上来源记录，回测可以读冻结的、物化的 parquet 库。见 [data-connector](packages/data-connector/README.zh-CN.md)。
6. **由 adapter 组装的模型评测台。** 模型族通过 adapter 接入，三个训练后端（PyTorch、表格 estimator、Kronos）写出同一种预测表，各个 stage 只通过盘上的产物通信。见[使用指南](docs/guides/usage.zh-CN.md)。

## 包

| 包 | 是什么 | import 名 |
|---|---|---|
| [`factor-kernel`](packages/factor-kernel/README.zh-CN.md) | 因子计算、评估和回测；公共 API 是 `factor_kernel.api` | `factor_kernel` |
| [`data-connector`](packages/data-connector/README.zh-CN.md) | 数据集目录及其 ClickHouse / parquet connector | `data_connector` |
| [`model-bench`](packages/model-bench/README.zh-CN.md) | 配置驱动、分阶段的模型评测台 | `model_bench` |

`factor-kernel` 和 `data-connector` 的发布名是 `alphaend-factor-kernel` 和 `alphaend-data-connector`。安装或声明依赖时用发布名，以后发布到 PyPI 也用这两个名字。import 名仍是 `factor_kernel` 和 `data_connector`。`model-bench` 只在本仓库里。

最快看到内核跑起来的方式是 [factor-kernel quickstart](packages/factor-kernel/README.zh-CN.md)，它用 Qlib 公开数据，只经公共 API 完成：算因子、RankIC、岭回归基线和一次 Qlib 回测。

## 安装

依赖用 [uv](https://docs.astral.sh/uv/) 管理。先装一次 uv：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

然后同步项目（创建 `.venv/`，按 `uv.lock` 安装运行时和开发依赖）：

```bash
uv sync
uv run pre-commit install
```

需要可选的 ClickHouse 依赖（直连上游数据仓库线上表）时：

```bash
uv sync --extra highfreq
```

## 快速开始

只靠公开数据就能跑通的入口是 [factor-kernel quickstart](packages/factor-kernel/README.zh-CN.md)。下面的 `model-bench` 命令除了 Qlib 数据目录，还需要时点参考数据（交易状态、ST 标记、原始价格和复权因子）：要么读上游数据仓库的 ClickHouse 表（在 `.env` 里写 `CH_HOST` / `CH_USERNAME` / `CH_PASSWORD`，见 `.env.example`，并执行 `uv sync --extra highfreq`），要么读用 `model-bench dataset materialize` 从这些表物化出来的 parquet 库，用 `--set reference.dataset_store=...` 指定（见[数据指南](docs/guides/data_usage.zh-CN.md)）。只用 Qlib 的数据路径（`packages/model-bench/configs/data/daily_csi300_qlib.yaml`，`trading_filter.flag_source=qlib`）两者都不需要，在公开的 Qlib 数据目录上就能跑；公开数据没有 ST 和涨跌停字段，所以在公开数据上这条路径只过滤停牌日（无成交量）和新股。

统一的配置驱动入口。配置里与机器相关的位置写成 `${data_root}/...`，不带默认根目录，所以先设置一个（或者传 `--set paths.data_root=...`，见 SPEC-0001）：

```bash
export ALPHA_KERNEL_DATA_ROOT=/path/to/your/data   # qlib_data/, features/, datasets/, ... live under it
uv run model-bench --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml --stage pipeline
```

这个实验没有打开 `train.enabled` 和 `eval.enabled`，所以在用 `--set` 打开之前，`pipeline` 只跑数据阶段。它的训练按 CUDA GPU 配置（`runtime.device=cuda:5`，开 AMP），在自己的机器上用 `--set runtime.device=...`（`cuda:0`、`mps`、`cpu`）改掉。

新的可对比实验应当由一个 profile 和一个模型默认配置组合而成：

```bash
uv run model-bench \
  --config packages/model-bench/configs/experiment/daily_alpha158_profile_informer_h123.yaml \
  --stage pipeline
```

这个实验会训练并评测，默认用 CUDA GPU（`runtime.device=cuda:0`，开 AMP）。它的 `portfolio_v1` 评测读数据阶段写出的特征面板。

profile 固定数据、标签、切分和评测语义；experiment 选择模型和运行时设置。锁定规则见 [`packages/model-bench/configs/README.zh-CN.md`](packages/model-bench/configs/README.zh-CN.md)。

只跑基础配置的数据阶段：

```bash
uv run model-bench --config packages/model-bench/configs/config.yaml --stage data
```

它不需要 GPU，但同样要读参考数据。

当前基于持仓的 `portfolio_v1` 回测流程也有一份专用的数据配置：

```bash
uv run model-bench --config packages/model-bench/configs/experiment/daily_alpha158_data_portfolio_v1.yaml --stage data
```

它在 CPU 上运行，同样要读参考数据。

## 目录结构

- `packages/model-bench/src/model_bench/`：包源码（模型评测流程）
- `packages/factor-kernel/`：共享的因子计算 / 评估 / 回测核（uv workspace 成员，AlphaLoop 也依赖它）
- `packages/data-connector/`：统一数据访问层：数据集目录（catalog）、`get_dataset()`，以及 ClickHouse 和 parquet 物化库两个 connector。参考数据经它读取；qlib 镜像有意留在 qlib session 里读。契约见 [`specs/SPEC-0008-dataset-catalog.md`](specs/SPEC-0008-dataset-catalog.md)
- `packages/model-bench/configs/defaults/`：可复用的运行时、数据、标签、切分、评测和模型默认配置
- `packages/model-bench/configs/profiles/`：锁定的对比场景
- `packages/model-bench/configs/experiment/`：具体的模型与运行时组合
- `specs/`：由 CI 强制的配置、artifact 和 stage 边界契约
- `docs/`：教程、参考说明和项目专题调查；从 [`docs/README.zh-CN.md`](docs/README.zh-CN.md) 开始
- `docs/guides/usage.md`：端到端使用说明
- `docs/guides/data_usage.md`：数据流程细节
- `docs/guides/portfolio_backtest_v1.md`：持仓回测的设计与协作说明

## 参与贡献

欢迎提 issue 和 pull request，见 [CONTRIBUTING.zh-CN.md](CONTRIBUTING.zh-CN.md)。缺陷报告需要能用合成数据或公开数据复现，提交需要按 DCO 签署。

## 许可证

[Apache License 2.0](LICENSE)。本仓库随附的第三方代码列在 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。AlphaEnd Labs 与 Microsoft 及 Qlib 项目无关联。
