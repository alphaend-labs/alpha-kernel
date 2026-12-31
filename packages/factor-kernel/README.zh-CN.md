[English](README.md) | 简体中文

# factor-kernel

因子计算、评估与回测共享核。为 model-bench（时序模型评测）与 AlphaLoop（LLM 因子挖掘）提供唯一真值源：

- `factor_kernel.factors` — 算子注册表 / qlib 表达式翻译器 / 原生算子 / 因子评估器（batch IC、layered）/ 因子面板与因子库工具
- `factor_kernel.portfolio` — portfolio_v1 持仓驱动回测引擎（重档，正式记分牌）
- `factor_kernel.backtest` / `metrics` / `schemas` — layered 分层回测（轻档，挖掘内环 fitness）、RankIC 族指标、artifact 校验器
- `factor_kernel.data` — qlib 会话初始化、因子库 bundle、因子面板数据层、通用 `config`/`io`
- `factor_kernel.backtest_api` — 版本化的日频回测调用契约（`DailyBacktestRequest` / `DailyBacktestResult`）
- `factor_kernel.semantics` — run 级、版本化的 `FactorEvaluationPolicy`（口径真值源，进 cache key 与 manifest）
- `factor_kernel.kernel_capabilities` — `get_kernel_capabilities()`：每个算子在各执行后端上能否执行、需要什么条件，以及 registry / source profile / 能力的内容 fingerprint（`kernel_capabilities/v1`，SPEC-0019）
- `factor_kernel.conformance` — 一致性对账与性能 harness：参考 oracle、多后端矩阵 harness、后端 adapter（生产因子模块禁止 import；原名 `factor_kernel.benchmarks`）
- `factor_kernel.config_tree` — 通用 YAML `extends` + 深合并加载器（`model_bench.core.config` 转引它）
- `factor_kernel.registry` — `field_registry.yaml`（随包分发的字段真值源）和 `operator_registry.yaml`（空的标记文件，指向 `DEFAULT_OPERATOR_REGISTRY`），经 `registry_path()` 取用
- `factor_kernel.artifact_schemas` — 因子库 artifact 的 JSON Schema（经 `schema_path()` 取用）

依赖方向单向：上层（model-bench、AlphaLoop）依赖本包；本包禁止 import 上层。

## 安装

在本仓内是 uv workspace 成员，`uv sync` 即装（editable）。

外部工程（如 AlphaLoop）按 git 子目录依赖：

```toml
[project]
dependencies = [
    "alphaend-factor-kernel @ git+https://github.com/alphaend-labs/alpha-kernel#subdirectory=packages/factor-kernel",
]
```

## Quickstart：公开数据跑一遍

[`examples/quickstart.py`](examples/quickstart.py) 只用 Qlib 公开数据，只导入 `factor_kernel.api`。它依次做四件事：算一组小因子（逐因子报告成败），按 RankIC 评价，用因子的截面排名拟合一个岭回归基线，再用 Qlib 自带的 TopkDropout 回测这个基线。

```bash
wget https://github.com/chenditc/investment_data/releases/download/2026-11-22/qlib_bin.tar.gz
echo "9a1e920e23151949cf08b93fa84341bf39f05d6dfa1fb6c085bd62a22482d878  qlib_bin.tar.gz" | sha256sum -c -
mkdir -p ~/.qlib/qlib_data/cn_data
tar -zxf qlib_bin.tar.gz -C ~/.qlib/qlib_data/cn_data --strip-components=1
uv run python packages/factor-kernel/examples/quickstart.py --provider-uri ~/.qlib/qlib_data/cn_data
```

数据用的是社区维护的 Qlib CN 镜像（[chenditc/investment_data](https://github.com/chenditc/investment_data)）。镜像每天重建，但每个日期的 release 都保留着；这里固定到 2026-11-22 这个 release，并用 GitHub 给出的 sha256 校验，这样同样的命令能复现同样的结果。把地址换成 `releases/latest/download/qlib_bin.tar.gz` 可以拿到最新数据，结果会随之变化。默认区间是 CSI300 2023-01 至 2025-12，训练段到 2024 年底。macOS 没有 `sha256sum` 时用 `shasum -a 256 -c -`。官方 Qlib CN 数据（`uv run python -m qlib.run.get_data qlib_data ...`）只到 2020-09-25，用它时要传更早的区间，例如 `--start 2018-01-01 --train-end 2019-06-30 --end 2020-06-30`。

训练只使用截至训练结束日已取得两笔收盘价的收益标签，按每只股票的实际行情日期判断。测试信号从训练结束日之后开始。

这个例子演示的是数据怎么流过 kernel，不是一个能赚钱的策略：只有五个价量因子加一个线性组合。

脚本里的每一步都有测试（`tests/test_kernel_quickstart.py`）在合成数据上跑过，并检查脚本只导入门面。

## 公共 API：`factor_kernel.api`

下游只从 `factor_kernel.api` 导入。这里导出的名字承诺兼容：不会不经弃用周期就改名或删除，契约写在各自的 SPEC 里（能力声明与门面本身见 SPEC-0019）。其余模块路径（`factor_kernel.factors`、`factors.specs`、`factors.expr`、`data`、`portfolio` 等）和所有 `_` 开头的名字都是实现细节，任何版本都可能变。

只经门面走完一轮「能力查询 → 校验 → 批量计算 → 评价和回测」，不需要 qlib 数据：

```python
import factor_kernel.api as fk

# market: long frame with datetime, instrument, open, close, volume, ...
# labels / execution_panel / benchmark_panel: built in the full test mentioned below
run_spec = fk.FactorRunSpec(
    provider_uri="unused",
    market="mine",
    start_time="2024-02-01",
    end_time="2024-03-29",
    # every runnable operator is computed in the kernel; only raw fields go to the evaluator
    history_policy="instrument_observation_continuity",
    history_start_time="2024-01-02",
)

caps = fk.get_kernel_capabilities(run_spec=run_spec)  # 1. what can run
plan = fk.build_execution_plan("RANK($close / DELAY($close, 5))").resolve(run_spec)
assert plan.runtime_status == "ready"  # 2. can this expression run

batch = fk.evaluate_factor_batch(  # 3. batch compute, one status per factor
    [fk.FactorSpec(factor_id="mom5", factor_name="mom5", expression=plan.raw_expression)],
    run_spec,
    qlib_evaluator=fk.field_frame_evaluator(market),
)
panel = batch.results[0].panel

prediction, _ = fk.build_prediction_frame_from_factor(panel, labels)  # 4. evaluate
rankic = fk.summarize_rankic(fk.compute_daily_rankic(prediction))

# request: fk.DailyBacktestRequest(..., backend=fk.PORTFOLIO_V1_BACKEND)
signal = prediction.set_index(["datetime", "instrument"])["pred"]
result = fk.run_daily_backtest(  #    backtest
    request,
    signal,
    execution_panel=execution_panel,
    benchmark_panel=benchmark_panel,
)
assert result.manifest["signal_hash"] == fk.score_hash(fk.scope_score_frame(signal, request))
```

两个日频后端在撮合前检查执行股票池在请求日期范围内（含首尾日）的买卖成交价。零价或负价会触发 `ValueError`，并提示日期、证券、字段和值。NaN 沿用各后端原有的缺失行情处理。

日频结果清单中的 `missing_deal_price` 按成交价字段记录成交价缺失且收盘价为有限正数的行数和最早日期，包括没有订单的行。从该日起，Qlib 可能改用收盘价成交，`portfolio_v1` 则跳过该报价。经 `run_portfolio_backtest_e2e` 的组合评测也拒绝零价和负价，检查所选预测周期的标的从首个预测日至最后一个延迟执行日的成交价，包括停牌行。缺失行情请用 NaN 表示。

因子结果对象上的 `stats`（单因子和批量的都算）是诊断信息（cache 命中、耗时等），键名不在兼容承诺内；判断成败只看 `status` / `error`。

完整可运行的版本就是 `tests/test_public_api_closed_loop.py`，它只导入 `factor_kernel.api`（有测试守住），从干净 venv 安装 wheel 后也能直接跑。

## 算子注册表

表达式里能写哪些算子，由随包分发的注册表决定（`factor_kernel.factors.expr.operators` 里的 `DEFAULT_OPERATOR_REGISTRY`，唯一的事实来源；包内的 `registry/operator_registry.yaml` 不列任何算子）。目前共 99 个算子：67 个 `native`，27 个 `pandas_post`（在 kernel 内做后处理），5 个 `planned`（已登记但还不能执行）。可读的全表是生成文档 [`docs/generated/operator_registry.zh-CN.md`](../../docs/generated/operator_registry.zh-CN.md)，有漂移测试守着。

注册表只回答算子本身是什么（参数个数和类型、窗口语义、缺失值语义），**不回答在你的运行条件下能不能执行**。后者要问 `get_kernel_capabilities(run_spec=...)`：同一个算子换一个 `history_policy` 或执行后端，结论可能不同。

<!-- readme-example -->
```python
import factor_kernel.api as fk

ts_mean = fk.DEFAULT_OPERATOR_REGISTRY.require("TS_MEAN")  # an unregistered name raises
assert ts_mean.argument_kinds == ("series", "window")

run_spec = fk.FactorRunSpec(
    provider_uri="unused",
    market="mine",
    start_time="2024-02-01",
    end_time="2024-03-29",
    history_policy="instrument_observation_continuity",
    history_start_time="2024-01-02",
)
caps = fk.get_kernel_capabilities(run_spec=run_spec, include_environment=False)


def runs_without_qlib(op: dict, backend: str = "numpy") -> bool:
    verdict = op["backends"][backend]
    return verdict["executable"] and not verdict["conditions"]


usable = {op["name"] for op in caps["operators"] if runs_without_qlib(op)}
assert "TS_MEAN" in usable

# Under the default history_policy, rolling operators go to the qlib expression engine,
# and the conditions say requires_qlib_expression_engine
default_caps = fk.get_kernel_capabilities(include_environment=False)
ts_mean_default = next(op for op in default_caps["operators"] if op["name"] == "TS_MEAN")
assert not runs_without_qlib(ts_mean_default)

# The capability table carries content fingerprints: any change to the registry or the capabilities changes them
assert caps["registry_fingerprint"] == fk.registry_fingerprint()
assert fk.capabilities_fingerprint_of(caps) == caps["capabilities_fingerprint"]
```

每个算子在每个后端上的结论有三部分：`executable`（能否执行）、`conditions`（执行需要满足的条件，空表示无条件）、`reason_code`（不能执行时的原因，例如 `operator_planned`）。能力表的结构和 fingerprint 规则见 SPEC-0019。

## 中性化

`neutralize_factor_matrix` 对一张宽表里的所有因子同时做逐日截面 OLS 中性化：每个交易日用当天的暴露（行业哑变量、对数市值等）拟合一次设计矩阵，返回残差。契约见 SPEC-0007。

<!-- readme-example -->
```python
import numpy as np
import pandas as pd

import factor_kernel.api as fk

rng = np.random.default_rng(0)
dates = pd.bdate_range("2024-01-02", periods=5)
instruments = [f"SH6{i:05d}" for i in range(60)]
keys = pd.MultiIndex.from_product([dates, instruments], names=["datetime", "instrument"])

# Exposure panel: one row per (datetime, instrument), each value known on that day (point-in-time)
exposures = keys.to_frame(index=False).assign(
    industry=np.tile(np.repeat(["bank", "tech", "energy"], 20), len(dates)),
    market_cap=rng.lognormal(23, 1, len(keys)),
)
# Wide factor frame: datetime, instrument, one column per factor
factors = keys.to_frame(index=False).assign(
    mom5=rng.normal(size=len(keys)),
    rev=rng.normal(size=len(keys)),
)

spec = fk.NeutralizationSpec.from_config(
    {
        "exposures": [
            {"name": "industry", "column": "industry", "kind": "categorical"},
            {"name": "size", "column": "market_cap", "kind": "continuous", "transform": "log"},
        ],
        # the defaults
        "min_observations": 30,
        "min_residual_dof": 10,
        "missing_exposure_policy": "drop",
        "insufficient_policy": "raise",
    }
)
result = fk.neutralize_factor_matrix(factors, exposures, spec=spec)

residuals = result.values  # datetime, instrument, mom5, rev
assert list(residuals.columns) == ["datetime", "instrument", "mom5", "rev"]
assert (result.row_status == "ok").all()
assert result.summary["successful_groups"] == len(dates)
assert (
    result.summary["max_abs_orthogonality_moment"] < 1e-8
)  # residuals are orthogonal to the exposures

# Content identity of the exposure slice used: record it in the manifest so a rerun can check the exposures did not change
digest = fk.exposure_panel_digest(exposures, columns=["industry", "market_cap"])
assert digest.startswith("sha256:")
```

几条容易踩的规则：

- **缺暴露的行不会回落到原始值**。`missing_exposure_policy="drop"` 时这些行的残差是 NaN（`row_status` 标出原因），`"raise"` 时直接报错。
- **样本不够的交易日**（少于 `min_observations` 行，或残差自由度低于 `min_residual_dof`）：`insufficient_policy="raise"` 报错，`"nan"` 时整天置 NaN。
- 逐日诊断（设计矩阵的秩、残差自由度、暴露对因子的 R²）在 `result.daily_diagnostics` 里。
- `exposure_panel_digest` 只哈希传进去的那些行和列，与行顺序无关。只把实际用到的切片传进去，面板里追加别的年份不会改变它。
- 中性化前后 IC 的保留率（`evaluate_neutralization_matrix`）目前不在门面里。评估门槛时看中性化后的 RankIC t 值，不要看保留率。

## 稳定因子评价接口

> 这一节的 `FactorEvaluationSpec` 等目前不在 `factor_kernel.api` 门面里，不在兼容承诺内。

外部管理系统应通过版本化 spec 调用 layered 因子评价或 Qlib 原生持仓回测，
不直接透传低层函数的零散参数：

```python
from factor_kernel.factors import (
    FactorEvaluationSpec,
    FactorPortfolioEvaluationSpec,
    evaluate_factor_performance,
    evaluate_factor_portfolio_performance,
    summarize_factor_performance,
    summarize_factor_portfolio_performance,
)

spec = FactorEvaluationSpec(layers=10, top_k=1)
result = evaluate_factor_performance(factor_df, execution_panel_df, spec)
metrics = summarize_factor_performance(result)

# DailyBacktestRequest carries provider, universe, benchmark, strategy,
# exchange costs and China-market execution assumptions.
portfolio_spec = FactorPortfolioEvaluationSpec(
    backtest_request=daily_backtest_request,
    factor_sign=1.0,
    preprocess={"method": "qlib_cs_rank"},
)
portfolio_result = evaluate_factor_portfolio_performance(factor_df, portfolio_spec)
portfolio_metrics = summarize_factor_portfolio_performance(portfolio_result)
```

spec 的完整序列化、fingerprint、输入 artifact 与指标命名契约见
[Factor performance API v1](../../docs/guides/factor_performance_api_v1.zh-CN.md)。

## 第三方来源与署名

`factor_kernel.data` 内置 WorldQuant 101 和国泰君安 191 两套公开因子（`wq101_factors`、`gtja191_factors`）。两套因子的源文件 `factor_sources/*.dos` 是 DolphinDB 写的实现，取自 [dolphindb/DolphinDBModules](https://github.com/dolphindb/DolphinDBModules)，按 Apache License 2.0 随包分发。许可证全文、对应的上游 commit 和本仓所做修改，见 [`factor_sources/THIRD_PARTY_NOTICES.md`](src/factor_kernel/data/factor_sources/THIRD_PARTY_NOTICES.md)。

公式出处：

- WQ101：Zura Kakushadze, "101 Formulaic Alphas", *Wilmott* 2016(84), 72-81, arXiv:1601.00991
- GTJA191：国泰君安证券研报《基于短周期价量特征的多因子选股体系》（2017）

这些公式仅供研究使用。AlphaEnd Labs 与 WorldQuant、国泰君安证券、DolphinDB 均无关联。
