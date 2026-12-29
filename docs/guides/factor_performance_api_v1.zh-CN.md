[English](factor_performance_api_v1.md) | 简体中文

# 因子表现 API v1

`factor_performance/v1` 是稳定的编排契约，面向把 factor-kernel 当作信号评估和分层回测后端的外部系统。调用方应依赖这个 API，而不是透传 `run_factor_layered_backtest` 的关键字参数。

## 公共接口

```python
from factor_kernel.factors import (
    FactorEvaluationSpec,
    evaluate_factor_performance,
    summarize_factor_performance,
)

spec = FactorEvaluationSpec(
    horizon="1d",
    factor_sign=1.0,
    layers=10,
    top_k=1,
    trade_delay=1,
    preprocess={"standardize": True, "method": "cross_section_rank"},
)

result = evaluate_factor_performance(factor_df, execution_panel_df, spec)
summary = summarize_factor_performance(result)
```

`run_factor_layered_backtest` 仍作为较底层的实现保留，但它各个关键字参数不是对外的兼容边界。

## 输入表

`factor_df` 是以 `datetime, instrument` 为唯一键的长表。它必须包含
`factor_value`（或兼容别名 `value`）；`factor_id` 和 `factor_name` 可选。

`execution_panel_df` 同样以 `datetime, instrument` 唯一。它必须包含 spec 选定的目标列和切分列。没有切分列时，现有的信号 adapter 使用 `test`。`tradability_filter.enabled=true` 时，同一张表还提供执行日的可交易性标记。

## FactorEvaluationSpec

序列化后的声明包含所有会改变计算出的指标、或改变返回产物身份的选项：

| 字段 | 默认值 | 契约 |
|---|---:|---|
| `api_version` | `factor_performance/v1` | 精确的公共契约版本 |
| `horizon` | `1d` | 正整数的日频 horizon（`<天数>d`），用于预测和年化 |
| `factor_sign` | `1.0` | 有限、非零的乘数，在排名之前应用 |
| `layers` | `10` | 截面分层数，至少为 2 |
| `top_k` | `1` | 顶部 / 底部层数，在 `[1, layers]` 之间 |
| `trade_delay` | `1` | 可交易性过滤用的非负执行交易日延迟 |
| `preprocess` | `{}` | JSON 兼容的因子预处理声明 |
| `target_col` | 派生 | 执行面板的目标列；不写时解析为 `label_{horizon}` |
| `split_col` | `split` | 执行面板的切分列 |
| `model_name` | `null` | 可选的稳定模型 / 因子显示名 |
| `run_id` | `factor_run` | 写进预测产物的 run 身份 |
| `long_only` | `true` | 分层组合的报告模式 |
| `factor_metric_names` | 固定的 v1 元组 | 选用的 RankIC 指标名 |
| `layered_metric_names` | 固定的 v1 元组 | 选用的分层指标名 |
| `tradability_filter` | `{}` | JSON 兼容的执行日过滤声明 |

配置映射在构造时被拷贝并递归冻结。`to_dict()` 返回一份新的、包含默认值的 JSON 兼容声明。`fingerprint` 是规范序列化声明的
`sha256:<hex>` 摘要。完整的下游缓存键还必须包含 `factor_df` 和 `execution_panel_df` 两者的摘要；单靠 spec 指纹只能标识配置，不能标识输入数据。

默认的指标元组以 `DEFAULT_FACTOR_PERFORMANCE_METRIC_NAMES` 和
`DEFAULT_LAYERED_PERFORMANCE_METRIC_NAMES` 导出。它们由 v1 显式冻结，而不是交给后端当前的「全部指标」集合。所以后端新增指标不会改变已有的默认请求或它的指纹；调用方要用新指标，需要显式写出它的名字。改变 v1 的默认值、改变 v1 字段的含义或删除 v1 字段，都需要新的 API 版本。

## 结果契约

`evaluate_factor_performance` 返回 `FactorLayeredBacktestResult`。已有的详细产物仍然可用：

- `prediction_df`
- `rankic_df`
- `layer_returns`
- `portfolio_curve`
- `factor_metrics`
- `layered_metrics`
- `signal_stats`

公共包装还在结果上记录 `evaluation_spec` 和 `evaluation_spec_fingerprint`。`result.to_dict()` 包含这些来源信息和标量指标字典；DataFrame 仍作为显式的产物字段，不嵌入 JSON。

## 稳定的汇总名

`summarize_factor_performance(result)` 只返回标量表现指标，类型为
`dict[str, float]`。它沿用因子表现报告已有的指标命名：

- 每个 RankIC 和分层回测指标都加 `layered_` 前缀；
- 把 `/`、`.` 和空格规范成 `_`；
- 排除运行性质的 `signal_stats`。

例如 `layered_rankic_mean`、`layered_rankic_mean_1d`、
`layered_top_information_ratio` 和 `layered_spread_annualized_return`。

这条命名规则就是 v1 的汇总契约。详细 DataFrame 的结构由各自现有的校验器单独版本化。

## Qlib 原生持仓接口

`factor_portfolio/v1` 把物化好的单因子面板接到现有的公共 Qlib 日频回测契约上。执行交给 `qlib.backtest.backtest` 和
`TopkDropoutStrategy`；它不使用本地的 Python `portfolio_v1` 引擎。

```python
import os

from factor_kernel.backtest_api import (
    DailyBacktestRequest,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
)
from factor_kernel.factors import (
    FactorPortfolioEvaluationSpec,
    evaluate_factor_portfolio_performance,
    summarize_factor_portfolio_performance,
)

request = DailyBacktestRequest(
    market_data=MarketDataSpec(
        provider_uri=f"{os.environ['ALPHA_KERNEL_DATA_ROOT']}/qlib_data/cn_data",
        market="csi300",
    ),
    start_time="2022-01-01",
    end_time="2025-12-31",
    benchmark="SH000300",
    strategy=TopkDropoutStrategySpec(topk=50, n_drop=5),
    execution=DailyExecutionSpec(
        deal_price="open",
        limit_threshold=0.095,
        buy_cost_rate=0.0005,
        sell_cost_rate=0.0015,
        min_cost=5.0,
        account=100_000_000.0,
        trade_unit=100.0,
        limit_trade_mode="all_trades",
    ),
    signal_kind="factor_value",
)

portfolio_spec = FactorPortfolioEvaluationSpec(
    backtest_request=request,
    factor_sign=1.0,
    preprocess={"method": "qlib_cs_rank", "fillna": 0.0},
)
portfolio_result = evaluate_factor_portfolio_performance(factor_df, portfolio_spec)
portfolio_summary = summarize_factor_portfolio_performance(portfolio_result)
```

这个函数有意不接受 `execution_panel_df`。Qlib 从 `MarketDataSpec` 指定的 provider 构建它的 Exchange，所以停牌 / 无报价状态、复权后的执行价格和动态的市场成分，都来自回测所用的同一个行情来源。
`factor_portfolio/v1` 要求 `backend="qlib_daily_v1"` 且 `signal_kind="factor_value"`；模型预测或集成打分的请求必须使用各自的编排契约。

从 SPEC-0020 v1.1.0 起，`qlib_daily_v1` 在估值和执行卖单时按证券代码升序遍历持仓，消除 `PYTHONHASHSEED` 对这两步遍历顺序的影响。浮点数累加顺序会影响舍入。当持仓数量达到 `topk + n_drop` 时，Qlib 没有新的买入候选。若持仓在卖出边界同分，遍历顺序就可能影响卖出哪些股票。持仓变化可能使历史年化收益相差零点几个百分点。比较两个方案时，请用同一版本重跑双方。

请求显式携带稳定的市场与执行边界：

- provider URI、区域、动态市场或显式的股票列表，以及基准；
- TopkDropout 的 `topk`、`n_drop` 和风险度；
- `rebalance_every_n_days`（默认 `1`，即两个后端共有的每日轮换）：`portfolio_v1`
  只在每第 N 个有信号的交易日应用 TopkDropout 规则，其间按市价估值持仓；`qlib_daily_v1` 遇到 `1` 以外的任何值都按 fail-closed 拒绝。相位锚定在请求窗口内第一个带信号的执行交易日，所以移动 `start_time` 会移动相位；结果 manifest 把它报告为 `rebalance_anchor_date`（`qlib_daily_v1` 上为 `null`），同时报告 `qlib_reconcilable`，后者由 Qlib 后端的 fail-closed 条件推出（周期调仓或冲击模型都会让它为 `false`）。
  `qlib_reconcilable` 只表示规则对齐：Qlib 不规定相同分数的先后顺序，所以 `portfolio_v1` 的 manifest 还报告 `selection_ties`
  （`boundary_tie_days`、`first_boundary_tie_date`），统计卖出线或买入线把两个相同分数分开的调仓日数。两个后端只在 `first_boundary_tie_date` 之前逐位一致（没有这种并列时为 `null`）；`qlib_daily_v1`
  报告 `selection_ties: null`；
- 成交价、涨跌停阈值和涨跌停处理方式；
- 买卖费率、最低费用、账户规模和交易单位；
- 执行窗口和固定的一个交易日信号滞后。

两个后端都把 ScoreArtifact 限制在包含两端的 `start_time`/`end_time` 请求窗口内。组合行情加载器可能会多读之前的一个交易日，只为计算第一天的基准收益；它从不执行 `start_time` 之前的信号。

对本地的 `portfolio_v1` 后端，`signal_diagnostics_enabled` 控制可选的跨交易日信号重叠诊断。它默认是 `False`，这样公共回测 API 除非显式要求，否则不付出逐日的计算代价。解析后的值保存在请求 manifest 里；Qlib 后端不使用这个本地诊断选项。

做市场冲击建模时，`DailyExecutionSpec` 支持 `impact_model: "disabled" | "sqrt"`、`impact_coefficient`、`impact_exponent`、`adv_window` 和 `impact_max_bps`：
`DailyExecutionSpec.execution_backend` 选择 `portfolio_v1` 账户路径使用的本地实现。`pandas` 是参考实现；`numpy` 启用已覆盖的 NumPy kernel，并把实际用到的后端记在 `PortfolioBacktestResult.backend_usage` 里。没有受支持 NumPy 形态的组件会自动回落到 Pandas，所以调用方可以在同一个序列化请求下比较两条路径。

- 使用 `backend="portfolio_v1"` 时，市场冲击成本由 `execute_daily_intents()` 原生计算，两种执行实现的日频记账均保证账户现金守恒。
- 使用 `backend="qlib_daily_v1"` 时，执行交给 Qlib 原生的 `SimulatorExecutor`，它的原生执行路径没有接本项目基于 ADV 的冲击模型。在 `qlib_daily_v1` 上配置 `impact_model != "disabled"`，会在创建请求和执行时都以 `ValueError` 拒绝。


`FactorPortfolioEvaluationSpec.to_dict()` 包含完整解析后的
`DailyBacktestRequest`；序列化后的声明可以直接恢复。它的指纹覆盖因子预处理和回测请求。完整的缓存键还必须包含因子产物和 Qlib provider 数据版本的摘要。

结果是现有的 `DailyBacktestResult`：规范化的日收益、规范化的 Qlib 持仓、标量指标、解析后的 manifest，以及原始的 Qlib 指标产物。因子 spec、指纹和打分准备统计会加进 manifest。

`DailyBacktestResult.metrics["qlib_compatible_metrics"]` 除了历史上的标量指标之外，还包含显式的 Qlib 兼容指标块。对空序列或零方差序列无定义的值序列化为 `null`；不会被悄悄转换成零。
