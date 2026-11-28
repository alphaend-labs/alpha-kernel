[English](portfolio_backtest_v1.md) | 简体中文

# Portfolio V1 回测框架协作说明

这份文档面向当前和后续会参与本仓库协作开发、复现实验、阅读产物的同学，说明最近这轮回测框架升级带来的主要变化。

重点回答下面几个问题：

1. 这次架构上改了什么
2. 回测机制和之前相比有什么变化
3. 现在会多输出哪些产物
4. 新增了哪些关键配置参数
5. 作为合作者，使用和排查时需要注意什么

配套配置参考见：

- [portfolio_backtest_v1_full_config.yaml](../reference/portfolio_backtest_v1_full_config.yaml)
- [portfolio_backtest_v1_config_reference.zh-CN.md](../reference/portfolio_backtest_v1_config_reference.zh-CN.md)

## 1. 一句话总结

回测模块已经从原来的“轻量分层收益聚合”扩展为一套最小可用的“持仓状态驱动回测引擎”。

当前主链路已经变成：

- `prediction -> target_weights -> orders -> fills -> holdings -> account -> portfolio_curve`

同时，旧的 layered backtest 仍然保留，继续作为分层诊断视角存在。

## 2. 这次变更的边界

这次升级的目标是在不引入过多复杂度的前提下，让 benchmark 回测具备更可信的交易语义。

当前 `portfolio_v1` 的支持范围明确限制为：

- `horizon='1d'`
- `strategy_mode='long_only'`
- `construction.method in {'topk', 'topk_drop', 'stable'}`
- `construction.weighting='equal'`
- `execution.non_tradable_action='carry'`

暂时还不支持：

- `5d/10d` 多日持有引擎
- `long_short`
- 容量约束
- 更复杂的交易执行策略

## 3. 架构变动

## 3.1 回测引擎从单文件改为模块化结构

`portfolio_v1` 之前的实现集中在一个文件中，现在已经拆分为一个小的子包，便于后续扩展调仓逻辑、换手控制和成交模型。

当前结构如下：

```text
packages/factor-kernel/src/factor_kernel/portfolio/
  __init__.py
  common.py
  interface.py
  market.py
  construction.py
  execution.py
  accounting.py
  metrics.py
  engine.py
```

各模块职责：

- `market.py`
  - 执行面板准备
  - 基准收益序列计算
- `construction.py`
  - 选股
  - 目标权重生成
  - 调仓订单生成
- `execution.py`
  - 订单成交模拟
  - 停牌/涨跌停阻塞
  - 手续费与滑点扣减
- `accounting.py`
  - 持仓更新
  - 账户更新
  - 组合净值曲线构建
- `metrics.py`
  - 组合回测指标计算
- `engine.py`
  - 主循环调度

为了兼容现有引用方式，旧入口 [portfolio_backtest.py](../../packages/model-bench/src/model_bench/evaluation/portfolio_backtest.py) 仍然保留，但现在只是一个 backward-compatible wrapper。

这意味着：

- 旧代码里 `from model_bench.evaluation.portfolio_backtest import run_portfolio_backtest` 仍然可用
- 新代码如果需要继续扩展内部逻辑，建议直接在 `evaluation/portfolio/` 目录下改

## 3.2 框架内新增统一输入输出接口（收口）

为了后续切到端到端输入输出，`portfolio_v1` 现在提供了框架内统一接口：

- `portfolio/interface.py`
  - `PortfolioBacktestInput`：统一输入载体
  - `resolve_portfolio_v1_backtest_defaults`：统一默认值入口
  - `validate_portfolio_v1_eval_requirements`：统一配置校验入口
  - `build_portfolio_backtest_input`：从 eval 配置构建运行输入
  - `run_portfolio_backtest_e2e`：端到端执行入口（input -> output）

这意味着 portfolio 业务规则（默认值、校验、参数组装）已经下沉到框架内部，不再散落在外层 orchestrator 里。

## 3.3 evaluator 支持双引擎分支

当前评测入口会根据 `eval.backtest.engine` 选择：

- `layered`
- `portfolio_v1`

也就是说：

- 旧的轻量分层回测仍然可用
- 新的持仓回测已经成为独立引擎，而不是对旧引擎做局部 patch

## 3.4 数据侧接口同步升级

为了支持更真实的执行语义，Alpha158 的执行面板现在会保留更多市场字段和交易约束标记。

当前 `portfolio_v1` 依赖的执行面板至少包括：

- `datetime`
- `instrument`
- `open`
- `close`
- `volume`
- `amount`
- `is_suspended_flag`
- `is_limit_up_flag`
- `is_limit_down_flag`

当前由数据侧 `trading_filter` 生成并保留的标记通常还会包括：

- `is_st_flag`
- `is_limit_up_down_flag`

对应地，实验配置中新增了一套更适合回测的数据产物：

- `packages/model-bench/configs/experiment/daily_alpha158_data_portfolio_v1.yaml`

基础 PatchTST 配置也已经切到新的数据路径：

- `packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml`

这意味着当前协作时如果要跑 `portfolio_v1`，应优先使用带 `_portfolio_v1` 后缀的数据产物，例如：

- `alpha158_csi500_portfolio_v1.parquet`
- `alpha158_feature_mapping_portfolio_v1.json`
- `alpha158_csi500_lookback40_portfolio_v1.npz`

## 4. 机制变动

## 4.1 从“分层收益统计”变为“持仓状态驱动”

旧版 layered 回测更接近：

- 按分层统计未来收益
- 计算 `top / bottom / spread / benchmark`

新版 `portfolio_v1` 则会显式维护组合状态：

- 给定某天预测分数，生成目标权重
- 根据当前持仓和目标权重生成调仓订单
- 在执行日按交易约束模拟成交
- 扣除成本后更新现金、持仓和净值
- 用下一交易日收益更新组合价值

这使得回测结果开始真正依赖：

- 当前持仓是否延续
- 当天是否发生交易
- 成本是否足以吞掉毛超额
- 某只股票是否因为停牌/涨跌停而无法成交

## 4.2 引入了真实交易语义中的关键最小要素

当前 `portfolio_v1` 已经支持：

- `trade_delay`
- `entry_price`
- 固定 `commission_bps`
- 固定 `slippage_bps`
- 停牌阻塞
- 涨停买不进
- 跌停卖不出
- 不可交易时 `carry`
- 部分成交模型（`fill_model=partial`）

这让回测不再是“用预测值直接乘未来收益”的纸面统计，而是更接近最小可信 benchmark。

执行阶段由统一的 sell → realized cash → buy → accounting coordinator 驱动；construction
只声明订单意图、`priority` 和 `execution_sequence`，不预估卖出回款。公开审计契约包括
`OrderIntentBatch`、`PreflightResultBatch`、`FillResultBatch` 与 `ExecutionResult`，当前
`EXECUTION_SCHEMA_VERSION` 为 `1.0.0`。Pandas 与 NumPy 后端都消费同一契约和费用、
可成交性、交易单位及现金规则，只在状态适配层不同。

## 4.3 持仓会连续，而不是每天假设从零开始

当前系统已经不再假设组合每天无摩擦重建。

如果某只股票前一天已经持有，今天仍在目标组合中：

- 不会被强制“先卖再买”
- 但会按照新目标权重做再平衡

这意味着当前高换手的来源主要是：

- 目标组合每天变化
- 等权组合每天重新对齐权重

而不是简单的“所有股票每天 round-trip 一次”。

## 4.4 新增了调仓频率与换手控制

新增参数：

- `construction.method`
- `construction.rebalance_every_n_days`
- `construction.buffer`
- `construction.drop_n`
- `construction.min_trade_threshold`

语义是：

- `=1`：每个信号日都调仓，和之前保持一致
- `=2`：每两个信号日才调一次仓
- 更大整数：按更低频率调仓

当前实现中：

- 非调仓日不会生成新订单
- 非调仓日持仓直接延续
- 非调仓日 `top_turnover=0`、`trading_cost=0`
- 调仓日会先做“稳定选股”：
  - `topk`：直接持有当前前 `K` 名
  - `topk_drop`：只限制单次最多替换 `drop_n` 个持仓
  - `stable`：同时使用 `buffer + drop_n` 控制换手
  - 当前持仓若仍在 `top_k + buffer` 内，可被保护不强制卖出
  - 单次最多替换 `drop_n` 个持仓（限制大换仓）
- 下单前会做“最小交易阈值”过滤：
  - 若某只股票 `|delta_weight| < min_trade_threshold`，则该笔订单归零并标记为 `hold`

这是一种低复杂度但很有用的控换手机制，能直接降低边界抖动导致的噪声交易。

## 4.5 layered 视角被保留为诊断图，而不是被删除

虽然主回测引擎已经切到 `portfolio_v1`，但 layered 分层视角仍然非常有价值，因为它更适合回答：

- 因子排序是否有单调性
- 各层收益曲线是否分化

因此现在的行为是：

- `portfolio_v1` 负责真实化组合回测
- layered 曲线仍然会额外计算，用于可视化诊断

## 5. 输出变动

## 5.1 新增的过程产物

在 `portfolio_v1` 下，评测现在会额外输出：

- `metrics/diagnostic_metrics.json`
- `metrics/*_target_weights.parquet`
- `metrics/*_orders.parquet`
- `metrics/*_fills.parquet`
- `metrics/*_daily_holdings.parquet`
- `metrics/*_daily_account.parquet`

这些产物分别回答：

- 主回测结果为什么好/坏（`diagnostic_metrics.json`）
- 目标组合是什么
- 实际下了哪些订单
- 哪些订单成交了、哪些被阻塞了
- 每天实际持有什么
- 每天的净值、现金、收益、换手、成本是多少

它们是后续排查“结果怪不怪”的第一手依据。

当前默认补充的辅助诊断指标包括：

- `top_gross_annualized_return`
- `top_annualized_cost_drag`
- `top_fill_rate`
- `top_blocked_order_ratio`
- `top_average_invested_ratio`
- `signal_rank_score_overlap_corr_mean`
- `signal_rank_score_churn_mean`

这组指标不会替代主 benchmark 指标，但很适合解释：

- 毛收益有没有被成本吃掉
- 目标交易能否真正成交
- 不可交易约束有没有显著干扰结果
- 组合是否长期接近满仓
- 预测排序本身是否日间抖动过大

## 5.2 `portfolio_curve` 的信息量增加

现在的 `*_portfolio_curve.parquet` 除了原有的累计收益外，还包含更多组合层字段，例如：

- `gross_return`
- `top_return`
- `benchmark_return`
- `top_excess_return`
- `top_turnover`
- `signal_rank_score_overlap_corr`
- `signal_rank_score_churn`
- `trading_cost`
- `cost_drag`
- `cumulative_gross_return`
- `cumulative_top_relative_return`
- `cumulative_gross_relative_return`

这些字段让我们能够分清：

- 毛收益是否有效
- 净收益为什么恶化
- 问题来自模型、换手还是成本

## 5.3 Qlib 对账指标块

`backtest_api` 的 `DailyBacktestResult.metrics` 同样包含
`qlib_compatible_metrics` 嵌套块；因此直接序列化 API 的 `metrics` 时也不会丢失这组口径。
评估阶段仅在使用 `portfolio_v1` 时额外写出 `metrics/qlib_compatible_metrics.json`，按 split
组织结果；layered 引擎不会生成空文件。该文件按 Qlib
`risk_analysis(freq="day")` 的字段名，分别对 `return`、`bench` 和
`excess_return_with_cost` 输出 `mean`、`std`、`annualized_return`、
`information_ratio` 与 `max_drawdown`。

这个块使用 Qlib 的日频默认口径：`mode="sum"`、年化因子 `238`、`std(ddof=1)`，
并在 `metadata` 中显式记录这些约定。它是对账专用产物，不替换历史的
`top_information_ratio`、`top_max_drawdown` 等指标；后者继续保持原有历史口径。
这里的 `return` 已是扣除交易成本后的组合收益，
`excess_return_with_cost = return - bench`，不应再次扣除成本。该块只声明兼容 Qlib
默认日频实现，不声明它是任何论文表格的已证实生成口径。
当某条序列为空或标准差不可定义时，对应数值写为 `null`，不以 `0` 冒充可计算结果。

## 5.4 图表输出语义发生了变化

当前 `figures/layered_backtest.png` 已经不再是旧版那种纯 layered 图。

在 `portfolio_v1` 下，这张图现在是一个混合诊断视图：

- 第 1 张：`net / gross / universe baseline`
- 第 2 张：`relative return vs universe baseline`
- 第 3 张：`layered return curves`

这样既能看真实化组合回测结果，也不会丢掉分层单调性视角。

## 6. 新增与调整的关键参数

下面列的是合作者最需要知道的参数。

## 6.1 引擎选择

```yaml
eval:
  backtest:
    engine: portfolio_v1
    accounting_contract_version: 1
```

可选值：

- `layered`
- `portfolio_v1`

## 6.2 执行面板加载

```yaml
eval:
  load_feature_panel: true
  feature_panel_path: /path/to/feature_panel.parquet
```

说明：

- `portfolio_v1` 必须加载执行面板
- 如果没有执行面板，回测会直接报错

## 6.3 组合构建参数

```yaml
eval:
  backtest:
    construction:
      method: topk
      top_k: 30
      drop_n: 5
      rebalance_every_n_days: 1
      weighting: equal
      buffer: 0
      min_trade_threshold: 0.0
```

说明：

- `method`
  - `topk` 表示每次调仓直接持有当前前 `K` 名
  - `topk_drop` 表示每次调仓只替换当前持仓中相对较弱的 `N` 个
  - `stable` 表示同时使用 `buffer + drop_n` 做稳定换仓
- `top_k`
  - 在 `portfolio_v1` 中表示“持有股票数量”
- `drop_n`
  - 在 `method=topk_drop` / `stable` 时生效
  - 表示每次调仓最多替换多少只股票
- `rebalance_every_n_days`
  - 调仓频率控制
- `weighting`
  - 当前仅支持 `equal`
- `buffer`
  - 仅在 `method=stable` 时生效
  - 持仓保护带宽，保护“仍在 `top_k + buffer`”内的当前持仓
  - `=0` 时等价于无额外持仓保护
- `min_trade_threshold`
  - 最小调仓阈值，若 `|delta_weight|` 小于该值则不下单
  - 适合过滤微小权重扰动带来的无效交易

推荐初始值（可作为 benchmark 起点）：

- `buffer: 2~5`
- `drop_n: max(1, floor(top_k * 0.1 ~ 0.2))`
- `min_trade_threshold: 0.001 ~ 0.003`（即 10~30 bps 权重变动阈值）

重要提醒：

- `layered` 的 `eval.backtest.layered_top_k` 和 `portfolio_v1` 的 `construction.top_k` 不是同一语义
- `layered` 里的 `layered_top_k` 表示“取前几层”
- `portfolio_v1` 里的 `construction.top_k` 表示“持有前多少只股票”

## 6.4 信号稳定性惩罚

```yaml
eval:
  backtest:
    construction:
      signal_stability:
        enabled: false
        penalty_strength: 0.0
```

说明：

- `signal_rank_score_overlap_corr` 是相邻两个信号日、重叠股票上标准化排序分数的 Pearson 相关性
- `signal_rank_score_churn` 是相邻两个信号日、两期股票池并集上标准化排序分数的平均绝对变化
- `enabled=false` 时只输出诊断指标，不改变选股排序
- `enabled=true` 时，调仓前会用 `当前排序分数 - penalty_strength * max(当前排序分数 - 上期排序分数, 0)` 作为 TopK 选择分数
- `penalty_strength` 越大，越惩罚“今天突然从低位冲上来”的股票

这个开关用于处理“RankIC 高但预测不稳定，实际换手和成本过高”的情况。它不是惩罚所有日间变化，而是做一个信号层面的 hysteresis：新冲进前排的股票需要比已有高分股票更强，才会被选入 TopK；已经在前排、今天略有回落的股票不会因为回落本身再被额外扣分。它和 `stable/topk_drop` 不重复：`stable/topk_drop` 是持仓层面的换手控制，`signal_stability` 是预测排序层面的稳定性惩罚。

## 6.5 执行参数

```yaml
eval:
  backtest:
    execution:
      trade_delay: 1
      entry_price: close
      non_tradable_action: carry
      fill_model: full
      max_fill_ratio: 1.0
```

说明：

- `trade_delay`
  - 信号日到执行日之间的延迟
- `entry_price`
  - 当前支持 `open` / `close`
- `non_tradable_action`
  - 当前仅支持 `carry`
- `fill_model`
  - `full`：可交易时全额成交（默认）
  - `partial`：可交易时按比例部分成交
- `max_fill_ratio`
  - 仅在 `fill_model=partial` 时生效
  - 取值范围 `[0, 1]`，例如 `0.5` 表示每笔订单最多成交 50%

`portfolio_v1` 每个交易 bar 先按执行价重估持仓，执行后再按当日收盘价盯市。卖出受当前持仓约束，买入受实际可用现金约束。

`execution.execution_backend` 选择实现。默认 `pandas` 是参考实现，`numpy` 选择 NumPy 收盘盯市内核。两者共用日循环和成交协调器。实际盯市路径记录在 `PortfolioBacktestResult.backend_usage` 中。

迁移 Model Bench 评测配置时，删除 `execution.accounting_profile` 并设置 `eval.backtest.accounting_contract_version: 1`。等价配置共享历史显式 `qlib_daily` 的契约摘要。省略记账字段与显式 `forward_return` 的历史配置各自保留原摘要。使用原代码版本和保存的 `resolved_config.yaml` 复现历史结果。

使用 `uv run python scripts/compare_portfolio_execution_backends.py` 对比同输入、同配置的结果。

## 6.6 成本与账户参数

```yaml
eval:
  backtest:
    costs:
      commission_bps: 3.0
      slippage_bps: 2.0
    account:
      initial_cash: 1.0
```

说明：

- 当前成本模型仍然是简单固定成本模型
- 但它已经足以让 benchmark 对高换手策略变得敏感

成本可以直接置零，用于区分“模型没有 alpha”和“模型有 alpha 但被交易成本吃掉”：

```yaml
eval:
  backtest:
    costs:
      commission_bps: 0.0
      slippage_bps: 0.0
```

## 6.7 layered 诊断参数

```yaml
eval:
  backtest:
    layers: 10
```

说明：

- 在 `portfolio_v1` 下，`layers` 主要用于 layered 诊断曲线
- 不直接决定组合持仓数

## 7. 对合作者的使用建议

## 7.1 默认推荐工作流

如果目标是复现或继续做当前的 benchmark 评测，建议：

1. 优先使用 `portfolio_v1`
2. 确认 feature panel 来自 `portfolio_v1` 数据配置
3. 先看 `factor_metrics`
4. 再看 `portfolio_curve`、`daily_account`、`fills`
5. 最后看图

因为在新框架下：

- 因子指标好，不代表净超额一定好
- 净超额差，可能是成本和换手的问题

## 7.2 如果结果异常，优先检查什么

建议优先检查下面这些产物：

- `metrics/*_daily_account.parquet`
  - 看 `top_turnover`、`trading_cost`、`cost_drag`
- `metrics/*_fills.parquet`
  - 看是否存在大量 `blocked_*`
- `metrics/*_target_weights.parquet`
  - 看每天是否真的持有预期数量的股票
- `metrics/*_portfolio_curve.parquet`
  - 看 `gross` 和 `net` 是否出现明显分叉

常见现象的解释：

- `gross` 还行、`net` 很差
  - 通常说明成本太高
- `target_weights` 很稳定，但 `fills` 异常少
  - 通常说明不可交易约束在起作用
- `layered` 曲线有一定分化，但 `net_vs_baseline` 很差
  - 通常说明信号有一点，但不够覆盖换手和成本

## 7.3 以TimeBridge为例，加入RANKIC相关性和 cost=0 的回测：

```bash
model-bench \
  --config packages/model-bench/configs/experiment/daily_alpha158_timebridge_1d.yaml \
  --stage train \
  --set artifacts.root_dir=artifacts \
  --set artifacts.run_name=timebridge_train \
  --set train.enabled=true \
  --set eval.enabled=false \
  --set runtime.device=cuda:3 \
  --set outputs.dataset_path=$ALPHA_KERNEL_DATA_ROOT/datasets/alpha158_csi500_lookback40_portfolio_v1.npz
```
记录这次训练 run 目录，后续三组 eval 都复用这份预测：
```bash
TRAIN_RUN_DIR=$(ls -td artifacts/daily_alpha158_timebridge_1d/*timebridge_train* | sed -n '1p')
echo "$TRAIN_RUN_DIR"
```
### 步骤 2：baseline 回测
默认交易成本（`commission_bps=3.0`, `slippage_bps=2.0`），关闭信号稳定性惩罚：
```bash
model-bench \
  --config packages/model-bench/configs/experiment/daily_alpha158_timebridge_1d.yaml \
  --stage eval \
  --set artifacts.root_dir=artifacts \
  --set artifacts.run_name=timebridge_portfolio_baseline \
  --set eval.enabled=true \
  --set eval.input_run_dir="$TRAIN_RUN_DIR" \
  --set eval.load_feature_panel=true \
  --set eval.feature_panel_path=$ALPHA_KERNEL_DATA_ROOT/features/alpha158_csi500_portfolio_v1.parquet \
  --set eval.backtest.engine=portfolio_v1 \
  --set eval.backtest.accounting_contract_version=1 \
  --set eval.backtest.construction.method=topk \
  --set eval.backtest.construction.top_k=30 \
  --set eval.backtest.construction.signal_stability.enabled=false
```
### 步骤 3：开启信号稳定性惩罚
其余条件与 baseline 相同，打开 `signal_stability`：
```bash
model-bench \
  --config packages/model-bench/configs/experiment/daily_alpha158_timebridge_1d.yaml \
  --stage eval \
  --set artifacts.root_dir=artifacts \
  --set artifacts.run_name=timebridge_signal_stability_1p0 \
  --set eval.enabled=true \
  --set eval.input_run_dir="$TRAIN_RUN_DIR" \
  --set eval.load_feature_panel=true \
  --set eval.feature_panel_path=$ALPHA_KERNEL_DATA_ROOT/features/alpha158_csi500_portfolio_v1.parquet \
  --set eval.backtest.engine=portfolio_v1 \
  --set eval.backtest.accounting_contract_version=1 \
  --set eval.backtest.construction.method=topk \
  --set eval.backtest.construction.top_k=30 \
  --set eval.backtest.construction.signal_stability.enabled=true \
  --set eval.backtest.construction.signal_stability.penalty_strength=1.0
```
### 步骤 4：cost=0 回测
仍复用同一份训练预测，只把交易成本置零，用于判断 alpha 是否被成本吃掉：
```bash
model-bench \
  --config packages/model-bench/configs/experiment/daily_alpha158_timebridge_1d.yaml \
  --stage eval \
  --set artifacts.root_dir=artifacts \
  --set artifacts.run_name=timebridge_cost0_signal_stability_0p9 \
  --set eval.enabled=true \
  --set eval.input_run_dir="$TRAIN_RUN_DIR" \
  --set eval.load_feature_panel=true \
  --set eval.feature_panel_path=$ALPHA_KERNEL_DATA_ROOT/features/alpha158_csi500_portfolio_v1.parquet \
  --set eval.backtest.engine=portfolio_v1 \
  --set eval.backtest.accounting_contract_version=1 \
  --set eval.backtest.construction.method=topk \
  --set eval.backtest.construction.top_k=30 \
  --set eval.backtest.costs.commission_bps=0.0 \
  --set eval.backtest.costs.slippage_bps=0.0 \
  --set eval.backtest.construction.signal_stability.enabled=true \
  --set eval.backtest.construction.signal_stability.penalty_strength=0.9
```
## 7.4 当前 `benchmark_return` 的语义

当前 `portfolio_v1` 里的 `benchmark_return` 更接近：

- 执行日股票池平均 1 日收益

它更像一个 `universe baseline`，而不是严格意义上的指数 benchmark。

这意味着：

- 当前相对收益主要是在和“可交易股票池平均收益”比
- 如果后续需要和指数或外部基准对比，需要再引入更明确的 benchmark 定义

## 8. 与旧工作流的兼容性

当前兼容性情况如下：

- 旧的 layered backtest 仍可继续使用
- 旧的 `portfolio_backtest` import 路径仍然可用
- 新的 `run_portfolio_backtest_e2e` 可作为统一框架入口（推荐新扩展用）
- 旧实验如果想直接切到新回测，通常不一定需要重新训练
- 但需要准备新的 `portfolio_v1` feature panel，保证执行字段完整

换句话说：

- 训练产物可以复用
- 执行面板不能再只保留纯因子字段

## 9. 当前最值得关注的已知问题

作为协作者，当前需要特别注意三个问题：

1. `portfolio_v1` 目前仍然是 `1d long_only topk/topk_drop/stable equal-weight` 的最小版本
2. `construction.top_k` 与 old layered 的 `top_k` 语义不同
3. `buffer/drop_n/min_trade_threshold` 会显著改变换手与成本，对结果解释要和旧版本分开看

这三个点如果忽略，最容易导致：

- 结果看起来“突然变差”
- 但其实是配置语义和交易成本共同改变了

## 10. 推荐后续演进方向

在当前架构上，后续最自然的演进顺序是：

1. 继续补“交易执行真实度”
   - 流动性驱动的部分成交（当前仅支持固定比例部分成交）
   - 容量约束（ADV participation）
   - 更细成本项（印花税/过户费等）
2. 明确 `baseline / benchmark / universe` 语义
3. 把组合指标和执行指标进一步分层输出
4. 再考虑多日持有、滚动子组合等更复杂能力

这也是目前最适合 benchmark 主链路的复杂度控制方式。

## 11. L2 NumPy 引擎与现金硬约束升级说明

在一次联合修复中，回测引擎完成了两个维度的升级：

### 11.1 L2 NumPy 状态向量化
- **一致性**：保持选股、打分排名、涨跌停阻断与基准收益计算逻辑与主线 100% 对齐。

### 11.2 现金硬约束与结算规则对齐
- **消除负现金**：旧版实现中，交易手续费或未成交卖单产生的资金缺口会由负现金垫付（实际投资比例有时达 100.3%）；新版通过统一的 `ExecutionCoordinator`，买单预算严格限制于 `cash_after_sells` 内，彻底杜绝负现金。
- **买单预算与标签规范**：
  - 买单手数取整造成的微量资金未用尽，标记为正常的 `filled`，只有真正因可用资金不足导致少买时才标记为 `cash_limited_partial`；
  - 浮点粉尘持仓（$\le 10^{-12}$）不再错误触发 `position_limited`。
- **存量基准影响声明**：
  由于现金流规则从“允许穿透透支”变为“物理可用现金硬约束”，在全市场 / CSI300 真实数据且包含手续费的场景下，存量策略年化收益会有约 $\pm 0.3\,\text{pp}$ 的合理漂移。该差异并非模型信号变化，而是资金真实性约束带来的正常对齐。
