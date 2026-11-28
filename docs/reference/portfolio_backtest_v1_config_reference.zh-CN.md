[English](portfolio_backtest_v1_config_reference.md) | 简体中文

# Portfolio V1 配置参考

这份文档配套 [portfolio_backtest_v1_full_config.yaml](portfolio_backtest_v1_full_config.yaml) 使用。

建议分工方式：

- 想直接抄配置时，优先看 YAML
- 想确认某个参数当前是否真的生效、支持哪些取值时，优先看这份 MD

## 1. 推荐使用方式

推荐在实验配置里保留下面几层：

- `eval.load_feature_panel`
- `eval.feature_panel_path`
- `eval.metrics`
- `eval.backtest`
- `eval.plots`

其中：

- `portfolio_v1` 真正依赖的是 `feature_panel + backtest`
- `metrics` 和 `plots` 负责决定输出哪些标量和图

## 2. 参数总览

| 参数路径 | 作用 | 当前推荐/支持取值 | 备注 |
| --- | --- | --- | --- |
| `eval.enabled` | 是否执行评测阶段 | `true` / `false` | 总开关 |
| `eval.input_run_dir` | 从已有 run 目录读取预测结果 | `null` 或绝对路径 | 可选 |
| `eval.prediction_paths` | 显式指定预测文件路径 | `{}` 或 split->path 映射 | 可选 |
| `eval.prediction_splits` | 要评测的 split 列表 | `[valid, test]` | 不能为空 |
| `eval.load_feature_panel` | 是否加载执行面板 | `true` / `false` | `portfolio_v1` 必须为 `true` |
| `eval.feature_panel_path` | 执行面板路径 | 绝对路径 | 可从 `outputs.feature_panel_path` 继承 |
| `eval.horizons` | horizon 过滤 | `null`、`[1d]`、`[1d, 5d]` | `portfolio_v1` 实际只支持 `1d` |
| `eval.metrics.error` | 误差指标 | `mse` `mae` `rmse` | 推荐使用结构化写法 |
| `eval.metrics.factor` | 预测能力指标 | `ic_mean` `ic_std` `ic_ir` `ic_positive_ratio` `cumulative_ic_final` `rankic_mean` `rankic_std` `rankic_ir` `rankic_positive_ratio` `cumulative_rankic_final` | 旧字段 `icir` 继续归一化为 `rankic_ir` |
| `eval.metrics.backtest` | 回测标量指标 | 见下节 | 支持子集选择 |
| `eval.backtest.enabled` | 是否执行回测 | `true` / `false` | 回测开关 |
| `eval.backtest.engine` | 回测引擎 | `portfolio_v1`、`layered` | 推荐优先用 `portfolio_v1` |
| `eval.backtest.layers` | 分层数量 | 正整数，常见 `10` | 在 `portfolio_v1` 下用于 layered 诊断图 |
| `eval.backtest.layered_top_k` | layered 引擎的 top 层数 | `1..layers` | 与 `construction.top_k` 语义不同；旧字段 `eval.backtest.top_k` 仅保留兼容 |
| `eval.backtest.horizon` | 回测 horizon | `1d` | `portfolio_v1` 当前只支持 `1d` |
| `eval.backtest.long_only` | layered 引擎的做多开关 | `true` | `portfolio_v1` 下基本忽略 |
| `eval.backtest.strategy_mode` | 持仓引擎策略模式 | `long_only` | 当前只支持这一种 |
| `eval.backtest.construction.method` | 组合构建方法 | `topk`、`topk_drop`、`stable`、`qlib_topk_drop` | 真实化回测推荐从 `topk_drop` 或 `stable` 开始；`qlib_topk_drop` 复刻 Qlib `TopkDropoutStrategy` 的选股淘汰顺序 |
| `eval.backtest.construction.top_k` | 持仓股票数量 | 正整数 | `portfolio_v1` 核心参数 |
| `eval.backtest.construction.drop_n` | 单次最多替换数量 | 正整数且 `<= top_k` | `topk_drop` / `stable` 生效；若省略，当前默认回退到 `construction.top_k` |
| `eval.backtest.construction.rebalance_every_n_days` | 调仓频率 | 正整数 | `1` 等价于逐日调仓 |
| `eval.backtest.construction.weighting` | 权重分配方式 | `equal` | 当前只支持等权 |
| `eval.backtest.construction.buffer` | 持仓保护带 | 非负整数 | 仅 `stable` 生效 |
| `eval.backtest.construction.min_trade_threshold` | 最小调仓阈值 | 非负数 | 小权重扰动过滤 |
| `eval.backtest.construction.risk_degree` | 买入可用现金比例 | `[0, 1]`，默认 `1.0` | 每个调仓日卖出后的现金乘以该比例再分给买单；Qlib 常用 `0.95` |
| `eval.backtest.construction.drop_st` | 选股前剔除 ST 标的 | `true` / `false`，默认 `false` | 依赖执行面板的 `is_st_flag` |
| `eval.backtest.construction.signal_stability.enabled` | 信号稳定性惩罚开关 | `true` / `false`，默认 `false` | 预测排序层面的 hysteresis，压换手；与持仓层面的 `stable/topk_drop` 不重复，见 `portfolio_backtest_v1.md` |
| `eval.backtest.construction.signal_stability.penalty_strength` | 惩罚强度 | 非负数，默认 `0.0` | 仅 `enabled=true` 时生效 |
| `eval.backtest.construction.tie_break` | 因子打分并列时的平局打破规则 | `instrument_asc`、`none` | 推荐使用 `instrument_asc` 保障跨环境完全确定性排序 |
| `eval.backtest.construction.signal_diagnostics.enabled` | 是否计算并输出信号诊断指标 | `true` / `false` | e2e 评测（`interface.py`）默认 `true`；生产 API 的独立请求字段 `signal_diagnostics_enabled` 默认 `false` |
| `eval.backtest.accounting_contract_version` | 账户契约版本 | 必须为整数 `1` | Model Bench 评测的契约标记。等价配置沿用历史显式 `qlib_daily` 的契约摘要。 |
| `eval.backtest.execution.execution_backend` | 收盘盯市实现 | `pandas`（默认）、`numpy` | 用于计算每日收盘持仓市值。实际盯市路径记在 `backend_usage` 中。该字段从 `contract_digest` 和 profile lock 排除。 |
| `eval.backtest.execution.trade_delay` | 交易延迟 | 非负整数 | 常见 `1` |
| `eval.backtest.execution.entry_price` | 执行价 | `open`、`close` | 决定当日成交价。持仓在同一 bar 收盘盯市。 |
| `eval.backtest.execution.non_tradable_action` | 不可交易时的处理方式 | `carry`（默认）、`rebalance_carry` | `carry`：被阻断的订单单独跳过、原持仓顺延；`rebalance_carry`：当日任一订单被阻断即取消整次调仓 |
| `eval.backtest.execution.limit_trade_mode` | 涨跌停阻断口径 | `directional`（默认）、`all_trades` | `directional`：涨停只拦买、跌停只拦卖；`all_trades`：涨跌停当日买卖都拦 |
| `eval.backtest.execution.limit_gate_mode` | 涨跌停门控的观察字段 | `legacy_close`（默认）、`causal_open` | `legacy_close` 用执行日日线 `close_raw` 判定，保留历史对账基线；`causal_open` 只用 `open_raw` 与 `high_limit/low_limit` 判定开盘门控，强制 `entry_price=open` 与 `reference_mode=required`，且仅 `portfolio_v1` 支持。eval 默认值解析会先去除模式名首尾空白并转为小写，参考读取与执行使用同一规范值；同义拼写的 `contract_digest` 相同。两种模式都不改变 `limit_trade_mode` 的方向假设 |
| `eval.backtest.execution.fill_model` | 成交模型 | `full`、`partial` | `partial` 用于比例成交 |
| `eval.backtest.execution.max_fill_ratio` | 单笔最大成交比例 | `[0, 1]` | 仅 `partial` 生效 |
| `eval.backtest.execution.trade_unit` | 交易单位（按手取整） | `null`（默认，不取整）或正数 | A 股常见 `100` 股；配合复权因子换算 |
| `eval.backtest.execution.missing_return_policy` | 持仓缺行情时的处理 | `raise`（默认）、`zero` | `raise` 直接报错并列出样例标的；`zero` 按零收益处理，需在 `diagnostic_metrics` 里检查缺失次数 |
| `eval.backtest.execution.impact_model` | 冲击成本模型 | `disabled`（默认）、`sqrt` | ADV 口径的平方根冲击，详见 `portfolio_impact_capacity.md` |
| `eval.backtest.execution.impact_coefficient` | 冲击系数 | 非负数，默认 `0.0` | 仅 `impact_model=sqrt` 生效 |
| `eval.backtest.execution.impact_exponent` | 冲击指数 | 正数，默认 `0.5` | `0.5` 即平方根律 |
| `eval.backtest.execution.adv_window` | ADV 回看窗口 | 正整数，默认 `20` | 启用冲击模型时，执行面板需在首个执行日前有足够的历史 |
| `eval.backtest.execution.impact_max_bps` | 冲击成本上限 | `null`（默认，不封顶）或非负数 | 单位 bps；默认不封顶 |
| `eval.backtest.costs.commission_bps` | 手续费 | 非负数 | 单位 bps |
| `eval.backtest.costs.cost_mode` | 费用模式 | `legacy`（默认）或 `separate_slippage` | 新模式仅限 portfolio_v1，最低费只约束基础费 |
| `eval.backtest.costs.slippage_bps` | 滑点 | 非负数 | 单位 bps。separate_slippage 默认 0，legacy 默认 2。legacy 下配置任一单边费率时，显式非零滑点会报错。 |
| `eval.backtest.costs.buy_cost_bps` / `sell_cost_bps` | 分方向费率 | `null`（默认）或非负数 | legacy模式设置后该方向改用此费率，替代 `commission_bps + slippage_bps`；只设一边时另一边仍用对称口径。separate_slippage模式将其视为基础费，独立滑点另加。用于复刻 Qlib 的买卖不对称费率（如买 5 / 卖 15 bps） |
| `eval.backtest.costs.min_cost` | 单笔最低费用 | 非负数，默认 `0.0` | legacy 约束基础费与滑点合计，separate_slippage 仅约束基础费；与 `account.initial_cash` 同一货币尺度；归一化资金 `1.0` 下设置人民币最低 5 元没有意义 |
| `eval.backtest.account.initial_cash` | 初始资金/NAV | 正数，常见 `1.0` | 主要是记账尺度 |
| `eval.plots.enabled` | 是否输出图 | `true` / `false` | 图表总开关 |
| `eval.plots.save_rankic_curve` | 是否输出 RankIC 曲线 | `true` / `false` | |
| `eval.plots.save_layered_backtest` | 是否输出 layered / portfolio 诊断图 | `true` / `false` | |
| `eval.plots.save_error_plot` | 是否输出误差图 | `true` / `false` | |

### 2.1 IC / RankIC 口径

- IC 是每个交易日、每个 horizon 上 `pred` 与 `target` 的横截面 Pearson 相关系数。
- RankIC 为同一横截面上的 Spearman 相关系数，并列值使用平均排名。
- 两者都只使用 `pred` 和 `target` 同时为有限值的样本；有效样本少于 2 或某一侧为常数的截面不进入时序汇总。
- `ic_ir` / `rankic_ir` 定义为日度相关系数的 `mean / std`，`std` 使用 `ddof=0`，不乘 `sqrt(252)` 年化。
- MASTER / Qlib 常见实现使用 pandas 默认 `ddof=1`；同一条长度为 $n$ 的日度序列，
  本仓的 `ddof=0` IR 是其 `sqrt(n/(n-1))` 倍。该差异通常很小，但精确对账前必须统一。
- 日度明细分别保存为 `metrics/<split>_ic.parquet` 和 `metrics/<split>_rankic.parquet`。
- 新配置建议显式使用 `ic_ir` 或 `rankic_ir`；旧列表配置中的 `icir` 仍指 RankICIR，以保持历史实验可复现。
- 未显式设置 `eval.metrics` 时，默认同时产出 IC 与 RankIC；显式旧列表或结构化列表只产出
  已声明的指标族。旧列表加入 `ic` 会改变配置/契约 digest；已锁定的 h123 实验应为 IC
  对比新建独立 comparison profile，而不是用 override 修改锁定字段。

## 2.2 日级参考状态与涨跌停口径（Python API）

公开 Qlib 日线字段不包含完整的交易状态。需要复现交易所状态时，`portfolio_v1` 可以在 `run_daily_backtest(..., reference_panel=...)` 或 `run_portfolio_backtest(..., reference_frame=...)` 传入按 `(datetime, instrument)` 唯一的参考面板。参考面板可使用 `trade_date/wind_code` 作为 `datetime/instrument` 的列名别名；代码值仅去除首尾空白，不自动转换代码格式。两侧须使用相同代码体系：接入 Qlib 执行面板时使用 `SH600000` 等格式，`600000.SH` 不会自动匹配；自定义执行面板也可使用双方一致的自定义代码。价格限制字段必须与 `close_raw` 使用同一原始价格口径，不能拿复权后的 `close` 直接比较。

- `paused=true` 或 `has_bar=false` 会阻断执行；`is_st` 进入状态标志；`limit_exempt=true` 会抑制涨跌停判断。
- `high_limit/low_limit` 与 `close_raw` 使用有限正数且 `high_limit >= low_limit` 时共同计算涨跌停，并覆盖旧面板中的涨跌停标志；停牌或豁免行无需这些价格字段。
- `reference_mode=required` 要求 `paused/has_bar/is_st/limit_exempt` 均为可识别的布尔值，活动行必须提供完整有效的 `high_limit/low_limit/close_raw`；已有涨跌停标志不能替代这些参考字段。状态支持布尔、数值 0/1、字符串 true/false、t/f、yes/no、y/n、1/0；空值或非法编码直接报错。
- `reference_mode=optional` 允许部分参考输入：缺失行或字段保留既有执行标志，有效的完整价格组替换旧涨跌停标志；已知停牌或豁免状态优先生效。清除既有停牌需要明确的 `paused=false` 和 `has_bar=true`。显式参考面板缺失的字段不会从执行面板同名旧列借用；`close_raw` 允许作为执行面板提供的原始收盘观察值，并在 manifest 中标记来源。
- `reference_mode=legacy` 在没有参考输入时保留旧执行标志，适合历史基线重放；传入参考面板或内联参考列后仍应用参考字段，结果不再标记为可直接与原生 Qlib 对账。
- `reference_min_match_ratio` 只在 `required` 模式检查匹配率。`causal_open` 还要求该值精确为 `1.0`，并在 `DailyExecutionSpec`、eval 配置校验、参考面板准备和 portfolio 引擎入口 fail-closed；这不会改变其余 `required` 模式的阈值语义。显式参考面板在 `optional/legacy` 模式下匹配率为 0 或低于该阈值时，仍按缺失输入回退，不额外告警或报错；调用方应检查 manifest 的 `matched_rows/matched_ratio/missing_rows`，区分未匹配行与已匹配行的字段缺失。
- 结果 manifest 记录来源、覆盖率、派生标志、按行去重的 `unknown_status_rows/unknown_limit_rows/fallback_rows`，并在 `coverage` 中逐字段记录 source、missing、invalid 与 fallback 行数；参考输入不完整时，公共 manifest 的 `capability_gaps` 会明确记录回退。
- 显式参考面板在所有模式下独占状态和限价字段来源；不借用执行面板中的同名列。只有参考面板完全没有 `close_raw` 列时，才允许执行面板的 `close_raw/raw_close` 作为原始行情观察值；参考列存在但单元格为空或无效时不逐格补齐，也不借用复权 `close` 或 `reference_close`。调用方负责确保原始观察值与参考限价口径一致，清单的 `price_basis=raw` 是输入契约声明，不是官方数据对账证明。
- `coverage` 列出所有支持字段（包括缺失列），保留 `non_null_rows/coverage_ratio`，追加 `valid_rows/missing_rows/invalid_rows/required_rows/fallback_rows` 和 `source`。字段回退数只统计执行所需但缺失或无效的值；停牌/豁免行无需限价，`pre_close/adj_factor` 目前不参与门控，缺失时不计为执行回退。行级 `fallback_rows` 仍为“任一必需状态未知或所需价格组无效”的去重行数，不表示整行数据都回退。`flag_fallback_rows` 分别记录保留旧执行标志（不存在时使用旧默认值）的行数，与未知字段行数区分。`field_sources` 标注 `reference_frame/inline_execution_panel/execution_panel` 或 `null`；顶层 `source` 仅描述参考源，执行面板元数据另存 `execution_panel_source`。
- 原生 `qlib_daily_v1` 不消费参考面板，任何模式传入 `reference_panel` 都会报错。`run_backend_comparison` 也不能将显式参考输入静默传给原生后端。

| Python API 参数 | 取值与作用 |
| --- | --- |
| `DailyExecutionSpec.reference_mode` / `run_portfolio_backtest(reference_mode=...)` | `legacy`（默认）、`optional`、`required` |
| `DailyExecutionSpec.reference_min_match_ratio` / `run_portfolio_backtest(reference_min_match_ratio=...)` | `legacy_close` 为 `[0, 1]`，`causal_open` 必须为 `1.0`，默认 `1.0`；`required` 检查行匹配覆盖率，降低阈值仍不能绕过逐行严格校验 |
| `run_daily_backtest(reference_panel=...)` / `run_portfolio_backtest(reference_frame=...)` | 按日、标的连接的参考 DataFrame，或在执行面板内提供同名参考列 |

`DailyBacktestRequest.to_dict()` 及结果的 `resolved_request.execution` 新增 `reference_mode` 和 `reference_min_match_ratio`，默认值 `legacy`、`1.0` 也会输出，包括未使用参考功能的请求。`backtest_request/v1` 版本保持不变；下游若对完整请求序列化内容取哈希，升级后指纹会变化，须按实际策略更新缓存或去重基线。

### 独立参考源与 eval YAML

`eval.backtest.execution.reference_mode/reference_min_match_ratio` 经默认解析、校验、typed input 与 e2e 调用传入执行器；`required` 无独立或内联参考输入、覆盖不足或必需字段未知时拒绝执行。`optional/legacy` 的缺行回退保持不变。缺少文件、哈希不符或数据源访问失败属于加载错误，不伪装成缺行回退。

```yaml
eval:
  backtest:
    engine: portfolio_v1
    accounting_contract_version: 1
    execution:
      reference_mode: required
      reference_min_match_ratio: 1.0
    reference:
      path: snapshots/daily_reference.parquet
      # sha256: <64-hex file content digest; required when contract.enforce=true>
      price_basis: raw
      version: vendor-snapshot-label
```

独立文件支持 parquet/CSV，以及 canonical `datetime/instrument` 或 `trade_date/wind_code` 列名。日期支持 ISO 字符串及 `YYYYMMDD` 日历标签（包括 CSV 推断出的整数）；不接受数值 epoch 时间戳，非法日期在加载时拒绝。源侧进行代码格式转换和已有历史别名解析；不修改执行面板的股票代码。北交所等历史映射可显式配置 `instrument_code_map_path`。没有显式映射配置的文件读取不会因为全局 ClickHouse 配置而访问网络。所有相对路径按当前入口配置文件（runtime.config_path）所在目录解析，包括继承的相对路径。

未配置 `eval.backtest.reference` 或显式设为 `null` 时保留原有内联/legacy 行为；`reference: {}` 才启用独立读取并继承顶层 `reference` 中适用的数据源与映射设置。只继承读取器字段，不传入数据阶段的 `enabled/columns/join_*`。局部来源设置覆盖继承来源：显式文件不继承物化库或线上连接；显式 ClickHouse/highfreq 来源清除继承的物化库（`clickhouse: {}` 也表示切换并复用已有连接设置）；显式物化库清除冲突的继承来源。文件默认不自动加载线上代码映射，显式局部启用除外。布尔覆盖保留 `false`；清除继承值用 `null` 时，必需布尔字段仍须满足布尔类型约束。最终有效设置保存在 `eval_resolved_config.json`。

在 `contract.enforce=true` 的比较中，独立文件必须声明 `sha256`；使用代码映射文件时必须同时声明 `instrument_code_map_sha256`。两个摘要都对实际读取并解析的同一份字节校验，不匹配拒绝执行。文件参考不能在强制契约下启用未锁定的自动映射源；可提供带摘要的映射文件或直接声明可完整 JSON 序列化的映射记录；强制契约不接受 DataFrame 等只会产生截断文本身份的运行时对象。只有声明了内容摘要的 eval 文件路径才不参与 `runtime.contract_digest`，并允许在锁定 profile 中移动路径；内容摘要变化仍改变分组且受 profile 锁定。未锁定内容的非强制契约文件仍保留路径敏感性。顶层数据阶段 `reference` 的既有路径契约保持原样：即使带摘要，全局路径迁移仍可能改变指纹或被 profile 拒绝；需迁移时可在 eval 段覆盖路径。

显式 `eval.backtest.reference: null` 与省略虽然都不启用读取器，仍保留各自的历史契约表示；不据运行行为相同断言指纹相同。

共享默认 YAML 不显式写入 `legacy/1.0/null` 三项无操作参考默认值，运行时仍使用这些默认值；未启用独立参考的历史实验比较指纹保持稳定。这与上述 `DailyBacktestRequest` 完整序列化指纹的变化是两个不同边界。

也可用 `reference: {dataset_store: /path/to/frozen/reference, load_instrument_code_map: false}` 读取 data-connector 物化目录；需要 `reference_status/v1/data.parquet`、`daily_bar/v1/data.parquet`、`adjustment_factor/v1/data.parquet`。默认启用历史代码映射时还需要相应 `instrument_code_map` 数据集；关闭映射不适用于依赖历史别名的面板。数据集戳及目录版本由 ParquetConnector 校验，缺少文件不会回退至线上。探索性线上读取可配置 `reference.highfreq_config_path` 或 `reference.clickhouse`，凭据使用现有环境配置。文件 `path` 与数据集源互斥。

当实际消费 `highfreq_config_path` 时，强制契约还要求 `highfreq_connection_sha256`。它不是 YAML 文件字节摘要，而是 `clickhouse-source/v1` 定义的最终有效连接设置摘要：先解析整个 `extends` 链，再合并局部 `reference.clickhouse`，归一化 host、port、database 和查询 settings（含连接器默认值），使用排序、紧凑 JSON 的 SHA-256。认证字段和凭据环境值不参与身份；凭据权限或线上表内容改变仍需另行审计。物化库优先、未消费连接文件时不要求该摘要。

可在绑定摘要前计算一次（传入与实际读取相同的连接覆盖）：

```python
from model_bench.data.connector import highfreq_connection_sha256, resolve_clickhouse_config

source = {"reference": {"highfreq_config_path": "packages/model-bench/configs/highfreq.yaml"}}
pin = highfreq_connection_sha256(resolve_clickhouse_config(source))
# write pin into eval.backtest.reference.highfreq_connection_sha256, then freeze the profile.
```

运行期对连接器将使用的同一个已解析设置对象校验，不匹配在查询前拒绝；父 YAML 中被消费的源设置改变同样会被发现。带该摘要的 eval 连接配置路径可迁移；它绑定连接选择，不代表锁定跨表数据快照。单个参考文件/映射文件的字节校验也不提供跨文件原子一致性。

ablation 的共同契约先解析完整参考设置，再剔除声明的语义维度，不会通过删除局部路径重新继承另一个源。只移动已钉摘要的文件位置不会改变内容契约；若要替换参考内容，应将摘要声明为维度（通常与路径放在同一个耦合维度）。完整配置的路径/摘要合法性校验仍然执行，内联映射在强制契约下须为非空记录序列，每条有非空 `vendor_code` 和 `instrument` 字符串。

Python 公共接口可通过应用层适配器接入同样的读取器：

```python
from model_bench.data.execution_reference import make_reference_panel_loader
from factor_kernel.backtest_api import run_daily_backtest

loader = make_reference_panel_loader({"reference": {"dataset_store": "/path/to/frozen/reference"}})
result = run_daily_backtest(request, scores, reference_panel_loader=loader)
```

默认 `reference_scope="reference"` 保留直接读取器约定：只消费顶层 `config.reference` 的读取设置，忽略 eval 段；该段不能混入数据阶段的 `enabled/columns/join_*`。传入完整应用配置时，显式使用 `make_reference_panel_loader(resolved_config, reference_scope="eval")` 或 `load_execution_reference(panel, resolved_config, reference_scope="eval")`；它与 eval 流水线共享继承及身份校验，eval 段必须用映射 opt-in，缺失或 null 不会隐式回落至顶层读取。工厂创建后固定配置副本，后续调用方修改配置不会更换其参考源。

`reference_panel` 和 `reference_panel_loader` 互斥，原生 `qlib_daily_v1` 拒绝两者。读取器接收实际执行面板，包含 Qlib 加载的历史/ADV 预热行；这些行同样进入覆盖分母。数据源不定义股票池、不删除执行行；仅 bar 或 factor 存在不算状态行匹配。

公共结果 `manifest.reference` 与 eval 的 `metrics/<split>_reference_manifest.json`、`eval_stage_summary.json.reference` 持久化相同的消费审计。`input_manifest` 追加每表来源、catalog 数据集版本、查询范围、内容摘要、物化 provenance 或文件 SHA-256，以及代码映射摘要。文件的真实数据版本为内容 SHA-256；`version` 是可选的信息标签，不声称绑定 catalog schema 版本。`price_basis_validation` 区分目录声明的原始价格契约与独立文件的未独立核验声明，哈希不证明文件使用了正确口径。调用方必须提供同口径的原始限制价和 `close_raw`；复权执行行情可不同，禁止拿复权 `close` 直接比较原始限价。

物化库与线上 canonical datasets 当前以运行时清单记录实际查询范围内各表的内容摘要、版本及 provenance；这些运行后摘要不属于运行前比较契约的内容锁定。相同来源配置对应的底层内容仍可能随时间变化，不能仅凭相同 `contract_digest` 认定输入逐字一致；需要核对清单或另行冻结、校验快照。本接口未宣称已实现物化库或线上源的预运行快照锁定。

结果 manifest 新增 `supported_limit_gate_modes`；对 manifest 做完整 JSON 序列化比对或取哈希的下游（例如对比脚本产出的 `summary.json`）会因此变化，升级后需重新建基线。`timing` 记录实际成交价选择和限价门控观察字段：`legacy_close` 使用日线 `close_raw`，`causal_open` 使用 `open_raw` 与 `high_limit/low_limit`。`causal_open` 只允许开盘成交、要求完整参考输入，并由 `portfolio_v1` 显式提供执行面板；`qlib_daily_v1` 拒绝该模式。`market_open_causal=true` 只表示门控字段已切换为 `open_raw`，当前日频路径的 `availability_verified` 固定为 `false`，调用方 attrs 不能将其提升；严格字段时点校验使用[独立观察后执行协议](../guides/post_open_execution.zh-CN.md)，仍须操作者审计来源真实性。`input_manifest.availability` 区分交易日生效、日终行情存在性、抓取时间与未经核实的市场可得时间；当前视图、文件哈希、catalog `point_in_time` 以及覆盖完整都不能单独证明开盘可得。该修复不改变 `all_trades/directional` 或 legacy 成交语义。

`causal_open + required` 要求实际执行键具有合法的 `limit_exempt_basis / limit_exempt` 组合：`vendor_sentinel`、`listing_rule` 必须为 `true`；`none_unchecked`、`none_bar_checked` 必须为 `false`。`none_bar_checked` 仍是事后日线核对标签，但在不改变普通限价决定时允许消费；不能将其视为盘前证据。`bar_breach / true` 是后验豁免，拒绝；矛盾组合、缺失、空或未知依据和非法布尔同样拒绝。普通活动非豁免行仍要求有效 `open_raw/high_limit/low_limit`。合法豁免或停牌不掩盖未知状态。依据随参考 left join 保留，显式参考源覆盖内联旧值；结构/重复键检查保留，组合守卫只检查实际消费行，不因无关参考行改变执行范围。`legacy_close` 保持旧字段投影及交易规则。

`CausalReferenceValidationError`（`ValueError` 子类）的 `issues` 保留全部被拒执行行，`summary` 记录完整执行行分母、可用/拒绝行数与每行单一主原因；原因包括 `missing_basis`、`unknown_basis`、`invalid_boolean`、`inconsistent_pair`、`posterior_exemption`。参考覆盖/状态/价格缺口继续由各自检查明确拒绝。成功 manifest 的 `limit_basis_validation` 使用 `causal_limit_basis_pairs/v1`；依据字段审计分列已知枚举、组合一致和当前模式可用行数。该策略只修复日频门控，不提升 `availability_verified`。基于后验标签的异常拒绝仍可能改变整窗可运行性；不得筛掉拒绝键或将本结果称为完整历史 PIT 验收。

`causal_open` 的配置与执行入口先要求 `reference_min_match_ratio == 1.0`；该比率不合法时抛普通 `ValueError`，不生成 `issues/summary`。比率合法后，再按覆盖、依据组合、状态、限价顺序校验；首个因果校验阶段通过 `CausalReferenceValidationError.issues/summary` 保留完整执行键分母和该阶段全部失败键，原因分别包含 `missing_reference`、依据组合原因、`invalid_status`、`invalid_limit_price`。每行在该阶段只计一个主原因；后续阶段尚未评估。`legacy_close` 继续采用原匹配阈值语义。直接调用 `engine.run_portfolio_backtest` 仍不参与后端能力表校验，但同样执行这一比率契约。

停牌判断仍使用日级 `paused/has_bar`，其中 `has_bar` 是整日行情存在性；盘中临时停牌没有按事件时点重放。因此 `causal_open` 的开盘限价门控不代表停牌状态也已实现严格因果，生产使用仍需开盘状态的历史版本与可得时间证据。

**成交假设声明（开盘模式适用）**：引擎按执行面板中由 `entry_price=open` 选择的 `open` 成交，公共 API 对应 `deal_price=open`；执行价的复权口径由输入管线决定，接口本身不保证所有显式面板都已复权。`open_raw` 用于限价门控，必须与 `high_limit/low_limit` 同属原始价格口径；执行价与门控价的字段角色不同，数值可以相同，调用方应明确价格口径，不能拿复权价格直接比较原始限价。`backtest_api` 固定 `fill_model=full`；eval 路径可通过 `execution.fill_model=partial` 降低比例，此时假设中“全部成交”的部分进一步减弱，但“成交价即开盘价”的价格假设不受影响。在这一成交口径上的假设是“看到开盘价后仍能按同一集合竞价价格成交”。这是理想化的成交假设，不是可执行性证明，也不保证偏差方向；特别是 `full` 成交并未验证开盘成交量约束或排队位置。日频数据无法证明排队位置、成交概率或成交方向；若策略需要先观察开盘再下单，就应另行声明下单截止时点与后续可成交价格。触及涨跌停也不等于任何排队订单都不可能成交；`limit_trade_mode` 只描述方向假设，不构成成交概率模型。收盘估值仍用当日收盘价，但不反向改变已确定的开盘订单与成交。

公共 `reference_panel_loader` 从请求取得 `limit_gate_mode`，eval 从生效配置取得。直接调用 `load_execution_reference` 时默认 `limit_gate_mode="legacy_close"`，canonical 数据集仅读取 `close` 以恢复引入开盘门控之前的 close-only 内容摘要口径；使用开盘门控须显式传入 `limit_gate_mode="causal_open"`，此时读取 `open/close`。旧 close-only 物化库按 parquet schema 识别，缺失 `open_raw` 的活动行仍会在 required 校验中拒绝。独立文件继续保留其已有的原始开盘价列。清单用 `not_requested_for_legacy_close` 区分旧模式未请求开盘价与源中实际缺失开盘价，避免把读取投影误报为数据源缺失。此前若已按 open+close 生成 legacy_close 的输入摘要，升级后该摘要会变化；交易语义不变，核对审计身份时应同时检查 requested_fields，保留历史 manifest 原件。

### 历史开盘事件交叉核验

当前日线以外，已有的历史 L1 快照、集合竞价结果或逐笔成交档案可用于补充开盘事件证据。应按实际执行键核验，分别记录开盘价格一致性、盘前状态/限价版本可得性和系统历史接收情况；不能因 current 表缺少发布时间就断言其他档案不存在，也不能用事件时间或事后入库时间替代历史接收时间。

可用 `scripts/audit_wind_opening_snapshots.py` 对冻结的执行面板、参考面板与 Wind 开盘快照聚合文件进行离线交叉核验：

```bash
python scripts/audit_wind_opening_snapshots.py \
  --execution-panel execution_panel.parquet \
  --reference-panel reference_panel.parquet \
  --observations opening_observations.parquet \
  --output-dir opening_audit
```

聚合文件每个 `wind_code/trade_date` 一行，包含 09:15–09:30（不含 09:30 边界）所有正值 `open_price` 的 `open_prices=groupUniqArray(open_price)`、`pre_closes=groupUniqArray(pre_close)`、`first_raw_time=min(raw_time)`、`last_raw_time=max(raw_time)`、`observations=count()`、`source_batches/source_files=groupUniqArray(...)` 及 `first_ingested_at/last_ingested_at=min/max(ingested_at)`。价格保持原始整数（缩放 10000），时间为源文件的 HHMMSSmmm。Wind 快照按秒截断，09:30:00 行可能已含连续竞价成交，因此最早、最晚时间均须严格早于 09:30:00；旧聚合缺少最晚时间时拒绝核验，需重新生成输入。审计规格为 `wind_opening_crosscheck/v2`。本工具面向沪深 A 股的该开盘窗口；更晚首笔成交或其他交易时段应单独审计，不能通过放宽截止时间消除缺证据项。

工具保留全部执行键和停牌行，拒绝重复键，将缺失、冲突、无效、价格不一致分别记录，保存实际读取字节的 SHA-256，并拒绝覆盖已有输出目录。正值开盘早于 09:25 或晚于 09:30 不计为该窗口的有效观察；比较容差仅覆盖浮点表示误差。结果只说明日线开盘价与档案中的开盘事件值是否一致，不能证明采集完整性、历史发布/接收时点、盘前状态/限价版本或观察开盘后仍能按同一价格成交。输出不接入生产 `availability_verified`，不会将其置为 true。报告行清除从输入继承的 attrs；来源与身份保存在显式列和摘要中，输入的可得性布尔声明不能随报告输出传播。源缺失不等于停牌；日级质量标记正常也不替代逐执行键覆盖核验。


## 3. `metrics.backtest` 可选项

当前 `portfolio_v1` 支持的回测标量如下：

| 名称 | 含义 |
| --- | --- |
| `benchmark_annualized_return` | 基准年化收益 |
| `top_annualized_return` | 组合年化收益 |
| `top_annualized_volatility` | 组合年化波动率 |
| `top_sharpe` | 组合夏普 |
| `top_max_drawdown` | 组合最大回撤 |
| `top_annualized_excess_return` | 相对基准的年化超额收益 |
| `top_tracking_error` | 相对基准的跟踪误差 |
| `top_information_ratio` | 相对基准的信息比率 |
| `top_win_rate` | 组合日胜率 |
| `top_turnover` | 平均换手 |
| `spread_annualized_return` | 目前占位，当前实现返回 0 |
| `spread_annualized_volatility` | 目前占位，当前实现返回 0 |
| `spread_sharpe` | 目前占位，当前实现返回 0 |
| `spread_max_drawdown` | 目前占位，当前实现返回 0 |
| `spread_win_rate` | 目前占位，当前实现返回 0 |

说明：

- `top_*` 是当前 holdings-based 回测真正有意义的主指标
- `spread_*` 目前仍是兼容字段，暂时不要过度解读
- `portfolio_v1` 还会额外输出 `metrics/diagnostic_metrics.json`，用于保存辅助诊断指标，不受 `eval.metrics.backtest` 子集选择影响
- 评估产物还会输出 `metrics/qlib_compatible_metrics.json`，其中的 `return`、`bench` 和 `excess_return_with_cost` 子块使用 Qlib `risk_analysis(freq="day")` 的字段名和默认口径，专门用于与 Qlib 对账

`qlib_compatible_metrics.json` 的兼容口径固定为：日频、`mode="sum"`、年化因子 `238`、标准差 `ddof=1`；其中 `return` 已扣除交易成本，`excess_return_with_cost = return - bench`，不应重复扣费。该块只对齐 Qlib 默认日频实现，不声明为论文已证实口径；也不会改变历史 `top_*` 指标，后者继续保留原有的 `252` 和 `ddof=0` 口径。

当前默认辅助诊断指标：

| 名称 | 含义 |
| --- | --- |
| `top_gross_annualized_return` | 不扣交易成本时的组合年化收益 |
| `top_annualized_cost_drag` | 年化成本拖累 |
| `top_fill_rate` | 目标调仓权重中实际成交的比例 |
| `top_blocked_order_ratio` | 交易指令中被停牌/涨跌停阻塞的比例 |
| `top_average_invested_ratio` | 平均实际投资比例（仓位利用率） |

## 4. 最常用的三种配置方式

### 4.1 最基础的 `topk`

适合先看策略毛效果和净效果：

```yaml
eval:
  load_feature_panel: true
  feature_panel_path: /abs/path/to/feature_panel.parquet
  backtest:
    enabled: true
    engine: portfolio_v1
    accounting_contract_version: 1
    horizon: 1d
    strategy_mode: long_only
    construction:
      method: topk
      top_k: 30
      rebalance_every_n_days: 1
      weighting: equal
    execution:
      trade_delay: 1
      entry_price: close
      non_tradable_action: carry
    costs:
      commission_bps: 3.0
      slippage_bps: 2.0
    account:
      initial_cash: 1.0
```

### 4.2 降换手的 `topk_drop`

适合在信号还可以、但成本吞噬较重时使用：

```yaml
eval:
  load_feature_panel: true
  feature_panel_path: /abs/path/to/feature_panel.parquet
  backtest:
    enabled: true
    engine: portfolio_v1
    accounting_contract_version: 1
    horizon: 1d
    strategy_mode: long_only
    construction:
      method: topk_drop
      top_k: 30
      drop_n: 5
      rebalance_every_n_days: 1
      weighting: equal
```

经验上：

- `drop_n` 越小，换手通常越低
- `drop_n` 越大，行为越接近纯 `topk`

### 4.3 更稳定的 `stable`

适合同时用持仓保护和换仓上限控制 turnover：

```yaml
eval:
  backtest:
    construction:
      method: stable
      top_k: 30
      drop_n: 5
      buffer: 3
      rebalance_every_n_days: 1
      weighting: equal
      min_trade_threshold: 0.001
```

语义上：

- `buffer` 保护还在 `top_k + buffer` 范围内的旧持仓
- `drop_n` 限制单次最多替换多少只股票
- `min_trade_threshold` 过滤很小的调仓噪声

### 4.4 进一步降低调仓频率

适合先用最小复杂度控制 turnover：

```yaml
eval:
  backtest:
    construction:
      method: stable
      top_k: 30
      drop_n: 5
      buffer: 3
      rebalance_every_n_days: 2
      weighting: equal
```

语义是：

- `1`：每天调仓
- `2`：每 2 个信号日调一次
- `5`：每 5 个信号日调一次

## 5. 当前最容易混淆的地方

### 5.1 `layered_top_k` 和 `construction.top_k` 不是一回事

- `eval.backtest.layered_top_k`
  - layered 引擎用，表示“取前几层”
  - 当 `engine=portfolio_v1` 时，它只影响附带输出的 layered 诊断视图，不影响实际持仓回测指标
- `eval.backtest.construction.top_k`
  - portfolio_v1 用，表示“持有多少只股票”
  - `portfolio_v1` 的 `top_*` 回测指标、换手、回撤、超额收益等都由这一层决定

兼容说明：

- 旧字段 `eval.backtest.top_k` 目前仍可读取
- 若同时写了 `layered_top_k` 和 `top_k`，两者必须相同
- 后续建议统一迁移到 `layered_top_k`

### 5.2 `layers` 在 `portfolio_v1` 里不是持仓参数

当 `engine=portfolio_v1` 时：

- 真正影响组合构建的是 `construction.*`
- `layers` 只影响附带输出的 layered 诊断图

### 5.3 当前不是所有字段都已经扩展成“真实交易系统”

目前已支持的真实化机制主要是：

- 持仓连续
- 手续费 / 滑点
- 调仓频率
- `topk_drop`
- `stable`
- `buffer`
- `min_trade_threshold`
- `partial fill`
- 停牌 / 涨跌停阻塞（`limit_trade_mode` 可选两种口径）
- 按手取整（`trade_unit`）、最低费用（`min_cost`）、分方向费率
- ADV 平方根冲击成本与容量分析（`impact_*`，见 `portfolio_impact_capacity.md`）

还没有完整支持的包括：

- 多日滚动子组合持有
- 更复杂的成交模型（冲击模型目前只有 `sqrt` 一种）
- 更精细的订单执行规则

### 5.4 `signal_diagnostics` 与 `tie_break` 的默认值口径

1. **`signal_diagnostics` 在不同入口的路径与默认值差异**：
   - 实验评测链路（`interface.py` e2e）：默认 `true`。保证离线研究产出完整的信号诊断（包括 `signal_rank_score_overlap_corr`、`signal_rank_score_churn` 等指标）与诊断图。
   - 生产 API 链路（`backtest_api` / AlphaLoop）：默认 `false`。由于生产批处理和扫参场景只关注最终回测绩效与资金曲线，关闭信号诊断序列可消除冗余的逐日相关性与变动率计算开销，提升批处理吞吐。
   - e2e YAML 使用 `eval.backtest.construction.signal_diagnostics.enabled`；Python API 使用 `DailyBacktestRequest.signal_diagnostics_enabled`。两者是不同入口的独立配置面，不能互换路径。

2. **`tie_break` 平局打破规则**：
   - 支持 `instrument_asc`（按标的代码升序排列，默认推荐）与 `none`（保持原始切片顺序）。
   - 在横截面打分大量并列（例如分位数离散打分或弱区分度信号）时，显式配置 `tie_break: instrument_asc` 能保证跨多进程、跨平台回测的选股和买卖顺序完全确定、逐位可复现。

## 6. 推荐协作习惯

- 新实验优先显式写 `construction.method`
- 如果用 `topk_drop` 或 `stable`，一定显式写 `drop_n`
- 如果用 `stable`，建议同时显式写 `buffer`
- 如果结果异常，优先检查：
  - `construction.top_k`
  - `construction.drop_n`
  - `construction.buffer`
  - `construction.min_trade_threshold`
  - `construction.rebalance_every_n_days`
  - `trade_delay`
  - `fill_model`
  - `max_fill_ratio`
  - `commission_bps`
  - `slippage_bps`
  - `entry_price`

## 独立滑点模式

新增eval.backtest.costs.cost_mode，默认legacy保留上表的单边覆盖规则。显式separate_slippage将单边费率视为基础费，未配置方向只回退commission_bps，最低费仅作用基础费，独立slippage_bps与冲击另加；新模式省略滑点默认0。公开API字段位于execution，研发YAML位于costs，错层费用字段会报错。详细规则、持久审计与可运行配置见[日频独立滑点](../guides/daily_independent_slippage.zh-CN.md)。

完整 YAML 示例复制到输入文件所在目录后，在该目录运行：`model-bench --config portfolio_independent_slippage.yaml --stage eval`。
