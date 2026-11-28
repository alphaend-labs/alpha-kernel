[English](post_open_execution.md) | 简体中文

# 观察后延迟执行：独立回放协议

`run_post_open_backtest` / `PostOpenBacktestRequest` 使用 `portfolio_post_open_v1` 和 `observe_then_trade_prints/v1`。这是独立的研究执行协议，不改变 `portfolio_v1` 的 `legacy_close/causal_open` 或 Qlib 对账基线。日频 API 拒绝新请求类型；新的入口拒绝日级 DataFrame/attrs 充当时点证据。eval 日频执行器不接受此协议，使用公共 Python API 或 `scripts/replay_post_open.py`。

## 时序与撮合

信号使用显式交易日历中至少前一交易日的固定预测。默认上海时间09:30观察，1毫秒后提交，09:31到期；正延迟、窗口、参与率和成本均为请求中的事前参数。只支持上午连续竞价窗口。观察时以已知的decision_price估值、选股和确定数量；不能用之后的成交价或卖出回款重写订单数量。这些订单是内部待执行意图，现金在每个打印事件处检查，不证明券商会接受无预留资金的挂单。TopkDropout选股复用既有排序规则，换仓间隔仍按有信号日期计数。

按事件时钟处理提交后、到期前（含到期时刻）的逐笔成交。提交同毫秒成交不匹配；同一时间戳跨标的先处理买入，再处理卖出，避免假设同时卖出的资金能够提前支撑买入。每笔按成交量×参与率、剩余订单量、手数、持仓和实际现金限制成交。最低手续费按订单累计收费。缺少对应滞后信号的执行日不下单、继续盯市且不推进换仓计数；account记录signal_date/signal_present，manifest列出缺信号执行日期、数量及换仓锚点。未成交部分到期，不回退日线open，不因无逐笔而认定停牌。晚于事件时刻才可得的历史打印直接跳过，不在到达时重撮合；只匹配available_at等于event_at的打印，manifest显式记录该政策。

逐笔打印只提供价量代理，不证明本订单在队列中成交。买卖方向与all_trades/directional限价假设保持显式；撮合时重新读取当时有效状态。滑点作用于打印价格，受有效上下限约束。系统实际接收时钟始终未验证，市场事件时钟与接收时钟不得混用。

`price_factor` 表示每个复权单位对应的原始股数：复权单位价格=原始价×price_factor，原始股数=复权单位数量×price_factor。撮合窗口内因子变化直接拒绝。收盘估值独立消费复权单位close；本协议使用复权单位研究记账，未实现公司行为现金分配账本，不构成实盘会计或容量认证。

## 严格字段证据

先由操作者审核数据生产方及字段语义，再指定 `EvidenceSource(path, sha256, kind)`。加载器核验文件内容SHA-256并直接从被固定的CSV/Parquet读取值；调用方不能另传一个无关哈希或attrs布尔值来认证字段。哈希和时钟校验只证明批准来源中的内容身份和时间一致性，不认证供应商陈述本身。

每行事实包含：

| 列 | 含义 |
| --- | --- |
| datetime / instrument | 上海交易日与原执行标的键 |
| field / value | 字段和值 |
| effective_at / expires_at | 生效区间，左闭右开，必须带UTC偏移 |
| available_at | 市场历史可得时间，必须带UTC偏移，不是回灌fetched_at |
| version / evidence_id | 非空版本及原始证据定位 |

消费条件为effective_at≤消费时间<expires_at且available_at≤消费时间。同一字段先取最新已生效事件，再取当时已发布的最新版本；同钟歧义拒绝，最新版本过期不恢复旧版本。

is_st是必需的审计锚点，本代理不据此剔除标的或推算限价；限价取自批准的high_limit/low_limit事实。必要状态为paused、is_st、limit_exempt；活动键还需decision_price、price_factor，以及非豁免键的high_limit/low_limit。确认停牌不要求价格；未知状态拒绝。合法豁免允许上下限缺失，但豁免本身必须有合格来源。`has_bar`、当日high/low推断及日终状态不能作为严格锚点。

来源类型：decision_price为market_event；状态与限价为exchange_notice/versioned_reference，制度型限价/豁免还允许regulatory_rule；price_factor为versioned_reference/corporate_action。名称不是证明：操作者仍须审计生产逻辑；不能把后验源重命名为versioned_reference。

`PointInTimeReference.audit()`返回全原始执行键分母上的字段问题，`require()`在存在缺口时拒绝。缺数据不删键，不把未知改为false。只有该输入对象经检查后新入口才执行。结果记录来源、字段事实摘要、键摘要、选用的evidence_id和时钟；`temporal_validation_passed`指批准事实的时间校验，不能等同供应商认证或真实成交保证。

现有日级 `causal_open` 仅是价格观察修补，`availability_verified`始终为false；过去可信调用方attrs自行置true的路径已取消。这会改变此前自报true的manifest，但不改变其订单、成交或旧模式门控计算。

## Python调用与离线束

```python
from factor_kernel.backtest_api import (
    PostOpenBacktestRequest,
    TopkDropoutStrategySpec,
    run_post_open_backtest,
)
from factor_kernel.portfolio.pit_reference import EvidenceSource, PointInTimeReference

reference = PointInTimeReference(keys, (status_source, price_source))
request = PostOpenBacktestRequest(
    start_time="2024-01-03",
    end_time="2024-01-04",
    strategy=TopkDropoutStrategySpec(topk=50, n_drop=5),
)
result = run_post_open_backtest(
    request,
    fixed_scores,
    calendar=explicit_calendar,
    reference=reference,
    trade_sources=(pinned_trade_source,),
    closing_prices=adjusted_close_panel,
)
```

逐笔文件列为datetime、instrument、event_at、available_at、sequence、price_raw、volume_raw。sequence为精确UInt64非负整数，CSV须使用ASCII纯数字，Parquet须为整数或纯数字文本；浮点、小数/科学计数文本、布尔、缺失、负值及溢出均拒绝，大于2**53的身份不经浮点转换。同标的同时间戳身份必须唯一；价量必须有效。market_trades来源与内容哈希绑定。空文件需保留列定义，结果是显式到期，不代表证明该市场没有成交。

离线JSON束包含request、reference_sources、trade_sources（每项path/sha256/kind），以及execution_keys、calendar、signal、closing_prices（每项path/sha256）。calendar文件列为datetime，signal为datetime/instrument/score，closing_prices为datetime/instrument/close。相对路径以束文件目录解析。输出目录必须不存在：

```bash
PYTHONPATH=packages/factor-kernel/src:packages/data-connector/src:packages/model-bench/src python scripts/replay_post_open.py --bundle /path/to/bundle.json --out /path/to/new-run
```

`--audit-only`只检查字段时点覆盖，不能称完整重放成功。观察预检完成后写preflight.json与pit_issues.parquet；加载、预检或执行失败另存failure.json，PIT错误的具体字段、键及消费时钟另存failure_pit_issues.parquet，保留原预检文件。哈希/格式错误可能发生在预检文件生成之前。成功才写strict_replay_completed=true。manifest固定请求、日历、信号、收盘估值、原执行键、证据及逐笔源身份。

全窗口验收需要相同固定预测、原实际执行键、费用及策略，对输入修补和新协议分别归因。证据不齐时应报告拒绝与缺口；局部/合成通过不能代替历史全窗口验收。

## 审计与记账边界补充

离线回放的 `status.json` 是运行阶段/终态入口，phase 为 loading、executing、audit_completed、execution_completed 或 failed；只有 execution_completed 的 strict_replay_completed=true。audit-only 成功和执行成功都用退出码0，须按 phase 判断完成种类。preflight.json 是观察预检的历史证据，保留 phase=preflight、audit_only 与 strict_replay_completed=false，即使后续执行成功也不覆盖；失败另存 failure.json。

逐笔源可以覆盖请求日期之外的会话；整个源仍固定内容哈希，trade_scope 记录 source_rows、requested_session_rows、outside_requested_session_rows。只对请求会话匹配，所消费会话的所有键必须属于原始参考键集；范围外会话不生成成交。开盘快照聚合由操作者冻结查询保证完整，aggregate_completeness_verified=false；open_prices 是唯一值集合，重复快照可使 observations 大于集合长度，不能用二者相等来认证完整性。

is_st 是必须有历史证据的状态审计锚点，本协议不根据它重算限价；有效限价取自批准事实，不把所有 ST 证券统一推断为5%。修订规则固定为最新已生效事件优先，该事件在消费时点已发布的最新修订优先；若最新修订过期则拒绝，不恢复旧事件。更早事件的晚发布修订不覆盖较新已生效事件。

当前每日仅构建一次订单，买入候选排除日初已持有标的，卖出意图仅处置日初持仓，因此同标的当日买卖互斥；没有通用结算年龄账本，不支持由此扩展为盘中重复换仓。卖出事件若连同已有现金仍不足支付累计最低费，会明确拒绝整个回放并保存失败；不生成负现金结果，也不把该笔静默当作未成交。复权单位及公司现金事件账本的原边界保持。


## 从离线来源构建数据束

`scripts/build_post_open_bundle.py` 在原固定执行键上生产被固定内容的数据束，并输出字段/逐笔可得时间缺口。观察定量价按事先固定的竞价、报价及显式启用的上一交易日参考价规则选择；未来首笔不能充当观察前已知价。成交时不再要求观察价格继续有效，状态、限价与复权因子仍按当时消费时钟校验。完整计划、输出状态、来源审核和Wind逐笔适配见 [post_open_bundle.zh-CN.md](post_open_bundle.zh-CN.md)。
