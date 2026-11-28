[English](post_open_bundle.md) | 简体中文

# 从批准的离线证据构建观察后执行数据束

本入口服务于 SPEC-0009。它复用已有 post-open 执行器，固定观察、定量、提交和撮合时序；不改变日频 causal_open/legacy_close。生产器不读取数据库、不联网采集、不把 current 日表转成时点事实。

## 两个独立步骤

从事先审核的文件生成并检查数据束：

~~~bash
PYTHONPATH=packages/factor-kernel/src:packages/data-connector/src:packages/model-bench/src \
python scripts/build_post_open_bundle.py --plan /path/to/plan.json --out /path/to/new-bundle
~~~

仅在输出 build_manifest.json 的 phase=bundle_ready 后执行：

~~~bash
PYTHONPATH=packages/factor-kernel/src:packages/data-connector/src:packages/model-bench/src \
python scripts/replay_post_open.py --bundle /path/to/new-bundle/bundle.json --out /path/to/new-replay
~~~

所有输出目录必须不存在。build 的退出码0只表示数据束就绪，strict_replay_completed 仍为 false；缺字段/逐笔可得证据时退出码2、phase=rejected，保留 pit_issues.parquet、trade_issues.parquet 和 decision_price_audit.parquet，不写 bundle.json。结构、哈希等加载错误为 phase=failed 并返回异常。只有 replay 的 execution_completed 才代表执行完成，audit-only 不代表完整重放。各源缺口都不得靠删除执行键消除。

## 构建计划

字段来源是 model_bench.data.post_open_bundle 中的代码；示例中的摘要需替换为实际文件SHA-256，不使用占位摘要运行：

~~~json
{
  "artifact_spec": "post_open_build_plan/v1",
  "evidence_class": "unspecified",
  "request": {
    "start_time": "2024-01-03",
    "end_time": "2024-01-04",
    "strategy": {"topk": 50, "n_drop": 5}
  },
  "execution_keys": {"path": "keys.parquet", "sha256": "<SHA256>"},
  "calendar": {"path": "calendar.csv", "sha256": "<SHA256>"},
  "signal": {"path": "fixed_scores.parquet", "sha256": "<SHA256>"},
  "closing_prices": {"path": "adjusted_closes.parquet", "sha256": "<SHA256>"},
  "reference_sources": [
    {"path": "approved_status_facts.parquet", "sha256": "<SHA256>", "kind": "versioned_reference"}
  ],
  "decision_price_sources": [
    {"path": "approved_price_candidates.parquet", "sha256": "<SHA256>", "kind": "decision_price_candidates"}
  ],
  "decision_price_policy": {"allow_previous_close": false},
  "trade_sources": [
    {"path": "approved_trades.parquet", "sha256": "<SHA256>", "kind": "market_trades"}
  ]
}
~~~

相对路径以计划文件目录解析。先核对输入SHA，再从同一份字节读取值并复制到新目录，回放不依赖原路径继续存在。keys 为 datetime/instrument；必须包含请求内每个会话的全部声明执行键，不含请求外会话；calendar 含滞后信号预热。signal 支持公共 API 的固定预测格式。closing_prices 为完全相同键集上的复权单位 close，独立用于收盘估值。缺滞后信号的会话遵循已有“持仓盯市、不借未来分数”政策。

reference_sources 直接提供 PointInTimeReference 的字段事实，字段、合法来源类别和双时态规则见 docs/guides/post_open_execution.md。不能在这里夹带 decision_price 绕过价格选择政策。无批准事实时使用空来源清单触发完整缺口审计；空CSV不等同批准事实。停牌、ST、限价、豁免和复权因子分别取证，日终 has_bar、当日 high/low 推断与 fetched_at 均不能补证。

## 决策估值和成交价分离

候选表使用代码中的 CANDIDATE_COLUMNS。每行含会话键、role、原始 price_raw、event_at、available_at、expires_at、version 与 evidence_id；时间带明确UTC偏移，available_at 不早于事件，expires_at 晚于事件。优先级固定为 auction_trade、quote，最后是显式启用的 previous_close：

- 当日竞价成交事件只能落在半开区间 [09:25:00,09:30:00)；报价事件必须严格早于观察时刻。两类事件都要求 available_at 不晚于观察且仍在有效期；09:30 后的连续竞价成交不能冒充 auction_trade 压过报价。
- previous_close 默认禁用。启用后只接受显式日历中恰好上一交易日的历史价格，不跨缺失会话猜补。每个 previous_close 候选必须同时声明用于数量换算的 price_factor 和 corporate_action 布尔结论；对观察时点的活动键，构建器核对候选因子与 PIT 因子完全一致，并拒绝声明存在公司行为的 previous_close；本入口尚不处理此类跨日价格转换。已确认停牌键不消费定量价，因此跳过因子配对与公司行为阻断，但每条 previous_close 候选仍须具有上述字段声明。生产方仍须证明原始价口径、公司行为转换和有效期；不将日线当天 open 当既有价格。
- 每类先取当时已知的最新事件及其最新可得修订，再检查有效期；最新版过期不恢复旧事件或旧修订，也不悄悄转用低优先级角色。同钟多行拒绝消歧；未知角色、非法时间、无效价格拒绝。
- 没有合格候选则保留缺口，不能将未来首笔成交作为09:30已知价格。策略需要“首笔出现才下单”时，应另立事件触发协议。
- 选中的价格只用于观察时估值和固定数量。撮合时继续要求当时有效的状态、限价和复权因子；观察价之后过期不会单独使成交失败。未来打印不倒写订单数量。

来源角色和时间均须由操作者审核生产逻辑。文件SHA只固定身份，命名为 quote/versioned_reference 不会认证供应商陈述。构建计划及各输入摘要、价格政策进入 producer_provenance.json，其内容SHA随 bundle 绑定并进入回放 manifest。

## Wind 原始逐笔适配

trade_sources 默认接受已有规范列的 market_trades；规范化入口与Wind入口均要求精确UInt64序号，CSV按纯数字文本读取，拒绝浮点、小数/科学计数形式、布尔、缺失、负值和溢出，防止大于2**53的身份被舍入。也可显式使用：

~~~json
{
  "path": "wind_trade_export.parquet",
  "sha256": "<SHA256>",
  "kind": "market_trades",
  "format": "wind_l2",
  "availability": {"path": "approved_availability.parquet", "sha256": "<SHA256>"}
}
~~~

raw 输入须具有 normalize_wind_trades 所需的 Wind 字段。混合事件流仅处理精确kind=trade；非空源若没有这样的成交行则按格式错误拒绝，防止拼写错误变成零缺口。确实没有逐笔时须提交保留列定义的显式空源。时间无效标记必须为 false；核对 Unix 毫秒、上海会话和原始 HHMMSSmmm。price/10000 转原始人民币价，volume 为原始股数，trade_id 原样成为 sequence；拒绝浮点序号，CSV按字符串读取以保留大于2**53的整数。同一证券同毫秒按 sequence 排序，同一事件身份重复拒绝。

availability 文件逐事件提供 datetime/instrument/event_at/sequence、available_at 和非空 evidence_id，与原逐笔一对一连接。缺证据报告到 trade_issues，绝不令 available_at=event_at 或 fetched_at。更晚的实际可得时间原样保留；现有执行协议会跳过此类打印，不追溯成交。没有 availability 文件可用于缺口审计，但不能生成成功数据束。

默认09:31到期、只支持上午连续竞价，提交同毫秒不撮合；无合格打印到期，未知状态拒绝。晚首笔或下午复牌不改变事先窗口。打印是价量代理，不证明本订单排队成交。

## 覆盖及历史证据边界

trade_coverage_verified=false：固定文件和逐事件时钟校验不认证供应商导出完整性，空文件只表达显式空输入，不能证明市场无成交。system_reception_verified=false：历史市场可得与本系统同期接收独立，禁止补造不存在的接收日志。现有日级来源缺历史状态/限价版本时，应保留真实拒绝报告；合成数据束通过只能验证代码，不能替代历史窗口验收。

## 数据性质标记和兼容性

计划可声明 evidence_class=synthetic/historical/unspecified，缺省为unspecified。合成示例必须显式标为synthetic；标记随build manifest、bundle、固定SHA的producer provenance、回放preflight/manifest传递，并检查束与生产记录一致。historical 束必须带固定 SHA 的 producer provenance；手写束也可提供符合版本与标记约束的来源记录。此检查只验证记录存在及其内容身份一致，不认证其由本生产器生成，也不认证供应商陈述。该标记仍不认证历史可得性、覆盖或接收；strict_replay_completed仍仅表示所声明输入的执行完成。

回放兼容旧的无artifact_spec手写束；显式版本只接受post_open_bundle/v1。synthetic/unspecified 手写束可没有producer_provenance，此时不声称经过本生产器或候选价格政策；含生产记录时必须核验内容SHA、版本及数据性质一致。

Wind availability的evidence_id按事件校验，原见证文件SHA和快照保存在生产来源记录中；当前逐笔回放结果不逐行展开见证ID，需用事件键回查被固定的见证文件。previous_close 的选择审计额外记录 corporate_action_review，构建清单中的 previous_close_corporate_action_review_count 统计选中候选的公司行为声明，包含未消费该价格的停牌键；因此该计数大于零可与 bundle_ready 并存，不是活动键的阻断数量。活动键声明存在公司行为会被拒绝，停牌键保留候选风险标记但不据此要求价格转换。
