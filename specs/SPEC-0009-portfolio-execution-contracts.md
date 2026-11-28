---
id: SPEC-0009
title: 组合回测执行调度与审计契约 (execution_schema 1.1.0 & backtest_request/v1)
status: superseded
version: 1.9.0
owner: factor-kernel
implementation:
  - packages/factor-kernel/src/factor_kernel/portfolio/costs.py
  - packages/factor-kernel/src/factor_kernel/portfolio/execution_schema.py
  - packages/factor-kernel/src/factor_kernel/portfolio/execution_coordinator.py
  - packages/factor-kernel/src/factor_kernel/backtest_api/contracts.py
  - packages/factor-kernel/src/factor_kernel/backtest_api/runner.py
  - packages/factor-kernel/src/factor_kernel/portfolio/reference.py
  - packages/factor-kernel/src/factor_kernel/portfolio/interface.py
  - packages/model-bench/src/model_bench/core/config_contract.py
  - packages/model-bench/src/model_bench/data/post_open_bundle.py
  - packages/factor-kernel/src/factor_kernel/portfolio/pit_reference.py
verification:
  - packages/factor-kernel/tests/test_independent_slippage.py
  - packages/model-bench/tests/test_independent_slippage_inputs.py
  - packages/factor-kernel/tests/test_execution_coordinator.py
  - packages/factor-kernel/tests/test_backtest_api.py
  - packages/factor-kernel/tests/test_reference_execution.py
  - packages/model-bench/tests/test_portfolio_forward_return_reconciliation.py
  - packages/model-bench/tests/test_execution_reference_inputs.py
  - packages/model-bench/tests/test_config_contract.py
  - packages/model-bench/tests/test_post_open_bundle.py
reconciliation:
  - packages/model-bench/tests/fixtures/portfolio_forward_return_reconciliation/manifest.json
  - docs/reports/qlib_daily_csi300_2021_reconciliation.md
supersedes: []
---

# SPEC-0009 组合回测执行调度与审计契约

契约的事实来源是 packages/factor-kernel/src/factor_kernel/portfolio/execution_schema.py（执行器审计数据结构）以及 packages/factor-kernel/src/factor_kernel/backtest_api/contracts.py（公开回测 API 契约）。本规格文件不复制字段定义，专注于契约设计动机、分层边界与变更规则。

## 这份契约解决什么

在 Internal issue #98（D3 审计契约冻结）与 internal PR #235（Internal issue #223 NumPy 执行器改造）中，回测引擎确立了统一的执行编排中枢（Execution Coordinator）。为了保证本地研发（portfolio_v1）、生产批量评测（`backtest_api`）与外部消费方（AlphaLoop）具有严格一致的物理真实性与可归因审计追踪，系统确立了以下两组核心契约：

1. **execution_schema 1.1.0**（在 1.0.0 基础上向后兼容追加市场冲击与资金容量审计列）：
   - 规定日度调仓执行的纯列式（Columnar / NumPy-native）不可变结构：OrderIntentBatch、MarketStateBatch、AccountStateBatch、PreflightResultBatch、FillResultBatch、AccountResultBatch。
   - 强制统一多阶段流水线执行拓扑：Preflight 预检 → Sell Fills 卖单成交结算 → Realized Cash 卖出实际回款 → Buy Budget 买入预算分配 → Buy Fills 买单成交结算 → Account 账务结转与现金不变量校验。
   - 严格区分成交状态（status）：区分正常满额（`filled`）、手数截断为零（`trade_unit_zero`）、可用资金不足造成的截断（cash_limited_partial / cash_limited）、持仓不足（position_limited / position_limited_partial）以及停牌涨跌停阻断（`blocked_*`、`no_adv_data`）。
   - 扩展市场冲击成本（Impact Cost）与审计列：
     - `adv_notional`：日均成交额（前 N 日移动平均），无前视偏差；
     - `participation_rate`：单笔成交对 ADV 的参与率；
     - `impact_bps`：平方根冲击模型（`sqrt`）计算的单笔冲击基点；
     - `impact_cost`：显式冲击现金支出；
     - 冲击模型支持 `impact_model: "disabled" | "sqrt"`。默认关闭（`disabled`）。关闭时旧逻辑与旧 fixture 逐位完全一致；开启时当 ADV 缺失严格 fail-closed（标记为 `no_adv_data` 阻断，保证风控严密）。
     - 买入预算二分求解与卖出回款扣减将冲击费用与显式手续费统一计入现金支出（`total_cost = commission_cost + slippage_cost + impact_cost`），严格保持可用现金非负硬约束。

2. **`backtest_request/v1`**：
   - 规范输入请求的 DailyBacktestRequest 协议模型。
   - 规范 start_time / end_time 时间裁剪契约：统一在执行前严格过滤评分数据，消除首日前视偏差。
   - 规范首日空仓行语义：首日未发单前账户持有全现金，提供统一的零仓盯市底行。

## 核心设计决策与硬边界

### 1. 可用现金硬约束（No Negative Cash）
旧版回测允许负现金透支（手续费或未成交卖单产生的资金缺口由负现金吸收，实际杠杆有时达到 100.3%）。本契约规定：
- 买单预算严格受限于实际可用现金（即 cash_after_sells），严禁负现金（若结算现金 < -1.0e-8 立即抛出致命异常）。
- 浮点现金守恒不变量：执行日末计算的剩余现金与成交台账核算必须满足容差约束，且容差必须按总周转资金规模（scale = cash_before + total_sells + total_buys + total_cost）以相对精度  `rtol=1e-11`（加基底 `atol=1e-7`）进行缩放，杜绝绝对值大误差泄露。

### 2. 构造层粉尘过滤（Dust Position Intent Pruning）
- 浮点粉尘持仓（<= EPS = 1e-12）在构造层必须直接过滤，不得对其生成平仓 OrderIntent；
- 若出现非零意图而成交额 <= EPS 的情况，严禁标为 `filled`，必须保持严格的未成交/受限状态，防止在部分成交场景下产生死循环无效挂单。
- `max_fill_ratio == 0` 是显式零成交模式；任意正比例必须先计算 `requested_notional * max_fill_ratio`。不得仅因比例本身小于 EPS 而把本应大于 EPS 的成交额归零。

### 3. API 与 Pipeline 的诊断分层
- `backtest_api`（生产批处理入口）默认关闭 signal_diagnostics_enabled=False，以追求极限吞吐；
- interface.py（研发评测入口）默认开启 signal_diagnostics_enabled=True，保证产出完整的因子诊断报表。
- e2e YAML 的有效路径是 `eval.backtest.construction.signal_diagnostics.enabled`；`DailyBacktestRequest.signal_diagnostics_enabled` 是生产 API 的独立字段，不是该 YAML 路径的别名。

### 4. `forward_return` 对账与现金差异传播

冻结的 13 个场景全部校验文件完整性。运行时对账覆盖 12 个收盘成交场景。`all_trades_open` 作为历史无效组合保留在冻结证据中，回归测试断言引擎拒绝该组合。

固定 legacy fixture 与当前 coordinator 的比较分为三层：

1. 选股主键及其原始行序、`pred`、`rank`、成交市场输入、`realized_return`、`benchmark_return` 必须逐位相等，不允许数值容差。信号诊断字段（`signal_rank_score_overlap_corr`、`signal_rank_score_churn`）是派生统计量：当前引擎用 `np.corrcoef`，legacy 用 pandas `.corr()`，两者在 arm64 上相差 1 ULP、在 x86-64 Linux 上逐位一致，因此按 1e-12 绝对容差比较，不作为差异根。该容差只放宽数值大小：存储 dtype 与 NaN 位置仍须逐位一致，且容差本身有边界测试锁定（1 ULP 级差异通过、量级更大的漂移失败）。
2. Internal issue #240 允许差异的根字段固定为 `account.cash_end`、`account.top_turnover`、`account.trading_cost`。测试必须以常量断言该集合，不能通过修改表契约静默扩大。
3. 现金规则会通过下一交易日账户状态传播到目标权重、订单名义金额、实际成交、持仓市值和 NAV/收益派生列。这些字段不是新的差异根：测试必须穷举每个差异字段的直接父依赖，禁止用“晚于首次现金受限日期”或“前一日任意账户列不同”作为整行豁免。具体传播边界为：
   - 普通等权选股的 `target_weights.target_weight` 不依赖现金，必须保持相等；`qlib_topk_drop` 的保留标的权重只接受同标的前日持仓金额或前日 NAV 差异，新买入权重只接受前日现金、实际卖出回款/费用或 NAV 差异。
   - 订单 `prev_notional` 只接受同标的前日 `holdings.end_notional` 差异。目标金额、金额差、权重和方向分别沿目标权重/NAV、前后金额、金额/NAV、金额差传播；最小交易阈值抑制的订单允许从本行前持仓权重传播到目标权重。
   - 成交的订单镜像字段只接受同订单主键的对应字段差异。成交金额只接受本订单请求金额差异、当前现金受限买单，或执行顺序之前的已验证现金预算差异；预算差异仅影响后续买单，不豁免卖单和 hold。成交数量、权重、费用和状态沿本行金额、订单或预算的直接依赖传播。
   - 持仓 `end_notional` 只接受同标的前日持仓金额或同日成交金额差异；`end_weight` 只接受本行金额或同日 NAV 差异。全局 NAV 变化不能单独解释无关标的的持仓金额变化。
   - 账户 `nav_before` 只接受前日 `nav_end` 差异；敞口、NAV、毛 NAV、收益及 cost drag 分别沿同日持仓金额、现金/敞口、NAV/费用和各自直接父账户字段传播。三个既定根字段仍须通过独立账务复算。

Coordinator 的执行拓扑固定为 sell -> buy -> hold。每个交易日的 `execution_sequence` 必须从 0 连续递增，orders 与 fills 的执行主键顺序必须完全一致。Legacy 的展示行序不作为执行顺序来源；选股排序由 target weights 的原始主键顺序和 `rank` 逐位对账。

所有现金传播后的当前路径数值还必须独立满足订单恒等式、成交/费用公式、持仓滚动、NAV 守恒、现金非负和收益派生关系。这样既验证与 legacy 相同的决策和市场语义，也防止一条内部自洽但无法沿现金状态转移追溯的错误轨迹被放行。

### 5. 执行引擎（Backend）与记账口径（Accounting Profile）边界约定

为了消除公开回测 API 与执行器内部记账口径的术语歧义，系统严格确立以下分层定义：

1. **公开回测引擎（Backend）边界**：
   - **`portfolio_v1`（生产推荐原生引擎）**：完全基于 `execution_schema 1.1.0` 与统一 `execute_daily_intents()` coordinator 构建。原生支持非线性市场冲击模型（`impact_model="sqrt"`）、ADV 无前视滚动计算、买入预算二分求解与资金容量敏感度评估（`capacity`）。
   - **`qlib_daily_v1`（基准对照适配引擎）**：委托给开源 Qlib 的 `SimulatorExecutor` 与 `Exchange` 执行，作为与外部 Qlib 生态横向对比的对照基准。本项目的原生 Qlib 适配路径尚未接入此次 ADV 冲击模型（不代表上游 Qlib 没有其他冲击成本扩展），因此此适配路径**明确不支持**本次非线性市场冲击成本配置。当在 `qlib_daily_v1` 下配置 `impact_model != "disabled"` 时，`DailyBacktestRequest` 合约构造及执行调度器均严格 fail-closed 抛出 `ValueError`，引导用户使用 `portfolio_v1`。

2. **记账口径（Accounting Profile）边界（仅作用于 `portfolio_v1` 内部）**：
   - **`forward_return`（前瞻收益口径）**：仅用于复现历史收盘成交基线。此路径直接记入相邻期收益，若按开盘成交，开盘至下一日收盘的时间区间会重叠，导致重复计入收益。配置校验和直接调用均要求 `entry_price=close`。新 model-bench 评测须使用 `qlib_daily`。历史收盘配置可重解析以核对摘要，须使用原运行的代码版本复现原结果。比较组拒绝 `forward_return`。底层引擎、配置默认值与 `backtest_request/v1` 默认使用 `qlib_daily`。
   - **`qlib_daily`（Qlib 日度逐日盯市口径）**：每日按实际执行价格和收盘盯市价格重估持仓市值与现金账户，精确复现日度连续交易账务。
   - **双 Profile 冲击成本一致性**：在 `portfolio_v1` 内部，两种 Accounting Profile 共享同一套底层调仓执行器 `execute_daily_intents()`。在相同输入订单、成交价格、ADV 与冲击参数下，两者输出的成交审计列（`participation_rate`、`impact_bps`、`impact_cost`、`total_cost`、`fill_notional`）完全一致（已由 `test_dual_profile_impact_cost_consistency` 测试硬约束锁定）。

3. **组合构建字段的收录原则（`strategy`）**：
   - `backtest_request/v1` 的 `strategy` 只收录两个后端都能解释、或在 `qlib_daily_v1` 下能 fail-closed 的字段；本地 `run_portfolio_backtest` 上的其他构建旋钮（`stable` 缓冲带、`signal_stability` 滞回等）不进契约，直到有跨池证据支持。
   - `rebalance_every_n_days`（默认 `1`）是 `strategy` 中追加的调仓周期字段，依据是 alpha-loop 的三池换手扫描（2026-10-27）：每 5 / 10 日调仓是三个池都起作用的旋钮，而缓冲带和滞回没有证据。语义是在 `qlib_topk_drop` 规则不变的前提下每 N 个有信号的执行日决策一次，中间各日照常盯市；预算策略与 `risk_degree` 不随之改变。`portfolio_v1` 透传给引擎；`qlib_daily_v1` 遇到 `!= 1` 时合约构造与调度器均 fail-closed，因为 Qlib `TopkDropoutStrategy` 没有这一步。默认值不变，`resolved_request` 清单多出该键属兼容性变更。
   - 调仓相位：锚点是请求窗口内第一个有信号的执行日，计数只在有信号的日子递增，平移 `start_time` 即平移相位。两个后端的结果清单都带 `rebalance_anchor_date`（`portfolio_v1` 写该锚点，`qlib_daily_v1` 为 `null`，因为 Qlib 每日都决策、没有相位）与 `qlib_reconcilable`（能否与 `qlib_daily_v1` 对账；请求属性由 Qlib 后端的 fail-closed 条件派生，而不是单独判断调仓周期，所以开了 `impact_model` 或非 legacy 参考模式的请求同样为 `false`；最终结果还要结合实际参考输入判断，详见第 6 节）；下游报告行用后者标注「仅 portfolio_v1」。
   - 并列分数（internal issue #378）：`qlib_reconcilable` 只表示「规则对齐」，请求属性跑之前可确定，但结果清单还需结合运行时参考输入收紧；即使结果为 `true`，也不承诺有并列分数时两个后端逐位一致。原因是 Qlib `TopkDropoutStrategy` 用 `sort_values(ascending=False)` 排序，并列分数的先后没有定义（随数组长度和排序实现变化），而 `portfolio_v1` 按股票代码升序打破并列。只有某个截断点两侧的分数相等时，两边才可能选得不一样。需要检查的截断点有两个：卖出截断（持仓与候选合并排序后的倒数 `n_drop` 个）、买入截断（未持仓股票按分数排序后取前 `buy_count` 个）。Qlib 先取候选 `today`（未持仓股票前 `n_drop + topk − 持仓数` 个）再从中取前 `buy_count` 个买入，因为 `buy_count` 不超过候选数，买入集合就是未持仓股票的前 `buy_count` 个；候选截断上的并列只交换两只都不买、分数又相同的股票，合并排序里的位置也不变，不影响决策，所以不单独检查（否则空仓时第 `topk + n_drop` 名与第 `topk + n_drop + 1` 名并列就会误报，比如 Top50 Drop5 的第 55、56 名，而这从不改变买入，internal #380 评审）。并列完全落在选中集合内部时不影响决策，不计。这是信号层面的事实，所以单独作为结果字段 `selection_ties: {boundary_tie_days, first_boundary_tie_date}` 写进 `portfolio_v1` 的结果清单，日期是执行日；`qlib_daily_v1` 写 `null`，因为 Qlib 那一侧的并列顺序本身没有定义。以 `first_boundary_tie_date` 为准：在此之前两个后端可以逐位对账，从这一天起持仓就可能不同，之后的并列天数只反映 `portfolio_v1` 自己的持仓路径。`portfolio_v1` 不模仿 Qlib 的并列顺序：要逐位复现，得同时复现三处排序各自的输入顺序和 numpy 排序的实现细节，pandas 或 numpy 升级后会悄悄失效。


### 6. 日级参考状态消费契约（Internal issue #334 第一阶段）

- `portfolio_v1` 通过 Python API 消费按日、标的唯一的参考面板；字段及参数以 `portfolio/reference.py`、`DailyExecutionSpec` 和配置参考文档为准。数据生产和读取仍属于上游边界，kernel 不反向导入 model_bench。
- `trade_date/wind_code` 仅是 `datetime/instrument` 的列名别名，代码值仅去除首尾空白，不自动转换代码体系；参考面板与执行面板须使用相同格式，接入 Qlib 时使用 `SH600000` 等代码，自定义执行面板可使用双方一致的自定义代码。`reference_min_match_ratio` 在 `required` 模式检查匹配率；`causal_open` 还要求该值精确为 `1.0`，并由 `DailyExecutionSpec`、eval 配置、参考面板准备和 portfolio 引擎入口共同 fail-closed；`optional/legacy` 即使零匹配也按缺失输入回退，不额外告警或报错，调用方应核对清单中的行匹配统计。
- 请求序列化及 `resolved_request.execution` 新增 `reference_mode/reference_min_match_ratio`，默认 `legacy/1.0` 也会输出，未使用参考功能的请求同样如此；`backtest_request/v1` 版本不变，但对完整序列化请求取哈希的下游须预期指纹变化，并按实际策略更新缓存或去重基线。
- `legacy` 无参考输入时保留历史行为；显式面板或内联参考列仍会启用参考处理，现有 `portfolio_v1` eval YAML 路径也可能因 feature panel 的内联列进入该逻辑。`optional` 允许部分输入，缺失或无效字段保留既有执行标志并记录未知、回退统计。`required` 严格检查行覆盖与状态编码；显式参考面板缺失字段不能从执行面板同名旧列借用，非停牌、非豁免且有行情的活动行必须具有有限、正值、上下限有序的完整原始价格组。`close_raw` 可以作为执行面板的原始收盘观察值，但必须在 manifest 中标记其来源；已有执行标志不能替代参考状态或限制价校验。
- 有效参考价格优先于旧涨跌停标志；停牌、缺行情及涨跌停豁免状态按参考契约处理。原生 `qlib_daily_v1` 拒绝非 legacy 模式，并拒绝任何模式下显式传入的参考面板，禁止静默忽略输入。
- 最终结果的 `manifest.qlib_reconcilable` 等于请求属性与“实际未启用参考处理”的合取；因此即使请求模式为 `legacy`，实际使用参考字段时也为 `false`。结果中的 `reference` 清单记录来源元数据、全字段覆盖率、逐字段缺失/无效/所需输入回退行数、实际保留旧标志的行数及能力缺口；缺失价格在停牌/豁免行不计为执行回退。字段来源区分显式参考、内联执行面板、执行面板原始收盘观察值；原始收盘仅在参考源完全缺该列时允许补充，不逐格填充参考源无效值。这些记录不证明数据本身是官方快照。
- 独立源读取由应用层 `model_bench.data.execution_reference` 复用 data-connector 完成，kernel 仅接收注入的 `ReferencePanelLoader(request, execution_panel)`；显式帧与 loader 互斥，原生 Qlib 后端均拒绝。读取范围由实际执行面板确定，包含历史/ADV 预热；不以状态表反推证券范围，不以 bar/factor 行替代缺失的状态行。
- eval YAML 的 `execution.reference_mode/reference_min_match_ratio` 经 typed input/e2e 传递；`backtest.reference` 支持独立 CSV/parquet、物化 dataset_store 或线上数据源。独立文件按读取的同一份字节计算并校验 SHA-256，真实数据版本以内容摘要标识；声明标签不冒充 catalog 数据集版本。源缺失或哈希不符拒绝加载，`optional/legacy` 仅对已成功加载输入中的数据缺口保持回退。
- 独立参考为显式 opt-in：缺省/null 保持内联行为，空映射继承顶层参考的适用来源/映射字段，局部显式来源切换清除冲突的继承来源；生效配置与来源进入审计。不得将数据阶段专用配置整段传入执行读取器。
- 强制比较契约中的独立文件与映射文件必须声明并核对内容 SHA-256；受摘要保护的 eval 文件路径可移动而不改变比较分组，摘要仍是锁定的语义字段。未锁定文件在非强制契约下保留路径敏感性。未启用参考功能的共享默认配置不得因写入无操作参考默认项而改变历史比较指纹。
- canonical dataset_store/线上来源的内容摘要目前仅提供运行时审计，未实现预运行快照身份锁定；相同配置分组不能证明底层内容一致。此限制与文件内容锁定及 internal #333 开盘可得性边界分别说明。
- 公共结果与 eval 持久 manifest 保留消费审计，并追加输入来源、各数据集版本/内容摘要/查询范围/物化 provenance、代码映射身份和价格口径依据；文件口径声明不等于官方正确性证明。`legacy_close` 的开盘请求仍记录日终 `close_raw` 观察值并保留 `market_open_causal=false/availability_verified=false`；`causal_open` 改用 `open_raw`，但当前日频路径固定 `availability_verified=false`，不能据此把源验收为开盘前可得。官方历史样本对账须具有独立、可追溯的源证据，旧期望标志只能作漂移检查。
- `legacy_close` 保持历史兼容语义，涨跌停按日线 `close_raw` 判定；`causal_open` 只允许开盘成交，必须使用按日参考中的 `open_raw` 与 `high_limit/low_limit` 判定开盘门控，不读取同日收盘涨跌幅或 `close_raw` 生成该门控。日线快照仍需在 manifest 中记录 `market_open_causal` 与 `availability_verified`；前者只说明门控字段已切换为 `open_raw`，后者在当前日频路径固定为 false，attrs 声明不构成可得性证据；严格字段证据由独立观察后执行协议验证。Qlib `qlib_daily_v1` 不支持 `causal_open`，应使用 `portfolio_v1` 并显式提供执行面板和参考面板。

- `causal_open + required` 按实际执行键校验 `limit_exempt_basis / limit_exempt` 组合：`vendor_sentinel/listing_rule` 要求 `true`，`none_unchecked/none_bar_checked` 要求 `false`；后者仅保持普通限价决定，`none_bar_checked` 仍是后验审计标签。`bar_breach` 不得作为开盘豁免输入；矛盾组合、缺失/未知依据、非法布尔均在下单前拒绝。严格布尔解析不得将未知转为false。保留完整执行键，守卫与字段审计共用组合规则；合法组合不证明历史发布/同期接收，`availability_verified=false`。`legacy_close` 维持旧投影及交易兼容。
- Wind 开盘快照审计使用 `wind_opening_crosscheck/v2`：聚合范围严格 `<09:30:00`，输入同时含 `min/max(raw_time)` 并逐一校验。09:30:00 的秒级快照可能混入连续竞价成交；旧聚合缺少最晚时间时拒绝核验，历史产物保留原件。
- 停牌门控仍消费按日的 `paused/has_bar`：`has_bar` 表示整日行情存在性，`has_bar=false` 会阻断执行，不等同于开盘时已知的不可交易状态。`causal_open` 只修正涨跌停价格观察时点，未实现盘中临时停牌事件的时点重放；若源未提供可追溯的开盘状态、限价历史版本及可得时间，不得将其解释为生产全链路因果执行。
- canonical 数据集读取按实际门控模式选择字段：`legacy_close` 仅请求 `close`，恢复引入 `causal_open` 之前的 `daily_bar.content_sha256` close-only 口径；`causal_open` 请求 `open/close`。旧 close-only 物化库通过 parquet schema 判断是否有 `open`，不解析异常文案；没有原始开盘价时仍由 kernel 按 required 契约校验拒绝活动行。对于已按 open+close 生成摘要的 legacy_close 运行，升级后审计摘要会变化；该投影调整不改变交易语义，历史 manifest 应保留原件并结合 requested_fields 比较。

- eval 配置默认值解析统一将 `limit_gate_mode` 去除首尾空白并转为小写，参考读取、校验、typed input 与持久配置消费同一规范值；不修改调用方原配置。`contract_digest` 对显式模式采用相同规范值，同义拼写不产生不同语义身份；不注入缺省字段，既有规范拼写与省略字段的摘要保持不变。完整 `config_digest` 仍记录原始配置身份；直接构造公共 `DailyExecutionSpec` 继续要求规范值。
- 执行模式能力必须显式声明。后端支持的 `limit_gate_mode` 集合由 `backtest_api.contracts.SUPPORTED_LIMIT_GATE_MODES` 定义，并驱动：两个后端进入执行前的 fail-closed 守卫、`qlib_reconcilable` 的推导，以及结果 `manifest.supported_limit_gate_modes`。模式词表本身（时间观察字段的合法取值）仍由 `DailyExecutionSpec` 与 `portfolio/*` 校验，与后端能力表分开；新增一种模式仍需同时改词表与各后端能力表。守卫覆盖的入口是 `backtest_api` 的 `DailyBacktestRequest.__post_init__`（两个后端在请求建立阶段检查，`_run_portfolio_v1` 保留执行前防御）、eval 配置期的 `validate_portfolio_v1_eval_requirements`，以及框架端点 `run_portfolio_backtest_e2e`（后者覆盖 `build_portfolio_backtest_input` 直连与 `factors/backtest/portfolio.py`）。**已知边界**：直接调用 `engine.run_portfolio_backtest` 不过后端能力表——engine 只认模式词表，后端能力属于编排层概念，且 engine 内无 backend 实体；`causal_open` 的 `reference_min_match_ratio == 1.0` 是独立的语义契约，仍在 engine 内 fail-closed。不支持的模式必须在请求建立阶段报错并列出可用模式，不得静默回退到收盘门控，也不得在结果中伪称已执行该模式。当前 `portfolio_v1` 声明 `legacy_close/causal_open`，`qlib_daily_v1` 仅声明 `legacy_close`。
- 成交假设也是契约的一部分，不能隐含。开盘模式下引擎按执行面板中由 `entry_price=open` 选择的 `open` 成交，公共 API 对应 `deal_price=open`。执行价的复权口径由输入管线决定，接口不保证所有显式面板都已复权；门控字段 `open_raw` 必须与 `high_limit/low_limit` 使用相同的原始价格口径。执行价与门控价的字段角色不同，数值可以相同，不得拿复权价格直接比较原始限价。`backtest_api` 固定 `fill_model=full`；eval 路径允许 `execution.fill_model=partial`，此时假设中“全部成交”的部分进一步减弱，但“成交价即开盘价”的价格假设不受影响。在该成交口径上假设看到开盘价后仍能按同一集合竞价价格成交。这是理想化的成交假设，不保证偏差方向，也不构成可执行性证明；`full` 成交未验证开盘成交量约束或排队位置。日频数据无法证明排队位置、成交概率或成交方向，触及涨跌停也不等于任何排队订单都不可能成交。`limit_trade_mode` 只描述方向假设。若策略需要先观察开盘再下单，应另行声明下单截止时点与随后可成交的价格。日线快照证据、价格一致或回测收益均不能替代这一假设的验证。

- 历史开盘事件核验与生产时点可得性须分项签收：历史 L1/逐笔档案可交叉核验开盘事件的价格和时钟，仍需核验消费截止前的状态/限价版本及相应可得依据；事件时钟、事后回灌时间和价格一致不能替代这些证据。开盘片段缺失不得反推停牌，亦不得删去该执行键以提高覆盖率。离线交叉核验结果不得直接提升生产可得性标记。

本 SPEC 的 1.3.0 在 1.2.0 兼容参考输入的基础上，新增后端执行模式能力声明与成交假设声明；`execution_schema` 仍为 1.1.0，`backtest_request` 仍为 v1。

## 变更规则

- **破坏性变更**：
  - 修改 FillResultBatch 或 AccountResultBatch 的已有字段名、dtype 或状态枚举取值；
  - 变更现金不变量或放松现金非负硬约束；
  - 变更 `backtest_request/v1` 的 start_time 裁剪逻辑；
  以上变更必须升级主版本号（例如 execution_schema 2.0.0），且本 SPEC 必须标为 superseded 并指向新规。
- **兼容性变更**：
  - 在 Schema 中追加可选审计列；
  - 在容差范围内优化浮点数累加算法；
  属于非破坏性演进，次版本号递增。


### 信号身份（internal #372）

`run_daily_backtest` 先把 score 规范化、裁到请求窗口 `[start_time, end_time]`，再对裁剪后的帧计算 `manifest["signal_hash"]`。所以哈希只覆盖实际交易的窗口，不是整份 score。这两步的定义由 `backtest_api` 公开：`scope_score_frame(signal, request)` 返回被交易的那一段，`score_hash(signal)` 就是 `signal_hash` 的定义，结果满足 `manifest["signal_hash"] == score_hash(scope_score_frame(signal, request))`。下游（如 alpha-loop 的 adapter）核对 score 身份时必须用这两个函数，不能自己重新实现编码，这样 kernel 改动定义时下游自动跟上。改变裁剪规则或哈希编码，都属于上面「`backtest_request/v1` 的 start_time 裁剪逻辑」一类的破坏性变更。

### Internal issue #88 数据与容量证据

ADV 使用面板交易日历上前 N 日的原始人民币成交额。标的缺失日不跳过，窗口缺失时阻断成交；调用者必须提供完整交易日历覆盖的行情，不能用复权价格乘成交量代替成交额。Qlib panel loader 开启模型时加载 N 日历史预热；评分的 start_time 裁剪规则保持不变。

容量报告按每档资金重新执行策略，净收益以初始资金为分母，费用直接汇总 fills.total_cost。缺失 ADV 或有订单但没有成交不能视为容量充足；未找到可行档位时报告 0（仅表示未找到已验证容量，不是理论容量为零）。所有档位均可行时 max_capital 仅为已测试下界，is_constrained=false，不得解释为数学上限。混合结果只有在采样可行性单调且有边界时二分，保存二分点；非单调结果报错，要求细化档位。该容量是指定样本、策略与阈值下的估计，不保证更大资金的策略轨迹单调。

开启模型的独立验证由 test_capacity.py 中双口径买卖轮换、首日费用净收益与逐笔费用核算，以及 test_execution_coordinator.py 中公式、现金预算、上限、缺失 ADV 测试承担。旧 reconciliation fixture 不重新生成，不扩大允许差异根或数值容差。


### 独立参考读取入口与源设置身份

- 公共读取器默认以 `reference_scope="reference"` 接受顶层读取器设置；完整应用配置须显式选择 `reference_scope="eval"`，按 `eval.backtest.reference` 解析与校验，缺失/null 不启用。eval pipeline 使用同一显式入口，避免两段配置的优先级歧义。
- 被实际消费的 `highfreq_config_path` 在强制契约下须声明 `highfreq_connection_sha256`：绑定完整 extends 链解析、局部连接覆盖后的 host/port/database/settings，使用 `clickhouse-source/v1` 规范及连接器默认值；不绑定认证字段、凭据环境值或线上数据。运行时校验同一已解析设置对象，错误在查询前拒绝。未消费的物化库备用连接不要求身份。
- ablation 在解析有效参考源后投影共同契约，不重新解析被删成半成品的配置。路径移动不隐藏摘要变化；换参考内容须声明对应摘要维度。原始完整配置校验仍严格执行。
- 保留历史契约表示：全局 reference 路径仍受既有锁定，eval 内显式 null 和缺失也不统一归一化；这些边界不改变参考运行语义。


## 独立的观察后执行协议（internal #333）

`portfolio_post_open_v1`通过`PostOpenBacktestRequest/run_post_open_backtest`执行`observe_then_trade_prints/v1`；它不属于`DailyExecutionSpec.limit_gate_mode`词表，也不能通过eval日频入口或Qlib隐式选择。公共日频入口对错误请求类型显式拒绝。完整输入与记账边界见`docs/guides/post_open_execution.md`。

订单数量在固定观察时点确定，提交需正延迟；按之后的逐笔事件顺序约束价量、手数和现金，同时间戳跨标的先买后卖。无成交价则到期，不填回日线open。此为价量代理研究撮合，不认证队列成交或系统同期接收。

严格输入消费被操作者批准、内容固定的字段事实，校验生效区间和市场可得时间。日终has_bar及后验high/low推断不得作为状态/豁免依据；未知拒绝，真实事前豁免保留。日频参考attrs的verified布尔值仅是调用方陈述，不能提升availability_verified；该输出在旧日频路径固定为false。新协议的temporal_validation_passed只表示批准证据的时点检查，不能替代来源真实性及实际成交验收。既有历史manifest保留原件，升级后的声明差异应单独解释。


### 离线时点输入生产与观察价生命周期

`model_bench.data.post_open_bundle` 是可选的离线生产入口，使用独立 `post_open_build_plan/v1` 与 `post_open_bundle_build/v1`，不改变既有请求和日频模式。字段列表和优先政策以代码为准，使用说明见 `docs/guides/post_open_bundle.md`。来源字节、计划和定量价格政策均固定内容身份；缺事实保留完整原始执行键并拒绝生成可回放束，不能用退出码或构建成功宣称完成执行。

竞价成交候选的有效窗口固定为 `[09:25:00,09:30:00)`；`previous_close` 候选必须声明同口径 `price_factor` 与 `corporate_action` 结论，生产器对活动键核对因子并阻断声明公司行为的上一收盘价，已确认停牌键不消费定量价，风险仍保留在候选审计与计数中。声明为 `historical` 的回放束必须绑定生产者 provenance；手写束也可提供满足约束的来源记录，检查其存在、SHA、版本和标记一致性不认证来源真实性或生产器身份。

观察价服务于观察时定量，过期后不应作为无关的撮合拒绝条件；撮合仍需当时有效的状态、限价及复权因子，已有订单数量不回写。原始逐笔事件时钟不能自行充当可得时钟，Wind适配需独立的逐事件可得事实；整数序号不得经浮点损失。同钟、截止、量价现金及队列证明边界沿用原协议。构建器不认证生产者陈述或导出完整性，也不提升系统实际接收声明。

## 日频独立滑点费用契约

默认legacy保留历史总费率覆盖与合计最低费。显式separate_slippage使用基础费取最低值后另加独立滑点及冲击，零成交不收费；现金预算与实际成交使用同一费用规则。public API与portfolio_v1研发YAML/typed路径、pandas/numpy及两会计口径使用相同契约，Qlib拒绝新模式。费用子结构拒绝未知或错层字段。研发配置在 legacy 下拒绝显式非零滑点与任一单边费率并用，省略滑点时沿用历史回退。其他 backtest 字段的宽松边界不变。生效参数、最低费范围、覆盖项与cost_contract_version写入公共及eval清单。具体可运行配置与序列化哈希兼容说明见[独立滑点说明](../docs/guides/daily_independent_slippage.md)。
