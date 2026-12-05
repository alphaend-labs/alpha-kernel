---
id: SPEC-0005
title: 因子评估 policy
status: active
version: 2.1.0
owner: factor-kernel
implementation:
  - packages/factor-kernel/src/factor_kernel/semantics.py
  - packages/factor-kernel/src/factor_kernel/factors/specs.py
  - packages/factor-kernel/src/factor_kernel/factors/expr/operators.py
  - packages/factor-kernel/src/factor_kernel/factors/expr/capabilities.py
  - packages/factor-kernel/src/factor_kernel/factors/expr/execution_plan.py
  - packages/factor-kernel/src/factor_kernel/factors/expr/evaluator.py
  - packages/factor-kernel/src/factor_kernel/factors/expr/definedness.py
  - packages/factor-kernel/src/factor_kernel/factors/panel.py
  - packages/factor-kernel/src/factor_kernel/data/qlib.py
  - packages/factor-kernel/src/factor_kernel/factors/expr/pandas_panel_materializer.py
  - packages/factor-kernel/src/factor_kernel/factors/external_fields.py
  - packages/factor-kernel/src/factor_kernel/registry/field_registry.yaml
  - packages/factor-kernel/src/factor_kernel/conformance/adapters.py
  - packages/factor-kernel/src/factor_kernel/conformance/reference_oracles.py
verification:
  - packages/factor-kernel/tests/test_factor_semantics.py
  - packages/factor-kernel/tests/test_factor_operator_registry.py
  - packages/factor-kernel/tests/test_operator_missing_semantics_behavior.py
  - packages/factor-kernel/tests/test_qlib_delegated_missing_semantics.py
  - packages/factor-kernel/tests/test_qlib_ema_missing_semantics.py
  - packages/factor-kernel/tests/test_execution_plan.py
  - packages/factor-kernel/tests/test_semantic_golden.py
  - packages/factor-kernel/tests/test_matrix_harness.py
  - packages/factor-kernel/tests/test_reference_oracles.py
  - packages/factor-kernel/tests/test_external_fields.py
  - packages/factor-kernel/tests/test_node_definedness.py
  - packages/factor-kernel/tests/test_membership_provider.py
  - packages/factor-kernel/tests/test_rolling_moment_conformance.py
reconciliation:
  - docs/reference/operator_semantic_mappings.md
  - packages/factor-kernel/tests/golden/operator_semantic_baseline.json
supersedes: []
---

# SPEC-0005 因子评估 policy

字段清单、取值枚举、`CANONICAL_DAILY_V1` / `STRICT_WINDOW_DAILY_V1` 两个 profile 的事实来源是 `factor_kernel/semantics.py`。本文件不复制它。

跨来源算子的语义映射表在 `docs/reference/operator_semantic_mappings.md`，那份表本身就是规格，本文件不重复。

## 这份契约的核心主张

**run 拥有统一 policy 值，算子拥有自身的结构语义。**

`FactorEvaluationPolicy` 仍是一次 factor run 内所有表达式共用的 NaN / rolling /
min-periods 合约：它提供 `min_periods` 阈值、panel alignment 与非有限输出处理等选择，算子不能
因来源不同而静默覆盖这些值。

但 run policy 不能替代算子的数学结构。固定窗口是否按 factual row 推进、窗口成员中的 NaN 是排除
还是传播、递归状态在缺口上保持还是衰减，属于 executable primitive 自身的语义。它们由
`OperatorSpec.missing_semantics` 声明，不是面向调用方的 run 级旋钮。

数学定义确有差异时，正确做法是**新增带语义后缀的显式变体**（`TS_MAD_MEDIAN`、
`WMA_EXP_DECAY_0P9`、`TS_PCTCHANGE_ZERO_FILL`），在映射表登记，并由显式 source profile
触发。反面做法是让同一个 canonical 名在不同上下文下算出不同结果。

## 算子级缺失语义

契约按可观测状态模型分为 tagged variant，而不是一组适用于所有算子的平铺字段：

| variant | 字段 | 当前取值 |
|---|---|---|
| `rolling/drop_missing` | `clock` | `factual_rows` / `valid_observations` |
| | `output` | `emit_reduction` / `require_current` |
| `rolling/propagate_missing` | 无附加字段 | 任一窗口成员缺失时整次归约缺失 |
| `recursive` | `transition` | `hold` / `decay` |
| | `output` | `mask` / `emit_state` |
| | `eligibility` | `rolling_valid` / `cumulative_valid` |

`propagate_missing` 一旦成立，缺失行是否占窗口槽位以及当前行是否必须有效都无法从输出观测，
因此该 variant 不携带 `clock` / `output` 占位字段。未来若归约支持部分传播，需要新增可观测
variant，而不是解释这两个死字段。

这些字段由 planner 从当前 registry 解析并固化到最终 executable primitive 的
`ExecutionPlanNode`。本地 materializer 必须读取该节点契约：能由当前 kernel 兑现的组合直接
执行，不能兑现的组合显式失败，禁止忽略声明继续沿用内核隐式行为。run policy 仍决定资格阈值；
`eligibility` 说明递归模型如何累计有效观测来应用该阈值。

契约所有权在最终 executable primitive：

- primitive 直接声明一个 tagged contract；
- 纯 primitive alias 通过 `missing_semantics_source` 引用唯一声明；
- planning 前 lowering 的算子不重复声明，由展开后的 DAG 继承；
- lag、cumulative、full-domain、cross-sectional、elementwise 与 external 模型暂不纳入本契约；
- planned/unsupported 算子在成为 runnable 之前不得冻结未验证的缺失语义。

default registry 在模块加载时执行完整性审计。新增 runnable `rolling` / `recursive` primitive
若没有直接声明或显式来源、声明模型与 `window_semantics` 不一致、或 lowering DAG 重复声明，
都会立即失败。生成的 operator registry 文档从同一对象导出 direct、inherited 与 lowered-DAG
状态。

`test_operator_missing_semantics_behavior.py` 提供算子无关的 gap property probe，用实际执行行为
验证初始声明；声明对声明的枚举测试只能防止后续漂移，不能证明首版登记正确。probe 自动遍历
direct primitive 与 alias，并同时覆盖 pandas / numpy backend。evaluator/materializer 开始读取
这些字段时必须保持该门通过。

probe 的构造避开算子自身的 `min_window` 下界，以 strict policy 的有效计数判断 `clock`，
并使用对 policy 中性的 inner expression，避免把 wrapper 遮罩误判为外层算子语义。多序列算子
必须在每个 series 参数上分别注入 member/current gap；`require_current` 表示任一当前行输入缺失均
不输出，输入位置之间行为不对称直接判失败。单轴变异测试要求每个字段变化要么得到与新契约
一致的行为，要么被 kernel capability 显式拒绝。

### 当前执行能力与默认路由边界

“执行或拒绝”不是两种数量对等的能力。当前只有 rolling 的
`output: emit_reduction -> require_current` 具备改变行为的执行能力，由统一 current-row mask
执行；成员模型、窗口时钟和 recursive 三轴目前是 fail-closed capability check。尤其 recursive
的 `transition / output / eligibility` 只校验 kernel 固有行为与声明相等，不会按 custom contract
切换算法。反向测试为每条变异固定 `execute` 或 `reject` 预期，禁止某条能力从执行退化为拒绝后
仍然通过，也禁止忽略契约继续执行。

完整的变异分支清单由
`test_operator_missing_semantics_behavior._single_axis_missing_semantics_mutations` 声明，并由
`test_single_axis_mutation_outcome_inventory` 固化；它是能力范围和统计数的唯一事实源。默认
policy 下的 Qlib、frame 与 rewrite 路由清单则由
`_EXPECTED_DEFAULT_CONTRACT_ROUTES` 声明，并由 `test_missing_semantics_default_route_inventory`
从真实 execution plan 校验；路由范围和统计数以该清单为准。

behavior probe 为了隔离外层算子语义，会用 policy-neutral wrapper 将表达式强制拉回本地路径；
所以它证明本地 materializer 的能力，不自动证明整体下推算子的 Qlib 实现符合声明。
`TS_RANK` 默认整体下推且声明 `require_current`，是该边界的直接例子。

Qlib provider 的已验证缺失能力由
`QLIB_DELEGATED_MISSING_SEMANTICS_CAPABILITIES` 独立声明，并按 Qlib 实现名复用；它表示
“provider 实际保证什么”，不能从 `OperatorSpec.missing_semantics` 这个“算子应该是什么”的声明
自动导出。planner 将两者同时固化到 `ExecutionPlanNode`，只有精确相等时才允许整体下推；能力缺失
或契约不相等时，节点必须回落到本地 materializer，再由既有 execute/fail-closed 门处理。默认
registry 的 19 个 Qlib canonical 算子均已匹配能力，因此生产路由和数值不变；自定义 registry
修改契约后不能再静默沿用 Qlib 原生行为。

`test_qlib_delegated_missing_semantics.py` 直接遍历 provider capability，对 14 个 rolling Qlib
实现验证 drop-members、factual-row clock 与 current-row output；不再复制 19 个 canonical 名单。
canonical `EMA(x, n)` 的 recursive 三轴继续由 `test_qlib_ema_missing_semantics.py` 单独审计，默认
实现符合 `transition=decay`、`output=emit_state`、`eligibility=cumulative_valid`。两组测试都直接
调用真实 Qlib operator，不以本地 materializer 代替委托实现；真实 EMA 数据记录见
`docs/reference/operator_semantic_mappings.md`。

`TS_MAD_MEDIAN` 已在 internal #212 选择 `factual_rows / drop_missing / emit_reduction`。它的具名差异是
`median(abs(x - median(x)))` 这一定义，而不是 AlphaLoop callback 使用 `np.median` 时顺带产生的
窗口级 NaN 传播；来源文档也只声明前者。默认 policy 因此排除窗口内缺失成员，并继续按 factual row
推进窗口；strict-window policy 仍会因有效成员不足而拒绝输出。该选择有意让缺口窗口的 NaN mask
偏离来源 callback，以避免一次缺口继续吞掉后续 `window - 1` 根有观测行。真实数据影响与独立
drop-missing oracle 对账见 `docs/reference/operator_semantic_mappings.md`。契约模型仍保留
`rolling/propagate_missing` 供未来具有明确传播定义的 primitive 使用，但当前默认 registry
不再有采用该模型的算子。

解析后的契约也是执行 identity 的一部分：批级节点复用签名与表达式磁盘缓存键都必须包含整棵
执行树的 `missing_semantics` 和 `delegated_missing_semantics`，避免自定义 registry、算子契约或
provider capability 升级命中旧结果。首次接入本规则时缓存版本升级为 `factor_evaluator_v7`；Qlib
委托门接入后再升级为 `factor_evaluator_v8`，避免契约不匹配的自定义 registry 复用旧的静默下推结果。

Qlib 整体下推节点同时携带解析后的算子契约与 provider capability；两者匹配时由 Qlib 代执行，
不匹配时本地 materializer 接管。`EMA($close, n)` 的通用 probe 通过 window-1 wrapper 验证本地
pandas 路径；另有直接 Qlib 依赖探针和真实 CSI300 对账为默认委托路径背书。该结论只覆盖 canonical
接受的正整数 `n`，不覆盖 Qlib 原生 `n == 0` expanding 或 `0 < n < 1` alpha 分支，也不声称解决
递归算子的 query-start 初始化问题。
当前 Qlib 扩窗只取 `n - 1` 行，属于独立的 history boundary；真实数据审计用 2018 年 history、
2019 年起输出隔离了这一边界。

## 节点定义域：观测、成分与定义是三件事

一个键（日期 × 标的）上有三个互不替代的事实：

1. **观测**：provider 有这一行（`PanelDomain.observation_mask`）。值可以是 NaN，比如停牌。
   它是滚动算子的时钟：窗口按标的自己的观测行推进。
2. **成分**：标的当天属于 run 的 universe（`UniverseMembership`，整个 run 共用一份）。
3. **定义**：当前表达式节点在这个键上有定义（`PanelValue.defined_mask`，缺省等于观测）。

未定义的键也存 NaN，但它不是"观测到的缺失值"：任何缺失值 policy 都不得把它变成值。
`condition_missing=two_valued_false` 只把**有定义的** NaN 读成 false；未定义键上的比较、
逻辑与 `IF` 仍未定义，滚动窗口也不把它算作成员。否则一个节点无定义的地方会被编成真实的
`0`，再被外层时序节点当作历史消费。

**规则归属**沿用上一节：每个 executable primitive 的定义域规则由它已有的 handler、
`window_semantics` 与缺失语义推导（`definedness.definedness_rule`），不另设按算子名的平行表；
每个 runnable primitive 都必须能推出唯一一条规则，推不出就显式失败（`test_node_definedness.py`
遍历全部 panel capability）。成员行是"该节点读取的所有 panel 输入都有定义"的键：

| 结构 | 输出有定义 |
|---|---|
| 逐元素（算术、比较、逻辑、逐元素函数） | 成员行 |
| 三元 `IF(c, t, f)` | `c` 有定义，且它选中的分支有定义：`c` 为真只要求 `t`，为假只要求 `f`；`c` 是有定义的 NaN 时按 `condition_missing`，`two_valued_false` 当作假、要求 `f`，`propagate` 输出有定义的 NaN，两个分支都不要求 |
| 横截面 | 成员行且当天是 universe 成员；截面只由这些键组成 |
| lag（`DELAY`） | 被引用的那一行是成员行 |
| lag 且读当前行（`DELTA`、百分比变化） | 当前行与被引用行都是成员行 |
| rolling `emit_reduction` | 窗口内存在成员行 |
| rolling `require_current`；recursive `output=mask` | 当前行是成员行 |
| recursive `output=emit_state` | 此前（含当前）出现过成员行，即状态已建立 |

被引用位置早于标的第一条观测行时没有可引用的行；只要当前行有定义，它就按"有定义的缺失"
处理，和原始字段在历史起点的表现一致。`min_periods` 只决定有定义的键上有没有数值，不决定
是否有定义。

**对齐**只决定输出键，即上层滚动节点的时钟。`outer_union` 下只在一侧存在的键，在另一侧
**未定义**，不再是另一侧的"缺失值"；`inner_intersection` 照旧丢掉这些键。

**成分**由生产 provider 给出（2.0.0 起）。provider 先列出 `market` 在
[provider 历史起点, `end_time`] 内任一天是成分的全部标的及其成分区间
（`data.qlib.load_qlib_universe`），再按**标的列表**读这些标的的完整历史，不再把 market 配置
交给 Qlib：后者会把每个标的的行裁到成分区间内，使本地时序节点从调入日才开始累计，而同一节点
整体下推给 Qlib 时读的是完整历史，两条路由结果不同。成分区间按交易日历展开成
`UniverseMembership`，首尾相接的相邻区间自然连成一段。Qlib 的区间端点是按天记录的日期，
展开时覆盖这些日期上的全部日历位置：日内日历下，区间最后一天的每个 bar 都是成员。两种 history policy 一起切换，
policy 只决定历史从哪天开始读，不决定读哪些行。整个表达式交给 Qlib 的 `qlib` 语言路径同样
只保留成员键。

调用方注入的取数函数（`qlib_evaluator=`）没有成分声明，缺省不受约束，横截面在所有有定义的键上
计算；内部的 `definedness.universe_membership_scope` 可以为它设置成分，不经
`factor_kernel.api` 导出。设置成分后，横截面节点只在当天成员上计算，根节点只输出成员键；成分须
覆盖 run 读取的整段 provider 历史。带成分的结果不读写磁盘表达式缓存，因为缓存键不含它。

**变化边界**（1.4.0）：所有输入共用同一观测域、且没有成分时，每个节点都不产生定义域掩码，
数值与此前完全一致。Qlib provider 路径属于这种情况：同一标的的各字段来自同一次请求，
观测键相同。只有在输入观测键不同的路径上（调用方注入的取数函数），`outer_union` 下单侧键的
比较与逻辑由真实的 `0`/`1` 变为未定义，滚动窗口不再把它们算作成员；`IF` 只在条件或被选中的
分支缺这个键时未定义，没被选中的分支缺键不影响输出。为此升了
`execution_plan_v8` 与表达式缓存版本 `factor_evaluator_v9`。相等的掩码在一次 batch 内共享，
其驻留字节计入 batch stats（`definedness_mask_count` / `definedness_mask_resident_bytes`）。

**变化边界**（2.0.0，破坏性）：生产 provider 路径的数值变化。

- 本地时序节点在新调入或重新调入成分的标的上，读到调入前的历史，不再从调入日重新累计；
  因此与同一节点整体下推给 Qlib 的结果一致（`test_membership_provider.py` 用伪造的 Qlib
  门面固定这一点，真实数据上的对账见映射表）。
- 横截面节点只在当天成员上计算。
- 输出键不变，仍是成分区间内的键。
- provider 读取的行数增加：成员调入前、调出后的历史都会读入；读取范围仍是同一个时间段。

升 `execution_plan_v9` 与表达式缓存版本 `factor_evaluator_v10`，旧缓存不再命中。

## 为什么 policy 与 capability 是两层

`policy` 说「语义应该是什么」，`capabilities` / `execution_plan` 说「这个语义能不能下推给 Qlib」。

`requires_local_materialization` 这类属性是两层的接缝：policy 一旦偏离 Qlib 的原生默认（`rolling_min_periods != "one"`、`panel_alignment != "outer_union"` 等），表达式就不能整体下推，必须由本地 frame materializer 计算。

**这里最容易出的错是「契约声明了但执行不兑现」**：plan 期声称某个 route 支持某语义，执行期却走了不兑现该语义的路径。internal #118–internal #123 一批 PR 收口的就是这类缺口。改动 policy / capability / plan 任一层时，优先检查三者是否仍然自洽。

## 外部字段：Qlib 不提供、由调用方传入的字段

字段从哪里读，由 `field_registry.yaml` 的 `provider` 决定（缺省 `qlib`）。`provider: external` 的字段（行业分类三级、基准指数 open/close，清单以注册表为准）没有 Qlib 来源，由调用方解析后经 `evaluate_factor_batch(external_fields=...)` 传入。内核不回头去读数据层：这样 `factor_kernel` 不产生向上依赖，调用方换来源（换 taxonomy、换指数、换表）也不需要改内核。

契约：

1. **fail-closed。** 引用了外部字段而调用方没有传入时，该因子以 `missing_field_dependency` 失败，同批其他因子不受影响；`compute_canonical_factor_panel` 在求值前就把它归为 `external_field_not_supplied` 阻断。不存在「缺了就当 0」或「缺了就跳过该字段」。
2. **外部值不扩键。** 外部值放在 Qlib `$close` 的观测域上：行情没有的键即使外部数据有也不出现；行情有而外部没有的键是观测到的缺失（NaN）。`scope: date` 的字段（如基准指数）按日期广播到该日每只股票，缺日期即缺失。外部字段与同值 Qlib 字段在任何算子下结果必须一致（`test_date_scoped_field_behaves_like_the_same_values_served_by_qlib`）。
3. **外部字段永不进入 Qlib 子树。** planner 把外部字段叶子路由为本地节点，任何包含它的子树都不能被整体下推给 Qlib。
4. **类别字段没有数值。** `dtype: category` 的字段只能作为算子 `category_field` 参数（目前是 `INDUSTRY_NEUTRALIZE` 第二参数）直接出现；参与算术、比较、条件、其他算子的 series 参数，或被括号包裹、单独作为根，都在 plan 期以 `invalid_category_field_usage` 拒绝。类别标签在求值时转为组编号，组编号只用于分组。
5. **分组截面就是求值截面。** `INDUSTRY_NEUTRALIZE` 在每个日期内对求值股票池做组内去均值。小股票池内细分行业组会退化（中证 500 内申万三级组中位数 2 只，见 internal #396），选择求值股票池是调用方的责任，内核不在算子里设最小组大小。
6. **可审计、不进缓存。** 批次 `stats["external_fields"]` 记录每个传入字段的内容摘要（`pandas_hash_v1`，与行顺序无关）、日期范围与对行情观测域的覆盖率；每个因子的 `stats["external_fields"]` 记录它读取的字段摘要。磁盘表达式缓存的键只含表达式与 run spec，看不到外部值，所以读外部字段的表达式既不读也不写磁盘缓存。

## 对账要求

这是数值语义规格，单元测试不足以验收。每条已落地的语义映射必须有：

1. registry / capability 层的测试；
2. 一条**真实来源数据**的逐点对账记录。

正确形态见映射表里的记录：

> 2026-08-14 CSI300：直接与 RANK-composite 各 241,909 共同键，0 value diff / 0 NaN diff

新增映射时，对账记录写进 `docs/reference/operator_semantic_mappings.md` 的表格，不是写进 PR 描述就算 —— PR 描述不会被后来的人读到。

## 对账基线 vs golden 基线：两件不同的事

对账要真实市场数据和一份外部参照，跑不进 CI。也就是说**两次对账之间没有任何东西阻止实现漂移**。

`packages/factor-kernel/tests/golden/operator_semantic_baseline.json` 补的是这一半：

| | 回答什么问题 | 数据 | 频率 |
|---|---|---|---|
| reconciliation | 与外部来源一致吗 | 真实市场数据 | 手工，带日期 |
| golden 基线 | 自那以后变过吗 | 合成 fixture | CI，每次提交 |

**两者互不替代。** golden 通过不代表语义正确，只代表没变；对账通过不代表以后不会变。

基线由 `scripts/build_semantic_golden.py` 生成（`--check` 做漂移检查），fixture 的每一行都对应映射表点名的一个边界：缺失观测、零分母、`LOG1P` 奇点、常数截面、单点截面。

`test_every_mapped_operator_has_a_baseline` 把两者绑在一起：**映射表新增一行而没有对应基线，测试直接失败**。

### 基线固化时发现的一处文档缺口

`TS_PCTCHANGE_ZERO_FILL` 的表述是「仅将缺失结果填为 `0`」，但没说零分母的情况。实测：分母为 0 时 pandas 给出的是 `inf` 而非 `NaN`，填充步骤够不着它，随后被 run-wide `non_finite_output=coerce_to_nan` 转成缺失。

也就是说**零分母在 canonical 与 zero-fill 变体里都是缺失**，只有「输入缺失」才会被填成 `0`。这条已固化在 `test_zero_fill_does_not_cover_a_zero_denominator`。

### 矩阵后端的容差不具不连续算子可组合性

矩阵滚动内核与 pandas 的逐窗实现可以在逐点 `atol` / `rtol` 契约内有极小 fp64 差异。该结论**不能**自动延伸到其外层的排序、分位数、极值选择等不连续算子：若截面存在精确并列，微小差异可改变并列块，从而产生远大于原始容差的输出差异。

因此每个新增矩阵后端必须分别对两类形状做 harness 对账：连续算子本身的逐点容差，以及带真实并列的 order-statistic 组合。`RANK(TS_MEAN(...))` 的并列 fixture 明确验证当前 harness 会将这种放大报告为 mismatch；在得到同内核计算、显式量化或其他已记录的解决策略前，不得据单个连续算子通过就将 numpy 设为默认后端。

### 方差族的 reference oracle

`TS_VAR` / `TS_STD` / `TS_ZSCORE` 在低变异系数、大基线窗口上不能把 pandas rolling variance 当作唯一 reference。`math.fsum` 独立慢速 oracle 已在 `factor_kernel.conformance.StableRollingReferenceAdapter` 提供，供小型 conformance fixture 使用；对于最终裁决，`RationalRollingReferenceAdapter` 以输入浮点值构造的 `fractions.Fraction` 保留精确的 sum / mean / sample variance 算术，再在输出边界转换为 fp64。两类 oracle 都不属于生产 evaluator，也不用于全市场性能计时。`TS_CORR` / `TS_COVARIANCE` 接入 harness 时必须沿用同样的独立 oracle 原则，不能仅通过全局放宽 `rtol` 掩盖 reference 的数值不稳定。

### 矩阵滚动累计量还受历史长度与动态范围共同约束

除了排序类不连续性和 `E[x^2] - E[x]^2` 的矩消去，rolling sum / mean / moment 还不能以全历史单个前缀和相减实现。当逐元素变换（例如 `EXP` 或高次 `POW`）扩大数值范围时，前缀量会随历史长度继续增长，两个相邻的大数相减可能丢失当前窗口的有效残差；短样本通过不代表长历史可靠。

矩阵后端必须将累计量限制在有界窗口内，并对 sum / mean / moment 使用可审计的平移量。新增或扩展此类内核时，测试至少覆盖长历史、高基线与经单调放大变换后的输入，并同 pandas 或精确参考逐点比较。该要求与排序组合检查独立，不能互相替代。

当动态范围或条件数大到 pandas 的 fp64 参考实现自身已无法保留足够有效位时，不能把“与 pandas 在固定 `rtol` 内一致”作为正确性闸门：它可能把更接近真值的实现误判为失败。此类病态 fixture 必须以可复算的精确算术基准（例如由输入浮点值构造的 `fractions.Fraction`）判定；报告仍应同时给出 pandas 误差，说明该闸门为何失效。常规输入的 pandas 逐点对账要求不受影响。

### 滚动偏度与峰度

`TS_SKEW` / `TS_KURT` / `TS_SKEW_BIASED` / `TS_KURT_BIASED` 由两个后端共用的
`matrix_materializer.rolling_standardized_moment_values` 计算，不用 pandas 的
`rolling().skew()` / `.kurt()`。后者在整段历史上累计原始幂和：近常数窗口的四阶中心矩是两个大数
的微小差，极端值移出窗口后其舍入残差还留在累计和里，污染之后的窗口。

内核按窗口长度分块。每个窗口由当前块的前缀和上一块的后缀组成，两段都完全在窗口内，所以任何
累计量都只含本窗口的行。每段用 Welford / Pébay 的单遍中心更新累计；前缀以块内第一个有效值
为平移量，后缀以块内最后一个有效值为平移量，两者都是用到该段的每个窗口的成员，偏差因此受窗口
自身的极差约束，与基线高低无关。两段再用 Pébay 的成对公式合并，两个平移量之差与两个局部均值
之差分开计算。

边界语义：

- 偏度至少 3 个有效成员，峰度至少 4 个，同时满足 run policy 的 `min_periods`。
- 有偏方差 `m2 <= (eps * mean)**2` 的窗口离散程度低于均值的舍入分辨率，没有形状，输出
  NaN。pandas 用的是与量纲无关的绝对阈值 `1e-14`，这里改为相对阈值。
- 唯一的例外是**精确常数窗口**：无偏形式给出偏度 `0`、峰度 `-3`，与 pandas 和 Qlib 一致，
  使整体下推与本地计算在这里结果相同；有偏形式仍为 NaN。

正确性以 `RationalRollingReferenceAdapter` 的精确有理数结果判定，覆盖近常数、高基线、
大趋势后转平、极端值与缺失。测试同时报告 pandas 的误差。还有一条专门的用例：两段历史只在窗口外
差一个极端值，所有不含该极端值的窗口必须逐位相同（`test_rolling_moment_conformance.py`）。

## 变更规则

- **改 policy 默认值**：破坏性变更。所有已有对账基线失效，必须重新对账。
- **加一个外部字段**：在 `field_registry.yaml` 声明 `provider: external`、`scope`、`dtype`，并升 `registry_version`；类别字段只能经 `category_field` 参数消费。不得在 evaluator 里为某个字段名写特判。
- **加一个 policy 字段**：同时更新 `to_dict` 与 `to_formula_policy_dict`；后者若无法表达新字段，必须显式抛错而不是静默丢弃（现有 `rolling_min_periods` 的处理是范例）。
- **加一个算子变体**：先在 registry 声明签名 / scope / window semantics / route，再实现，最后补映射表条目与对账。顺序不能颠倒 —— 先实现后补声明的话，static plan 会与实际执行不一致。
- **新增 source profile**：命名 `<producer>_<implementation>_v<major>`，按解析后的 call node 替换，不得对原始字符串做正则替换，并在 run manifest 里记录 profile 与映射版本。
  profile 是来源 bundle 的契约，不是单个算子的隐式开关：新 bundle 在 `bundle.json` 用
  `{name, version, fingerprint}` 声明；读取时必须与本地注册表逐项核验。CSV 等无 bundle 的
  临时输入可在 `FactorSpec.metadata` 保留同形声明或旧字符串名称，但任何显式调用参数与该声明
  冲突都必须失败，不能静默覆盖。
