---
id: SPEC-0019
title: kernel 公共门面、能力声明（kernel_capabilities/v1）与 registry fingerprint
status: active
version: 1.2.0
owner: factor-kernel
implementation:
  - packages/factor-kernel/src/factor_kernel/api.py
  - packages/factor-kernel/src/factor_kernel/kernel_capabilities.py
  - packages/factor-kernel/src/factor_kernel/factors/expr/field_frame.py
  - packages/factor-kernel/src/factor_kernel/data/factor_library.py
  - packages/factor-kernel/src/factor_kernel/artifact_schemas/bundle.schema.json
verification:
  - packages/factor-kernel/tests/test_kernel_capabilities.py
  - packages/factor-kernel/tests/test_public_api.py
  - packages/factor-kernel/tests/test_public_api_closed_loop.py
reconciliation: []
supersedes: []
---

# SPEC-0019 kernel 公共门面、能力声明与 registry fingerprint

字段的事实来源是 `factor_kernel.kernel_capabilities.get_kernel_capabilities()` 的输出本身。本文件写的是：为什么是这个形状、哪些东西进 fingerprint、什么改动算破坏性。设计讨论见 internal #427。

## 要解决的问题

下游的公式生产方（alpha-loop、coco-alpha）要知道「这个 kernel 能算哪些算子」。过去 alpha-loop 自己从 `OperatorSpec` 推：`is_runnable` 且不是 `planned`，再手工排除 `INDUSTRY_NEUTRALIZE`（要调用方传行业字段）。这等于在 kernel 之外又维护了一份执行规则，kernel 一改就会漂移。

能力声明把这个问题收回 kernel，而且**不新增任何执行规则**：每个算子按它声明的 `argument_kinds` 造一个最小合法表达式（探针），交给 `build_execution_plan(...).resolve(run_spec)`，对 `FactorRunSpec` 接受的每个执行后端各问一次。结论就是规划器的结论。

## 三档状态

- **已登记**：`operators[]` 列出注册表里的全部算子，包括 `planned`。`planned` 在所有后端上都是 `executable: false`、`reason_code: operator_planned`。
- **当前后端可执行**：`operators[].backends[<backend>].executable`，这是本构建的**声明态**判定，在任何机器上都相同。不可执行时 `reason_code` 给出原因：规划器自己的代码原样透传（如 `numeric_backend_capability_unavailable`），本模块只加 `operator_planned`、`probe_unavailable` 两个。本机缺可选依赖造成的阻塞不写在这里，见下文 environment。
- **带条件可执行**：可执行，但 `conditions` 不为空，调用方满足条件才能真正算出值：
  - `requires_qlib_expression_engine`：节点整体交给 qlib 表达式求值，调用方需要 qlib provider 或等价的 `qlib_evaluator`；
  - `requires_external_field`（带 `dtype`）：要通过 `evaluate_factor_batch(external_fields=...)` 传入外部字段。

`execution_backends` 列的是 kernel **认识**的后端，不代表每个算子在上面都能跑。torch 目前没有声明任何数值能力，所以在本地计算（`route: frame`）的算子上如实报 blocked，不从列表里隐藏。

## 边界：探针只到算子这一层

探针回答「这个算子以最小合法形式能否在某后端执行」。它**不**回答某个具体因子表达式能不能跑：参数组合、嵌套、字段选择都会改变路由。具体表达式的校验仍然是 `build_execution_plan(expression).resolve(run_spec)`。

探针本身写错会把能跑的算子误报成不能跑。所以每个可运行算子的探针必须能被规划器接受，这一点由测试保证；新增的参数种类如果没有探针绑定，报 `probe_unavailable`，不靠猜。

## 身份：fingerprint

本模块新增的 fingerprint 都是 `sha256:<hex>`，对规范 JSON（键排序、紧凑分隔符）计算。payload 不得包含路径、函数 repr、内存地址或其他随环境变化的值。

**例外**：`source_profiles[].fingerprint` 沿用 `SourceProfile.fingerprint` 的历史格式，是不带前缀的 64 位 hex，算法也是它自己的（`json.dumps(sort_keys=True)`）。这个值已经写在因子库产物的 `source_profile` 声明里，改格式会让已有产物失配，所以原样保留；下游不要按 `sha256:` 前缀去校验它。汇总它们的 `source_profiles_fingerprint` 则是新格式。

| fingerprint | 覆盖 | 回答 |
|---|---|---|
| `operator_registry_fingerprint` | 每个 `OperatorSpec.to_dict()` | 算子是什么意思 |
| `field_registry_fingerprint` | 打包的 `field_registry.yaml` | 字段是什么意思 |
| `registry_fingerprint` | 上面两个 | 一个公式是什么意思 |
| `source_profiles_fingerprint` | 所有 source profile（名字、版本、各自 fingerprint、映射） | 生产方的方言怎样映射到规范算子 |
| `capabilities_fingerprint` | 整份声明（除 `kernel_version` 和 `environment`） | 这个构建声明能跑什么 |

分开的理由：给 torch 补上数值能力只改「能跑什么」，不改「公式是什么意思」，所以只有 `capabilities_fingerprint` 会变。source profile 会改变源方言到规范算子的映射，属于复现身份的一部分，因此单独有 fingerprint，同时也进 `capabilities_fingerprint`。

`run_contract`（探针解析时用的 evaluation policy、history policy、freq、region）进 `capabilities_fingerprint`：policy 不同，路由可能不同。`run_spec` 的数据坐标（`provider_uri`、`market`、起止日期）不进 payload。

### environment 是独立的运行时叠加层

`environment.backends.<backend>` 报告这台机器上该后端的可选依赖能不能导入。依赖缺失时，它给出 `reason_code: optional_dependency_missing`，并在 `blocked_operators` 里列出因此不能在本机执行的算子：声明态可执行、且走本地计算（`route: frame`）的那些。交给 qlib 的节点不经过数值后端，不受影响。

environment **从不改写** `operators`，也不进任何 fingerprint，所以返回的 payload 永远和它自己的 `capabilities_fingerprint` 一致（`capabilities_fingerprint_of(payload)` 可以重算校验），不同机器上相同的 fingerprint 一定对应相同的声明态判定。本机能不能跑某个算子 = 声明态 `executable` 为真，且不在该后端的 `blocked_operators` 里。

### 因子库 bundle

`bundle.json` 继续写原来的 `operator_registry_version`，含义不变（一个固定的来源标签）。新生成的 bundle 另外写 `operator_registry_fingerprint` 和 `field_registry_fingerprint`。这两个字段在 `bundle.schema.json` 里是**可选**的，所以 internal #427 之前生成的 bundle 仍然合法。以后要把它们改成必填，走 bundle schema 版本升级，并写明旧产物怎样迁移。

## 公共门面 `factor_kernel.api`

导出名单的事实来源是 `factor_kernel/api.py` 的 `__all__`，由 `tests/test_public_api.py` 逐字固定。这份名单就是兼容承诺：名单里的名字不经弃用周期不改名、不删除；名单外的模块路径和 `_` 开头的名字不承诺。

**承诺到哪一层**：承诺的是名字、调用签名，以及结果对象上有明确语义的字段：`FactorEvaluationResult` 的 `spec`、`status`、`error`、`panel`，`FactorBatchEvaluationResult` 的 `results`、`success_count`、`failure_count`，回测结果的 `daily_report`、`metrics` 和 `manifest` 里由 SPEC-0009 定义的键。两个因子结果对象上的 `stats`（单个因子的和批量的）只是**诊断信息**，比如 cache 命中、耗时、节点计数，键名和含义随实现变化，不在兼容承诺内，下游不要依赖它做判定。

**名单怎么来的**：以 alpha-loop main（01006bd）实际用到的名字为起点（回测请求、批量计算、中性化、RankIC、规格类型），加上闭环需要的能力查询、校验入口（`build_execution_plan` + `ExecutionPlan.resolve`）和 `field_frame_evaluator`。alpha-loop 过去导入的两个私有函数已由 `scope_score_frame` / `score_hash` 取代（internal #372）。

**首个公开版的验收底线**由 `tests/test_public_api_closed_loop.py` 守住：只导入门面（AST 检查），在合成行情上走通能力查询 → 校验 → 批量计算（含一个运行期失败的因子，逐因子状态）→ RankIC → `portfolio_v1` 回测 → digest（`capabilities_fingerprint` 自洽、`signal_hash` 可由公开函数重算、重跑逐字相同）。这个测试不依赖仓库路径，从干净 venv 安装 wheel 后原样运行。

### 不用 qlib 数据也能算：`field_frame_evaluator`

`evaluate_factor_batch(qlib_evaluator=...)` 会把跨 qlib 边界的表达式交给这个回调。默认的 `provider_extended_window` 下，很多算子整体交给 qlib（能力声明里的 `requires_qlib_expression_engine`），一张表答不了；`history_policy="instrument_observation_continuity"` 下所有可运行算子都在 kernel 内计算，只有原始 `$field` 叶子跨边界。`field_frame_evaluator(market)` 只回答叶子，按 run spec 的窗口切行；遇到非叶子表达式直接报错并指出原因，绝不返回它没有的数据。

## 变更规则

- 新增算子、字段，或给后端补数值能力：输出变化、相应 fingerprint 变化，属于正常演进，不算破坏性。
- 新增或删除一个 source profile（删除时连同它的全部 revision）：`source_profiles[]` 多一项或少一项，`source_profiles_fingerprint` 与 `capabilities_fingerprint` 都随之变化；schema、字段含义和 fingerprint 算法不变，仍在 `kernel_capabilities/v1` 内。删除另有一层兼容后果，须单独看待：它在结构上兼容，但不再保证能执行旧产物——仍声明该 profile 的持久化声明从此以 `Unknown source_profile` 失败，要复现只能固定最后一个还支持它的 kernel 提交。`alphaloop_function_lib_v1` 即按此删除，最后一个支持它的提交记在删除它的 issue 里。
- 删除一个算子：`operators[]` 少一项，`operator_registry_fingerprint`、`registry_fingerprint` 与 `capabilities_fingerprint` 随之变化；payload 结构、字段含义和 fingerprint 算法不变，仍在 `kernel_capabilities/v1` 内。但在公式层面它是破坏性的，同一 PR 里须做到三点：
  - 引用被删算子的表达式在 planning 期失败，`reason_code` 为 `unknown_operator`，消息为 `unknown_operator: Operator <NAME> is not registered.`，不经别名或自动改写换成别的定义；
  - 在 `docs/reference/operator_semantic_mappings.md`（及中文版）的「已删除的兼容算子」一节逐个记下删除原因、替代写法或处理建议，以及最后一个仍注册它的 kernel 提交；原有对账记录移到该节保留；
  - bundle 只记录 `operator_registry_fingerprint`，读取时不核验，所以旧 bundle 照常通过 schema 校验并能加载。这不代表其中的公式都还能执行：引用被删算子的那些按上一条失败，要复现只能固定到记下的那个提交。
- 改变已有字段的含义、删字段、改 `reason_code` / `conditions` 的已有取值：破坏性变更，`schema` 升到 `kernel_capabilities/v2`。
- 改 fingerprint 的覆盖范围或规范化方式：破坏性变更，同上，因为下游记录的 fingerprint 会全部失配。
- 新增 `reason_code` 或条件代码：可以在 v1 内加，但同一 PR 里要更新本文件和测试。
- 门面加名字：同一 PR 改 `tests/test_public_api.py` 的名单，说明为什么值得承诺兼容。删名字或改签名：先弃用一个版本。
