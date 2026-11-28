[English](README.md) | 简体中文

# specs/

契约面的规格集中在这里。这不是文档目录 —— `docs/` 存放教程、参考和调查记录，`specs/` 只存放**被 CI 强制的契约**。各份规格的正文用中文写。

## 规格覆盖什么

只覆盖**契约面**：

- 配置结构（有哪些段、每段收哪些键）
- artifact 格式（列、dtype、必需字段）
- stage 之间的接口（谁依赖谁的哪个文件）
- 算子与评估的数值语义

**不覆盖实验参数取值。** `packages/model-bench/configs/experiment/` 下大量 sweep 配置本质是一次性实验，对参数取值上强 schema 是负收益。

## 一份规格长什么样

YAML frontmatter + 正文：

```markdown
---
id: SPEC-0001
title: 实验配置的结构契约
status: active          # draft | active | superseded
version: 1.0.0
owner: model-bench
implementation:         # where the source of truth lives
  - packages/model-bench/src/model_bench/core/config_spec.py
verification:           # acceptance tests
  - packages/model-bench/tests/test_config_spec.py
reconciliation: []      # reconciliation baselines for numeric-semantics specs, see below
supersedes: []
---
```

字段约束由 `packages/model-bench/tests/test_spec_registry.py` 强制：`id` 必须与文件名前缀一致，`status` 必须在枚举内，`owner` 必须是某个 workspace 成员的包名（`packages/*/pyproject.toml` 里的 `project.name`，即对这份契约负责、拆包后它跟着走的那个包），`implementation` 与 `verification` 指向的路径必须存在。

## 三条硬约定

**1. 规格不复制事实来源。**

这个仓库里大量契约的事实来源就是代码本身（`FactorEvaluationPolicy` 的字段、`config_spec.py` 的模型、`operators.DEFAULT_OPERATOR_REGISTRY` 的算子表）。规格文件**不得**把这些内容抄一遍 —— 抄本必然漂移。规格只写代码写不下的东西：

- 为什么是这个契约，当初排除了哪些替代方案
- 变更规则：什么样的改动算破坏性，需要走什么流程
- 边界：这份契约**不**负责什么，由谁负责

需要一份可读的字段清单时，从代码生成（见 `scripts/build_operator_registry_doc.py`），并用 CI drift check 保证生成物不陈旧。

**2. `status: active` 的规格必须有测试。**

`verification` 里至少一个文件，且该文件里至少有一个 `@pytest.mark.spec("SPEC-000N")` 标记的测试。没有测试的规格降级为 `draft`。这条由 `packages/model-bench/tests/test_spec_registry.py` 强制。

**3. 结构校验与语义校验分层，规则不得跨层搬迁。**

- **结构层** —— 有哪些字段、什么类型。必须无文件系统副作用、非侵入，才能在每次解析和 CI 全量扫描里跑。
- **语义层** —— 跨字段规则、存在性检查、数值一致性。由能对它采取行动的那一层持有。

例：配置的结构契约在 `core/config_spec.py`，语义契约在 `training/config.py` / `evaluation/config.py`。把语义规则并进结构层，会因为语义校验要读文件系统而让 CI 全量校验失效。

## 数值语义类规格的额外要求

量化工程的规格大量不是「函数返回什么」，而是「数值语义」（NaN 传播、`min_periods`、前视边界）。这类规格光有单元测试不够，必须携带**对账基线**：一个真实数据上的逐点比对结果。

正确形态见 `docs/reference/operator_semantic_mappings.md`：

> 2026-08-12 CSI300：241,909 共同键，0 value diff / 0 NaN diff

`reconciliation` 字段填这类基线的指向（fixture 路径或对账记录的位置）。

## 改动流程

1. 改契约面之前，先读对应规格；
2. 契约要变，规格与实现在**同一个 PR** 里改，PR 描述里写 `Spec: SPEC-000N`；
3. 破坏性变更：老规格标 `status: superseded`，新规格在 `supersedes` 里指回去，不要原地重写；
4. 只改实现不改契约的 PR，写 `Spec: N/A`。

## 当前规格

| ID | 标题 | 状态 |
|---|---|---|
| [SPEC-0001](SPEC-0001-experiment-config.md) | 实验配置的结构契约 | active |
| [SPEC-0002](SPEC-0002-feature-panel-artifact.md) | feature panel artifact | active |
| [SPEC-0003](SPEC-0003-prediction-frame.md) | 预测帧 artifact | active |
| [SPEC-0004](SPEC-0004-stage-contracts.md) | stage 之间的输入输出契约 | active |
| [SPEC-0005](SPEC-0005-factor-evaluation-policy.md) | 因子评估 policy | active |
| [SPEC-0006](SPEC-0006-factor-library-artifacts.md) | 因子库 artifact 的 JSON Schema | active |
| [SPEC-0007](SPEC-0007-factor-neutralization.md) | 因子截面中性化数值与审计契约 | active |
| [SPEC-0008](SPEC-0008-dataset-catalog.md) | 规范数据集目录 | active |
| [SPEC-0009](SPEC-0009-portfolio-execution-contracts.md) | 组合回测执行调度与审计契约 | superseded |
| [SPEC-0019](SPEC-0019-kernel-capabilities.md) | kernel 公共门面、能力声明（kernel_capabilities/v1）与 registry fingerprint | active |
| [SPEC-0020](SPEC-0020-portfolio-daily-accounting.md) | 组合回测日频账户记账和执行审计契约 | active |

SPEC-0010～0015 与 SPEC-0018 描述的是高频分钟管线，已随该管线一起移除（internal #466），最后版本在内部 tag `highfreq-final`，不在公开仓库里。这些编号不再复用。
