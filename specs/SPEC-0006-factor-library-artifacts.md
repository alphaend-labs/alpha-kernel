---
id: SPEC-0006
title: 因子库 artifact 的 JSON Schema
status: active
version: 2.0.0
owner: factor-kernel
implementation:
  - packages/factor-kernel/src/factor_kernel/artifact_schemas/__init__.py
  - packages/factor-kernel/src/factor_kernel/artifact_schemas/factor.schema.json
  - packages/factor-kernel/src/factor_kernel/artifact_schemas/bundle.schema.json
  - packages/factor-kernel/src/factor_kernel/artifact_schemas/unified_factor_catalog.schema.json
  - packages/factor-kernel/src/factor_kernel/data/factor_library.py
  - packages/factor-kernel/src/factor_kernel/data/unified_factor_catalog.py
  - packages/factor-kernel/src/factor_kernel/data/factor_panel.py
verification:
  - packages/model-bench/tests/test_spec_schemas.py
reconciliation: []
supersedes: []
---

# SPEC-0006 因子库 artifact 的 JSON Schema

字段清单的事实来源是 `factor_kernel.artifact_schemas` 里打包的那几个 `.json` 本身。本文件说的是这些 schema 与产出方的关系。

## 契约

因子库同步（`sync_public_factor_bundle` / `run_factor_library_sync`）在 `<library_root>/public/<factor_set>/` 下产出：

| 文件 | schema | 说明 |
|---|---|---|
| `factors.json` | `factor.schema.json` | `factors` 列表里的**每一项**按该 schema 校验 |
| `bundle.json` | `bundle.schema.json` | 整个文档 |
| `operator_coverage.json` / `field_coverage.json` | 无 | 派生统计，随时可重算 |

`build_unified_factor_catalog` 产出 `unified_factor_catalog.json`，按 `unified_factor_catalog.schema.json` 校验整个文档。

`build_factor_panel` 在 `<library_root>/reports/` 下写构建报告 `build_factor_panel_<market>_<时间戳>.json`。它和 `operator_coverage.json` 一样是派生统计，**没有** JSON Schema，只在顶层带 `artifact_spec: "factor_panel_build_report/v1"`（`factor_panel.FACTOR_PANEL_BUILD_REPORT_SPEC`），下游可以按这个版本识别格式。v1 是第一个带版本标记的格式。在它之前，内部提交 `4a0c4ed` 产出的报告没有版本标记，每个 WQ101/GTJA191 bundle 记一个 `external_field_request` 对象；v1 改为 `external_field_requests` 列表，每个求值股票池对应一个请求（internal #400）。不带标记的报告不保证字段形状。

`bundle.json` 可选的 `source_profile` 是历史公式来源的执行语义声明，形状为
`{name, version, fingerprint}`。它仅适用于 `expression_language: canonical` 的 bundle：运行时用
`name` 找本地 profile 注册表，并核验版本和 fingerprint，避免来源方在未升级 profile 版本时
静默改变历史因子的解释。profile 与本次实际命中的映射会写入 factor-run manifest；字段定义和
映射真源仍在 `factors/expr/source_profiles.py` 与算子语义映射表，不在 schema 中复制。

## 分层：JSON Schema 管结构，validate_* 管语义

与 SPEC-0001 同一条分层原则：

| 检查 | 归属 |
|---|---|
| 必需字段是否存在、类型、枚举取值 | 打包的 `*.schema.json` |
| `factor_id` 是否重复 | `validate_factor_bundle` |
| `expression_hash` 与 `canonical_expression` 是否一致 | 同上 |
| 因子数量是否与声明相符 | 同上 |
| 公式去重与静态可执行性汇总 | `validate_unified_factor_catalog` |

JSON Schema 表达不了「hash 要等于内容的 hash」这类关系，硬塞进去只会得到一个复杂且仍然不完整的 schema。

## schema 随包分发，强制点在写入处

schema 曾放在仓库根的 `schemas/`，不随包分发，后果有两个：AlphaLoop 把 factor-kernel 当作 git-subdirectory 依赖消费，拿不到它们；本包的写入方也无法自校验，因为文件可能不在磁盘上。唯一的强制点是外层仓库的一个测试 —— 即事后检查。

现在它们打包在 `factor_kernel.artifact_schemas`（沿用 `factor_kernel.registry.registry_path()` 的 package-data 模式），并由 `sync_public_factor_bundle` / `write_unified_factor_catalog` 在**写入前**校验：违约的 bundle 不会落盘，下游不会把它当作权威数据。

两条实现约定：

- **校验在 `save_json` 之前**，不是之后。落盘再报错会留下一个「已存在但无效」的 artifact，比直接失败更难处理。
- **一次报告多条失败**（`validate_instances` 默认最多 10 条）。产出方漂移时通常每条记录都漂移，一次只报一条会让系统性问题看起来像单行数据出错 —— `parser_status` 那次漂移正是 472 条全错。

各包只分发自己产出的 artifact 的 schema。run manifest 由 `model_bench` 写，其 schema 放在 `model_bench.artifact_schemas`（见 SPEC-0004）；kernel 不得携带 `model_bench` 的契约，这与 `test_no_upward_imports.py` 在代码层面守的是同一条单向规则。

## 集合是封闭的：不存在没有产出方的 schema

打包目录里的 `*.schema.json` 必须与 `artifact_schemas` 里声明的 `*_SCHEMA` 常量**一一对应**，且每个常量必须被 `artifact_schemas` 以外的模块引用。由 `test_every_packaged_schema_is_declared_by_a_constant` 与 `test_every_packaged_schema_has_a_producer` 强制。

理由是这个仓库已经付过一次代价：`panel_manifest.schema.json` 与 `quality_report.schema.json` 长期存在却没有任何写入方，读规格的人会以为它们描述了真实 artifact。**这两份已删除**（内部提交 `a2cf71e` 之后），原件只在内部仓库的历史里，公开仓库不含。删除时的事实记录：

- `panel_manifest.schema.json` 描述 `panels/` 的清单。该目录确实会被创建，但按设计始终为空 —— bundle 的 `notes` 明写「Definitions only; factor-value panels are intentionally not built in this stage」。它是给一个**尚未存在的阶段**准备的。真要做 panel 构建时，先看这份历史版本。
- `quality_report.schema.json` 的字段（`bundle_id` / `total_factors` / `operator_frequency` / `field_frequency` / `unsupported_operators` / `unsupported_fields`）实际被**拆进了两个真实产出的文件**：`operator_coverage.json` 与 `field_coverage.json`。也就是说概念没死，是实现分岔了，而 schema 停在了合并版本上。若将来要合并成一份质检报告，同样先看这份历史版本。

注意 `quality_report` 这个名字曾在代码里出现，指的是已移除的高频管线（`data_highfreq/quality_check.py`，最后版本在内部 tag `highfreq-final`）的质检报告 —— 那是**另一个东西**，形状与已删除的 schema 无关。

## 标识与 catalog 2.0.0

artifact 里的标识统一用 AlphaEnd 品牌，不带仓库名（internal #449）：

- 规范公式语言是 `alphaend_formula/v1`，代码里只有 `factor_kernel.formula_language.CANONICAL_FORMULA_LANGUAGE` 一处写法；normalizer、去重、静态可执行性审计和表达式语言别名表都引用它。schema 的 `const` 不能 import 常量，由 `test_formula_language.py` 钉住与常量一致。
- unified catalog 的 `catalog_id` 是 `alphaend.public_factors`（`unified_factor_catalog.CATALOG_ID`）。
- 三份 schema 的 `$id` 是 `https://alphaend-labs.github.io/schemas/<name>.schema.json`，`title` 以 `AlphaEnd` 开头。`$id` 只是标识，校验时不解析。

公式语言名和 `catalog_id` 都是 schema 里的 `const`，改名后旧 catalog 通不过新 schema，所以 `CATALOG_SCHEMA_VERSION` 从 `1.3.0` 升到 `2.0.0`。**不做读取兼容**：旧语言名不再是表达式语言别名，旧 catalog 不会被新代码接受。迁移方式是用 `scripts/build_unified_factor_catalog.py` 从来源 bundle 重建。公式哈希只对表达式文本计算、不含语言名，改名本身不改变任何哈希或去重分组：同一份来源、同一版本代码构建的新旧两份 catalog，除这几个标识字段外逐字段相同。重建还会带上旧 catalog 生成之后 normalizer 与静态可执行性审计的其他改动，这部分与本次改名无关。旧 frozen 目录作为不可变历史产物保留，不覆盖、不删除。

## registry 身份字段

`bundle.json` 的 `operator_registry_version` 是一个固定的来源标签，算子改了它也不变。internal #427 起新生成的 bundle 另写 `operator_registry_fingerprint` / `field_registry_fingerprint`（按内容计算，定义见 SPEC-0019）。两个字段在 schema 里是可选的，旧 bundle 仍然合法；改成必填要走 bundle schema 版本升级并写明迁移。

## 变更规则

- 改 schema 的必需字段：与产出方同 PR 改。写入时校验会让不一致直接变成 sync 失败，所以先跑一遍 `uv run pytest packages/model-bench/tests/test_spec_schemas.py`。
- `schema_version` / `semantic_version` 字段（`FACTOR_SCHEMA_VERSION`、`BUNDLE_SCHEMA_VERSION`、`CATALOG_SCHEMA_VERSION`）：破坏性变更时 bump major，并说明旧 artifact 如何迁移。
- **新增一份 schema：必须同时有产出方并在 `artifact_schemas` 声明常量。** 只放文件会被上面两个测试挡住 —— 这是刻意的，不要绕过。规划中的 artifact 写进 issue，不要先塞一份 schema 占位。
