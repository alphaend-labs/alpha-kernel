[English](factor_library.md) | 简体中文

# 因子库准备

本仓库把因子**定义**与计算出的因子值分开保存。这个准备层只规范公开因子的公式和元数据，不计算因子面板，不评估 IC/RankIC，不跑组合回测，也不训练模型。

## 流程

```text
factor definition -> field/operator normalization -> canonical expression -> factor computation -> factor panel
```

这个阶段止于规范定义、静态支持分析、校验和导出。

## 统一的公开目录

五个来源 bundle 保持不变，作为来源记录。在不覆盖它们的前提下，构建一个规范化的、每个因子一个输出列的视图：

```bash
PYTHONPATH=packages/factor-kernel/src python scripts/build_unified_factor_catalog.py \
  --library-root $ALPHA_KERNEL_DATA_ROOT/factor_library
```

默认输出是库根目录下的 `unified_factor_catalog.json`。每个条目都有稳定的 `factor_id`、带来源限定的 `factor_name`、显式的来源族、公式和公式语言、规范的输入字段、命名的交易日窗口，以及一个 `output` 契约。有多个输出的 TA-Lib 函数，每个输出一个条目；`source_column`、`selector` 和 `sibling_outputs` 让选中的列一目了然。JSON 契约见 `factor_kernel.artifact_schemas` 里的 `unified_factor_catalog.schema.json`。

目录 schema `2.0.0` 把公式语言改名为 `alphaend_formula/v1`，目录 ID 改为 `alphaend.public_factors`。此前写出的目录通不过当前 schema，要从来源 bundle 重建。公式哈希只对表达式文本计算，改名本身不改变任何哈希或去重分组；重建还会带上旧目录生成之后 normalizer 的其他改动。

### 公式级去重

从目录 schema `1.3.0` 起，记录按精确规范化后的规范表达式的 SHA-256 哈希分组（语言名从 schema `2.0.0` 起为 `alphaend_formula/v1`，`1.x` 目录用的是旧名）。公式哈希还会与实际表达式核对，以拒绝理论上的哈希碰撞。名称、因子 ID、来源库和输出列别名都不影响公式身份。

稳定的主来源顺序是：

```text
Alpha158 -> Alpha360 -> WorldQuant Alpha101 -> GTJA Alpha191 -> TA-Lib
```

同一来源内，先按 `source_index`、再按 `factor_id` 决定先后。`factors` 只包含主记录。每条主记录都带 `formula_deduplication`，其中 `source_mappings` 列出全部原始 ID、名称、来源、bundle、selector 和输出列。目录级的 `formula_deduplication_summary.duplicate_groups` 为每个被去掉的别名提供反向映射。五个 `public/*` 来源 bundle 保持不变。

当前结果（用现在的代码从公开 bundle 重建的 `2.0.0` 目录，2026-11-23）：

| 指标 | 数量 |
|---|---:|
| 来源记录 | 990 |
| 唯一的规范化公式 | 958 |
| 重复组 | 32 |
| 去掉的重复别名 | 32 |

其中 8 组是 Alpha158/Alpha360 之间的重复，24 组是 WorldQuant/GTJA 之间的重复。

### 规范公式契约

`canonical_formula` 对所有来源方言都使用 `alphaend_formula/v1`：

- 物理字段使用小写的 `$` 名称，例如 `$close`、`$volume`、`$market_cap`、`$industry_sector` 和 `$benchmark_close`；
- 时序算子使用显式的 `TS_` 名称，截面算子使用 `CS_` 名称，消除 Qlib/WorldQuant 中 `Rank` 的歧义；
- 参数保持规范的 `series[, series], window` 顺序；省略的一日 `DELAY` 滞后会写成 `DELAY(series, 1)`；
- TA-Lib 调用写成 `TALIB(function, inputs=[...], <排序后的参数>, output=...)`，输入在排序后的关键字参数之前，选中的输出总在最后；
- 来源公式和实现表达式与规范形式并存，用于追溯来源和后端编译。

所有因子都引用 `canonical_daily_v1` 缺失值策略：缺失输入和算术结果向后传播，除以零和非有限输出变成 NaN，滚动算子使用 `min_periods=1`，截面运算排除缺失观测并还原它们的 NaN，缺失的条件视为 false，多输入表达式按外并集对齐，最终的 NaN 保留。

规范化从不悄悄猜测未解决的语义。目录记录 `canonicalization_status` 和 `canonicalization_issues`；已知的上游拼写和有文档的简写修复都是显式的 adapter 规则。WQ101 adapter 遵循随包分发的 DolphinDB 实现，把正的小数交易日窗口四舍五入（.5 向上）到最近的整数，普通的数值权重保持不变。DolphinDB 的 `^`、`.*` 和 `./` 语法降为现有的规范乘方、乘法和除法原语。GTJA191 的转录修复以 `normalization_formula` 存在受影响的来源记录上，与未改动的论文公式和 DolphinDB 函数体并存，而不是藏在求值器里。每条修复还记录它的依据：遵循实现的函数体时为 `faithful_to_dolphindb_body`，上游函数体本身有已记录的转录 / 实现错误时为 `paper_intent_corrects_dolphindb_body`（目前是 GTJA127 和 GTJA190）。

经过这些只改来源的改写，定义审计报告 WQ101 有 83/101 个公式、GTJA191 有 183/191 个公式就绪。其余因子需要已登记的外部字段、行业中性化、截面极值、递归状态或上游已实现的定义；它们不被当作语法改写的候选。

### 静态可执行性审计

目录 schema `1.1.0` 为每个规范公式加了一个不执行的审计。它检查已登记字段、算子能力、参数个数和字面量类型、整数与小数交易日窗口、`()[]{}` 是否配对、裸变量、元组表达式、赋值和语句分隔符。它还核对单列输出契约，并把 TA-Lib 的命名参数和显式输出选择器与来源元数据比对。

每个因子有一个 `static_executability.classification`：

- `direct_executable`（标签 `直接可执行`）：当前 Qlib 日频路径已经接受；
- `syntax_rewrite_required`（标签 `需要语法改写`）：语义可以识别，但来源语法、笔误、小数窗口或元数据声明需要确定性的改写；
- `custom_implementation_required`（标签 `需要自定义实现`）：解析清楚，但因子需要截面 / 递归 / TA-Lib 算子或外部字段加载器；
- `unparseable`（标签 `无法明确解析`）：结构畸形、参数个数 / 类型无效、变量未解析、缺少递归初值，或来源语义有歧义，无法安全实现。

`static_executability_summary` 包含总数、按主来源的总数、字段能力表和算子签名。公式去重之后，同一次 `2.0.0` 重建中 958 个主公式的审计结果是：

| 分类 | 数量 |
|---|---:|
| `direct_executable` | 495 |
| `syntax_rewrite_required` | 91 |
| `custom_implementation_required` | 346 |
| `unparseable` | 26 |

这是静态的就绪结果，不是数值正确性的声明。直接可执行的因子仍需要 provider 有数据，以及之后的面板 / 对账测试。

## 因子 schema

准备好的 `factors.json` 条目保留来源信息，包含 `raw_expression`、`canonical_expression`、`required_fields`、`required_operators`、`parser_status`、`compute_status`、`validation_status`、`unsupported_reason` 和 `expression_hash`。它们还带有 `build_execution_plan` 产出的静态执行就绪审计（`execution_status`、`execution_reason_code`、`execution_reason_detail`），所以 `formula_status` 和 `operator_coverage.json` 汇总的是真实的就绪情况，而不只是 `parser_status`。bundle 级的 `formula_status` 对走规范路径的 bundle 仍是 `ready`/`partial`/`failed`，对 TA-Lib 集合报告 `not_applicable`，因为它们归 Python TA-Lib 后端处理，而不是规范求值器。schema 见 `factor_kernel.artifact_schemas` 里的 `factor.schema.json`。

## Bundle schema

每个 bundle 在配置的输出根目录下写出同样的目录契约：

```text
public/<bundle>/
  factors.json
  bundle.json
  operator_coverage.json
  field_coverage.json
  panels/
```

`panels/` 会创建，但在这个阶段保持为空。bundle manifest 见 `factor_kernel.artifact_schemas` 里的 `bundle.schema.json`。

## 注册表

算子元数据只在 Python 注册表里：`factor_kernel.factors.expr.operators` 的 `DEFAULT_OPERATOR_REGISTRY`；`packages/factor-kernel/src/factor_kernel/registry/operator_registry.yaml` 不列任何算子，只指向它。字段元数据记录在 `packages/factor-kernel/src/factor_kernel/registry/field_registry.yaml`。有歧义的字段或算子不会被悄悄猜测；原始表达式会保留，因子被标为未解决，并写明原因。

当某个来源框架有意给同名算子赋予不同语义时，它的导入映射和任何显式的兼容变体都记录在 [`operator_semantic_mappings.zh-CN.md`](../reference/operator_semantic_mappings.zh-CN.md) 里。这样来源兼容性不会混进规范归一化器，它的选择也能在 run manifest 里审计。

生成的可读算子表是 `docs/generated/operator_registry.zh-CN.md`（英文版 `docs/generated/operator_registry.md`）。

## 外部字段：行业和基准

`field_registry.yaml` 中标为 `provider: external` 的字段没有 Qlib 来源：三级行业（`$industry_sector`、`$industry`、`$industry_subindustry`）、基准指数价格（`$benchmark_open`、`$benchmark_close`）和市值（`$market_cap`，即 WorldQuant 的 `cap`）。kernel 从不从数据层读取它们，由调用方提供（SPEC-0005「外部字段」一节）。因子面板通过 `scripts/build_factor_panel.py` 拿到它们，该脚本运行 `model_bench.data.factor_panel_inputs`：

- 行业来自 `industry_membership` 数据集，按 as-of 展开到评估股票范围的 Qlib 键上。默认映射：WorldQuant 的 sector / industry / subindustry → 申万 `sw_l1` / `sw_l2` / `sw_l3`，可以用 `factor_panel.industry_taxonomies` 覆盖；
- 基准价格来自 `factor_panel.benchmark_instrument` 的 Qlib 指数序列；没设置时使用输出股票范围对应的指数（`csi500` → `SH000905`）。ClickHouse 目前还没有指数行情；有了以后只需要改 `factor_panel_inputs`；
- 市值来自同样键上的 `float_market_cap` 数据集。股本口径是 `factor_panel.market_cap_column`（默认 `total_mv`，因为 WorldQuant 的 `cap` 是总市值；也可以用 `circ_mv` / `free_mv`）。中性化（SPEC-0007）单独读取市值，保持自己的 `free_mv` 默认值。

外部字段无法提供的因子报告为被阻断（`external_field_not_supplied`），从不用猜测的值计算。

**行业因子要在全市场上评估。** `INDUSTRY_NEUTRALIZE` 在评估股票范围内、每个日期的行业组里去均值。在 CSI300 内部，申万三级行业组的中位数只有一只股票，21.8% 的输出恰好为 0；在 `csiall` 上中位数是九只股票，0.28% 为 0（2025 年一季度）。设置 `factor_panel.category_evaluation_market: csiall`，让读取类别字段的因子在全市场上评估，再裁剪到输出股票范围的键上；其他因子仍在输出股票范围上评估。

更宽的股票范围作用于这类因子的**整个表达式**，而不只是它的 `INDUSTRY_NEUTRALIZE` 子树：其中每个 `RANK` / `CS_SCALE` 也在更宽的范围上排名或缩放，这与 WorldQuant 对这些 alpha 的定义（在整个交易范围上）一致。18 个 WQ101 行业因子里有 14 个含有这类算子，常常作用在完全不含行业字段的子表达式上（例如 alpha 70 里的 `RANK(DELTA($vwap, 1))`），所以同一个子表达式在其他 WQ101 因子里按输出股票范围排名，在这些因子里按更宽的范围排名。比较这两组因子时要记住这一点。

更宽的股票范围必须覆盖窗口内输出股票范围的键：覆盖比例必须达到 `factor_panel.category_min_key_coverage`（默认 1.0），否则构建失败，而不是让键悄悄缺失。`csiall`（中证全指）并不完全覆盖 CSI500，因为它的半年度调整比 CSI500 晚约两周生效：2022-01..2025-06 期间，它缺 421,201 个 CSI500 键中的 515 个（0.12%，40 只股票）。所以示例配置设为 0.995；构建报告列出未覆盖的股票，这些键在行业因子上保持缺失。`all` 不能替代：它还列出指数代码（`SH000300`、`SH000905` 等），会进入每一个 `RANK`。见 `packages/model-bench/configs/data/build_factor_panel_wq101_gtja191_csi500.yaml`。构建报告（`artifact_spec: factor_panel_build_report/v1`，SPEC-0006）按 bundle 记录外部字段的摘要和覆盖率，每个评估股票范围一条 `external_field_requests`（字段、股票范围、含历史的窗口），以及哪些因子用了更宽的范围。

## 滚动预热语义

本地混合求值器遵循项目环境所用 qlib `0.9.7` 的滚动预热行为：`Rolling` 和 `PairRolling` 在固定窗口计算中使用 `min_periods=1`。本地 frame 滚动的回退实现和原生的成对滚动辅助函数有意保持同样的预热行为，而不要求满窗口。

## 命令行

运行只处理定义的准备命令：

```bash
python -m factor_kernel.factors.library.prepare --config packages/model-bench/configs/factors/factor_library_config.yaml --stage all
```

`--config` 是必填的：准备配置继承基准侧的配置树并与它放在一起，而不在 factor-kernel 里。`python -m factor_kernel.data.factor_library --config packages/model-bench/configs/data/factor_library_public.yaml` 也一样。

为方便起见可以筛选 bundle：

```bash
python -m factor_kernel.factors.library.prepare --config packages/model-bench/configs/factors/factor_library_config.yaml --bundle wq101 --bundle alpha158 --stage all
```

支持的 stage 名称有 `load`、`normalize`、`analyze`、`validate`、`export` 和 `all`。它们目前共用 `factor_kernel.data.factor_library` 里现有的只处理定义的同步路径，所以只有一条实现路径。

## 添加一个 bundle

1. 添加一个返回原始因子记录和来源元数据的抽取器。
2. 把 bundle 名加进 `factor_library.public_sets`，或者传 `--bundle`。
3. 在抽取器输出中保留原始表达式。
4. 运行准备命令，检查 `operator_coverage.json`、`field_coverage.json` 和 `bundle.json`。

## 已知局限

- 规范表达式的格式化是确定性的，但不是完整的语义解析器。
- 数值 / 相关性层面的去重有意不在范围内。
- 在加入计算 adapter 之前，DolphinDB 和 TA-Lib 定义可能只停留在静态层面。
- 字段单位、复权方式和来源语义在生产计算之前必须审核。
