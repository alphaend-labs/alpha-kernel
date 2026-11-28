---
id: SPEC-0008
title: 规范数据集目录（canonical dataset catalog）
status: active
version: 1.7.0
owner: data-connector
implementation:
  - packages/data-connector/src/data_connector/catalog/datasets.yaml
  - packages/data-connector/src/data_connector/catalog/spec.py
  - packages/data-connector/src/data_connector/api.py
  - packages/data-connector/src/data_connector/frame.py
  - packages/data-connector/src/data_connector/connectors/clickhouse.py
  - packages/data-connector/src/data_connector/connectors/parquet.py
  - packages/model-bench/src/model_bench/data/connector.py
verification:
  - packages/data-connector/tests/test_dataset_catalog.py
  - packages/data-connector/tests/test_connectors.py
reconciliation: []
supersedes: []
---

# 规范数据集目录

## 这份契约管什么

**消费方按「数据集」取数，不按「数据源」取数。** 目录声明一个数据集*是什么*——列、符号口径、时间语义、真实覆盖区间；connector 负责让每个源满足这份声明。

目录是**生产侧（上游数据仓库采集与物化）与消费侧（model_bench / alpha-loop）之间的共享契约**：生产侧按它产出，消费侧按它读取，任何一侧都不得持有私有副本。因此 YAML 随包发布，经 `catalog_path()` 解析，与 `factor_kernel.registry` 发布 `operator_registry.yaml` 同一模式——两侧不需要就仓库布局达成一致。

`data-connector` 包不带流水线依赖（P0 只依赖 PyYAML，源客户端进 extras），生产侧要程序化校验时，可以在不继承训练栈的前提下读这份契约。

## 为什么是这个形状

### 目录级约定只声明一次

`conventions` 段承载索引、符号口径、时区，**不允许 per-dataset 覆盖**。消费方永远不需要问"这个数据集是哪个时区"。三条约定的定法与理由：

- **索引 `(datetime, instrument)`**：与既有 artifact（feature panel、prediction frame）一致。
- **符号统一 qlib 形（`SH600000`）**：Wind（`600000.SH`）与 JoinQuant（`600000.XSHG`）是源侧细节，connector 出口处转换（`core/symbols.py` 已有映射），消费方永不见二者。
- **时区 `Asia/Shanghai`、落盘 naive**：这是**确认现状而非变更**。qlib 全链无时区（日历为裸日期字符串，解析用裸 `pd.Timestamp`）；原高频管线计算内部 tz-aware（`data_highfreq/calendar.py` 以 session 边界为界；该管线已于 internal #466 移除，最后版本在内部 tag `highfreq-final`），但存储边界统一 `tz_localize(None)` 剥壳。故规则为：持久化帧一律 naive 本地时间；tz-aware 只允许存在于计算过程内部；RunContext 运行元数据继续用 UTC——那是"运行发生在何时"，与"行情发生在何时"是两个互不侵犯的轴。改为 UTC 落盘会破坏与 qlib 的 join 兼容性及全部存量产物。

### 时间语义是结构性防线，不是标注

`temporal_semantics ∈ {snapshot, interval, event}` 决定 connector 如何解析时间：

- `interval` 型（行业归属）**必须**带 `interval` 块声明有效期边界列，解析器强制两者一致——`interval` 却无边界块会报错，`snapshot` 却带边界块也会报错（说明作者选错了语义）。
- 行业归属被定为 `interval` 而非日频 `snapshot`，是因为**用今日分类回填历史是前视缺陷**，而这正是该数据集存在的意义所在。把它写进契约结构，前视风险就从"每个消费点自觉"变成"结构上无法表达"。connector 做 as-of 展开，不做回填。

### 覆盖区间必须声明

`known_coverage` 记录数据集真实起点。`reference_status` 的目录覆盖起点为 2007-01-04（`has_bar` 在 2008-01-02 前为未知；实际窗口仍须逐行审计），早于此的请求返回零行——下游表现为一个与真实原因无关的 join 失败。契约要求 connector 报告覆盖缺口，而不是让消费方从空帧里反推。

`is_available` 由源状态派生：尚未接入的数据集报 planned，消费方拿到的是"未接入"而不是一个空帧。

### 行身份必须声明（v1.1.0）

`key` 是一行的身份：snapshot / event 数据集默认取目录级索引 `(datetime, instrument)`；interval 数据集**必须**显式声明（身份包含区间起点和判别列，例如行业归属是 `(taxonomy, instrument, valid_from)`）。物化 upsert 与存储读取都按它去重，所以它不能缺省到"不知道"。

## 取数契约（v1.1.0）

目录之外，本规格现在也固定**消费方如何取数**。事实来源是 `data_connector.api.get_dataset` 与 `data_connector.frame`；这里只写不变量。

### 读取 API 只有一个形状

`get_dataset(name, connector=…, instruments, start, end, as_of, fields, filters)` 返回一个 canonical DataFrame。消费方永远不写 SQL、不认表名、不认文件路径；源的差异由 connector 吃掉。`fields` 可裁列，但行身份列总是随之返回。

### 时间语义决定查询，不是标注

- `snapshot` 数据集按 `datetime` 取窗口 `[start, end]`；
- `interval` 数据集要么取**与窗口有交集**的区间（`start_col <= end AND end_col > start`，按 `end_inclusive` 决定 `>` 还是 `>=`），要么用 `as_of` 取**当日有效**的区间。两条查询里都不存在把后来的区间回填到更早日期的子句——这是结构性的，不是约定。展开到日频面板是消费方的 as-of join（`model_bench.data.industry.expand_membership_as_of`），同样只向后看。
- 对 `snapshot` 传 `as_of`、同时传 `as_of` 和窗口、`start > end`、裁不存在的列、过滤不存在的列，都是请求错误，在打到任何源之前就拒绝。

### 出口帧的形状由目录决定，违约不出门

每个 connector 的输出都经同一道 `coerce_canonical_frame`：目录列序、声明 dtype（`datetime`/`date` → naive `datetime64[ns]`，可空 `bool` → `boolean`）、`instrument` 转 qlib 形、按行身份排序。**非空列出现 NULL、源缺非空列、connector 多返回未声明的列，一律报错**而不是补 NULL 或静默丢弃。物化前再跑一次同样的校验，所以违约帧既到不了消费方，也落不了盘。

### 每个帧都带来源

返回帧的 `attrs["provenance"]` 记录 `dataset / version / source（connector:定位串）/ query_digest / fetched_at / rows / request / coverage_gap`。`query_digest` 是 `(spec_id, 规范化请求)` 的 sha1，同一请求无论从 ClickHouse 还是物化 parquet 读，digest 相同。消费方把它写进 stage manifest（`reference` 的 `tables.*.provenance`、行业 / 市值 stats 的 `provenance`），输入侧由此有了与产物 `artifact_spec` 对称的戳。

### 日内与事件级数据集（v1.2.0–v1.4.0，v1.7.0 改写）

这几版为 `datetime` 细于日的数据集定下了取数口径。当时登记的分钟线、逐笔事件流和快照三个数据集随分钟管线在 internal #466 移除（目录 v1.7.0），口径本身仍由 API 与 connector 支持，测试改用测试目录里虚构的数据集覆盖：

- **命名随源、稀疏即契约**：目录声明源的口径（例如 bar 结束命名），不替消费方折中；没有成交的时段没有行，补网格是消费方的事，补了就得标出来。
- **`materialization: direct_ok` 与分区过滤**：体量大到不进单文件物化库的数据集直接读源；窗口过滤走 binding 的 `partition_column`（交易日分区），不扫细粒度时间列。
- **`start` / `end` 对 event 数据集是时间戳**。只给日期仍表示整天；带时分秒就在日分区过滤之外再对事件时间加界。tz-aware 输入先换成交易所本地 naive 时间，与存储约定一致。对 snapshot / interval 数据集传带时刻的值是请求错误。
- **`ranges` 与 `limit` 进请求**：`ranges` 是数值列上的比较谓词（`{"price": (">", 0)}`），与 `filters` 一样**在源里、在排序与截断之前**执行，所以带 `limit` 的读取不会因为前面有无效行而少返回有效行；`limit` 按行身份排序后截断，冒烟与探针用。两者只有设置时才进 `request` 载荷，既有请求的 digest 不变。
- **排序由 connector 承诺、不由消费方重排**：ClickHouse connector 的查询自带 `ORDER BY <行身份>`，返回帧打 `sorted_by_key` 标记，`coerce_canonical_frame` 据此跳过 pandas 排序。行身份的粒度由数据集自己决定；行身份之内的并列顺序不承载语义，需要时由消费方按明确规则处理。
- **源格式常量归 binding**：价格缩放、时间拼接、厂商代码写法这类源的事实在 binding 里处理，消费方配置里不出现。
- **日历是分区问题，不是行问题**：`list_dataset_dates(name, connector, start, end)` 返回数据集在窗口内实际持有的交易日，connector 从分区列（或物化帧的日期）回答，**不读行**。

### 证券主表与「哪些代码是股票」（v1.5.0）

`instrument_master`（证券类型 + 上市区间，interval 语义 `[list_date, delist_date)`，`delist_date` 是首个不再交易的日子）回答"全市场里哪些代码是股票"。交易所的全市场数据装着全部代码（ETF / LOF / 可转债 / B 股 / 回购），消费方取股票口径时按 `security_type IN (Common Stock, Depositary Receipt)` as-of 交易日过滤。

明确一条禁令：**`reference_status` 不得用来定义股票范围。** 它是日状态 feed，某只股票当日缺行是数据缺陷而不是"不是股票"；拿它当范围会把缺陷解释成剔除，匹配率反而变成 100%，原有的 `min_match_ratio` 守卫被绕过（internal #311 评审指出）。两张表相互独立，所以消费方用主表定范围、用状态表做独立校验，两者互相覆盖率低于阈值即失败——这是目录提供两个来源的目的，不是冗余。真表对账（2025-05-06 / 05-30）两者只差 CDR 一只，主表登记后完全一致。

### 覆盖缺口必须报告

请求起点早于 `known_coverage.start` 时，connector 发 `CoverageWarning` 并把缺口写进 provenance。之前的失败形态是"下游 join 报一个与真实原因无关的错"；现在是"你要的这段本来就没有"。

### 存取策略：物化优先，读侧永不回退

- 存储布局 `<root>/<dataset>/v<version>/data.parquet`，一个数据集版本一个文件；
- 物化（`model-bench dataset materialize`）按行身份 upsert，schema metadata 带 `artifact_spec = "<dataset>/v<version>"`、目录版本和每次物化的 provenance 历史；`--replace` 才整体覆盖；写入经每次独立的临时文件原子替换，读者不会看到半截文件、临时文件名不冲突；但 upsert 的 read → merge → write 不是事务，同一数据集的并发物化是 last-writer-wins，当前不支持并发 upsert（真要支持须对整个临界区加跨进程文件锁，只锁写入不够）；
- `ParquetConnector` 读到数据集戳或**目录版本**不匹配的文件直接拒绝（目录加可空列不 bump 数据集版本，仅靠数据集戳认不出缺列的旧文件）；数据集未物化时报错并指明物化命令，**不会回退到 ClickHouse**——回测可复现要求输入冻结，静默回退会让同一配置在不同日子读到不同数据而不自知；
- `*_current` 视图日更，所以直连 ClickHouse 只留给探索与物化管线自身。消费仓里由 `reference.dataset_store` 一个键切换（空 = 直连，路径 = 只读物化库），凭据和服务器地址（`CH_HOST`）仍只来自 `.env` / 环境变量，入库配置不写地址；`clickhouse.host` 只作为 `--set` 或本地 overlay 的覆盖（internal #466）。

## 可以变什么

- **加数据集**：追加一条 `datasets` 条目 + 重新生成文档，并在 `connectors/clickhouse.py` 的 `BINDINGS` 登记列映射（测试会拦住只做了一半的）。不是破坏性变更。
- **给已有数据集加列**：加可空列不破坏消费方，`version` 不变；加非空列或改列语义要升 `version`（`<name>/v<major>` 与 artifact 戳同构）。
- **改 `conventions`**：破坏性，全部消费方与上游数据仓库同时受影响，须走 `superseded` 流程。

## 这份契约不负责什么

- **不负责源到目录列的映射本身**。那是 connector 的实现（`BINDINGS`），目录只声明消费面看到什么；映射错了由对账和 binding 测试兜住，不进本规格。
- **不负责源侧表结构**。上游数据仓库如何建表、如何物化是生产侧的事，表结构由生产侧维护。
- **不负责 qlib 镜像与 alpha-loop 的 HDF5 面板**。internal #232 原计划的 P4（qlib `.bin` 作为 `QlibConnector` 源、`daily_pv.h5` → parquet）于 2026-10-10 决定**不做**：qlib 数据继续经 qlib session 读取（`factor_kernel.data.qlib`），`daily_pv.h5` 仍是 alpha-loop 自己的中间文件；日频原始 bar 已由上游数据仓库以 `daily_bar` 提供。目录的 `qlib` connector 枚举值保留但无实现。
- **不负责市场级状态表**。上游数据仓库的导入核对表（按表 × 交易日记录）没有 `instrument`，不符合目录的 `(datetime, instrument)` 索引约定；残缺日目前由消费方按中位 bar 数守卫。要登记它需要先决定目录是否允许市场级数据集。
- **不负责字段语义**。`field_registry.yaml`（factor-kernel）定义因子字段的语义与别名；本目录定义数据集的形状。P0 刻意不交叉引用，以免上游数据仓库为读契约而被迫依赖 factor-kernel。
- **不做通用查询语言**。目录描述数据集，不描述查询。

## 结构层与语义层的分界

`spec.py` 的校验是**纯结构**的：键是否存在、枚举是否闭合、字段之间是否自洽。它无文件系统副作用，因此可以在任何 CI 任务里跑。

"表里是否真有声明的行"是**语义**问题，归 connector（它能读到源）——`coerce_canonical_frame` 的非空校验与 `CoverageWarning` 就是这一层的实现，它们只在真的取数时运行，不进结构层——与 `config_spec.py` / stage 校验器的分界同理。
