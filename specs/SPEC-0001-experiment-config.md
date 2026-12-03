---
id: SPEC-0001
title: 实验配置的结构契约
status: active
version: 1.14.0
owner: model-bench
implementation:
  - packages/model-bench/src/model_bench/core/config_spec.py
  - packages/model-bench/src/model_bench/core/config.py
  - packages/model-bench/src/model_bench/data/dataset.py
  - packages/factor-kernel/src/factor_kernel/config_tree.py
verification:
  - packages/model-bench/tests/test_independent_slippage_inputs.py
  - packages/model-bench/tests/test_config_spec.py
  - packages/model-bench/tests/test_config_contract.py
  - packages/model-bench/tests/test_listing_age.py
  - packages/model-bench/tests/test_portfolio_accounting_digest.py
  - packages/model-bench/tests/test_config_roots.py
  - packages/model-bench/tests/test_feature_panel_cache_pin.py
reconciliation: []
supersedes: []
---

# SPEC-0001 实验配置的结构契约

字段清单的事实来源是 `core/config_spec.py` 里的 pydantic 模型。
日频 costs 子结构由 kernel CostSpec 持有，结构校验后复用其字段、数值及模式能力检查；
省略 engine 按框架默认 layered 检查，新模式仅允许显式 portfolio_v1。
其他引擎的费用结构仍由其各自契约持有；其余 backtest 参数不在这里重复建模。

## 这份契约解决什么

在结构校验引入之前，一个拼错的 `--set` 键会静默落进 resolved config、进 `config_digest`、写进 `resolved_config.yaml`，然后表现为某个 stage 悄悄自跳过。`--set trian.enabled=true` 甚至会凭空造出一个死的顶层段。两者都不报错，排查要一路追到 stage 的 `enabled` 判断。

因此契约的核心不是「字段类型对不对」，而是**拒绝未声明的键**：建模段内用 `extra="forbid"`，顶层未知段一并拒绝。

## 分层配置与比较契约

新实验配置采用 `defaults -> profile -> experiment` 三层组合。`packages/model-bench/configs/defaults/` 只放跨实验稳定的语义基座，`packages/model-bench/configs/profiles/` 固定数据、标签、切分、过滤和回测口径，`packages/model-bench/configs/experiment/` 只选择模型并声明运行时覆盖。历史配置暂不迁移，以保留已有 run 的复现路径。

profile 可声明 `contract.enforce: true`。解析器会检查 horizon 与标签列数量、显式模型 `output_dim` 与标签数量、过滤策略与参考数据开关，并在 `runtime.contract_digest` 写入不含模型参数的语义摘要。模型默认不再固定 `output_dim`；训练默认解析阶段会从 profile 的标签列数量推导它，只有显式覆盖时才执行维度一致性校验。`runtime.config_digest` 仍表示完整运行配置；契约摘要用于确认同一比较组的模型确实共享数据和评测口径。日频比较 profile 默认采用 `1d/5d/10d` 多 horizon；单 horizon 必须使用名称明确的独立 profile。

`contract.enforce=true` 同时建立 profile 的配置锁定边界。默认锁定 `contract_digest` 覆盖的语义路径；下游 experiment 和 `--set` 不得改变这些字段。需要改变数据、标签、切分、预处理或回测口径时，必须新建 profile。`contract.locked_paths` 可显式扩展或收窄路径，`null` 使用标准边界。模型、设备、随机种子和 artifact 路径不在默认锁定范围。回测执行实现开关 `eval.backtest.execution.execution_backend` 是非语义字段：它保留在完整 `config_digest` 中，但不进入 `contract_digest`，也不受 profile lock 限制，便于在同一语义实验上进行 pandas/NumPy 对账。ClickHouse 服务器地址（`reference.clickhouse.host`、`eval.backtest.reference.clickhouse.host` 及对应的 `host_env`）同理只说明去哪读：入库配置不写地址，由各机器的 `CH_HOST` 提供。`CH_HOST` 和凭据一样是部署信息，只在连接时读取，不出现在 resolved config 里，两个摘要都不进；用 `--set` 或本地 overlay 写进配置的 `clickhouse.host` 进 `config_digest`、不进 `contract_digest`、不受 profile lock 限制。数据内容的身份由物化库与 `highfreq_connection_sha256` 承担，后者按解析后的地址计算，地址从 YAML 挪到环境变量不改变该值（internal #466）。

默认配置在 `trading_filter.listing_age_basis` 声明上市日龄规则版本，各阶段通过同一配置继承和比较摘要机制使用该字段。历史解析配置若未声明此字段，重读时保留原摘要。从源数据构建面板且执行新股过滤时，数据阶段要求声明该字段，缺失时在读取数据源前报错。复用缓存面板时，比较摘要通过缓存输入标识追踪实际数据来源，并忽略未应用的上市日龄规则版本。上市日龄由上市日期和数据源交易日历决定。上市历史左截断时，可观测交易日数是日龄下限，达到阈值时允许通过，历史不足以判断时构建失败。使用新规则需从源数据重建。

对 `portfolio_v1`，新的 Model Bench 评测配置在 `eval.backtest` 中显式声明 `accounting_contract_version: 1`。该标记仅用于契约版本，`contract_digest` 将其映射到历史 `execution.accounting_profile: qlib_daily` 的载荷。internal #285 之前，省略记账字段的配置以 `forward_return` 运行。省略字段、显式 `forward_return` 和显式 `qlib_daily` 的历史文件使用 `resolve_config(..., validate=False)` 重解析时各自保留原摘要。切换执行后端不影响契约摘要。冻结的合成 `resolved_config.yaml` 覆盖三类历史输入。子配置继承版本标记后切换评测引擎时，摘要映射仍沿用父配置的历史记账标记。

批量 ablation 使用 `AblationSpec` 声明允许变化的一个或多个 dotted path。批量工具在解析 experiment 时把 `spec.varied_paths` 作为受控例外传给 `resolve_config(..., contract_variation_paths=...)`，再通过 `validate_ablation_group` 检查所有 resolved config；这不会放开其他语义字段。除默认忽略的运行元数据外，任何未声明差异都会失败；声明的路径若没有实际差异也会失败，避免生成名义上的空 ablation。

## 边界

**结构契约只管结构。** 跨字段语义规则默认不在 `core.config_spec.py`；结构层之外另设一个显式 opt-in 的比较契约，用于新 profile 的口径保护：`contract.enforce=true` 时，`core.config_contract.validate_contract` 在正常 `resolve_config(validate=True)` 流程中执行跨字段检查，`validate=False` 仍只用于查看不完整配置，不触发这些检查。`contract` 元数据也不参与历史 `config_digest`，只生成独立的 `runtime.contract_digest`。`core.config_spec.py` 的结构边界保持不变。

| 规则 | 归属 |
|---|---|
| 有哪些段 / 每段收哪些键 / 什么类型 | `core/config_spec.py`（本契约） |
| IC loss 要求 `train.batch_mode='by_datetime'` | `training/config.py:validate_train_config` |
| PyTorch 使用 `ic` / `ic_mse` loss 时，`train.primary_metric != 'ic'`；tabular 允许 `ic`，仅记录验证指标，不据此选择模型 | 同上 |
| backend 支持范围（`pytorch` / `kronos` / `tabular`） | 同上 |
| feature panel / benchmark panel 存在性 | `evaluation/config.py:validate_eval_config` |
| 比较 profile 的 horizon、输出维度、过滤与参考数据一致性 | `core/config_contract.py:validate_contract`（仅 `contract.enforce=true`） |

**不要把需要文件系统或 stage 上下文的语义规则搬进结构层。** 比较契约是一个受限例外：它只检查不依赖文件系统的、保证模型可比性的跨字段不变量，并且只有显式启用的 profile 才执行。这样结构校验仍可在没有共享数据根的 CI 环境中扫描全部历史配置。

## 非侵入保证

`validate_config` 在 `deepcopy` 上校验，pydantic 的类型强制结果被丢弃。`resolve_config` 返回的 dict 与引入校验之前逐字节相同。

这一条不能退让：`config_digest` 是 run 目录的身份，一旦校验顺手把 `"7"` 规范化成 `7`，历史 run 的 digest 就全变了。由 `test_validation_does_not_mutate_the_config` 锁住。

## 刻意未建模的段

以下段落按不透明 mapping 放行。它们各有自己的事实来源，重复建模会制造第二份会漂移的真相：

| 段 | 事实来源 |
|---|---|
| `train.kronos` | `training/config.py` 的默认值解析（约 30 键） |
| `train.tabular` | 结构由 `core/config_spec.py` 建模；跨字段语义由 `training/config.py` 持有 |
| `eval.backtest`、顶层 `backtest` | `factor_kernel.portfolio.resolve_portfolio_v1_backtest_defaults`，文档见 `docs/reference/portfolio_backtest_v1_config_reference.md` |
| `factor_combination.training` / `weight_estimation` | 对应的 factor-kernel 估计器；公共 envelope 由 `core/config_spec.py` 建模 |
| 数据侧顶层段 | 尚未建模 |

数据侧顶层段：`data` / `dataset` / `paths` / `outputs` / `split` / `labels` / `features` / `preprocess` / `trading_filter` / `reference` / `clickhouse`。高频分钟管线的 `walk_forward` / `quality` / `price_sanity` / `bar` / `lob` / `lob_dataset` 已随管线移除（internal #466），写这些段的配置会被结构校验拒绝。

收紧它们是独立工作：先跑一遍看多少存量配置受影响，配置清理单独成 PR。

## 路径根占位符

和机器相关的位置写成 `${data_root}/...`，不写死服务器路径（internal #419）。另有一个 `${factor_root}`，指向因子挖掘循环导出的因子库运行产物（目前只有两个缓存源 profile 用到），它与数据根各自独立存放，所以单列一个根；下面的规则对两个根相同，`factor_root` 的配置键和环境变量是 `paths.factor_root` / `ALPHA_KERNEL_FACTOR_ROOT`。规则：

- **取值顺序**：`--set paths.data_root=...` 优先，其次环境变量 `ALPHA_KERNEL_DATA_ROOT`，最后是配置树里的 `paths.data_root`（只应出现在不入库的 local overlay 里）。取到的值必须是绝对路径，`~` 会展开，末尾的 `/` 会去掉。实际使用的根记录在 `runtime.config_roots`。
- **展开时机**：在 extends 合并和 `--set` 覆盖之后、结构校验和语义校验之前，所以存在性检查和 `resolved_config.yaml` 看到的都是真实路径。只展开字符串值，不展开 mapping 的键。占位符只能出现在值的开头，写成 `${data_root}` 或 `${data_root}/...`，并且只能出现一次；嵌在中间、重复出现或未闭合的写法（如 `file://${data_root}/...`、`prefix-${data_root}`、`${data_root`、`${data_root}/a/${x`）直接报错，不会残留在展开结果里，因为 digest 只能把开头的根无歧义地换回规范值，嵌入式写法会让 digest 随机器变化。不经过 `resolve_config` 的入口也会展开：data-only 路径用的 `factor_kernel.data.config.load_config`，以及 `reference.highfreq_config_path` 读连接配置文件用的 `model_bench.data.connector.load_connection_config`。
- **根没设置就失败**：配置里用了 `${data_root}`，但三个来源都没给值时直接报错，错误信息写明是哪个键、可以怎么设置。不会静默回退到服务器路径。未知的占位符名同样报错。
- **digest 按规范根计算**：`contract_digest` 和 `config_digest` 都在 `core/config_contract.py:digest_view` 上计算：位于 `runtime.config_roots` 所记根目录下的路径字符串（等于根，或以 `<根>/` 开头），一律换成 `CANONICAL_CONFIG_ROOTS` 里的规范值。**每个值按它写的占位符归根，不按路径前缀倒推**：`resolve_config` 在展开前把每个 `${根}` 值的位置记进 `runtime.config_root_sources`（`{"data.provider_uri": "data_root"}`）。ablation 生成变体时，先删掉被赋值位置及其所有下级（mapping 和 list）的旧记录，再给赋值里新引入的占位符补记；物化时被改写到 run 目录下的 `outputs.*` 也删掉旧记录。不这样做，赋成字面量的值会沿用旧根，而它若同时落在两个嵌套根下，前缀检查也发现不了，规范化时这些位置按所记的根替换；两个根设成同一目录或互相嵌套时，路径本身分不出来自哪个根，只有这样才无歧义（internal #442 复核）。没有记录的字符串（写死的字面量路径、记录出现前写下的 resolved config）照旧按前缀匹配，最长的根优先，等长时按 `CONFIG_ROOTS` 顺序（`data_root` 在前）；记录了来源但值已不在该根下的也按前缀处理（兜底，正常路径上记录已随改写删除）。`paths.data_root` 本身去掉，去掉后若所在段落为空，段落也一并去掉（只放了默认根的片段配置与没有 `paths` 段的配置 digest 相同；原本就写成空的段落保留）；`runtime.config_roots` 和 `runtime.config_root_sources` 都不进 digest。规范化放在两个 digest 函数内部，所以 `resolve_config`、ablation 生成变体、ablation 重新加载时的校验、`ablation_runner` 等所有重算 digest 的地方都自动一致。结果：同一份配置在任何机器上 digest 都相同；把字面量 `/shared/stockbenchmark/...` 改写成 `${data_root}/...` 后 digest 不变。规范值是历史上的服务器根，只是 digest 里的常量，不是默认位置。根目录之外的绝对路径照原样参与 digest。根不能是 `/`。
- **enforced profile 的锁校验**用本次解析的同一组根展开 profile 基线（包括 `--set` 给的根）再比较，所以 profile 和子配置都写占位符时不会误报。ablation 用 base 的根展开变体里新引入的占位符。
- **checked-in 配置不带任何根的默认值**（internal #410）：根由使用者给，`--set`、环境变量或 local overlay 三选一；没给就按上一条报错。原先的 `defaults/paths/data_root.yaml`（值为服务器根）已删除，服务器上改为设置环境变量。守卫是 `test_config_roots.py::test_checked_in_configs_declare_no_root_and_no_server_path`：任何入库配置写了 `paths.data_root` / `paths.factor_root`，或取值以 `/shared` 开头，都会失败。删除默认根不改任何 digest：根的取值本来就不进 digest，规范化后的路径也不变（全量对比见文末）。
- **代码和 CLI 里的默认路径也在根下**：配置缺某个路径键时（如 `paths.report_dir`、`factor_library.root_dir`、`train.kronos.models_root`），代码的兜底值是 `${data_root}/...`，用 `factor_kernel.config_tree.config_root_path` 计算：优先用 `resolve_config` 记在 `runtime.config_roots` 里的根，没经过 `resolve_config` 的配置按上面的取值顺序找。没有配置可读的入口（kernel 的 CLI 参数、函数参数的默认值，如 `label_check`、`reference_compare`、`portfolio_compare`、`default_factor_root()`）只从 `ALPHA_KERNEL_DATA_ROOT` 取根（`environment_root_path` / `apply_root_defaults`）。根没设置就报错，错误信息写明缺的是哪一项，不再回退到服务器路径。Kronos 例外：训练默认值对所有后端都会补，根缺失时 `models_root` 先记为 `null`，只有真正用 Kronos 且没给 `model_path` + `tokenizer_path` 时才报错。
- **`--set paths.data_root` 显式给出时一定生效**：值为空或 null 直接报错，不会回退到环境变量。
- 占位符机制本身不改任何已有配置的 digest：本变更对 155 份 checked-in 配置（`packages/model-bench/configs/` 下的 config、defaults、profiles、experiment、factors、data）做了全量对比，两种 digest 零变化。删除默认根、两个缓存源 profile 改用 `${factor_root}` 时（1.9.0）又对 157 份配置做了一次：与改动前相比，用服务器根和用另一组根解析，148 份的两种 digest 都不变，另 9 份独立段配置两边报的错误逐字相同。按占位符归根时（1.10.0）对 158 份配置再做一次：两个根分开（服务器根、另一组根）、相同、`factor_root` 嵌在 `data_root` 下、`data_root` 嵌在 `factor_root` 下五种布局的两种 digest，都与改动前用服务器根的结果一致；改动前在两根相同的布局下，4 份缓存源配置的 `config_digest` 会变（`contract_digest` 不变）。

## 变更规则

- `factor_combination.neutralization` 与 `eval.neutralization` 由 `config_spec.py` 建模结构，逐日 OLS 的跨字段和数值语义由 factor-kernel 持有（SPEC-0007）；`eval.neutralization` 的存在性检查（暴露面板文件）在 `evaluation/config.py:validate_eval_neutralization_config`。
- **可选阶段段落按「启用才进契约」处理**：`eval.neutralization` 列在 `core/config_contract.py:OPTIONAL_CONTRACT_SECTIONS`，只有 `enabled: true` 时才进入 `contract_digest`；缺省和显式 `enabled: false` 的摘要相同，所以该段落引入前写下的全部配置保留原 `contract_digest`（本 PR 对 118 份 checked-in 配置做过全量对比，config / contract 两种摘要零变化）。`exposure_panel_path` 是存储位置，与 `eval.feature_panel_path` 同理不进契约；暴露的 `name` 负责标识口径（如 `sw_l1` / `free_mv`），同一面板换口径必须换名字。面板内容的身份由 `exposure_digest` 承担：它是语义字段、进契约，eval 运行时按实际读取的切片校验，不一致即失败；`contract.enforce=true` 且中性化启用时它必填（`validate_contract`，不读文件）。理由见 SPEC-0007「暴露数据的身份」。enforced profile 下中性化属于锁定路径：要打开它需要新建 profile，而不是在 experiment 里 `--set`。
- **缓存重建的输入按内容钉住**（internal #420）：`data.rebuild_from_feature_panel_cache=true` 时，data 阶段读 `data.source_feature_panel_path` / `data.source_feature_mapping_path`。可以为它们各声明一个 `data.source_feature_panel_sha256` / `data.source_feature_mapping_sha256`，值是文件字节的 sha256（64 位十六进制，大小写不敏感），对应关系在 `core/config_contract.py:DATA_SOURCE_FILE_HASHES`。规则与参考文件（`_REFERENCE_FILE_HASHES`）相同：
  - **声明了合法的 sha256**：路径只是存放位置，不进 `contract_digest`，由 sha256 代替它参与；enforced profile 下子配置和 `--set` 可以改路径，但不能改 sha256；锁校验比较 sha256 时同样不分大小写（`_same_locked_value`，参考文件的三个 sha 字段也按此比较）。所以同一份文件放到另一台机器、另一个目录，`contract_digest` 不变；文件内容换了，digest 就变。
  - **没声明**（或显式写 `null`）：路径照旧参与 digest，internal #420 之前的配置 digest 不变。
  - **运行时校验**：data 阶段总会算出实际读到的两个文件的 sha256，写进 stage summary 的 `feature_stats.source_artifacts`（`path` / `sha256` / `pinned`），没钉时也写，方便照抄。钉了的文件内容不一致、文件不存在、或 sha256 格式不对，阶段直接失败；没钉的 mapping 文件缺失时仍按原逻辑退回列名映射。
  - **enforced 下必填**：`contract.enforce=true`、开启缓存重建、并且显式设了某个源路径时，对应的 sha256 必须是合法值（`validate_contract`，不读文件）。没显式设源路径、读本 run 自己 `outputs.feature_panel_path` 的配置（如 h123 profile）不受影响。
  - `contract_digest` 只在 checked-in 配置里真正声明了 sha256 时变化：本变更只有 `alphaloop_compatible_flat_csi300_1d` 的 profile 和 experiment 两份变了一次（`729793f3…` → `2972eb60…`），其余 154 份两种 digest 零变化。
- **加一个配置键**：在 `config_spec.py` 声明，与用到它的代码同一个 PR。漏声明会让该键在 `--set` 时被拒绝。
- **加一个顶层段**：同上，且要在本文件的表格里说明它的事实来源归谁。
- **删一个键**：先确认没有 checked-in 配置在用（`uv run model-bench validate packages/model-bench/configs/config.yaml packages/model-bench/configs/defaults/*.yaml packages/model-bench/configs/defaults/*/*.yaml packages/model-bench/configs/profiles/*.yaml packages/model-bench/configs/experiment/*.yaml` 会告诉你）。
- **收紧透传段**：属于破坏性变更，配置清理与规格更新同 PR。
- **改变锁定语义**：不要在 experiment 中覆盖 enforced profile 的锁定字段；新口径新建 profile，或在 profile 中显式调整 `contract.locked_paths` 并同步更新比较契约。

## 验收

- `packages/model-bench/configs/config.yaml`、`packages/model-bench/configs/defaults/`、`packages/model-bench/configs/profiles/*.yaml`、`packages/model-bench/configs/experiment/*.yaml` 与 `packages/model-bench/configs/factors/alpha150_*portfolio.yaml` 全部通过结构校验（CI 的 `Validate configs` 步骤，及 `packages/model-bench/tests/test_config_spec.py` 的参数化用例）。
- 拼错的键被拒绝且给出最近邻建议。
- 校验不修改 config。
- `${data_root}` 按上面的取值顺序展开；根未设置时失败；digest 与机器上的根无关，并且与改写前的字面量服务器路径相同（`packages/model-bench/tests/test_config_roots.py`）。
- 新 profile 的语义契约在 `validate=True` 下拒绝跨字段不一致；`validate=False` 可继续读取不完整或待诊断配置。

## 日频独立滑点费用契约

默认legacy保留历史总费率覆盖与合计最低费。显式separate_slippage使用基础费取最低值后另加独立滑点及冲击，零成交不收费；现金预算与实际成交使用同一费用规则。public API与portfolio_v1研发YAML/typed路径、pandas/numpy及两会计口径使用相同契约，Qlib拒绝新模式。费用子结构拒绝未知或错层字段。研发配置在 legacy 下拒绝显式非零滑点与任一单边费率并用，省略滑点时沿用历史回退。其他 backtest 字段的宽松边界不变。生效参数、最低费范围、覆盖项与cost_contract_version写入公共及eval清单。具体可运行配置与序列化哈希兼容说明见[独立滑点说明](../docs/guides/daily_independent_slippage.md)。
