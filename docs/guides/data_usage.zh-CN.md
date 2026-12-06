[English](data_usage.md) | 简体中文

# model-bench 数据模块使用说明

## 1) 模块目标

`model_bench.data`（源码路径为 `packages/model-bench/src/model_bench/data`）负责把 Qlib 数据处理为模型可直接读取的标准数据集，输出 `X/y/meta`，并保留 `instrument/datetime/split` 元信息，便于后续 RankIC 与分层回测。

当前支持两类输入：

- `features.input_type=alpha158`：默认因子路径，输出 Alpha158 因子窗口
- `features.input_type=raw_kline`：原始行情路径，输出原始 K 线通道窗口

## 2) 当前实验设定

- 默认输入：Alpha158 因子
- 可选输入：原始 K 线 `open, low, high, close, volume, amount`
- 股票池：CSI500
- 频率：day
- 输入窗口：`lookback=40`
- 标签：`label_1d`、`label_5d`、`label_10d`
- 交易可行性过滤：ST、停牌、新股、涨跌停（可配置开关）

## 3) 共享路径

历史配置仍可从 `packages/model-bench/configs/config.yaml` 运行；新实验优先使用 `packages/model-bench/configs/defaults/`、`packages/model-bench/configs/profiles/` 和 `packages/model-bench/configs/experiment/` 的组合。路径基座位于 `packages/model-bench/configs/defaults/paths/`，数据窗口位于 `packages/model-bench/configs/defaults/data/`，切分位于 `packages/model-bench/configs/defaults/splits/`。具体运行时以 resolved config 为准。

共享数据根目录：

- `$ALPHA_KERNEL_DATA_ROOT`（入库配置不带默认值，运行前用环境变量、`--set paths.data_root=...` 或 local overlay 设置，见 SPEC-0001）

输出文件重点关注：

- `outputs.feature_panel_path`（parquet）
- `outputs.feature_mapping_path`（输入字段到标准特征列名的映射；Alpha158 时为原始因子名到 `alpha_001...`，raw K 线时为 Qlib 字段到标准原始 K 线列名）
- `outputs.dataset_path`（npz）
- `outputs.report_path`（data check 报告）

如果后续要接 `portfolio_v1` 持仓回测，建议直接使用：

- `packages/model-bench/configs/experiment/daily_alpha158_data_portfolio_v1.yaml`

对应输出会带 `_portfolio_v1` 后缀，和旧版轻量数据产物分开，避免混用。

Qlib 的 `instruments/<market>.txt` 是静态名单。数据阶段会将名单最大结束日与 `calendars/day.txt` 的末日比较：由上游数据仓库维护的 `csi300`、`csi500`、`sz50` 在请求窗口越过名单结束日时直接失败，其他名单只告警。刷新共享日历后，必须同步从数据仓库把这三份名单重导到 `qlib_data/cn_data/instruments`。

检查结果会写入 data pipeline summary 的 `feature_stats.instrument_coverage`，包括 `instruments_file_max_end`、`calendar_last_day` 和检查状态。

## 4) 如何修改配置

新实验优先在对应的 `packages/model-bench/configs/defaults/` 或 `packages/model-bench/configs/profiles/` 中选择语义基座，再由 `packages/model-bench/configs/experiment/` 组合模型和运行参数；只有维护历史实验时才直接编辑 `packages/model-bench/configs/config.yaml`。

常用字段：

- `data.provider_uri`：Qlib 数据目录
- `data.start_time / end_time`：时间范围
- `data.rebuild_from_feature_panel_cache`：是否直接基于已有 `feature_panel` 重建 split-safe 标签
- `data.source_feature_panel_path`：缓存重建时的输入 `feature_panel` 路径，默认回退到 `outputs.feature_panel_path`
- `data.source_feature_mapping_path`：缓存重建时的输入 mapping 路径，默认回退到 `outputs.feature_mapping_path`
- `data.source_feature_panel_sha256 / source_feature_mapping_sha256`：可选，钉住上面两个输入文件的内容（文件字节的 sha256）。钉了以后路径不进 `contract_digest`，换机器换目录不影响比较组；内容不一致时 data 阶段失败。实际读到的值写在 `manifests/data_stage_summary.json` 的 `feature_stats.source_artifacts`，enforced profile 显式设了源路径时必填（SPEC-0001）
- `data.debug_small_sample`：是否启用小样本调试模式
- `data.debug_start_time / debug_end_time`：调试模式时间范围
- `data.debug_max_instruments`：调试模式最大股票数
- `features.input_type`：`alpha158` 或 `raw_kline`
- `features.raw_kline_cols`：raw K 线输出通道顺序，默认 `[open, low, high, close, volume, amount]`
- `features.raw_kline_fields`：raw K 线通道到 Qlib 字段表达式的映射
- `preprocess.raw_kline_enabled`：是否对 raw K 线通道启用默认截面预处理，默认 `false`
- `labels.horizons`：预测 horizon
- `trading_filter.*`：交易可行性过滤参数（ST/停牌/新股/涨跌停）
- `reference.*`：参考数据配置（ClickHouse 连接或物化 parquet 库）；当 `trading_filter.flag_source=reference` 时必需
- `reference.dataset_store`：留空直连上游数据仓库 ClickHouse；填一个目录则**只读**该目录下用 `model-bench dataset materialize` 物化的 parquet（见下方「物化数据集」）
- `dataset.lookback`：窗口长度
- `dataset.profile`：数据契约，`default`（本文描述的 split-safe 路径）或 `alphaloop_compatible`（见下方说明）
- `dataset.drop_nan_window`：窗口内有 NaN 时丢弃样本（旧开关，仍然有效）
- `dataset.drop_nan_features` / `dataset.drop_nan_labels`：把上面的开关拆成特征侧和标签侧分别控制；缺省时都回退到 `drop_nan_window`，既有配置无需迁移。保留特征缺失的 artifact 必须写到独立路径，不能覆盖共享 benchmark 数据集
- `split.*`：train/valid/test 时间切分

### `dataset.profile: alphaloop_compatible`

用于和 AlphaLoop 做跨仓对账的**另一套数据契约**，与默认路径有三处本质不同：

- 跳过可交易性过滤，直接用原始面板 universe
- 特征按 `fillna(0) → inf 置 0 → 每日 rank(pct=True) - 0.5` 处理，而不是默认的去极值 + z-score
- 标签是 `Ref($close, -2) / Ref($close, -1) - 1`，在**全序列**上计算——train/valid 末尾两天会读到下一段的价格，**按设计不是 split-safe 的**，不能和默认 profile 放进同一个比较组

产物是 `[N, 1, F]` 的扁平数据集，目前只支持 `layout: single_asset`。完整契约与对账结果见
[alphaloop_compatible_profile.zh-CN.md](alphaloop_compatible_profile.zh-CN.md)，示例配置
`packages/model-bench/configs/templates/experiment/alphaloop_compatible_flat_csi300_1d.yaml`。

## 5) 运行 Data Pipeline

```bash
python -m model_bench.data.dataset --config packages/model-bench/configs/config.yaml
```

执行后会：

1. 按 `features.input_type` 加载 Alpha158 因子或 raw K 线字段
2. 过滤不可交易样本（ST、停牌、新股、涨跌停）
   - 默认配置当前优先使用 ClickHouse `reference` 表
3. 生成时间切分 split
4. 在每个 `instrument x split` 内部生成未来收益标签
5. 预处理输入特征：Alpha158 默认按日期截面处理；raw K 线默认保留原始值
6. 保存 `feature_panel.parquet`
7. 保存 `feature_mapping.json`
8. 构造滑动窗口并保存 `npz`

若 `data.rebuild_from_feature_panel_cache=true`，则第 1、2、5 步会复用已有 `feature_panel` 的结果，只重建
`split + label + dataset`，适合修复 split 边界标签问题而不重新回源 Qlib。

## 6) 运行 Data Check

```bash
python -m model_bench.data.data_check --config packages/model-bench/configs/config.yaml
```

检查项包括：

- feature panel shape、时间范围、股票数、特征数
- label 缺失比例
- X/y shape 与 split 样本数量
- NaN/inf 检查
- **标签 split 安全性**，分两层：
  - 面板层（`split_safe_label_*`）：逐标签列重算未来收益，核对没有跨 split 取价。启用了行级可交易性过滤时标为 `NOT_APPLICABLE`（标签在过滤之前生成，面板层无法还原）
  - 数据集层（`dataset_split_safe_*`，仅 `single_asset`）：直接检查 npz 里每个有限目标值的 horizon 是否跨过 split 边界。即使窗口因 NaN 被丢弃，边界附近的跨段标签也能被抓出来

每项输出 `PASS` / `FAIL` / `INCOMPLETE` / `NOT_APPLICABLE`，汇总为 `overall_status`。
进程退出码：`PASS=0`、`FAIL=1`、`INCOMPLETE=2`，可以直接接进脚本或 CI。

`alphaloop_compatible` profile 的标签按契约跨段计算，两层检查都标为 `NOT_APPLICABLE`；
但数据集层仍会输出 `dataset_split_safe_crossing_row_count` 和跨段样例，供审计。

## 7) 输出文件说明

### Feature Panel（parquet）

标准列：

- `datetime`
- `instrument`
- 输入特征列：
  - Alpha158: `alpha_001 ... alpha_158`
  - raw K 线: `open, low, high, close, volume, amount`
- 市场/执行列：
  - `open`
  - `close`
  - `volume`
  - `amount`
- 交易约束标记：
  - `is_st_flag`
  - `is_suspended_flag`
  - `is_limit_up_flag`
  - `is_limit_down_flag`
  - `is_limit_up_down_flag`
- `label_1d / label_5d / label_10d`
- `split`

说明：
- Alpha158 特征列默认做缺失值处理、截面去极值和截面标准化。
- raw K 线特征列默认保持原始行情数值；若需要使用相同预处理，可显式设置 `preprocess.raw_kline_enabled=true`。
- 面板已按配置过滤不可交易样本（`trading_filter`），同时保留交易约束标记，便于后续 `portfolio_v1` 执行模拟直接复用。

### Window Dataset（npz）

`dataset.layout=single_asset`（默认）时包含字段：

- `X`: `[N, lookback, F]`（Alpha158）或 `[N, lookback, C]`（raw K 线）
- `y`: `[N, 3]`
- `instrument`: `[N]`
- `datetime`: `[N]`（窗口结束日）
- `split`: `[N]`
- `feature_cols`: `[F]` 或 `[C]`
- `label_cols`: `[3]`
- `dataset_layout`: `single_asset`
- `artifact_spec`：artifact 版本戳（SPEC-0004）
- `dataset_nan_policy`：JSON 字符串，记录最终生效的 `drop_nan_window` / `drop_nan_features` / `drop_nan_labels`，下游据此判断 artifact 是否可能含非有限特征（PyTorch 训练默认拒绝含非有限特征的 artifact）

`dataset.profile=alphaloop_compatible` 时是扁平数据集：`X` 为 `[N, 1, F]`（没有历史回看），
并额外带 `dataset_profile: alphaloop_compatible` 成员。

`dataset.layout=cross_section` 时包含字段：

- `X`: `[D, S, lookback, F]`
- `y`: `[D, S, 3]`
- `valid_mask`: `[D, S]`，只有完整对齐 lookback 且标签有效的股票 slot 为 `true`
- `instrument`: `[S]`，固定股票 slot 顺序
- `datetime`: `[D]`（窗口结束日）
- `split`: `[D]`
- `feature_cols`: `[F]`
- `label_cols`: `[3]`
- `dataset_layout`: `cross_section`

其中 `D` 是有效窗口结束日数量，`S` 是固定股票 universe 大小。无效 slot 会用
`dataset.cross_section.pad_value` 填充，并在训练 adapter 中通过 `valid_mask` 从 loss、
metrics 和 prediction parquet 中排除。

## 8) 读取 X/y/meta方式

```python
import os

import numpy as np

data_root = os.environ["ALPHA_KERNEL_DATA_ROOT"]
data = np.load(
    f"{data_root}/datasets/alpha158_csi500_lookback40.npz",
    allow_pickle=True,
)

X = data["X"]
y = data["y"]
instrument = data["instrument"]
datetime = data["datetime"]
split = data["split"]

X_train = X[split == "train"]
y_train = y[split == "train"]
```

cross-section 读取示例：

```python
data = np.load(
    f"{data_root}/datasets/alpha158_csi500_cross_section_lookback40.npz",
    allow_pickle=True,
)

X = data["X"]  # [D, S, lookback, F]
y = data["y"]  # [D, S, K]
valid_mask = data["valid_mask"]  # [D, S]
instrument = data["instrument"]  # [S]
datetime = data["datetime"]  # [D]
```

## 9) 推荐运行顺序

Step 1:

```bash
python -m model_bench.data.dataset --config packages/model-bench/configs/config.yaml
```

Step 2:

```bash
python -m model_bench.data.data_check --config packages/model-bench/configs/config.yaml
```

## 10) trading_filter 配置建议

`trading_filter.enabled=true` 时，流水线会按 `trading_filter.flag_source` 选择过滤字段来源。

### `flag_source = qlib`

流水线会尝试从 Qlib 读取过滤字段并执行：
- `drop_st`：剔除 ST 样本
- `drop_suspended`：剔除停牌样本（优先用停牌字段，缺失时回退为成交量为 0 或缺失）
- `drop_new_listing` 会剔除已知上市交易日龄低于 `min_listed_days` 的样本。上市日当日或之后的首个交易日计为第 1 天。Qlib 路径读取 `instruments/all.txt` 中的起始日期，reference 路径读取 `instrument_master.list_date`。两条路径均要求每只面板股票都有上市日期，并使用数据源的日频交易日历。reference 上市日期早于日历首日，或 Qlib 起始日期早于或等于日历首日时，上市历史视为左截断。可观测交易日数达到阈值时保留样本，历史不足以判定是否达标时停止并报错。过滤报告记录左截断样本数。默认配置声明 `trading_filter.listing_age_basis: listing_date_trading_sessions_lower_bound_v1`，源数据构建的各阶段均在比较摘要中使用此字段。复用缓存时通过缓存输入标识追踪原面板。从源数据构建面板时，如果要执行新股过滤，必须在读取数据源前声明该字段。可在独立配置中加入该字段，或继承过滤默认配置。
- `drop_limit_up_down`：剔除涨跌停样本。涨跌停字段按原始（不复权）交易所价格读，和 reference 路径同一口径。Qlib 的 `$close` 是复权价，所以先除以复权因子（`factor_field_candidates`，默认 `$factor`），再把两边都四舍五入到分，然后按 `limit_epsilon` 比较，因为 Qlib 以 float32 存价格。开启 `drop_limit_up_down` 时，有涨跌停字段却没有复权因子字段会直接报错；面板里某行有收盘价、涨停价或跌停价至少有一个，复权因子却是 NaN、0 或无穷时也报错。关闭时不读复权因子。

若你的 Qlib 字段名与默认候选不一致，请在 `*_field_candidates` 中补充；将
`strict_field_check=true` 可强制缺字段时报错。

### `flag_source = reference`

流水线会从 ClickHouse reference 表读取并判定：

- `paused`
- `is_st`
- `high_limit`
- `low_limit`

当前默认配置已经切到：

```yaml
trading_filter:
  enabled: true
  flag_source: "reference"

reference:
  enabled: true
```

此时要求：

1. `reference.enabled=true`
2. `reference.clickhouse` 或 `reference.highfreq_config_path` 可用，**或** `reference.dataset_store` 指向一个已物化的 parquet 库
3. 直连时，仓库根 `.env`（模板 `.env.example`）或环境变量提供 `CH_HOST` / `CH_USERNAME` / `CH_PASSWORD`（与上游数据仓库同一套键名）；入库的 YAML 既不放服务器地址也不放凭据。用 `--set` 或本地 overlay 给出的 `clickhouse.host` 仍优先于 `CH_HOST`。地址只说明去哪读、不是语义：从 `CH_HOST` 读到的地址和凭据一样属于部署信息，两个摘要都不进；写进配置的 `clickhouse.host` 进 `config_digest`，不进 `contract_digest`

所有参考数据（日状态 / 原始收盘 / 复权因子 / 行业归属 / 市值 / 指数成分 / 换码表 / 证券主表）都经 `data_connector.get_dataset()` 读取，数据集的列与语义由 [`docs/generated/dataset_catalog.zh-CN.md`](../generated/dataset_catalog.zh-CN.md) 声明。每张表拉取的 provenance（数据集版本、来源、query digest、拉取时间）写进 data stage manifest 的 `reference.tables.*.provenance`。

#### 物化数据集（可复现回测的推荐路径）

上游数据仓库的 `*_current` 视图每日更新，直连意味着同一配置在不同日子可能读到不同数据。把窗口物化到共享盘，再让 run 只读它：

```bash
uv run model-bench dataset materialize --config packages/model-bench/configs/config.yaml \
    --dataset reference_status --root $ALPHA_KERNEL_DATA_ROOT/datasets \
    --start 2018-01-01 --end 2024-12-31
# likewise for daily_bar / adjustment_factor / float_market_cap; interval datasets can be materialized whole, without a window:
uv run model-bench dataset materialize --dataset industry_membership --root $ALPHA_KERNEL_DATA_ROOT/datasets --filter taxonomy=sw_l1
uv run model-bench dataset materialize --dataset instrument_code_map --root $ALPHA_KERNEL_DATA_ROOT/datasets
uv run model-bench dataset materialize --dataset instrument_master --root $ALPHA_KERNEL_DATA_ROOT/datasets
uv run model-bench dataset inspect --dataset reference_status --root $ALPHA_KERNEL_DATA_ROOT/datasets
```

然后在 run 配置里 `--set reference.dataset_store=$ALPHA_KERNEL_DATA_ROOT/datasets`。再次物化按行身份 upsert（`--replace` 整体覆盖）；文件 schema metadata 带 `artifact_spec = "<dataset>/v<version>"` 和每次物化的 provenance。**读侧不会回退到 ClickHouse**：库里没有的数据集直接报错并指明物化命令。

当前 Reference 过滤的业务含义：

- `drop_st`：基于 `is_st`
- `drop_suspended`：基于 `paused OR has_bar = false`（`has_bar` 为 NULL 视为未知，不置停牌）
- `drop_limit_up_down`：基于 `high_limit / low_limit` 与**原始价** `close_raw` 比较（`limit_exempt` 日涨跌停价为 NULL，不判封板）

**Reference 路径是 fail-closed 的**——没有参考数据的行会被当成"可交易"静默放行，所以：

- 参考表在请求窗口内**返回零行**直接报错（`reference.allow_empty_tables=true` 降级为告警）；
- 面板行"匹配"的定义是 **daily_status 行存在**，以 catalog 声明 non-null 的 `paused / is_st / limit_exempt` 为锚，而不是"任一参考列非空"（某键只有 `close_raw / adj_factor` 而没有状态行时，可交易标记全为 NULL，不能算匹配）；只 join 复权因子等、完全不 join 状态表时才退回"任一列非空"，`stats.matched_on` 会写明；
- 匹配率低于 `reference.min_match_ratio`（默认 `1.0`：上游数据仓库状态表是"在市证券 × 交易日"的完整网格，日频面板应当全匹配）直接报错，并列出未匹配的证券与日期范围；确有原因要放宽时显式调低；
- 请求了但来源没有的列，只有 catalog 声明可空的（`has_bar / high_limit / low_limit / pre_close`）才补 NULL；non-null 列（`paused / is_st / limit_exempt / close_raw / adj_factor`）缺失直接报错，本地 bundle 同规则；
- `trading_filter.drop_*` 打开但对应参考列不在 `reference.columns` 里直接报错，`trading_filter.strict_field_check` 只作用于 `flag_source=qlib` 的字段候选搜索，不会放松这一条。

### 已知数据源注意事项

Reference 表当前已确认有两个缺日：

- `2025-03-28`
- `2025-05-30`

在这两天：

- `joinquant_daily_status_df`
- `joinquant_is_st_status_df`

是整天缺失的；`fq_factors` 仍有部分数据。

> 2026-09 起 reference 源已切到上游数据仓库的 `instrument_daily_status_current`（2007-01-04 起全市场，网格完整）、`instrument_daily_bar_current`（原始收盘 `close_raw`）与 `instrument_adj_factor_current`（后复权因子），上面两天的缺失不再存在。语义：可交易 = `has_bar AND NOT paused`；涨跌停价是原始价，封板用 `close_raw` 比；`limit_exempt` 日涨跌停价为 NULL；不再提供 `factor_pre / factor_post`。

切表时的对账（`paused / is_st` 与聚宽旧表在两者共同覆盖的键上逐行比对）是在一份真实参考数据快照上做的。供应商数据不能再分发，所以这份快照和回放它的测试只保留在内部。
