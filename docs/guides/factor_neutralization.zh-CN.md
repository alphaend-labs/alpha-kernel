[English](factor_neutralization.md) | 简体中文

# 因子行业/市值中性化（alpha150 runner 与 eval stage）

组合 runner 可以在最终因子信号生成后、`portfolio_v1` 选股前执行逐日截面 OLS：

```text
factor_value ~ intercept + industry dummies + zscore(log(market_cap))
```

回测使用 OLS 残差。转换阶段不读取收益标签；中性化前后的 IC/RankIC 在相同有限值样本
上独立计算。该能力不会把 TopK 持仓变成严格行业约束组合，持仓风险约束需在 construction
层另行实现。

## Exposure panel

`--exposure-panel` 必须指向 parquet 或 CSV，至少包含：

```text
datetime, instrument, industry, market_cap
```

行业必须为 point-in-time 分类，禁止用最新分类回填历史；市值必须固定总市值或流通市值
口径并且严格大于零。推荐将生产数据保存到：

```text
$ALPHA_KERNEL_DATA_ROOT/factors/exposures/
```

字段注册表只描述字段语义，不代表当前 Qlib 或 execution panel 已经提供真实暴露数据。

### 从上游数据仓库生成行业暴露

行业 PIT 数据已在 ClickHouse `quant_ods.industry_membership_current`（数据集 `industry_membership`，
申万一/二/三级 `sw_l1 / sw_l2 / sw_l3`，Tushare 来源，半开区间，历史已统一到申万 2021 版代码）。
`scripts/build_neutralization_exposure_panel.py` 按给定面板的 `datetime × instrument` 做 as-of 展开，
写出 `datetime, instrument, industry, industry_name`：

```bash
uv run python scripts/build_neutralization_exposure_panel.py \
  --config packages/model-bench/configs/config.yaml \
  --from-panel $ALPHA_KERNEL_DATA_ROOT/features/alpha158_csi300_portfolio_v1_rebuild.parquet \
  --taxonomy sw_l1 \
  --out $ALPHA_KERNEL_DATA_ROOT/factors/exposures/csi300_sw_l1_pit.parquet
```

- 区间之前的日期不会用后来的分类回填，得到 NaN，由 `missing_exposure_policy` 处理；输出里会打印覆盖率与未覆盖证券。
- `market_cap` 默认取上游数据仓库 `instrument_daily_basic_current.free_mv`（自由流通市值，元，Tushare 自由流通股本 × 收盘价；
  数据集 `float_market_cap`），`--market-cap circ_mv|total_mv` 可换口径，`--market-cap none` 只出行业列；
  只做行业中性用 `packages/model-bench/configs/factors/alpha150_equal_weight_industry_neutralized_portfolio.yaml`。
- 库函数：`model_bench.data.industry.fetch_industry_membership / expand_membership_as_of / build_industry_exposure_panel`，
  `model_bench.data.market_cap.fetch_market_cap / attach_market_cap`。

## 等权基线命令

```bash
.venv/bin/python scripts/run_alpha150_equal_weight_portfolio.py \
  --config packages/model-bench/configs/factors/alpha150_equal_weight_neutralized_portfolio.yaml \
  --alpha150-json /path/to/AlphaLoop/data/factorlib/alpha150.json \
  --cache-dir $ALPHA_KERNEL_DATA_ROOT/factors/cache \
  --execution-panel $ALPHA_KERNEL_DATA_ROOT/features/alpha158_csi300_portfolio_v1_rebuild.parquet \
  --exposure-panel $ALPHA_KERNEL_DATA_ROOT/factors/exposures/csi300_industry_market_cap_pit.parquet
```

Lasso、XGBoost、iTransformer 使用同一个 `--exposure-panel` 参数。可在各自配置中加入同样的
`factor_combination.neutralization` 段，或通过新的 overlay 配置启用。

## 输出

- `data/combined_factor_raw.parquet`：中性化前信号；
- `data/combined_factor.parquet`：实际参加回测的残差信号；
- `data/neutralization_coefficients.parquet`：逐日 OLS 系数；
- `metrics/neutralization_daily.parquet`：秩、自由度、R²、正交误差和缺失覆盖；
- `metrics/neutralization_ic_daily.parquet`：共同样本上的 raw/neutralized IC 与 RankIC；
- `metrics/metrics.json`：中性化汇总、IC 差值及保留率。

当原始 IC 均值接近零时，保留率写为 `null`，不输出不稳定的巨大比例。缺失暴露和截面
自由度不足不会静默回退为原始信号。

## eval stage：`eval.neutralization`

统一 CLI 的 eval stage 也能做同一件事（SPEC-0007）。打开后，每个 split 的 `pred` 在任何指标 / 回测之前
被替换成当日对暴露回归的残差，整条 stage（IC 族、layered、portfolio_v1、容量分析）都消费残差：

```yaml
eval:
  neutralization:
    enabled: true
    exposure_panel_path: ${data_root}/factors/exposures/csi300_sw_l1_freemv_2015_2025.parquet
    exposure_digest: null             # pin the panel content: the sha256:… from the last run log / neutralization_metrics.json
    exposures:
      - {name: sw_l1, column: industry, kind: categorical}
      - {name: free_mv, column: market_cap, kind: continuous, transform: log}
    min_observations: 30
    min_residual_dof: 10
    missing_exposure_policy: drop     # rows without exposures become NaN and leave the prediction frame; no fallback to raw
    insufficient_policy: raise        # a day with too few observations / degrees of freedom raises
```

- 多 horizon 的预测帧按 `horizon` 逐个回归（每个 horizon 的 `target` 就是它自己的标签）。
- 产物在 `metrics/`：`<split>_neutralized_predictions.parquet`（`pred_raw` / `pred` / `neutralization_status`）、
  `<split>_neutralization_daily.parquet`（秩、自由度、R²、正交误差）、`<split>_neutralization_coefficients.parquet`、
  `<split>_neutralization_ic_daily.parquet`（共同样本上的 raw / neutralized IC、RankIC 日序列）、
  `neutralization_metrics.json`（含保留率、`dropped_by_status`、分类暴露的 Top-k 主动份额 raw / neutralized /
  随机篮子基线）。`eval_metrics.json` 与 `manifests/eval_stage_summary.json` 带同一份 `neutralization` 摘要。
- 该段只在 `enabled: true` 时进入 `contract_digest`，`exposure_panel_path` 不进；暴露的 `name` 负责标识口径
  （换 `sw_l2` 或 `total_mv` 要换名字）。enforced profile 下它是锁定路径，要开就新建 profile。
- `uv run model-bench validate <cfg> --deep` 会检查暴露面板文件存在、后缀为 parquet / CSV、`exposures` 非空。
- **面板内容身份**：路径不是语义，内容才是。每次运行都对「预测帧里出现过的键 × 声明的暴露列」这个切片求摘要
  （`exposure_panel_digest`），写进 `neutralization_metrics.json` 与 stage manifest。把它填进 `exposure_digest`
  就钉进了契约：之后面板在切片内有任何改动，stage 直接失败并给出新摘要；面板往后追加年份或多出别的股票不受影响。
  enforced profile 打开中性化时必须钉。
- **门槛用 t，保留率只看**：摘要里 `raw_rankic_t` / `neutralized_rankic_t` 是日度序列的普通 t 值，与 alpha-loop
  严格门同一统计量；`rankic_retention_ratio` 在原始 RankIC 接近零时不稳定，只适合报告。
- **随机篮子基线**：行业主动份额旁的 `*_random_baseline` / `_p05` / `_p95` 是每日从真实行业构成里无放回抽 200 次
  的结果，`*_neutralized_below_random_share` 是中性化后不高于随机篮子的抽样比例。

## 批量接口：`neutralize_factor_matrix`

对整个因子库（alpha-loop 一轮几百个候选）逐列调用长表入口太慢——每日设计矩阵对所有因子相同，
`factor_kernel.factors.neutralize_factor_matrix` 对宽表 `datetime, instrument, <每列一个因子>` 每日只解一次
多右端最小二乘，列按有限值模式分组，残差与长表入口逐列一致（对账见 `docs/reports/factor_neutralization_reconciliation.md`）。
`evaluate_neutralization_matrix` 返回每列的 raw / neutralized IC、RankIC、保留率和四个 t 值（`summary["by_factor"]`），
即提供给 alpha-loop 的接口。接严格门用 `neutralized_rankic_t`，保留率只作报告列。

```python
from factor_kernel.factors import (
    NeutralizationExposure,
    NeutralizationSpec,
    neutralize_factor_matrix,
    evaluate_neutralization_matrix,
    exposure_panel_digest,
)

spec = NeutralizationSpec(
    exposures=(
        NeutralizationExposure("sw_l1", "industry", "categorical"),
        NeutralizationExposure("free_mv", "market_cap", "continuous", "log"),
    ),
    insufficient_policy="nan",
)
result = neutralize_factor_matrix(wide_factor_frame, exposure_panel, spec=spec)
retention = evaluate_neutralization_matrix(result, label_panel, target_col="label_1d")
retention.summary["by_factor"]["<factor_id>"]["neutralized_rankic_t"]  # gate
retention.summary["by_factor"]["<factor_id>"]["rankic_retention_ratio"]  # report
exposure_panel_digest(exposure_slice, columns=["industry", "market_cap"])  # exposures used
```

在 CSI300 2022–2025 年数据上，矩阵实现实测处理 300 列用时 37 秒。长表逐列处理 300 列的估计用时为 1,369 秒，由 20 列的实测耗时外推。全窗口暴露面板（2015-04 → 2025-12，
行业覆盖 99.2%、自由流通市值 98.1%，2015–2018 市值缺口 4–8%）由同一脚本对 CSI300 执行面板生成。
