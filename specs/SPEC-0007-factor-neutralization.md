---
id: SPEC-0007
title: 因子截面中性化数值与审计契约
status: active
version: 1.1.0
owner: factor-kernel
implementation:
  - packages/factor-kernel/src/factor_kernel/factors/neutralization.py
  - packages/model-bench/src/model_bench/evaluation/neutralization.py
  - packages/model-bench/src/model_bench/evaluation/config.py
  - scripts/build_neutralization_exposure_panel.py
  - scripts/reconcile_factor_neutralization.py
verification:
  - packages/factor-kernel/tests/test_factor_neutralization.py
  - packages/model-bench/tests/test_eval_neutralization.py
reconciliation:
  - docs/reports/factor_neutralization_reconciliation.md
supersedes: []
---

# SPEC-0007 因子截面中性化数值与审计契约

## 目标与边界

中性化是最终因子信号生成后、portfolio construction 前的显式阶段。转换只读取
point-in-time 暴露，不读取收益标签；IC 对比是完成转换后的独立评价步骤。它不承诺 TopK
持仓满足行业权重约束，严格的组合风险约束属于 portfolio construction 的另一份契约（internal #87）。

三个入口共用同一套数值语义：

| 入口 | 消费者 | 形态 |
|---|---|---|
| `neutralize_factor_panel` / `evaluate_neutralization` | 单信号；alpha150 组合 runner、eval stage | 长表 `datetime, instrument, factor_value`，可带 `factor_id` |
| `neutralize_factor_matrix` / `evaluate_neutralization_matrix` | 整个因子库；alpha-loop 选池 / fitness 的保留率接口 | 宽表 `datetime, instrument, <每列一个因子>`，每日一次多右端最小二乘 |
| `eval.neutralization`（`evaluation/neutralization.py`） | 本仓 eval stage | 预测帧按 `horizon` 拆成单信号逐个走长表入口 |

## 数值语义

实现事实来源是 `factor_kernel.factors.neutralization`。每日设计矩阵包含截距、分类暴露的
K-1 个哑变量，以及经过声明变换和截面标准化的非退化连续暴露。最终信号是
`numpy.linalg.lstsq` 的残差。无效暴露或自由度不足时不得静默退回原始信号：缺暴露的行按
`missing_exposure_policy` 要么报错要么置 NaN；观测数或残差自由度低于阈值的日期（宽表入口
下还包括某一列自己的有限值子集）按 `insufficient_policy` 要么报错要么置 NaN。

宽表入口按「每列有限值模式」分组求解。标准化和哑变量都在截距存在时是设计空间的可逆重参数化，
所以子集行上的残差与长表入口逐列相同；对账把这一点当作硬断言（见下）。

中性化前后 IC/RankIC 必须在完全相同的有限值样本上计算。保留率是日度 IC 均值之比，
而不是日度比例的均值；原始均值接近零（`|raw| <= 1e-12`）时保留率为空。

## eval stage 的接法

`eval.neutralization.enabled=true` 时，`run_eval_pipeline` 在加载预测帧之后、任何指标和回测之前
把每个 split 的 `pred` 替换成残差；整条 stage（IC 族、layered、portfolio_v1、容量分析）看到的都是
残差。原始信号只保留在 `metrics/<split>_neutralized_predictions.parquet`（`pred_raw` / `pred` /
`neutralization_status`），同目录另有逐日诊断、系数、共同样本上的 raw/neutralized IC 日序列，
以及 `neutralization_metrics.json`。残差为 NaN 的行从预测帧中删除，不回退到原值。

该段落只在启用时进入 `contract_digest`（`core/config_contract.py:OPTIONAL_CONTRACT_SECTIONS`），
`exposure_panel_path` 不进契约；暴露的 `name` 负责标识口径。详见 SPEC-0001。

## 暴露数据的身份

路径只是位置，暴露面板的内容才是中性化的语义输入。同一路径下的面板被重建（PIT 行业归属修正、
市值回补）时，残差会变，比较契约必须能看出来。

- **摘要取实际读到的切片**。eval stage 先把面板裁到预测帧里出现过的 `datetime, instrument` 键和
  声明的暴露列，再用 `factor_kernel.factors.exposure_panel_digest` 求摘要（方案
  `neutralization-exposure-slice/v1`：按键排序，日期按 int64 纳秒，数值列按 float64 并规范化 `-0.0`
  与 NaN，其余按带空值标记的 UTF-8 文本）。所以面板往后追加年份、加入从未预测过的股票、加多余列，
  摘要都不变；切片内改一个行业归属或一个市值，摘要就变。不用 `pd.util.hash_pandas_object`，
  因为它不承诺跨 pandas 版本稳定。
- **每次都记录**。摘要、行数、是否已钉写进 `neutralization_metrics.json` 和 stage manifest。
- **钉住才进契约**。`eval.neutralization.exposure_digest` 是语义字段，进 `contract_digest`；
  钉了而实际切片摘要不同，stage 直接报错并给出观察到的值，不会静默用新数据。
  契约摘要在跑之前由配置算出、不读文件，所以内容身份要进比较契约只能经由这个钉住的字段。
- **enforced profile 必须钉**。`contract.enforce=true` 且中性化启用时，
  `core/config_contract.py:validate_contract` 要求 `exposure_digest` 非空。非 enforced 配置可以不钉，
  但比较前要对一下两边产物里的摘要。

## 报告口径

- **保留率只做报告**。中性化后 / 原始的 IC 均值之比在原始 IC 接近零时会跳大或反号，跨因子不可比。
  摘要同时给出四条日度序列的普通 t 值 `mean / (std(ddof=1) / sqrt(T))`（`raw_ic_t`、
  `neutralized_ic_t`、`raw_rankic_t`、`neutralized_rankic_t`），与 alpha-loop 严格门同一统计量；
  拿来做门槛的应该是 t，不是保留率。
- **随机篮子基线按无放回抽样**。分类暴露的 Top-k 主动份额旁边报告同一批日期上随机 k 只篮子的分布：
  每个日期从当日真实的行业构成里无放回抽 200 次（固定种子），报均值、5% / 95% 分位，以及中性化后
  主动份额不高于随机篮子的抽样比例。早先的多项分布正态近似漏掉了有限总体修正，在 CSI300 量级上
  偏高约 8%。

暴露面板由 `scripts/build_neutralization_exposure_panel.py` 从 `industry_membership`（申万 PIT，
半开区间 as-of 展开，不回填）和 `float_market_cap`（默认 `free_mv`）生成，字段
`datetime, instrument, industry, industry_name, market_cap`。

## 变更规则

- 改设计矩阵的构造（哑变量基准、标准化、变换）、缺失语义或保留率定义，属破坏性变更：重跑对账并更新
  `docs/reports/factor_neutralization_reconciliation.md`，版本号升主位。
- 改暴露摘要的方案（字段编码、切片范围）属破坏性变更：方案名升 `/v2`，已钉住的配置要重钉。
- 新增暴露类型（如风格因子）走 `NeutralizationExposure.kind` 扩展，同时补长表 / 宽表两个入口的等价测试。
- eval stage 侧新增配置键，在 `core/config_spec.py:EvalNeutralizationSection` 声明（SPEC-0001）。

## 对账基线

见 `docs/reports/factor_neutralization_reconciliation.md`。2026-10-22 CSI300 2022–2025，一份
LightGBM 信号 289,760 行 / 966 日：内核长表 vs 独立正规方程 OLS 289,361 共同键，
0 NaN 差异，最大绝对差 5.2e-15；长表 vs 宽表 0 差异；与独立手写 lstsq 的行业中性残差
289,623 行最大差 1.7e-15；raw / neutralized IC 与 `scipy.stats` 独立计算逐项一致。
eval stage 端到端在同一股票池上：费后超额 +8.7% → +1.1%，RankIC t 7.8 → 10.0，Top50 行业主动份额 0.368 → 0.237（无放回随机篮子 0.250，5%–95% 为 0.248–0.252）。
