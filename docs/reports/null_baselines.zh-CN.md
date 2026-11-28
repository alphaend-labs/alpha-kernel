[English](null_baselines.md) | 简体中文

# Null-model 基准

## 为什么要做

低频或带缓冲的策略（`TopK 5D`、`TopK Drop5 2D`、`Stable Drop5 Buf3 ...`）在
当前实验中普遍取得 Sharpe ≥ 0.9，即便底层模型的 RankIC 很弱。这里面有一部
分是真实的风险调整后收益改善（换手低 → 成本拖累小），但**也有一部分是策略
本身的人为产物**：任何信号（哪怕是纯噪声）只要被低频/缓冲策略过滤掉日间反
复跳动、把交易成本摊薄，Sharpe 都会被抬高。

为了把这两部分分开，我们用**同一套回测栈跑一组不含模型信息的"null"预测**。
真实模型相对 null 多出来的部分才是真 alpha；剩下没拉开差距的部分是
frequency-reduction 带来的红利。

## 提供了什么

`packages/model-bench/src/model_bench/evaluation/null_baselines.py` 读取训练阶段已经产出的
prediction parquet（须满足 `evaluation/schemas.REQUIRED_PREDICTION_COLS`），
保留除 `pred` 之外的所有列，仅把 `pred` 替换成下列四种合成信号之一：

| kind                 | 信号定义                                  | 期望 RankIC | 用途                                            |
| -------------------- | ----------------------------------------- | ----------- | ----------------------------------------------- |
| `random`             | 每行独立采 [-1, 1] 均匀分布，按 seed 重置 | ~0          | 纯噪声，任何策略的下界                          |
| `constant`           | 全部置 0                                  | 0（全平）   | 等权全市场，rank 同分时由实现侧任意打破         |
| `persistent`         | 把"昨日实际 1d 收益"作为今日预测，广播到所有 horizon | 1d 接近 0 | 一日动量基准（template 必须含 horizon='1d' 行） |
| `reverse_persistent` | 上面那个取负                              | 1d 接近 0   | 一日反转基准（同上要求）                        |

`target` 列原样保留，所以 RankIC、误差指标和回测引擎看到的标签与真实模型那
次运行**完全一致**。

> **关于 `persistent` 在多 horizon 上的语义**：早期实现是按 horizon 对 `target`
> 做 `.shift(1)`，但 5d/10d 的 `target` 本身是 5/10 日 forward return，相邻两日的
> target 重叠 4/5 或 9/10 天，导致 RankIC 机械性接近 1（曾观测到 5d/10d 上 RankIC
> 0.75–0.87），这不是信号是 label-window 重叠产物。现实现统一从 `horizon='1d'`
> 的 target 取"昨日 1 日实际收益"再广播到 1d/5d/10d，所有 horizon 共享同一语义。

## 怎么用

### 1. 生成 null 预测 parquet

可以指向训练阶段写出的任意 prediction 文件：

```bash
# pure random noise on the test split
python -m model_bench.evaluation.null_baselines \
    --input  artifacts/<exp>/<run_dir>/predictions/test_predictions.parquet \
    --output artifacts/null/random_seed0/test_predictions.parquet \
    --kind random --seed 0

# use yesterday's realized return as today's prediction
python -m model_bench.evaluation.null_baselines \
    --input  artifacts/<exp>/<run_dir>/predictions/test_predictions.parquet \
    --output artifacts/null/persistent/test_predictions.parquet \
    --kind persistent
```

如果同时想看 validation 指标，对 `val_predictions.parquet` 再跑一次即可。
对 `random` 想要分布而不是单点估计，多换几个 `--seed` 跑就行。

### 2. 在 null 产物上跑 eval

eval 阶段支持通过 `eval.prediction_paths` 指向任意预测路径（见
`evaluation/io.resolve_prediction_paths`）。最干净的做法是复制现有 experiment
YAML，关掉训练，只覆盖预测输入：

```yaml
extends: [../local/local_mac.yaml]   # or any experiment/profile config you want to compare against

experiment:
  name: null_baseline_random_seed0

train:
  enabled: false

eval:
  enabled: true
  prediction_paths:
    valid: artifacts/null/random_seed0/val_predictions.parquet
    test:  artifacts/null/random_seed0/test_predictions.parquet
  # backtest / construction / costs are inherited from the extended config,
  # so the null runs through exactly the same strategy stack as the real model. Do not change them.
```

然后：

```bash
model-bench --config packages/model-bench/configs/experiment/null_baseline_random_seed0.yaml --stage eval
```

### 3. 对比

指标和图会落在和正常 run 一样的位置
（`artifacts/<exp>/<run_dir>/metrics/...`），用和真实模型一样的方式拼跨策略
对比表。重点看：

- **TopK Daily Sharpe / Excess Return** — 纯噪声会亏多少？这是成本拖累的
  headline 数字。
- **Stable Drop5 Buf3 2D Sharpe** — 缓冲策略在纯噪声上"凭空造出"多少
  Sharpe？真实模型在这个策略下的 Sharpe 只要接近这个值，就**不能算 alpha**。
- **Turnover** — `persistent` / `reverse_persistent` 的换手率接近真实信号；
  `random` 的换手率接近上限（每天全换 TopK），可以用来给最坏情况的成本定界。

一个实用判据：某模型只有在某策略下的 Sharpe 比 **同策略 random baseline** 的
Sharpe 高出**超过 random baseline 自身 seed-to-seed 标准差**的量，才算真在这
个策略上有 alpha。

## Null 控制了什么、没控制什么

- **能控制**：策略侧的低频化、缓冲、成本摊薄、等权 TopK 的市场 beta 暴露。
- **不能控制**：universe 的幸存者偏差、标签构造（forward return、trade
  delay）、特征 look-ahead。这些是数据 panel 本身的性质，需要单独审计 ——
  `persistent` 顺带可以探一探标签/look-ahead：如果它的 RankIC 高得离谱，说明
  panel 有泄漏。
