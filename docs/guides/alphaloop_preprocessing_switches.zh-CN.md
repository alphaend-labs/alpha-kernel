[English](alphaloop_preprocessing_switches.md) | 简体中文

# AlphaLoop 特征预处理开关

`train.tabular.feature_preprocess` 将 AlphaLoop/Qlib 常见的特征侧步骤拆成可独立组合的配置项。默认值为空，不改变现有实验。

```yaml
train:
  tabular:
    feature_preprocess:
      fillna: {enabled: true, value: 0.0}
      process_inf: {enabled: true, method: constant, fallback_value: 0.0}
      cross_section_rank: {enabled: true, scale: 1.0}
```

执行顺序固定为 `Fillna -> ProcessInf -> CSRankNorm`；未开启的步骤不会隐式执行。`cross_section_rank` 开启时必须显式写 `scale`（布尔写法 `cross_section_rank: true` 会被校验拒绝）：AlphaLoop 预计算因子路径实际执行的截面排序是 `rank(pct=True) - 0.5`，对应 `1.0`；Qlib `CSRankNorm` 的 `3.46` 也可显式配置。对树模型特征缩放不影响结果，但口径要在配置里可见。`process_inf.method` 支持 `constant` 和 `cross_section_mean`，前者用于复现 AlphaLoop 当前 runner 的无穷值置零行为，后者用于 Qlib 风格的按日期、按列有限值均值替换。

这些步骤只处理特征，不改变标签。标签排序仍由 `train.tabular.target_transform` 单独控制；要复现 AlphaLoop 预计算因子路径的标签处理，应使用 `centered_cross_section_rank` 并设置 `target_rank_scale: 1.0`。两个居中排名变换（`centered_cross_section_rank` 与已弃用的别名 `alphaloop_cs_rank`）都要求显式 `target_rank_scale`，缺省直接报错；`lightgbm_alphaloop` 也不再默认填任何标签变换。对于需要保留特征缺失并在训练阶段处理的配置，可以同时设置：

```yaml
dataset:
  drop_nan_window: true
  drop_nan_features: false  # keep windows for feature-side preprocessing
  drop_nan_labels: true
```

`drop_nan_features` 和 `drop_nan_labels` 缺省时分别回退到旧的 `drop_nan_window` 行为，因此既有配置无需迁移。数据阶段会把最终生效的三项策略写入 NPZ 的 `dataset_nan_policy` 元数据；保留特征缺失的 artifact 必须使用独立路径，不能覆盖共享 benchmark 数据集。PyTorch 训练默认拒绝含非有限特征的 artifact；tabular 只有在显式配置缺失值策略后才允许保留它们。AlphaLoop 配置必须显式声明 `feature_preprocess`（即使为空），避免旧 YAML 因默认注入而静默改变语义；普通 LightGBM、深度模型和其他实验不会因为模型名称自动启用这些处理。

标签缩放不是口径对错，而是超参数的重参数化：MSE 目标下梯度随标签乘 c、二阶导恒为 1，`(c·y, lambda_l1)` 训练出的模型等于 c × `(y, lambda_l1 / c)` 训练出的模型；换句话说，在 c·y 上要复现 `(y, lambda_l1)` 就得把 `lambda_l1` 乘以 c。`lambda_l2` 不受影响；`min_gain_to_split`（随 c²）与 `max_delta_step`（随 c）若非默认值 0 也要同步缩放，本仓与 alpha-loop 的配置都未设置。alpha-loop `configs/backtest.yaml` 里的 LightGBM 参数原样取自 Qlib benchmark，是在单位方差（`CSZScoreNorm`）标签上调的；预计算路径实际用 `1.0`，λ1 的相对强度因此是调参时的 3.46 倍。kernel600_278 库 8 seed 配对对照里两种缩放的年化超额无差异（5.65% vs 5.50%，p = 0.83），但模型不同（预测秩相关 0.87）。当前截面排序在 tabular 的 `last_step` 输入上使用样本日期分组。若要对 `flatten` 的历史每一天分别排序，应在窗口构造前增加面板级变换，不能把末端日期分组结果误用于整个历史窗口。
