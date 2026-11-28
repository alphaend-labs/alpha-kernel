[English](tabular_baselines.md) | 简体中文

# 表格型机器学习基线

`train.backend: tabular` 复用现有 Alpha158 数据、时间切分、预测 artifact 和评估/回测，
但不经过 PyTorch trainer。配置中不需要 `loss`、optimizer、scheduler、epoch 或 checkpoint
字段；模型自己的目标函数（例如 XGBoost 的 `reg:squarederror`）放在
`train.model.params`。

## 输入与多周期口径

- `train.tabular.input_mode: last_step`：每个窗口只取最后一个交易日的 Alpha158
  截面，适合作为标准表格模型基线。
- `train.tabular.input_mode: flatten`：按时间顺序展开完整 lookback，显式保留滞后特征。
- `train.tabular.target_horizons` 显式选择训练周期；当前 CSI500 基线统一为
  `[1d]`，不再因为数据 artifact 同时带有 5d/10d 就额外训练两个模型。
- 每个选中的 `label_col` 独立训练一个 estimator，避免依赖不同库各自的多输出实验接口。
- `native` 缺失策略把 NaN 交给 XGBoost/LightGBM；`median` 只使用训练集统计量填充。
- valid/test 仍输出标准的 `*_predictions.parquet`，其中 `target` 始终是原始未来收益；
  后续 eval 和 portfolio_v1 无需适配。

## 四种 LightGBM 目标口径

| 口径 | 训练标签与目标 | 适用指标 |
|---|---|---|
| raw return | 直接回归 1d 未来收益 | MSE、IC、RankIC、回测 |
| rank target | 每日内部把收益映射到 0–1 百分位，再做回归；日期等权 | IC、RankIC、回测 |
| LambdaRank | 每日作为 query，收益映射到十档 relevance，优化 NDCG 排序 | RankIC、Top-K 回测 |
| AlphaLoop-compatible | 标签按日居中排名后回归：`centered_cross_section_rank`（`rank(pct)-0.5`，缩放 1.0）或 `alphaloop_cs_rank`（Qlib 缩放 3.46）；特征预处理由 `feature_preprocess` 单独控制 | IC、RankIC、回测 |

rank-target、LambdaRank 和 AlphaLoop-compatible 的预测值是排序分数，与收益不同量纲，所以对应配置显式关闭
MSE/MAE/RMSE，只保留相关性与回测指标。标签排名只使用训练标签本身按日转换，不进入
特征，也不改变输出 artifact 中用于评价的原始收益。AlphaLoop-compatible 配置显式将
`eval.metrics.error` 设为空列表，并保留 RankIC 相关指标。

当前提供七个 CSI500 配置：

- `packages/model-bench/configs/experiment/daily_alpha158_xgboost_csi500_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_lightgbm_csi500_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_lightgbm_rank_target_csi500_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_lightgbm_lambdarank_csi500_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_random_forest_csi500_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_ridge_csi500_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_lightgbm_alphaloop_csi500_1d.yaml`

## 运行

先训练并记录输出中的 run directory：

```bash
uv run model-bench \
  --config packages/model-bench/configs/experiment/daily_alpha158_xgboost_csi500_1d.yaml \
  --stage train
```

再从同一个 run 的预测文件执行评估和回测：

```bash
uv run model-bench \
  --config packages/model-bench/configs/experiment/daily_alpha158_xgboost_csi500_1d.yaml \
  --stage eval \
  --set eval.input_run_dir=/path/to/the/train/run
```

公共配置显式设置 `execution.missing_return_policy: zero`，与现有 Alpha150
组合实验一致，并在 `diagnostic_metrics` 记录缺失次数。正式比较前必须检查
`top_missing_return_count`：若非零，应优先补齐 execution panel 或收紧可交易池，不能把
zero policy 下的结果直接当作无缺口回测。当前 Ridge smoke 的 test 段记录了 243 个缺失
持仓期，因此它只证明链路可运行，不是可汇报的最终基线。

模型以 `models/tabular_models.pkl` 保存，同时写
`models/tabular_model_contract.json`，其中包含输入模式、缺失策略、标签顺序、目标变换、
rank 档数、训练样本/日期组数、特征维度、并发数和依赖版本。pickle 仅用于可信的本地
artifact，不应加载来源不明的文件。


### AlphaLoop 兼容 LightGBM

`lightgbm_alphaloop` 是单独注册的模型，不会改变现有 `lightgbm` 路径；别名为 `lgbm_alphaloop`。它对齐 AlphaLoop 当前的 Qlib `LGBModel` 口径：使用底层 `lightgbm.train`、MSE 目标、相同的树参数和 train/valid early stopping。

特征侧和标签侧的预处理是**两个独立配置面**，都必须显式写：

- **特征**：`train.tabular.feature_preprocess`，按 `Fillna -> ProcessInf -> CSRankNorm` 的固定顺序，每步单独开关。该模型**必须显式声明这个段**（即使全部关闭），否则校验直接报错，防止旧 YAML 因默认注入而静默改变语义。各开关含义见 [alphaloop_preprocessing_switches.zh-CN.md](alphaloop_preprocessing_switches.zh-CN.md)。
- **标签**：`train.tabular.target_transform` 与 `target_rank_scale` **都必须显式写**，该模型不再有默认标签变换：
  - `centered_cross_section_rank` + `target_rank_scale: 1.0` —— 复刻 AlphaLoop 预计算因子路径实际执行的 `rank(pct=True) - 0.5`（示例配置用的是这个）
  - `centered_cross_section_rank` + `target_rank_scale: 3.46` —— Qlib `CSRankNorm` 口径（单位方差）
  - `alphaloop_cs_rank` —— 已弃用的别名，行为与 `centered_cross_section_rank` 完全相同，同样要求显式 `target_rank_scale`；保留只为兼容历史配置

  两种缩放训练出的是不同的模型，结果不能互比。MSE 目标下标签乘 c 时梯度 G 跟着乘 c、二阶导 H ≡ 1 不变，叶子值 `w = -sign(G) * max(|G| - lambda_l1, 0) / (H + lambda_l2)`，因此 **`(c·y, lambda_l1)` 训练出的模型 = c × `(y, lambda_l1 / c)` 训练出的模型**；反过来说，要在 c·y 上复现 `(y, lambda_l1)` 的模型，需要把 `lambda_l1` 乘以 c。`lambda_l2` 的收缩比例 `H / (H + lambda_l2)` 不随 c 变。所以 3.46 只是 λ1 的一种重参数化，不是口径对错。这个等价在 `min_gain_to_split`（按 c² 缩放）和 `max_delta_step`（按 c 缩放）取默认值 0 时严格成立，本仓与 alpha-loop 的 LightGBM 配置都没有设置这两项。实测（kernel600_278 库，8 seed）：标签 ×1.0 且 `lambda_l1 = 205.7 / 3.46` 的预测，与标签 ×3.46 且 `lambda_l1 = 205.7` 的预测按 3.46 倍比例逐点一致（差 1e-9），早停轮次全部相同；而只改缩放不改 λ1 时，年化超额 5.65% vs 5.50%（p = 0.83）无差异，但预测秩相关只有 0.87、早停提前约 6 轮。和 AlphaLoop 对数用 1.0；原样搬用 Qlib 调好的超参数时用 3.46（那组 λ1 是在单位方差标签上调的）。

其余强约束：

- `train.tabular.input_mode` 必须是 `last_step`（截面排名按样本日期分组，`flatten` 的历史各日需要在窗口构造前做面板级变换）；
- `train.tabular.missing_policy` 必须是 `native`；
- `train.model.task_type` 必须是 `regression`；
- 不使用按日期等权的训练方式。

对应配置为 `packages/model-bench/configs/experiment/daily_alpha158_lightgbm_alphaloop_csi500_1d.yaml`。该模型的预测值是排序分数，不是收益量纲，因此配置关闭误差指标，只保留相关性指标和回测指标。

> 要和 AlphaLoop 做**逐行对账**（同一批行、同一标签、同一特征归一化），用数据侧的
> `dataset.profile: alphaloop_compatible`，见 [alphaloop_compatible_profile.zh-CN.md](alphaloop_compatible_profile.zh-CN.md)。
> 那条路径在数据阶段就完成了预处理，而且标签按契约跨 split 计算，**不是 split-safe 的**；
> 上面的 tabular 开关则是在默认 split-safe 数据集上复刻 AlphaLoop 的模型侧处理。两者用途不同，别混用。
