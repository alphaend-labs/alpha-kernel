---
id: SPEC-0002
title: feature panel artifact
status: active
version: 1.0.0
owner: model-bench
implementation:
  - packages/model-bench/src/model_bench/data/schemas.py
  - packages/model-bench/src/model_bench/data/dataset.py
verification:
  - packages/model-bench/tests/test_spec_artifacts.py
reconciliation: []
supersedes: []
---

# SPEC-0002 feature panel artifact

必需列与校验逻辑的事实来源是 `data/schemas.py`（`INDEX_COLS`、`validate_feature_panel`、`validate_window_dataset`）。本文件不复制它。

## 契约

data stage 产出三个 artifact，后续 stage 只通过它们通信：

| 文件 | 内容 |
|---|---|
| `feature_panel.parquet` | 长表，索引列 `datetime` + `instrument`，加特征列、label 列、`split` 列 |
| `feature_mapping.json` | 特征列名到来源的映射 |
| `dataset.npz` | 滑窗后的 `X: [N, T, F]`、`y: [N, K]`，及 `instrument` / `datetime` / `split` 对齐数组 |

`validate_feature_panel` 校验索引列与**声明的** feature/label 列存在；`validate_window_dataset` 校验维度与样本对齐，并按布局分派到 `validate_cross_section_dataset`。

## 这份契约里最容易出错的地方

**预处理只在 train split 上拟合。** 横截面 winsorize + z-score 的统计量来自 train split，再套用到 valid/test。这不是性能优化，是防泄漏的正确性要求 —— 在整个 panel 上拟合会把未来信息带进训练。

`build_feature_panel` 负责这件事。改动预处理路径时，split-safe 必须保持。

**label 是前向收益，带 `trade_delay`。** 多个 horizon 同时生成（`label_1d` / `label_5d` / `label_10d`）。改 label 定义会静默改变所有下游指标，属于破坏性变更。

## 已知缺口

**校验是手写断言，不是声明式 schema。** 目前可接受：列集合随 feature set 变化（alpha158 / agent20 / agent149 各不相同），声明式 schema 反而要参数化。若将来收敛为固定列集，再考虑迁移。

## 版本号

feature panel 带 `artifact_spec: "feature_panel/v1"`（parquet schema metadata），window dataset 带 `"window_dataset/v1"`（npz 成员）。载体与 bump 规则见 SPEC-0004。

## 变更规则

- 改列名 / dtype：writer 与 `data/schemas.py` 的 validator 必须同 PR 改；若旧读取方会因此得出错误结果，bump `artifact_spec` 的 major。
- 加新 label horizon：`labels.horizons` 与 `labels.label_cols` 同步，且确认下游 `label_col_to_horizon` 能解析新列名。
- 改预处理：必须说明 split-safe 是否仍成立。

## 验收

- `validate_feature_panel` 拒绝空表、缺索引列、缺声明的特征列。
- `validate_window_dataset` 拒绝维度错误与样本数不对齐。
- cross-section 布局走 `validate_cross_section_dataset`。
