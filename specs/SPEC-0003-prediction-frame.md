---
id: SPEC-0003
title: 预测帧 artifact
status: active
version: 1.0.0
owner: model-bench
implementation:
  - packages/factor-kernel/src/factor_kernel/schemas.py
  - packages/model-bench/src/model_bench/training/schemas.py
verification:
  - packages/model-bench/tests/test_spec_artifacts.py
reconciliation: []
supersedes: []
---

# SPEC-0003 预测帧 artifact

必需列的事实来源是 `REQUIRED_PREDICTION_COLS`。本文件不复制它。

## 契约

预测帧是 train stage 与 eval stage 之间**唯一**的接口。eval 不重新加载模型、不重新推理，只读 `predictions/{val,test}_predictions.parquet`。

长表格式，一行一个 (日期, 标的, horizon) 三元组。这个形状是刻意的：多 horizon 用行而非列表达，`train.model.family` 换了也不改变 eval 侧的读法。

`pred` 与 `target` 必须数值且无 NaN。这条比看起来重要 —— RankIC 对 NaN 的处理方式会静默改变指标口径，所以契约选择在写入端就拒绝，而不是在指标端做缺失值策略。

## 单点实现

`factor_kernel.schemas` 持有唯一实现（`REQUIRED_PREDICTION_COLS` 与 `validate_prediction_frame`），`model_bench.training.schemas` 按既有 `data/io.py` 的 shim 惯例 re-export，因此 `from .schemas import validate_prediction_frame` 的既有调用方不用改。

此前两侧各有一份逐行相同的手写实现，各自独立维护 —— 改一处忘另一处，训练侧写出的帧能过训练侧校验却过不了评估侧校验，而且两侧都不会在 CI 里撞上，因为它们各自的测试用各自的实现。`packages/model-bench/tests/test_spec_artifacts.py` 里的判定一致性测试保留了下来：收敛之后它断言的是同一个对象，成本近乎为零，而一旦有人再拆出第二份实现，它会立刻失败。

方向是**契约下沉到 kernel**：kernel 不能反向依赖 `model_bench`（由 `test_no_upward_imports.py` 守住），所以共享契约只能放在 kernel 一侧。`validate_feature_panel_for_eval` 与 `validate_backtest_frame` 本来就已经是这个形态。

## 已知缺口

**`run_id` / `model_name` 是必需列但无格式约束。** 目前只要求存在。若要用它们做跨 run 的自动比对（如 ensemble），需要先约定格式。

## 变更规则

- 加/删必需列：改 `factor_kernel/schemas.py` 一处，且 `evaluation/` 侧的读取方要一起过一遍。**不要在 `model_bench` 侧重新实现。**
- 放宽 NaN 约束：属于破坏性变更 —— 下游 RankIC 的口径会跟着变，必须在 PR 里给出新旧指标的对账。

## 验收

- 空表、缺列、`pred`/`target` 含 NaN 或非数值，全部拒绝。
- 两个导出点对同一批用例判定一致（收敛后是同一实现；该测试保留为「不许再分叉」的守卫）。
- 预测帧带 `artifact_spec: "prediction_frame/v1"`，见 SPEC-0004。
