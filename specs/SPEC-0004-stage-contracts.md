---
id: SPEC-0004
title: stage 之间的输入输出契约
status: active
version: 1.1.0
owner: model-bench
implementation:
  - packages/model-bench/src/model_bench/core/stage_spec.py
  - packages/model-bench/src/model_bench/core/artifact_spec.py
  - packages/model-bench/src/model_bench/core/stages.py
  - packages/model-bench/src/model_bench/artifact_schemas/stage_summary.schema.json
verification:
  - packages/model-bench/tests/test_spec_stage_contracts.py
reconciliation: []
supersedes: []
---

# SPEC-0004 stage 之间的输入输出契约

契约的事实来源是 `core/stage_spec.py` 里的 `STAGE_SPECS`。本文件不复制它。

## 这份契约解决什么

`core/stages.py` 是一张 dispatch table。stage 之间没有进程内的 artifact registry，全部通过 run 目录下的文件通信 —— 这个设计是对的，它让每个 stage 都能独立重跑。

问题曾是依赖关系不可执行：「train 依赖 `outputs.dataset_path`、eval 依赖 `predictions/*.parquet`」只写在 CLAUDE.md 的散文里。后果是拿 `eval.input_run_dir` 指向别人的 run 目录而文件缺失时，报错发生在 pandas 内部、信息是某个列不存在，而不是「这个 run 没有 predictions」。

现在 `run_stage` 在进入 stage 前检查 `requires`、返回后校验 `produces`。

## 三个待定问题的结论

原 draft 列了三个问题，实现时的结论：

**1. `requires` 是 resolver，不是字面路径。**

eval 的输入有三条路径（本 run / `eval.input_run_dir` / 显式 `eval.prediction_paths`），字面路径列表表达不了。因此 `ArtifactRef.resolve` 接受 `RunContext` 返回路径列表，并**复用 stage 自己用的那个解析函数**（`evaluation.io.resolve_prediction_paths`）。

这一点是刻意的：如果契约自己重新实现一遍解析，就多了一个需要同步的地方，而契约与实现不一致比没有契约更糟。

**2. `pipeline` 没有自己的 spec。**

它是 data → train → eval 的组合。`run_pipeline_stage` 改为通过 `run_stage` 分派叶子 stage，因此每个叶子在组合里受到的检查与单独运行时**完全相同**。给 pipeline 再定一份并集只会制造第二个真相。

**3. 会 skip 的 stage 不受契约约束。**

两道防线：
- `StageSpec.applies(ctx)` —— `train` / `eval` 在 `enabled: false` 时整个契约不适用。**这一条是必需的**：否则 data-only 的运行会因为「eval 缺 predictions」而失败，而 eval 本来就不打算跑。
- `check_produces` 对 `status == "skipped"` 的结果直接放行，兜住运行期才决定跳过的情况。

## `ArtifactRef.resolve` 返回空列表 = 无需检查

不是错误。用于两种情况：

- 配置项未设置 —— 「必须设置」归 `validate_data_config` / `validate_train_config` 管，不归结构性的路径存在检查管；
- 路径是模板（含 `{}`）—— 按日期等参数展开的 artifact，此处无法判断。

`data.source == "highfreq"` 的高频分钟管线已移除（internal #466，最后版本在内部 tag `highfreq-final`，不在公开仓库），data stage 遇到它直接报错。

## artifact 版本号

每个 artifact 现在带 `artifact_spec: "<name>/v<major>"`，实现在 `core/artifact_spec.py`：

| artifact | 载体 |
|---|---|
| feature panel / prediction frame 等 parquet | pyarrow schema 的 key/value metadata |
| window dataset npz | 一个 0 维数组成员（与 lazy loader 已有的 `_lazy_load_dataset` 同样的做法） |
| `manifests/*.json` | 顶层键 |

`manifests/*.json` 另有 JSON Schema（`model_bench.artifact_schemas` 的 `stage_summary.schema.json`），`write_stage_summary` 在写入前校验。校验对象是 **JSON 往返之后**的文档：manifest 里带 numpy 标量和 `Path`，`default=str` 会在写入时强制转换，校验原始 dict 等于校验了另一份文档。

**版本号是 metadata，不是数据。** parquet 的戳写在 schema metadata 里，`pd.read_parquet` 不受影响，所有既有读取方不用改 —— 由 `test_parquet_stamp_round_trips_without_changing_the_data` 锁住。

major 的 bump 条件是「旧读取方会因此得出错误结果」，不是「加了列」。

## 变更规则

- **加一个 stage**：在 `STAGE_SPECS` 声明 `requires` / `produces`，与 runner 同 PR。
- **改 stage 的输入解析**：契约必须复用同一个解析函数，不得另写一份。
- **改 artifact 格式**：见 SPEC-0002 / SPEC-0003；破坏性改动要 bump `artifact_spec` 的 major。
- **`produces` 只声明必然产出的东西。** 条件产出（如 `test_predictions.parquet` 只在有 test split 时写）不要声明，否则正常运行会被误判为违约。

## 验收

- 缺输入时在 stage 入口报错，且信息里带路径与修复提示。
- 未设置 / 模板化的路径不构成要求。
- 高频路径不适用日线契约。
- eval 的要求跟随 `input_run_dir`。
- 禁用的 stage 契约不适用；skip 的结果不校验 `produces`。
- artifact 版本戳可往返读取，且不改变既有读取方看到的数据。
