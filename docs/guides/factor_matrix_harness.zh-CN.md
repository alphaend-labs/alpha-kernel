[English](factor_matrix_harness.md) | 简体中文

# 因子矩阵 harness

`factor_kernel.conformance.matrix_harness` 是一个独立的一致性与性能基准使用方。`factors/expr/`、`ExecutionPlan` 和各个 materializer 里的生产代码不得 import 它。

每个矩阵化 PR 都要提供后端 adapter。旧的双 adapter API 仍然可用；同时评审多个候选实现时，新的对比应使用 N 路 API：

- 一个 fp64 参考 adapter，刻意写得简单，可以独立读懂；
- 候选 adapter，例如 numpy 矩阵 materializer 或以后的 torch 后端。

做 N 路对比时，把 `{"stable_oracle": ..., "numpy": ..., "torch": ...}` 这样的映射传给
`run_multi_backend_operator_harness` 或 `run_multi_backend_factor_harness`。
harness 独立评估每个后端，在预热轮和计时轮之间轮换后端顺序，按 p50 延迟给成功的后端排名，并保留所有无序两两之间的加速比。它还记录每一对之间的精度比较。`oracle="stable_oracle"` 额外给出一个相对 oracle 的视图；oracle 只是一致性参考，不会被默认当作性能基线。

方差族用例（`TS_VAR`/`VAR`、`TS_STD`/`STD`、`TS_ZSCORE`、
`TS_COVARIANCE`/`TS_COVARIANCE_SEQUENCE` 和
`TS_CORR`/`TS_CORR_SEQUENCE`，包括含有它们的因子表达式）默认要求显式指定 oracle。包含 sequence 形式，是因为归一化可能把对应的成对算子用 `SEQUENCE(...)` 降成那种写法。有意不做正确性判定的成对诊断或吞吐测试，必须传 `allow_unadjudicated=True`；它的状态和报告结论保持为 `unadjudicated`。

给用例附上数值型的负载描述，可以研究后端优势如何随表达式复杂度变化：

```python
FactorCase(
    "alpha_001_depth_4",
    "RANK(TS_MEAN(REF($close, 1), 20))",
    context=run_context,
    metadata={"expression_depth": 4, "node_count": 6, "rolling_count": 1},
)
```

这些元数据会带进多后端报告。harness 计算每个后端的计时统计、两两加速比统计，以及数值负载描述与 p50 加速比之间的 Pearson 和 Spearman 相关。这些统计只描述所给的负载，不代表某个后端在所有情况下都更快。

仓库为两条执行路径提供了可复用的因子 adapter：

```python
from factor_kernel.conformance import NumpyFactorAdapter, PandasFactorAdapter

adapters = {
    "pandas": PandasFactorAdapter(),
    "numpy": NumpyFactorAdapter(),
}
case = FactorCase(
    "alpha_001",
    "RANK(TS_MEAN($close, 20))",
    context={
        "run_spec": run_spec,
        # Optional: inject a deterministic in-memory provider for a fixture.
        "evaluator_kwargs": {"qlib_evaluator": fixture_provider},
    },
)
```

adapter 只选择 `FactorRunSpec.execution_backend` 并转发表达式求值器的参数。它们不负责数据加载和缓存，这样基准 run 的 provider、历史策略和 fixture 范围都是显式、可复现的。因子用例必须使用只读的共享 context。

做滚动矩（rolling moment）一致性检查时，使用 `factor_kernel.conformance` 里显式的
`StableRollingReferenceAdapter`。它是一个慢速、独立的 `math.fsum` oracle，覆盖 `TS_MEAN`、`TS_SUM`、`TS_VAR`、`TS_STD` 和
`TS_ZSCORE`，以及成对归约 `TS_COVARIANCE` 和 `TS_CORR`。一元用例用 `args=(values, window)`；成对用例用
`args=(left, right, window)`。它面向小规模的病态 fixture，不用于全市场基准计时。特别是，对变化很小、基数很大的窗口，不要把 pandas 的滚动方差或协方差当作唯一的 oracle：相消误差可能让参考值反而不如稳定的矩阵实现准确。

最终在小 fixture 上仲裁时，使用
`RationalRollingReferenceAdapter`。它把有限的输入值作为精确的
`Fraction`，贯穿求和以及中心化的一元或成对矩计算，只在 fp64 输出边界上转换。`TS_STD`、`TS_ZSCORE` 和 `TS_CORR`
最后不可避免要取一次浮点平方根。这个 adapter 只是一致性 oracle，太慢，不能用于性能测量；pandas
和 numpy 都应直接与它比较，而不是把其中任何一个实现当作真值。

adapter 的求值按冷计算计时。对 `OperatorCase`，harness 在**每一次**比较、预热和计时调用之前深拷贝 `args` 和 `kwargs`，所以原地修改的矩阵 kernel 不会污染之后的样本。这次拷贝有意放在计时区间之外。`FactorCase.context` 则有意共享、不拷贝：它可能持有很大的面板，或者不能拷贝的后端 / 数据句柄，所以因子 adapter 必须把它和它引用的对象当作只读。adapter 仍然必须关闭或清空持久化的结果缓存：缓存命中不算计算基准，而通用 harness 无法安全地重置某个后端特有的缓存或数据句柄。

harness 把算子 fixture 当矩阵比较，把完整因子当按 `datetime` / `instrument` 为键的值表比较。比较成功要求同时满足：形状或键集合相同、NaN / 非有限值的位置一致、有限值在配置的容差之内。所以它不会让预热期、停牌股票或缺键上的回退藏在高 IC 或高相关性后面。

通用的比较默认值仍是 `atol=1e-12` 和 `rtol=1e-10`，由 `HarnessConfig`、`compare_matrices` 和
`compare_value_frames` 共用同一份定义。它们描述的是选定真值来源之后的数值验收带；改这两个值，并不能把不可靠的参考实现变成 oracle。

```python
from factor_kernel.conformance import (
    FactorCase,
    HarnessConfig,
    OperatorCase,
    run_factor_harness,
    run_operator_harness,
    StableRollingReferenceAdapter,
    write_harness_reports,
)

operator_records = run_operator_harness(
    [OperatorCase("mean_20_with_gap", "TS_MEAN", args=(values, 20))],
    reference=slow_reference_adapter,
    candidate=matrix_adapter,
    config=HarnessConfig(atol=1e-12, rtol=1e-10, timed_runs=6),
)

# For variance-family fixtures, make the oracle choice explicit:
variance_records = run_operator_harness(
    [OperatorCase("var_20_ill_conditioned", "TS_VAR", args=(values, 20))],
    reference=StableRollingReferenceAdapter(),
    candidate=matrix_adapter,
    config=HarnessConfig(timed_runs=2),
)
factor_records = run_factor_harness(
    [FactorCase("alpha_001", "RANK(TS_MEAN($close, 20))", context=run_context)],
    reference=legacy_factor_adapter,
    candidate=matrix_factor_adapter,
)
paths = write_harness_reports(
    "artifacts/matrix_harness",
    operator_records=operator_records,
    factor_records=factor_records,
)
```

多后端报告会额外生成 `backend_performance.csv`、
`backend_pairwise_speed.csv`、`backend_pairwise_precision.csv` 和
`backend_oracle_precision.csv`，以及 `backend_summary.csv`、
`backend_pairwise_speed_summary.csv` 和 `backend_speed_correlation.csv`。
第一张表在每个用例内按排名排序；两两比较的表保留后端名称和比较方向。
汇总表包含 `operator_family`；方差相关的算子
（`TS_VAR`/`VAR`、`TS_STD`/`STD`、`TS_ZSCORE`、`TS_COVARIANCE` 和 `TS_CORR`，
包括协方差 / 相关的 `*_SEQUENCE` 降级写法）归到
`variance_family` 下报告，这样它们的精度和速度统计可以与普通滚动算子分开看。
对方差族的两两结果，只有调用方在没有 oracle 的情况下显式使用了 `allow_unadjudicated=True`，`backend_pairwise_precision.csv` 才会标
`adjudicated=false` 和 `decision=unadjudicated`。
对因子用例，算子族从表达式推断，所以漏写手工的 `operator_family` 元数据标签，并不能让方差表达式变成普通表达式的报告。这样的 pandas/numpy 比较只是诊断，不是正确性结论，它原始的 `passed` 字段留空。
要做一致性判定，请提供 `RationalRollingReferenceAdapter` 或
`StableRollingReferenceAdapter` 作为显式 oracle，并看 `backend_oracle_precision.csv`。
某个后端失败时，其余后端仍会为这个用例产出比较和计时行，而用例状态会明确标为 `error`。

报告目录包含 `operator_conformance.csv`、
`factor_differential.csv` 和 `summary.json`。每个成功的行都包含两个 adapter 的 p50 和最大挂钟时间，以及它们的加速比
（`reference / candidate`）。样本交错进行，每次运行交替顺序，以减少单边的机器负载漂移；`timed_runs` 总是偶数，这样每个 adapter 正好先跑一半的计时对。参考耗时为零而候选非零时记为 `-inf`，反过来记为
`inf`，保留时钟分辨率的边界情况，而不是当作普通的零加速比。每一行分别报告
`comparison_status` 和 `timing_status`：计时阶段失败时，仍保留已完成的值比较，并标明失败发生在哪个阶段、哪一侧的 adapter。
比较行还包含 `tolerance_ratio` 的最大值和 p99，计算时用的是与通过 / 失败判定相同的 `atol + rtol * abs(candidate)` 界；
不大于 1 的值在容差之内。

计时是回退信号，不是 CI 门槛：CI 只跑精简的语义 fixture。完整的 AlphaLoop 语料对比和吞吐基准，应当作为可复现的脚本在目标 CPU/GPU 机器上运行。

对每个 P0/P1 算子，都要补 fixture，覆盖普通值、NaN 间隙、严格和部分预热，以及任何会改变结果的已观测历史或源 profile 策略。使用磁盘缓存的因子级 adapter，在比较和计时运行中都必须使用新的缓存命名空间，或者关闭读写。
