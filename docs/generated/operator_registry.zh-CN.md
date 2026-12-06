[English](operator_registry.md) | 简体中文

# 算子注册表

由 `factor_kernel.factors.expr.operators.DEFAULT_OPERATOR_REGISTRY` 和 `factor_kernel.factors.expr.capabilities.NUMERIC_BACKEND_CAPABILITIES`（唯一的事实来源）生成。重新生成：`python scripts/build_operator_registry_doc.py`。

本表与英文版逐格对应：只有说明文字、列名和「说明」一列是中文，其余格子都是代码、能力查询和 SPEC-0005 里同样写法的标识符。算子的含义以英文 `description` 为准，中文说明是它的翻译。

「定义来源」说的是算子的*定义*从哪来：Qlib 表达式（`qlib`）、pandas 后处理（`pandas`）、手写内核（`custom`）、改写成其他算子（`rewrite`），或 TA-Lib（`talib`）。「数值后端」回答的是另一个正交的问题：一旦规划器决定在本地物化这个节点，`FactorRunSpec.execution_backend` 的哪些取值有获批的本地实现；它不说明规划器会把节点留在本地还是交给 Qlib。`numpy+pandas` 通常表示两个后端共用同一份矩阵内核，所以 `execution_backend` 开关对这个节点没有区别；`pandas` 表示 `execution_backend="numpy"` 时包含它的那一块会回退到 pandas。`lowered` 的算子在规划前就被改写，由改写后的展开式决定后端；空白表示没有声明任何本地实现，目前恰好就是那些还不能执行的算子。

其余几列的取值：「作用域」`time_series` 时序、`cross_sectional` 截面、`elementwise` 逐元素、`logical` 逻辑；「元数」`unary` / `binary` / `ternary` / `variable` 是一元、二元、三元和可变参数；「支持级别」`native` 已实现、`pandas_post` 在 kernel 内做 pandas 后处理、`planned` 已登记但还不能执行；「缺失语义」写的是窗口按什么推进、窗口里的缺失值是排除（`drop_missing`）还是传播（`propagate_missing`），递归算子在断档处怎么处理，`inherits` 表示沿用另一个算子的声明，`lowered DAG` 表示规划前改写成其他算子的组合，`unresolved (not runnable)` 表示算子还不能执行、没有声明缺失语义，各取值的含义见 SPEC-0005。「约束」里的 `window >= n` 是窗口长度的下限。

| 名称 | 作用域 | 元数 | 定义来源 | 数值后端 | Qlib | 支持级别 | 约束 | 缺失语义 | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ABS` | elementwise | unary | qlib | numpy+pandas | Abs | native |  |  | 绝对值。 |
| `ADV` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | 滚动日均成交额。 |
| `BB_LOWER` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | 布林带下轨：滚动均值减一倍滚动标准差。 |
| `BB_MIDDLE` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | 布林带中轨，即滚动均值。 |
| `BB_UPPER` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | 布林带上轨：滚动均值加一倍滚动标准差。 |
| `COUNT` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | 滚动窗口内满足条件的观测个数。 |
| `CS_QUANTILE` | cross_sectional | binary | pandas | numpy+pandas |  | pandas_post |  |  | 按日期的截面分位数，用线性插值。 |
| `CS_SCALE` | cross_sectional | variable | pandas | numpy+pandas |  | pandas_post |  |  | 按日缩放，使有限值的绝对值之和等于目标值（默认 1）。 |
| `CS_STD` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | 截面样本标准差。 |
| `CS_STD_POPULATION` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | 截面总体标准差。 |
| `CS_STD_SAMPLE` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | 截面样本标准差。 |
| `CUM_SUM` | time_series | unary | custom |  |  | planned |  |  | 沿时间的累计和。 |
| `DECAYLINEAR` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | DECAY_LINEAR 的来源写法别名，线性衰减权重相同。 |
| `DECAY_LINEAR` | time_series | binary | custom | numpy+pandas |  | native |  | rolling: factual_rows / drop_missing / emit_reduction | 线性衰减滚动值：由旧到新权重为 1..n，除以满窗的三角和归一化。 |
| `DELAY` | time_series | binary | qlib | numpy+pandas | Ref | native |  |  | 滞后若干期的值。 |
| `DELTA` | time_series | binary | qlib | numpy+pandas | Delta | native |  |  | 与滞后值之差。 |
| `EMA` | time_series | binary | qlib | pandas | EMA | native |  | recursive: decay / emit_state / cumulative_valid | 指数移动平均。 |
| `EXP` | elementwise | unary | rewrite | numpy+pandas |  | native |  |  | 指数变换。 |
| `FILTER` | logical | binary | rewrite | lowered |  | native |  | lowered DAG | 乘以条件掩码：条件为假处的有限值置为零。 |
| `FLOOR` | elementwise | unary | pandas | numpy+pandas |  | pandas_post |  |  | 向下取整。 |
| `HIGHDAY` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | 距最早一次滚动最大值的期数，从 1 开始计。 |
| `HIGH_DAY` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | 距最早一次滚动最大值的期数，从 1 开始计。 |
| `IF` | logical | ternary | rewrite | lowered |  | native |  | lowered DAG | 按条件在两个序列之间二选一。 |
| `INDUSTRY_NEUTRALIZE` | cross_sectional | binary | custom | numpy+pandas |  | native |  |  | 按日减去行业组均值：x 减去当日同一类别标签下有限 x 的均值。标签缺失或 x 非有限时结果缺失；组内只有一只时结果为 0。 |
| `INV` | elementwise | unary | rewrite | lowered |  | native |  | lowered DAG | 倒数。 |
| `KURT` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | 截面无偏 Fisher 超额峰度。 |
| `KURT_BIASED` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | 截面有偏 Fisher 超额峰度，AlphaLoop function_lib 使用的定义。 |
| `LOG` | elementwise | unary | qlib | numpy+pandas | Log | native |  |  | 自然对数。 |
| `LOG1P` | elementwise | unary | rewrite | numpy+pandas |  | native |  |  | 1 加输入后的自然对数，即 ln(1+x)。 |
| `LOWDAY` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | 距最早一次滚动最小值的期数，从 1 开始计。 |
| `LOW_DAY` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | 距最早一次滚动最小值的期数，从 1 开始计。 |
| `MACD` | time_series | ternary | rewrite | lowered |  | native |  | lowered DAG | 短窗与长窗指数均值之差。 |
| `MAX` | elementwise | binary | rewrite | numpy+pandas |  | native |  |  | 两个值的逐元素最大值。 |
| `MEAN` | time_series | binary | qlib | pandas | Mean | native |  | inherits `TS_MEAN` | 滚动均值，TS_MEAN 的别名。 |
| `MEDIAN` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | 按日期的截面中位数。 |
| `MIN` | elementwise | binary | rewrite | numpy+pandas |  | native |  |  | 两个值的逐元素最小值。 |
| `PERCENTILE` | time_series | ternary | rewrite | lowered |  | native |  | lowered DAG | 滚动分位数，参数顺序沿用来源写法，等价于 TS_QUANTILE(x, p, q)。 |
| `POW` | elementwise | binary | qlib | numpy+pandas | Power | native |  |  | 对序列求幂。 |
| `PREVIOUS_OUTPUT` | time_series | unary | custom |  |  | planned |  |  | 引用之前生成的输出。 |
| `PROD` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | TS_PRODUCT 的来源写法别名。 |
| `RANK` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | 截面排名；与时序排名 TS_RANK 不同。 |
| `REGBETA` | time_series | ternary | rewrite | lowered |  | native |  | lowered DAG | 带截距的滚动回归 beta 的来源写法别名。 |
| `REGRESI` | time_series | ternary | custom | numpy+pandas |  | native | `window >= 2` | rolling: factual_rows / drop_missing / require_current | 滚动双变量回归在当前点的残差。 |
| `REGRESSION_BETA` | time_series | ternary | custom | numpy+pandas |  | native | `window >= 2` | rolling: factual_rows / drop_missing / emit_reduction | 带截距的滚动双变量回归 beta。 |
| `REGRESSION_BETA_SEQUENCE` | time_series | ternary | custom | numpy+pandas |  | native | `window >= 2` | rolling: factual_rows / drop_missing / emit_reduction | 对窗口内固定观测序号做滚动回归的 beta。 |
| `REGRESSION_RESIDUAL` | time_series | variable | custom |  |  | planned |  | unresolved (not runnable) | 滚动多元回归残差。 |
| `REGRESSION_RESIDUAL_SEQUENCE` | time_series | ternary | custom | numpy+pandas |  | native | `window >= 2` | rolling: factual_rows / drop_missing / require_current | 对观测序号做滚动回归在当前点的残差。 |
| `RETURNS` | time_series | unary | rewrite | lowered |  | native |  | lowered DAG | 单期收益率。 |
| `RMA` | time_series | binary | custom | numpy+pandas |  | native | `window >= 2` | recursive: hold / mask / rolling_valid | Wilder 移动平均：以运行历史中第一个满窗算术均值为种子，此后 alpha = 1/n。 |
| `RSI` | time_series | binary | rewrite | lowered |  | native | `window >= 2` | lowered DAG | 经典 Wilder RSI：初始用窗口均值，alpha = 1/n。 |
| `RSI_EMA_SPAN` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | AlphaLoop 兼容的 RSI：涨跌均值用 span 形式的调整型 EMA（alpha = 2/(n+1)），在来源数据断档处保留递归值。 |
| `SCALE` | cross_sectional | variable | pandas | numpy+pandas |  | pandas_post |  |  | 截面绝对值和缩放的来源写法（默认目标 1）。 |
| `SEQUENCE` | time_series | unary | custom |  |  | planned |  |  | 广播一个时间序号序列。 |
| `SIGN` | elementwise | unary | qlib | numpy+pandas | Sign | native |  |  | 符号。 |
| `SIGNED_POWER` | elementwise | binary | rewrite | lowered |  | native |  | lowered DAG | 带符号的幂变换。 |
| `SKEW` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | 截面样本偏度，含偏差校正。 |
| `SKEW_BIASED` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | 截面有偏矩偏度；日期是否可用按运行策略判定。 |
| `SMA` | time_series | ternary | custom | numpy+pandas |  | native | `window >= 2` | recursive: hold / mask / rolling_valid | 平滑移动平均递归，alpha = m/n，以首个观测值为种子（未调整，adjust=False）。 |
| `SMA_EWM_ADJUSTED` | time_series | ternary | pandas | numpy+pandas |  | pandas_post | `window >= 2` | recursive: decay / emit_state / cumulative_valid | AlphaLoop 兼容的指数加权均值，alpha = m/n：调整型权重（adjust=True）、累计 min_periods，断档处按 pandas 的方式输出。 |
| `SQRT` | elementwise | unary | rewrite | numpy+pandas |  | native |  |  | 平方根。 |
| `STD` | time_series | binary | qlib | pandas | Std | native |  | inherits `TS_STD` | 滚动标准差，TS_STD 的别名。 |
| `SUM` | time_series | binary | qlib | pandas | Sum | native |  | inherits `TS_SUM` | 滚动求和，TS_SUM 的别名。 |
| `SUMAC` | time_series | binary | rewrite | lowered |  | native |  | lowered DAG | 滚动求和，TS_SUM 的别名。 |
| `SUMIF` | logical | ternary | rewrite | lowered |  | native |  | lowered DAG | 条件为真时的滚动求和。 |
| `TALIB` | time_series | variable | talib |  |  | planned |  |  | 调用指定名字的 TA-Lib 函数。 |
| `TS_ARGMAX` | time_series | binary | pandas | numpy+pandas |  | pandas_post |  | rolling: factual_rows / drop_missing / emit_reduction | 距最早一次滚动最大值的期数，从 0 开始计。 |
| `TS_ARGMAX_FROM_START` | time_series | binary | pandas | numpy+pandas |  | pandas_post |  | rolling: factual_rows / drop_missing / emit_reduction | 最早一次滚动最大值在窗口内的位置，从窗口起点数，从 1 开始计。 |
| `TS_ARGMIN` | time_series | binary | pandas | numpy+pandas |  | pandas_post |  | rolling: factual_rows / drop_missing / emit_reduction | 距最早一次滚动最小值的期数，从 0 开始计。 |
| `TS_ARGMIN_FROM_START` | time_series | binary | pandas | numpy+pandas |  | pandas_post |  | rolling: factual_rows / drop_missing / emit_reduction | 最早一次滚动最小值在窗口内的位置，从窗口起点数，从 1 开始计。 |
| `TS_CORR` | time_series | ternary | qlib | pandas | Corr | native |  | rolling: factual_rows / drop_missing / emit_reduction | 滚动相关系数。 |
| `TS_CORR_SEQUENCE` | time_series | binary | pandas | numpy+pandas |  | pandas_post | `window >= 2` | rolling: factual_rows / drop_missing / emit_reduction | 与每只标的自己的观测序号做滚动相关。 |
| `TS_COVARIANCE` | time_series | ternary | qlib | pandas | Cov | native |  | rolling: factual_rows / drop_missing / emit_reduction | 滚动协方差。 |
| `TS_COVARIANCE_SEQUENCE` | time_series | binary | pandas | numpy+pandas |  | pandas_post | `window >= 2` | rolling: factual_rows / drop_missing / emit_reduction | 与每只标的自己的观测序号做滚动协方差。 |
| `TS_KURT` | time_series | binary | qlib | numpy+pandas | Kurt | native | `window >= 4` | rolling: factual_rows / drop_missing / emit_reduction | 滚动无偏 Fisher 超额峰度。 |
| `TS_KURT_BIASED` | time_series | binary | pandas | numpy+pandas |  | pandas_post | `window >= 4` | rolling: factual_rows / drop_missing / emit_reduction | 滚动有偏 Fisher 超额峰度；窗口是否可用按运行策略判定。 |
| `TS_MAD` | time_series | binary | qlib | pandas | Mad | native |  | rolling: factual_rows / drop_missing / emit_reduction | 滚动平均绝对偏差。 |
| `TS_MAD_MEDIAN` | time_series | binary | pandas | pandas |  | pandas_post |  | rolling: factual_rows / drop_missing / emit_reduction | 滚动中位数绝对偏差；缺失窗口按运行策略处理。 |
| `TS_MAX` | time_series | binary | qlib | numpy+pandas | Max | native |  | rolling: factual_rows / drop_missing / emit_reduction | 滚动最大值。 |
| `TS_MEAN` | time_series | binary | qlib | numpy+pandas | Mean | native |  | rolling: factual_rows / drop_missing / emit_reduction | 滚动简单均值。 |
| `TS_MEDIAN` | time_series | binary | rewrite | pandas |  | native |  | rolling: factual_rows / drop_missing / emit_reduction | 滚动中位数。 |
| `TS_MIN` | time_series | binary | qlib | numpy+pandas | Min | native |  | rolling: factual_rows / drop_missing / emit_reduction | 滚动最小值。 |
| `TS_PCTCHANGE` | time_series | binary | rewrite | pandas |  | native |  |  | 相对滞后值的百分比变化。 |
| `TS_PCTCHANGE_ZERO_FILL` | time_series | binary | pandas | pandas |  | pandas_post |  |  | AlphaLoop 兼容的百分比变化，缺失的输出补零。 |
| `TS_PRODUCT` | time_series | binary | custom | numpy+pandas |  | native |  | rolling: factual_rows / drop_missing / emit_reduction | 滚动连乘。 |
| `TS_QUANTILE` | time_series | ternary | qlib | pandas | Quantile | native |  | rolling: factual_rows / drop_missing / emit_reduction | 滚动分位数。 |
| `TS_QUANTILE_FULL_DOMAIN` | time_series | binary | custom |  |  | planned |  |  | 非因果的全输入域分位数兼容变体；刻意不允许执行。 |
| `TS_RANK` | time_series | binary | qlib | pandas | Rank | native |  | rolling: factual_rows / drop_missing / require_current | 滚动时序排名。 |
| `TS_RESI` | time_series | binary | qlib | numpy+pandas | Resi | native | `window >= 2` | rolling: factual_rows / drop_missing / require_current | 滚动回归残差。 |
| `TS_RSQUARE` | time_series | binary | qlib | numpy+pandas | Rsquare | native | `window >= 2` | rolling: factual_rows / drop_missing / emit_reduction | 滚动回归的 R²。 |
| `TS_SKEW` | time_series | binary | qlib | numpy+pandas | Skew | native | `window >= 3` | rolling: factual_rows / drop_missing / emit_reduction | 滚动样本偏度，含偏差校正。 |
| `TS_SKEW_BIASED` | time_series | binary | pandas | numpy+pandas |  | pandas_post | `window >= 3` | rolling: factual_rows / drop_missing / emit_reduction | 滚动有偏 Fisher-Pearson 偏度；窗口是否可用按运行策略判定。 |
| `TS_SLOPE` | time_series | binary | qlib | numpy+pandas | Slope | native | `window >= 2` | rolling: factual_rows / drop_missing / emit_reduction | 滚动回归斜率。 |
| `TS_STD` | time_series | binary | qlib | numpy+pandas | Std | native |  | rolling: factual_rows / drop_missing / emit_reduction | 滚动标准差。 |
| `TS_SUM` | time_series | binary | qlib | numpy+pandas | Sum | native |  | rolling: factual_rows / drop_missing / emit_reduction | 滚动求和。 |
| `TS_VAR` | time_series | binary | qlib | numpy+pandas | Var | native |  | rolling: factual_rows / drop_missing / emit_reduction | 滚动方差。 |
| `TS_ZSCORE` | time_series | binary | rewrite | numpy+pandas |  | native |  | rolling: factual_rows / drop_missing / require_current | 滚动 z-score。 |
| `VAR` | time_series | binary | qlib | pandas | Var | native |  | inherits `TS_VAR` | 滚动方差，TS_VAR 的别名。 |
| `WMA` | time_series | binary | qlib | pandas | WMA | native |  | rolling: factual_rows / drop_missing / emit_reduction | 加权移动平均。 |
| `WMA_EXP_DECAY` | time_series | ternary | pandas | pandas |  | pandas_post |  | rolling: factual_rows / drop_missing / emit_reduction | 显式指定衰减系数的滚动指数衰减加权均值。 |
| `WMA_EXP_DECAY_0P9` | time_series | binary | pandas | pandas |  | pandas_post |  | inherits `WMA_EXP_DECAY` | 与 AlphaLoop 权重兼容的指数衰减均值（decay=0.9）；缺失窗口按运行策略处理。 |
| `ZSCORE` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | 截面 z-score。 |
| `ZSCORE_POPULATION` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | 用总体标准差的截面 z-score。 |
| `ZSCORE_SAMPLE` | cross_sectional | unary | pandas | numpy+pandas |  | pandas_post |  |  | 用样本标准差的截面 z-score。 |
