[English](operator_semantic_mappings.md) | 简体中文

# 跨来源算子语义映射

本文件记录外部因子语言、当前 canonical 公式以及本地兼容变体之间的**有意语义映射**。
它是接入层与对账的审计索引，不替代以下事实来源：

- 算子的 canonical 名称、签名与静态路由：`factor_kernel.factors.expr.operators`；
- 已实现的本地 frame materializer：`factor_kernel.factors.expr.capabilities`；
- 全局 history / NaN / min-periods 规则：`FactorEvaluationPolicy`。

## 基本约定

1. 一个无后缀 canonical 名只能有一个明确默认数学定义；不得为了兼容某个来源而静默改写。
2. 来源实现确有意义、且与默认定义不同，应新增带语义后缀的变体，并在本表登记。
3. 映射仅由**显式 source profile**触发。例如 GTJA191 DolphinDB bundle 的公式会被映射；
   用户直接提交的 canonical 公式不应被重写。
4. `EvaluationPolicy` 是一次 factor run 共用的 history / missing / min-periods 合约；它不能用于
   偷换某个同名算子的数学定义。显式具名的来源兼容变体可以把来源特有的缺失发射规则纳入自身定义，
   但必须在本表与测试中单独声明，不能反向改变 canonical 算子或变成隐式的 run 级旋钮。
5. 每条已落地映射至少要有 registry/capability 测试和一条真实来源数据的逐点对账记录。
6. 每条映射还必须出现在 golden 基线里（`packages/factor-kernel/tests/golden/operator_semantic_baseline.json`，
   由 `scripts/build_semantic_golden.py` 生成）。对账证明「与来源一致」，golden 证明「自那以后没变」——
   对账跑不进 CI，两者互不替代。漏掉基线会让 `test_every_mapped_operator_has_a_baseline` 失败。

**对账记录的历史口径。** 2026-12（SPEC-0005 2.0.0）之前，生产 provider 把 market 配置交给
Qlib，每个标的的行被裁到成分区间内：本地时序节点在调入或重新调入成分的标的上从调入日重新累计。
下表此前日期的对账都在这个口径下完成，原文保留；写明"在每只股票完整历史上计算"的记录不受影响。
2.0.0 起 provider 读成员的完整历史，成分只约束横截面与输出键（见 SPEC-0005「节点定义域」）。

建议的 source profile 命名格式为 `<producer>_<implementation>_v<major>`，例如
`gtja191_dolphindb_v1`。映射器应按解析后的 call node 进行替换，而不是对原始字符串做
全局正则替换，并在运行 manifest 中保存 profile 和映射版本。

### Arg-position 算子的 NaN policy

`TS_ARGMAX`、`TS_ARGMIN` 以及由它们 lower 得到的 `HIGHDAY`、`LOWDAY` 不定义私有的
NaN 规则；它们与同一次 run 中的其他 rolling 算子共同服从 `FactorEvaluationPolicy`：

- 默认 `rolling_missing=skip_available`、`rolling_min_periods=one` 时，窗口内的 NaN 不参与
  最大/最小值及位置选择；只要窗口内至少有一个有效值，就从有效值中返回位置。位置仍按
  instrument 的实际观测行计数，因此被跳过的 NaN 行也占一个 periods-since 距离；
- strict-window profile 将 `min_periods` 设为完整窗口长度。窗口内出现 NaN 会使有效值数量不足，
  因而该点输出 NaN，直到缺失行离开窗口；
- `HIGHDAY` / `LOWDAY` 只是对应 0-based arg-position 结果加 1，不会重新解释或覆盖上述规则。
- `TS_ARGMAX_FROM_START` / `TS_ARGMIN_FROM_START`（Qlib `IdxMax` / `IdxMin`）按同样的规则选出同一行，只是改为从窗口最早一行数起。

AlphaLoop 当前 `function_lib` 将原始窗口直接传给 `numpy.argmax` / `numpy.argmin`。NumPy 不会
在这里自动忽略 NaN，首个 NaN 可能被选为极值并返回一个有限位置。factor-kernel 不复制这个
偶然行为，也不为它新增 source-profile 变体，因为那会让单个算子绕过 run-wide missing policy。
2026-08-20 的真实数据对账中，23 个值差异全部落在含 NaN 的窗口，且均可由这一边界解释；
无 NaN 的 9,667 个窗口逐点相等，NaN 输出形状差异为 0，未解释差异为 0。

## Qlib 委托缺失语义能力

canonical 算子的 `missing_semantics` 说明预期契约；Qlib capability 另行说明受托 provider 已经验证的
固有行为。两者必须独立维护，因为从预期声明自动复制 provider capability 会形成自证。execution plan
同时携带这两个 tagged contract，仅在逐字段相等时允许 Qlib 整体下推；能力缺失或自定义 registry
改动契约后自动回落本地，由 materializer 执行或显式拒绝。

当前 19 个默认 Qlib canonical 算子映射到 15 个 Qlib 实现名：14 个 rolling 实现由
`test_qlib_delegated_missing_semantics.py` 直接构造含缺失窗口，分别验证成员排除、factual-row 窗口
时钟与 current-row 输出；`EMA` 的 recursive 三轴由下一节所述专门测试验证。默认 19 个算子的
provider capability 均与 registry 契约一致，因此这道门不改变默认路由或存量数值。性质测试只证明
缺失语义，不替代每个算子的数学定义和浮点精度对账。该 probe 使用合成序列、单个缺口并直接调用
Qlib `_load_internal`；连续多缺口、窗口内全缺失以及 Qlib query 扩窗不在其覆盖范围内，分别由专项
边界测试或真实数据对账背书。

## Qlib EMA 缺失语义边界

canonical `EMA(x, n)` 的默认路由由 Qlib 整体执行。对 canonical 接受的正整数窗口，pyqlib 0.9.7
实际调用 `Series.ewm(span=n, min_periods=1).mean()`，即 pandas 2.3.3 默认的
`adjust=True`、`ignore_na=False`。这一实现与 registry 声明的递归缺失契约逐轴一致：

- `transition=decay`：缺失行仍占绝对位置，缺口前的权重会继续老化；gap 后恢复输入时，与
  `ignore_na=True` 的 hold 口径明确分叉；
- `output=emit_state`：缺失行的分子、分母同步衰减，归一化结果不变并继续发射；
- `eligibility=cumulative_valid`：`min_periods=1` 按累计有效观测判定，一旦播种，即使最近
  `n` 行全部缺失也不会重新失去资格；首个有效观测之前仍为缺失。

CI 的 `test_qlib_ema_missing_semantics.py` 直接调用真实 Qlib `EMA`，分别构造 leading NaN、
超过窗口长度的连续 gap 以及 gap 后恢复输入，避免用同一份 pandas 表达式自证。2026-08-26 的
CSI300 真实数据审计使用 `$close`、`n=20`、history 2018-01-01 起、输出 2019-01-01..2025-12-31：
动态成分面板 509,509 行中的 675 个缺失输入行全部继续发射，gap emit-state max abs diff 为 `0`。
为排除动态成分过滤对递归历史的干扰，又固定抽取缺失最多的 32 个标的；49,177 个输出行中有 571 个
gap、69 个 gap 后恢复点、最长连续缺失 194 行，并有 264 个输出点的最近 20 行输入全为缺失。
gap 后恢复点相对独立 pandas decay oracle 的 fp64 max/mean abs diff 为
`1.59e-06` / `2.26e-07`，相对 hold oracle 则为 `1.06` / `8.37e-02`；将 oracle 转为
Qlib 输出的 float32 边界后，预热区之后逐点完全一致，max abs diff 为 `0`。

因此默认 canonical 路径继续由 Qlib 代执行，不修改生产代码或路由。审计范围不包括 Qlib 原生的
`n == 0` expanding 与 `0 < n < 1` alpha 形态，因为 canonical 签名只接受正整数窗口。
Qlib 为递归 EMA 只扩 `n - 1` 行历史的 query-start 初始化误差是另一条 history boundary，
本次用一年预热隔离它，不把它误记成 NaN 契约问题。

## PERCENTILE 语义边界

`PERCENTILE` 不再表示可选二参/三参的混合算子。当前 registry 将两个可执行的含义拆开：

| 形式 | 含义 | 当前状态 |
|---|---|---|
| `PERCENTILE(x, q, p)` | AlphaLoop 参数顺序的滚动分位数别名；planning 前声明式 lower 为 `TS_QUANTILE(x, p, q)` | 可执行 |
| `CS_QUANTILE(x, q)` | 每个日期跨 instrument 计算分位数并广播到该日期的 factual keys；linear interpolation，NaN 排除规则沿用 pandas canonical 行为 | 可执行 |

AlphaLoop 历史 `function_lib.PERCENTILE(x, q)` 实际是最后一种 full-domain 时间序列语义，不是
截面分位数：每个 instrument 在整个输入区间上计算一次分位数并广播，结果依赖未来数据和调用方传入的
evaluation domain。原先的 `alphaloop_function_lib_v1` source profile 会把二参调用精确映射为
一个专门描述它的 `planned` 算子并失败关闭；该 profile 和那个算子都已删除（见「已删除的兼容算子」），
二参调用现在因 arity 不合法而拒绝。这里不自动改成 `CS_QUANTILE`，因为这会静默改变已挖因子的数值定义。

对一个用 AlphaLoop 挖出的 160 个因子的因子库做静态审计，三参形态出现在
1 个因子/1 次调用，可直接进入 `TS_QUANTILE` 路径；二参形态出现在 1 个因子/2 次调用，现在因
arity 不合法而拒绝（按名字直接调用已删除的 `TS_QUANTILE_FULL_DOMAIN` 则报 unknown operator）。后二者所在 Leader 因子的文字意图是截面筛选，后续应由 AlphaLoop 侧显式
改写为 `CS_QUANTILE` 并重新验证，而不是在兼容层替它猜测语义。

## SMA 语义边界

`SMA` 与 `PERCENTILE` 同属 arity 重载来源名：来源侧同一个名字下藏着两个不相关的函数，且三参
形态的递推口径与本仓已有的递推族不一致。registry 因此把三个含义拆开：

| 形式 | 含义 | 当前状态 |
|---|---|---|
| `SMA(x, n, m)` | 平滑移动平均，`alpha = m / n` 的**纯递推**：`Y_t = (m·X_t + (n−m)·Y_{t−1}) / n`，以**首个观测值播种**（`Y_0 = X_0`），即 `ewm(alpha=m/n, adjust=False, ignore_na=True)` | 可执行 |
| `SMA_EWM_ADJUSTED(x, n, m)` | 同一 `alpha` 的 pandas **adjusted EWM 完整口径**（`adjust=True`、`ignore_na=False`）；DolphinDB 参考实现在有观测序列上使用同一权重。`min_periods` 按累计有效观测判定，达到门槛后缺失行继续发射当前递推值 | 可执行 |
| `SMA(x, p)` | 来源侧二参重载，实际是等权滚动均值，与平滑无关 | 由 profile 精确映射为 `TS_MEAN(x, p)` |

三条边界值得单独说明。

**canonical 的播种由 SMA 自己的来源约定决定，不从邻居算子借。** 通达信 `SMA(X,N,M)` 的定义是
`Y = [M*X + (N-M)*Y'] / N`，从**第一根**就出值。广泛用作该函数族参考实现的
[MyTT](https://github.com/mpquant/MyTT)（自称与通达信、同花顺结果一致）直接写成：

```python
def SMA(S, N, M=1):  # 中国式的SMA,至少需要120周期才精确
    return pd.Series(S).ewm(alpha=M / N, adjust=False).mean().values
```

因此 canonical `SMA` 固定为 `ewm(alpha=m/n, adjust=False, ignore_na=True)`，与该定义逐点一致
（`test_canonical_sma_matches_pandas_unadjusted_ewm` 守着）。MyTT 注释里那句「至少需要 120 周期
才精确」也说明这条约定不做满窗播种，而是从第一根递推、靠时间收敛。

**两个算子的 `ignore_na` 不同，这是有意的、也是被测试钉住的。** canonical 用 `ignore_na=True`
（缺失观测不推进递推状态，与 `matrix_wilder_rma` 同规则），变体用 `ignore_na=False`（pandas 默认，
即来源实际跑出来的东西）。理由是**来源对"跨缺口怎么衰减"根本没有表态**：通达信/DolphinDB 的序列里
停牌日不成 bar，这个情形不会出现，pandas 的默认值在那里是偶然而非约定。既然来源沉默，canonical 就
该服从 run-wide missing policy（基本约定第 4 条）；而变体的职责是 bit 级复现来源，所以照抄默认值。
`test_the_two_sma_kernels_pin_different_ignore_na_conventions` 同时钉住两边遵循的、和不遵循的那一半，
免得这处不对称被读成疏忽。

实测佐证：CSI300 上把 canonical 与 `ewm(alpha=m/n, adjust=False)` 逐 instrument 比对，**无缺失行的
标的 max abs diff 精确为 `0`**（如 `SH600000`）；差异只出现在含缺失行的标的（如 `SZ001979`，10 个
缺失，首个差异 `6.08e-04` 并逐期收敛），全部由上述 `ignore_na` 口径解释。

**它与 `RMA` 共享递推形式但不共享播种，这是有意的。** `RMA` 用 Wilder 约定（首个满窗算术均值
播种，前 `n-1` 行无输出），那是 Wilder 自己的定义并已对 TA-Lib 验过；`SMA` 用通达信约定。
**`SMA(x, n, 1)` 因此不等于 `RMA(x, n)`**，不要把任何一方「修正」成另一方
（`test_sma_and_wilder_rma_share_a_recursion_but_not_a_seed`）。唯一的例外是 `n = 2`：此时 Wilder 的
`mean(x0, x1)` 恰好等于从 `Y_0 = x0` 递推一步的结果，两者数值重合，但预热长度仍不同。

顺带一提，本仓 canonical `EMA`（backend=qlib）是 `ewm(span=N, min_periods=1)`，pandas 默认
`adjust=True`；而通达信/MyTT 的 `EMA` 是 `adjust=False`。**两者口径本就不同**，与本节无关，
但将来接 GTJA/DolphinDB 翻译器时同一类问题会在 `EMA` 上重现。

**两个来源都用 adjusted 口径，因此变体不是可选项。** AlphaLoop `function_lib.SMA` 走
`x.ewm(alpha=n/m).mean()`；随 gtja191 一起分发的 DolphinDB 参考实现
（`factor_sources/gtja191Alpha.dos`）走 `ewmMean(A, alpha=m\n)`。两者都取 pandas 系默认
`adjust=True`。两者都从第一根出值、在 `t=0` 处相等，差异从第二个观测开始出现并随时间收敛——`n=6, m=2` 的
合成序列上 `max|diff|` 为 `7.33e-02`，第 30 个观测之后降到 `1.3e-05`。**因此复现历史 GTJA/AlphaLoop
数值必须显式使用 `SMA_EWM_ADJUSTED`，而不是 canonical `SMA`。**

GTJA191 的 DolphinDB bundle 使用显式 `gtja191_dolphindb_v1` source profile：三参数
`SMA(x, n, m)` 映射为 `SMA_EWM_ADJUSTED(x, n, m)`，二参数 `SMA(x, p)` 映射为
`TS_MEAN(x, p)`。bundle manifest 保存 profile 的版本和指纹，面板 evaluator 必须消费该声明；
缺失或指纹不一致时应阻断执行，不能退回 canonical `SMA` 的默认语义。

**二参形态不被静默当成平滑。** 来源实现里 `SMA(x, p)` 落在 `rolling(p, min_periods=1).mean()`
分支，是等权均值。`gtja191_dolphindb_v1` 把二参调用精确映射为 `TS_MEAN(x, p)`，原先的 `alphaloop_function_lib_v1` profile 也是如此；
不通过 profile 的二参 canonical 调用因 arity 不合法而拒绝。这里不把它并进三参平滑语义，理由与
`PERCENTILE` 相同：那会静默改变已挖因子的数值定义。

**缺失行发射是变体兼容语义的一部分。** `Series.ewm(...).mean()` 在缺失行继续给出当前加权均值。
这不是把缺失输入填成上一条观测，也不推进新的数值状态：在 `ignore_na=False` 下，分子与分母按相同
因子衰减、比值保持不变。例如 `alpha = 1/3`、输入
`[1, 2, nan, 4, nan, nan, 7, 8]`，pandas 给
`[1, 1.6, 1.6, 2.97872, 2.97872, 2.97872, 5.63167, 6.80964]`，本变体逐点复现。

这条规则只属于显式的 `SMA_EWM_ADJUSTED` 来源兼容变体。canonical `SMA` 与 `RMA` 仍在当前输入
缺失时遮罩输出且保留递推状态；Qlib 下推的 `EMA` 与由它组成的表达式则沿用 pandas EWM
的缺失行发射。算子之间不要求表面对称；差异由各自的结构契约显式声明，不把特例提升为 run 级
配置，也不借一个算子的修复静默改变其他算子的存量数值。

陈旧值风险有真实样本锚点：CSI300 2019-01-01..2025-12-31、`SMA_EWM_ADJUSTED(x,10,2)`
的最长连续沿用为 45 行（`SH600816`），其中 11 行落在该标的最后一次有效观测之后；总面板为
509,509 行。这只是该样本上的观测上界，不是算子的 staleness cap：兼容语义本身不会按沿用长度
自动截断，调用方若需要新鲜度限制，应在数据或交易资格层显式处理。

**`min_periods` 的取值归 run 所有，资格判定按 EWM 数学语义累计。** 默认 policy 传入 `1`；
strict-window profile 传入窗口长度。与 fixed-window rolling count 不同，pandas EWM 的有效观测计数
只累计、不随旧观测离开最近窗口而下降，因此一旦达到门槛，后续长缺口不会让已取得资格的序列再次
失效。门控只决定是否发射结果，不改变权重递推；`test_both_sma_kernels_honour_min_periods`、
`test_adjusted_ewm_min_periods_eligibility_is_cumulative_across_long_gaps` 与
`test_adjusted_variant_retains_state_across_rows_withheld_by_min_periods` 分别钉住预热、长缺口和状态保持。

**平滑系数的定义域在 planning 期校验。** 第三个参数声明为新的 `smoothing_numerator` kind：必须
是正整数字面量，且不得大于同一调用中的 `window`，否则 `alpha = m/n > 1`，递推会发散成一个没有
金融含义的振荡序列。校验发生在 AST 层与文本层两处（见 `execution_plan.py` 与
`data/static_executability.py`），两处覆盖同一 kind。

## DECAY_LINEAR 语义边界

`DECAY_LINEAR(x, p)` 是 canonical 拼写，`DECAYLINEAR(x, p)` 是 AlphaLoop 来源拼写；后者在
planning 前声明式 lower 到前者。完整窗口按从旧到新 `1, 2, ..., p` 加权，分母固定为
`p * (p + 1) / 2`。历史起点处只有 `k < p` 个观测时使用权重前缀 `1, 2, ..., k`，但分母仍是
完整窗口分母，不对 partial window 重新归一化。这一边界与 AlphaLoop `function_lib.DECAYLINEAR`
一致，也正是它不能复用 canonical `WMA` 或其他归一化加权均值的原因。

`rolling_min_periods` 仍由 run-wide policy 所有。输入中的 factual NaN 在 `skip_available` 下不参与
分子，其对应位置的权重也从分母排除；历史边界之外尚不存在的观测不是 factual NaN，未使用的权重
仍留在完整分母中。这是一次有意的方向性归一化，而不是对来源 callback 的逐位复现：AlphaLoop
`rolling.apply` 会让 factual NaN 传播到当前及后续 `p - 1` 个窗口，内核则选择与 `TS_MEAN` 一致的
`skip_available`。`WMA_EXP_DECAY` 采用同一方向：缺失位置及对应权重不进入归约，
但事实行仍推进固定长度窗口。`TS_MAD_MEDIAN` 采用同一方向：它只冻结 median-MAD 的数学
定义，不冻结来源 callback 使用 `np.median` 时顺带产生的窗口级 NaN 传播；有效成员与输出资格服从
run-wide policy。这个选择会在含缺失成员的窗口上有意产生 source-vs-kernel NaN mask 差异，但不会
继续丢掉缺口后的有观测行。直接恢复的 2,774 个算子输出不是组合因子的影响上界：若外层再套
`ZSCORE`、`RANK` 等截面算子，单只股票从缺失变为有限值会改变当日截面成分，其他股票的输出也可能
随之变化。因此存量影响应按完整 DAG 重算评估，不能只按 `TS_MAD_MEDIAN` 自身的变化行占比外推。

pandas / NumPy 两条 frame 路径共用按 instrument 打包的矩阵内核。加权和通过滚动递推计算，并按
窗口长度周期性直接重算以约束长序列浮点漂移；没有 `rolling().apply(python_fn)` 的逐窗口回调。

## 已确认并已实现

标为 AlphaLoop function_lib 的行，记录的是与 alpha-loop 原先 pandas `function_lib` 的对账。改写这些调用的 `alphaloop_function_lib_v1` source profile 已删除：alpha-loop 现在直接写 canonical 公式，不再有任何东西映射这些来源调用。之后逐个审计了这些兼容目标：留下的仍是已注册的算子，可以按名字直接调用，这些对账记录对它们依然成立；删掉的四个及其原记录移到了「已删除的兼容算子」。

<!-- semantic-mappings:begin -->
| 来源 profile / 来源调用 | canonical 目标 | 关键语义 | 执行边界 | 验证 |
|---|---|---|---|---|
| `qlib_daily_v1`: `EMA(x, n)` | `EMA(x, n)` | `n` 为正整数字面量；Qlib adjusted EWM（`span=n`、`min_periods=1`、`adjust=True`、`ignore_na=False`）；缺失契约为 `decay / emit_state / cumulative_valid` | 默认 canonical 路径整体委托 Qlib；本地 policy-sensitive 路径按同一声明执行。Qlib 原生 `n == 0` / fractional-alpha 形态不属于 canonical 契约；query-start 初始化另属 history boundary | 2026-08-26 CSI300、`$close`、`n=20`、history 2018 起、输出 2019..2025：动态成分面板 509,509 行、675/675 gap 行继续发射且 max abs diff `0`；固定 32 个缺失最多标的共 49,177 行、571 gap、69 gap 后恢复点，decay oracle 转为 float32 后预热区逐点一致、max abs diff `0`，hold oracle max abs diff `1.06`；直接 Qlib 三轴 CI probe 另覆盖 leading/long-gap 边界 |
| `qlib_daily_v1`: `TS_PCTCHANGE(x, p)` | `TS_PCTCHANGE(x, p)` | `p` 为正整数字面量；`x / shift(p) - 1`；首期、缺失输入与零分母遵循 canonical 缺失/非有限值 policy；负 lag 在 plan 期拒绝 | 标准 Qlib 可 rewrite；observation/hybrid 时由 frame materializer 计算 | factor-kernel 语义测试；observation 对账 |
| AlphaLoop function_lib: `TS_MAD(x, p)` | `TS_MAD_MEDIAN(x, p)` | 每个 window 计算 `median(abs(x - median(x)))`；窗口按 factual row 推进，缺失成员不进入两次 median，有效数与输出资格服从 run-wide `min_periods`。来源 callback 的 `np.median` 会传播 NaN，但来源文档只声明 median-MAD 定义，因此不把该实现副作用冻结为变体语义 | 显式 local-frame compatibility variant，canonical `TS_MAD` 继续表示 Qlib mean absolute deviation；pandas / NumPy 共用按 instrument 分块的矩阵化 order-statistic 内核，无逐窗口 Python callback | 2026-08-26 CSI300、`$close`、`p=20`、2019-01-01..2025-12-31、history 2015-01-05、`instrument_observation_continuity`：509,509 共同键；相对 AlphaLoop callback，506,707 个共同有限值逐点完全一致、max abs diff `0`，新增 2,774 个有限输出且丢失 0，其中 647 个为缺口行、2,127 个为有观测行（排除每只股票 warmup 后为 2,010 个）。相对独立 pandas `nanmedian` oracle，509,481 个共同有限值 0 tolerance mismatch、max abs diff `0`，0 NaN shape diff；剩余 28 个双方缺失点均为窗口没有任何有效成员 |
| AlphaLoop function_lib: `DECAYLINEAR(x, p)` | `DECAY_LINEAR(x, p)`（来源拼写 `DECAYLINEAR` 为声明式别名） | 完整窗口从旧到新使用 `1..p` 权重，分母为完整三角和；partial window 只取权重前缀但不重新归一化；factual NaN 与输出资格有意服从 run-wide `skip_available`，不复制来源 callback 的窗口级 NaN 传播 | pandas / NumPy 共用矩阵化线性衰减内核，无逐窗口 Python callback | 2026-08-25 CSI300、`p=10`、2019-01-01..2025-12-31、`instrument_observation_continuity`：509,509 共同键，其中 507,848 个双方有限值为 0 tolerance mismatch，max abs diff `1.14e-13`（阈值 `1e-12`）；1,548 个 NaN shape diff 分为缺口行 562 个、缺口后 `+1..+9` 根 986 个，均由上述 policy 偏离解释。原 2023-01-01..03-31 区间没有 factual NaN，只能验证有限值与 history-policy 边界；若误用默认 `provider_extended_window`，三个在区间首日重新入指的标的会产生 24 个已解释的历史域差异 |
| AlphaLoop function_lib: `LOG(x)` | `LOG1P(x)` | `log(x + 1)` | canonical `LOG1P` rewrite 为 Qlib `Log(x + 1)`；frame/hybrid 路由由 local materializer 计算 | AlphaLoop function_lib 定义；observation 对账 |
| AlphaLoop function_lib: `INV(x)` | `INV(x)` | 逐元素计算 `1 / x`；AlphaLoop 在原始 fp32 面板上求倒数后升为 fp64，factor-kernel 保留 fp64 value boundary；`x = +/-0` 时来源保留 `+/-inf`，factor-kernel 按 run-wide `non_finite_output=coerce_to_nan` 转为缺失 | planning 前声明式 lower 为 `1 / x`，复用 canonical 除法与统一输出 policy | 2026-08-21 CSI300：9,690 共同键，9,685 个有限值精度差异，max abs diff `2.9633311471322088e-08`；来源逐点精确匹配 fp32 reciprocal oracle，内核逐点精确匹配 fp64 oracle；0 NaN diff / 0 unexplained mismatch。边界 probe 的 `+/-0` 差异均为已记录 policy 差异 |
| AlphaLoop function_lib: `FLOOR(x)` | `FLOOR(x)` | 逐元素向负无穷取整；有限输入与来源逐点一致；`x = +/-inf` 时来源保留 `+/-inf`，factor-kernel 按 run-wide `non_finite_output=coerce_to_nan` 转为缺失 | local frame materializer；pandas / NumPy 路由均使用 `floor`，不下推 Qlib | 2026-08-21 CSI300：9,690 共同键，0 value diff / 0 NaN diff / 0 unexplained mismatch；边界 probe 的 `+/-inf` 差异均为已记录 policy 差异 |
| AlphaLoop function_lib: `FILTER(x, condition)` / `SUMIF(x, p, condition)` / `SUMAC(x, p)` | 同名 | 分别等价于 `x * condition`、`TS_SUM(x * condition, p)`、`TS_SUM(x, p)`；`FILTER` 在条件为假且输入有限处置 0，不会删除该点；condition missing、rolling missing 与 `min_periods` 服从 run-wide policy。`SUMIF` 下 propagate 的 NaN 与 two-valued false 的 0 对求和贡献相同，这一等价是 SUM 特有的，不能类推到 MEAN 等其他归约 | planning 前由 registry 中的声明式 lowering 展开，复用基础乘法与 `TS_SUM`；`SUMAC` 只是 `TS_SUM` 的来源别名；不增加算子专用 evaluator 或数值内核 | 2026-08-23 CSI300（2023-01-01 至 2023-03-31）：每个算子 17,700 个共同键；pandas / NumPy 两后端均为 0 key diff / 0 NaN diff / 0 value diff（阈值 `1e-12`），max abs diff `0` |
| AlphaLoop function_lib: `TS_ZSCORE(x, p)` | `TS_ZSCORE(x, p)` | 每 instrument rolling mean 与 sample std（`ddof=1`）；零方差自然为缺失 | Qlib rewrite / frame materializer | 2026-08-12 observation 对账：逐点 OK |
| AlphaLoop function_lib: `TS_MEDIAN(x, p)` | `TS_MEDIAN(x, p)` | observed rows rolling median，`min_periods` 来自 run policy | Qlib rewrite / frame materializer | 2026-08-12 observation 对账：逐点 OK |
| AlphaLoop function_lib: `TS_QUANTILE(x, p, q)` | `TS_QUANTILE(x, p, q)` | `q in [0,1]`、linear interpolation | Qlib / frame materializer | 2026-08-12 observation 对账：逐点 OK |
| AlphaLoop function_lib: `TS_CORR(x, y, p)` | 同名 | 每 instrument 按实际存在的 keyed observation 行滚动；outer/inner 输入键域由 run-wide `panel_alignment` 决定，不能因其他 instrument 的日期补出伪空行 | Qlib 默认直通；observation/policy-sensitive route 由 long-form pair materializer 计算 | 2026-08-14 CSI300：直接与 RANK-composite 各 241,909 共同键，0 value diff / 0 NaN diff |
| AlphaLoop source syntax: `TS_CORR(x, SEQUENCE(n), p)` / `TS_COVARIANCE(x, SEQUENCE(n), p)` | `TS_CORR_SEQUENCE(x, n)` / `TS_COVARIANCE_SEQUENCE(x, n)` | `SEQUENCE(n)` 表示窗口内从旧到新的观测序号；与来源一致，由 `n` 决定实际窗口并覆盖外层 `p`。partial window 使用对应长度的序号前缀；窗口、NaN 与最小有效点仍服从 run-wide policy。有限零方差窗口中，canonical `TS_CORR_SEQUENCE` 与 `TS_CORR` 一致返回缺失，AlphaLoop ndarray 特例返回 `0.0`；COVARIANCE 两边均返回 `0.0`。单独的 `SEQUENCE(n)` 继续保持 `planned_operator`，不会被误报为可执行 | planning 前按声明的嵌套 call shape lower 到两个内部 rolling primitive；pandas / NumPy 共用按 instrument 批量矩阵化的中心矩内核，不构造全局日期序列，也没有逐窗口 Python callback | 2026-08-24 CSI300 同输入 FP64 对账：每个算子、每个后端 17,700 共同键，容差外有限值差异 0、未解释差异 0；CORR max abs `2.22e-16`，COV max relative `2.22e-16`（结果量级导致 max abs `2.98e-08`）。逐点审计各 9 个 NaN shape diff：均为 `SZ001979` 的 20 观测窗口，分别含 9 至 1 个输入 NaN，来源传播 NaN、run-wide `skip_available` 排除 NaN 后给出有限值；所有窗口的有限值方差均非零，未命中上述平窗差异。AlphaLoop 当前 `SEQUENCE` 的 fp32 构造不作为语义变体 |
| AlphaLoop function_lib: `TS_ARGMAX(x, p)` / `TS_ARGMIN(x, p)` | 同名 | 返回距当前观测行的 0-based 位置；并列极值取窗口内最早出现者；窗口与缺失资格服从 run-wide policy，`skip_available` 下 NaN 不参与极值选择 | 显式 local frame primitive；pandas/numpy 共用无逐窗口 Python callback 的向量化 arg-position 内核；不下推 Qlib `IdxMax`/`IdxMin`，因为后者返回窗口左端起的 1-based 位置 | 2026-08-20 CSI300：每个算子 9,690 共同键、0 NaN diff；9,667 个无 NaN 窗口逐点相等；23 个值差异均由 AlphaLoop raw `numpy.argmax`/`argmin` 选择 NaN、而 run policy 排除 NaN 导致；0 unexplained mismatch |
| AlphaLoop function_lib: `HIGHDAY(x, p)` / `LOWDAY(x, p)` | 同名（公开因子归一化别名为 `HIGH_DAY` / `LOW_DAY`） | 与对应 `TS_ARGMAX` / `TS_ARGMIN` 使用同一窗口和并列规则，但结果为 1-based periods-since；声明式 lowering 为 arg-position 原语加 1 | planning 前 lower 到 `TS_ARGMAX(x, p) + 1` / `TS_ARGMIN(x, p) + 1`，复用同一 local frame / numpy primitive | 2026-08-20 CSI300：每个算子 9,690 共同键、0 NaN diff；9,667 个无 NaN 窗口逐点相等；同一 23 个值为已记录的 run-wide NaN policy 差异；0 unexplained mismatch |
| AlphaLoop function_lib: `TS_KURT(x, p)` | `TS_KURT_BIASED(x, p)` | 冻结 SciPy `kurtosis(..., fisher=True, bias=True, nan_policy="omit")` 的有偏 Fisher excess kurtosis；canonical `TS_KURT` 保留 Qlib/Pandas 的无偏校正口径。窗口内 NaN 从矩计算中排除，输出资格仍服从 run-wide `min_periods`；`p >= 4` 且至少 4 个有效点是峰度的数学定义域 | canonical 可直接下推 Qlib；biased variant 由 local frame materializer 直接计算 rolling 二、四阶中心矩，避免逐窗口 Python callback | 2026-08-20 CSI300：9,690 共同键，0 NaN diff，max abs diff `3.55e-15`，0 点超过 `1e-12` |
| AlphaLoop function_lib: `TS_SKEW(x, p)` | `TS_SKEW_BIASED(x, p)` | 仅冻结 SciPy `skew(..., bias=True, nan_policy="omit")` 的有偏 Fisher-Pearson 矩系数；canonical `TS_SKEW` 保留 Qlib/Pandas 的无偏校正口径。窗口内 NaN 从矩计算中排除，输出资格仍服从 run-wide `min_periods`（strict window 下任一 NaN 会使该窗口不够格）；`p >= 3` 且至少 3 个有效点是偏度的数学定义域 | canonical 可直接下推 Qlib；biased variant 由 local frame materializer 直接计算 rolling 二、三阶中心矩，避免逐窗口 Python callback | 2026-08-19 CSI300：11,100 共同键，0 NaN diff，max abs diff `8.88e-16`，0 点超过 `1e-12` |
| AlphaLoop function_lib: `SKEW(x)` | `SKEW_BIASED(x)` | 来源使用 SciPy 默认 `bias=True` 的截面 Fisher-Pearson 矩系数；canonical `SKEW` 固定为 sample skewness（bias correction）。每个日期排除 NaN，至少 3 个有效 instrument；输出仅广播到 factual keys | pandas / NumPy 共用截面矩阵 materializer；biased 变体直接计算二、三阶中心矩，sample 变体复用 pandas 稳定实现 | 2026-08-24 CSI300 同输入 FP64 对账：每个后端 17,700 共同键，0 NaN diff、0 容差外有限值差异、0 未解释差异，max abs diff `3.55e-15` |
| AlphaLoop function_lib: `KURT(x)` | `KURT_BIASED(x)` | 来源使用 SciPy 默认 `bias=True` 的截面 Fisher excess kurtosis；canonical `KURT` 固定为无偏校正口径。每个日期排除 NaN，至少 4 个有效 instrument；常数截面自然为缺失，输出仅广播到 factual keys | pandas / NumPy 共用截面矩阵 materializer，直接由二、四阶中心矩计算；source profile 仅改写一参 `KURT` | SciPy `kurtosis(..., fisher=True)` 合成截面对账覆盖 biased / unbiased 两种口径、缺失与不足 4 个有效值边界；pandas / NumPy 表达式结果逐点一致 |
| AlphaLoop function_lib: `MEDIAN(x)` | `MEDIAN(x)` | 每个日期排除 NaN 后计算截面中位数，并将结果广播到该日 factual keys；与 rolling `TS_MEDIAN(x, p)` 明确分离 | pandas / NumPy 共用截面矩阵 order-statistic 内核，无 `groupby.transform(lambda)` 逐组 Python 回调 | 独立 pandas `groupby(datetime).transform("median")` oracle；两后端逐点一致，并覆盖 factual NaN 与稀疏截面 |
| AlphaLoop function_lib: `SCALE(x[, target])` | `SCALE(x[, target])`（同义名 `CS_SCALE`） | 每日计算 `x * target / sum(abs(x))`，默认 `target=1`；NaN 不进入分母，原缺失位置保持缺失；绝对值和为 0 时整日自然为缺失 | pandas / NumPy 共用截面矩阵归约；一参、二参调用走同一 capability handler | 独立 pandas 截面 oracle；两后端逐点一致，并覆盖非默认 target、输入 NaN 与零分母边界 |
| AlphaLoop source syntax: `PROD(x, p)` | `TS_PRODUCT(x, p)` | 每 instrument 按 factual row 滚动乘积；窗口成员、输出资格和 `min_periods` 服从 run-wide policy。`skip_available` 排除 NaN，不复制来源 `rolling.apply(lambda x: x.prod())` 的窗口级 NaN 传播副作用 | planning 前声明式 lower 到 `TS_PRODUCT`；pandas / NumPy 共用向量化滚动乘积内核，无逐窗口 Python callback | 独立 pandas rolling product oracle；两后端逐点一致，并覆盖 partial window、输入 NaN、strict / skip-available policy |
| AlphaLoop function_lib: `REGBETA(y, x, p)` / `REGRESI(y, x, p)` | `REGRESSION_BETA(y, x, p)` / `REGRESI(y, x, p)` | 每 instrument 对窗口内成对有限样本做带截距 OLS；前者发射 slope，后者发射当前点 residual，因此 residual 要求当前 `y/x` 均有效；至少 2 对有效样本，窗口资格服从 run-wide policy。来源会先将 `y/x` 的缺失填为 0，canonical 有意沿用 run-wide `drop_missing`，不复制该 `fillna(0)` 行为 | `REGBETA` 在 planning 前声明式改写；两者共用批量 pair-regression 内核 | 独立 `numpy.linalg.lstsq` oracle覆盖缺失配对、退化自变量与 partial/full window；pandas / NumPy 端到端结果一致 |
| AlphaLoop source syntax: `REGBETA(y, SEQUENCE(n), p)` / `REGRESI(y, SEQUENCE(n), p)` | `REGRESSION_BETA_SEQUENCE(y, n, p)` / `REGRESSION_RESIDUAL_SEQUENCE(y, n, p)` | 来源使用外层 `p` 作为实际滚动窗口，并从 `SEQUENCE(n)` 截取 `1..p`；因此要求 `n >= p`，不沿用 CORR/COV 中内层 `n` 覆盖外层 `p` 的规则。同样采用带截距 OLS；单独的 `SEQUENCE(n)` 继续保持 `planned_operator` | planning 前保留 `n/p` lower 到内部 regression primitive；spec 在后端路由前校验 `sequence_length >= window`，执行使用 `p`，并与 pair 路径共用 OLS 求解器 | `n > p` 的 contextual lowering 与独立序号回归 oracle；`n < p` fail-closed；pandas / NumPy 端到端结果一致 |
| AlphaLoop function_lib: `SMA(x, n, m)` | `SMA_EWM_ADJUSTED(x, n, m)` | 来源变体的 observed-value 权重与随 gtja191 分发的 DolphinDB 参考实现（`ewmMean(A, alpha=m\n)`）一致；缺口发射则明确冻结 AlphaLoop 使用的 pandas adjusted EWM（`adjust=True`、`ignore_na=False`）。run policy 决定 `min_periods` 的取值，EWM 以累计有效观测判定资格，播种并达到门槛后缺失行继续发射当前递推值。canonical `SMA` 为同一 alpha 的**非 adjusted** 递推 `ewm(alpha=m/n, adjust=False)`（`Y_0 = X_0`，通达信/GTJA 约定），缺失行不推进状态，输出资格服从 run-wide `min_periods`；它与 `RMA` 共享递推形式但播种不同，`SMA(x, n, 1)` 有意**不等于** `RMA(x, n)`（`n = 2` 时数值恰好重合，预热长度仍不同）。定义域 `1 ≤ m ≤ n` 在 planning 期校验 | canonical 与 adjusted 变体各自一个按 instrument 批量矩阵化的递推内核，差别只在 `adjust`；pandas / NumPy 共用同一按 instrument 批量矩阵化内核，无逐窗口 Python callback | 2026-08-24 CSI300 同输入 FP64 对账，pandas / NumPy 两后端结果逐点相同。**(a) 输出区间无缺失**（2023-01-01..03-31，history 2022-01-01）：每后端 17,700 共同键、17,700 双方有限、0 NaN shape diff，`SMA_EWM_ADJUSTED(x,6,2)` max abs `1.71e-13` / max rel `5.11e-16`，`(x,20,1)` max abs `2.27e-13` / max rel `1.68e-15`，两者超过 `1e-12` 的点均为 0。**(b) 兼容修复后含缺失区间重对**（2022-01-01..06-30，history 2021-01-01）：两个窗口 × pandas / NumPy 共四组，每组 35,100 共同键且全部双方有限，0 key diff / 0 NaN shape diff / 0 点超过 `1e-12`；`SMA_EWM_ADJUSTED(x,6,2)` max abs `1.71e-13`，`(x,20,1)` max abs `3.98e-13`。来源 oracle 为按 instrument 执行 pandas `ewm(adjust=True, ignore_na=False, min_periods=1)`，包含原先暴露 21 个 shape diff 的 factual-NaN 行 |
| AlphaLoop function_lib: `SMA(x, p)` | `TS_MEAN(x, p)` | 来源二参重载落在 `rolling(p, min_periods=1).mean()` 分支，是等权滚动均值，与三参平滑语义无关；不通过 profile 的二参 canonical 调用因 arity 不合法而拒绝 | planning 前声明式映射，无新增内核 | 2026-08-24 CSI300 同输入 FP64 对账：上述两个窗口 × pandas / NumPy 两后端共四组，每组 17,700 / 35,100 共同键，**max abs diff 恒为 `0`**、0 NaN shape diff。含缺失窗口同样为 0 shape diff：来源 `rolling(p, min_periods=1).mean()` 与 run-wide `skip_available` 在窗口尚有有效值时都给出有限值，两者本就一致 |
| `gtja191_dolphindb_v1`: `SMA(x, n, m)` | `SMA_EWM_ADJUSTED(x, n, m)` | 与上面 AlphaLoop function_lib 三参 `SMA` 行的目标相同：随包分发的 `gtja191Alpha.dos` 实现跑的是 `ewmMean(A, alpha=m\n)`（adjusted EWM）；见 SMA 语义边界 | 用于 GTJA191 DolphinDB bundle；bundle manifest 记录 profile 的版本和 fingerprint，声明缺失或 fingerprint 不符时阻断执行，不回落到 canonical `SMA` | 按随包 DolphinDB 实现和合成序列核对权重（SMA 语义边界）；数值由共享目标的 golden baseline 钉住。未在 DolphinDB 服务器上实跑 |
| `gtja191_dolphindb_v1`: `SMA(x, p)` | `TS_MEAN(x, p)` | 与上面 AlphaLoop function_lib 二参 `SMA` 行的目标相同：等权滚动均值，与三参平滑语义无关 | 同上一行 | 同上一行 |
| `qlib_formula_v1`: `REF(x, p)` | `DELAY(x, p)` | Qlib `Ref`。只接受正 lag：`Ref(x, 0)` 和负 lag（引用未来）在求值时失败。canonical `DELAY(x, 0)` 由 normalizer 化简为 `x`，而 normalizer 在 profile 之前运行，所以经 profile 改写的 `Ref(x, 0)` 得不到这一处理 | plan 期改名；目标算子的注册表 `qlib_name` 为 `Ref`，默认路径仍委托 Qlib | 2026-12-05 CSI300 对 Qlib 自身结果（2025-01-02..03-31，history 自 2024-01-02，kernel 在每只股票完整历史上本地计算），pandas 与 NumPy 相同：17,062 共同键、0 key diff、0 NaN shape diff，值完全相同 |
| `qlib_formula_v1`: `CORR(x, y, p)` | `TS_CORR(x, y, p)` | Qlib `Corr` | plan 期改名到 `qlib_name` 为 `Corr` 的算子 | 2026-12-05 CSI300 对 Qlib 自身结果（2025-01-02..03-31，history 自 2024-01-02，kernel 在每只股票完整历史上本地计算），pandas 与 NumPy 相同：17,062 共同键、0 key diff、0 NaN shape diff，max rel diff `5.9e-8`（Qlib 的 float32） |
| `qlib_formula_v1`: `COV(x, y, p)` | `TS_COVARIANCE(x, y, p)` | Qlib `Cov` | plan 期改名到 `qlib_name` 为 `Cov` 的算子 | 2026-12-05 CSI300 对 Qlib 自身结果（2025-01-02..03-31，history 自 2024-01-02，kernel 在每只股票完整历史上本地计算），pandas 与 NumPy 相同：17,062 共同键、0 key diff、0 NaN shape diff，max rel diff `5.9e-8` |
| `qlib_formula_v1`: `QUANTILE(x, p, q)` | `TS_QUANTILE(x, p, q)` | Qlib `Quantile`，参数顺序相同 | plan 期改名到 `qlib_name` 为 `Quantile` 的算子 | 2026-12-05 CSI300 对 Qlib 自身结果（2025-01-02..03-31，history 自 2024-01-02，kernel 在每只股票完整历史上本地计算），pandas 与 NumPy 相同：17,062 共同键、0 key diff、0 NaN shape diff，max rel diff `4.8e-8` |
| `qlib_formula_v1`: `SLOPE(x, p)` | `TS_SLOPE(x, p)` | Qlib `Slope`；见 Qlib rolling regression primitives | plan 期改名 | 2026-12-05 CSI300 对 Qlib 自身结果（2025-01-02..03-31，history 自 2024-01-02，kernel 在每只股票完整历史上本地计算），pandas 与 NumPy 相同：17,062 共同键、0 key diff、0 NaN shape diff，max rel diff `5.9e-8` |
| `qlib_formula_v1`: `RSQUARE(x, p)` | `TS_RSQUARE(x, p)` | Qlib `Rsquare`；见 Qlib rolling regression primitives | plan 期改名 | 2026-12-05 CSI300 对 Qlib 自身结果（2025-01-02..03-31，history 自 2024-01-02，kernel 在每只股票完整历史上本地计算），pandas 与 NumPy 相同：17,062 共同键、0 key diff、0 NaN shape diff，max rel diff `5.9e-8` |
| `qlib_formula_v1`: `RESI(x, p)` | `TS_RESI(x, p)` | Qlib `Resi`；见 Qlib rolling regression primitives | plan 期改名 | 2026-12-05 CSI300 对 Qlib 自身结果（2025-01-02..03-31，history 自 2024-01-02，kernel 在每只股票完整历史上本地计算），pandas 与 NumPy 相同：17,062 共同键、0 key diff、0 NaN shape diff，max rel diff `5.8e-8` |
| `qlib_formula_v1`: `SKEW(x, p)` | `TS_SKEW(x, p)` | Qlib `Skew(x, p)` 经 normalizer 后以 `SKEW` 进入 profile；只映射二参形式，截面 `SKEW(x)` 含义不变 | plan 期改名 | 2026-12-05 CSI300 对 Qlib 自身结果（2025-01-02..03-31，history 自 2024-01-02，kernel 在每只股票完整历史上本地计算），pandas 与 NumPy 相同：17,062 共同键、0 key diff、0 NaN shape diff，max rel diff `1.7e-7` |
| `qlib_formula_v1`: `KURT(x, p)` | `TS_KURT(x, p)` | Qlib `Kurt(x, p)`，同上一行；截面 `KURT(x)` 含义不变 | plan 期改名 | 2026-12-05 CSI300 对 Qlib 自身结果（2025-01-02..03-31，history 自 2024-01-02，kernel 在每只股票完整历史上本地计算），pandas 与 NumPy 相同：17,062 共同键、0 key diff、0 NaN shape diff；17,044 个有限值中有 1 个相对差 `1.8e-5`，位于近常数窗口。以精确有理数运算为准，Qlib（float32）在该点偏差 rel `1.4e-5`，kernel 偏差 `3.2e-5`，即 `TS_KURT` 所用 pandas rolling kurtosis 的误差，不是映射差异。其余值 rel 均在 `5.4e-6` 以内。此后 `TS_SKEW` / `TS_KURT` 改用共享的有界窗口矩内核（SPEC-0005「滚动偏度与峰度」），该误差已消除 |
| `qlib_formula_v1`: `MED(x, p)` | `TS_MEDIAN(x, p)` | Qlib `Med` | plan 期改名；本地计算（目标算子没有声明 `qlib_name`） | 2026-12-05 CSI300 对 Qlib 自身结果（2025-01-02..03-31，history 自 2024-01-02，kernel 在每只股票完整历史上本地计算），pandas 与 NumPy 相同：17,062 共同键、0 key diff、0 NaN shape diff，max rel diff `6.0e-8` |
| `qlib_formula_v1`: `POWER(x, y)` | `POW(x, y)` | Qlib `Power` | plan 期改名到 `qlib_name` 为 `Power` 的算子 | 2026-12-05 CSI300 对 Qlib 自身结果（2025-01-02..03-31，history 自 2024-01-02，kernel 在每只股票完整历史上本地计算），pandas 与 NumPy 相同：17,062 共同键、0 key diff、0 NaN shape diff，max rel diff `5.9e-8` |
| `qlib_formula_v1`: `GREATER(x, y)` | `MAX(x, y)` | Qlib `Greater`，逐元素最大值；不是首字母大写的滚动 `Max(x, p)`，后者已先由 normalizer 解析为 `TS_MAX` | plan 期改名 | 2026-12-05 CSI300 对 Qlib 自身结果（2025-01-02..03-31，history 自 2024-01-02，kernel 在每只股票完整历史上本地计算），pandas 与 NumPy 相同：17,062 共同键、0 key diff、0 NaN shape diff，值完全相同 |
| `qlib_formula_v1`: `LESS(x, y)` | `MIN(x, y)` | Qlib `Less`，逐元素最小值；首字母大写的 `Min(x, p)` 仍是 `TS_MIN` | plan 期改名 | 2026-12-05 CSI300 对 Qlib 自身结果（2025-01-02..03-31，history 自 2024-01-02，kernel 在每只股票完整历史上本地计算），pandas 与 NumPy 相同：17,062 共同键、0 key diff、0 NaN shape diff，值完全相同 |
| `qlib_formula_v1`: `IDXMAX(x, p)` | `TS_ARGMAX_FROM_START(x, p)` | Qlib `IdxMax`（`rolling(p).apply(argmax + 1)`）：最大值从窗口最早一行数起的 1-based 位置，方向与 `TS_ARGMAX` 相反。并列取最早一行。run policy 允许的不满窗口从它自己的第一行数起，所以对任意窗口长度结果都是 `rows - TS_ARGMAX`；`p - TS_ARGMAX` 只在窗口满时成立。NaN 遵循 arg-position NaN policy | 本地 frame 原语，复用共享 arg-position 内核（pandas 与 NumPy）；不委托 Qlib，Qlib 的 float32 与 `min_periods=1` 属于 run 语义，profile 不采用 | 2026-12-05 CSI300 对 Qlib 自身结果（2025-01-02..03-31，history 自 2024-01-02，kernel 在每只股票完整历史上本地计算），pandas 与 NumPy 相同：17,062 共同键、0 key diff、0 NaN shape diff。`IdxMax($close, 10)` / `($high, 20)` / `($volume, 5)` 与 `IdxMin($close, 10)` / `($low, 20)`：所有不含 NaN 的窗口逐点相同；73 / 113 / 38 与 73 / 113 个差异值全部落在输入含 NaN 的窗口，Qlib 的原始 `argmax` 在那里选中 NaN，且每个都等于同一窗口上的跳过 NaN oracle。0 unexplained。golden baseline 与单元测试钉住不满窗口和并列 |
| `qlib_formula_v1`: `IDXMIN(x, p)` | `TS_ARGMIN_FROM_START(x, p)` | Qlib `IdxMin`，同上一行，取最小值 | 同上一行 | 同上一行 |
| AlphaLoop function_lib: `DELAY(x,p)` / `DELTA(x,p)` | 同名 | 按每 instrument 实际观测行的 lag / diff；负 lag 拒绝，零 lag 在 canonical normalizer 消解 | Qlib / frame materializer | 2026-08-12 observation 对账：逐点 OK |
| AlphaLoop function_lib: `ZSCORE(x)` | `ZSCORE(x)` / `ZSCORE_SAMPLE(x)` | 按日期计算 mean 与 sample std（`ddof=1`）；缺失值排除，常数或单点截面自然为缺失 | local frame materializer | observation 对账 |
| AlphaLoop function_lib: `STD(x)` | `CS_STD(x)` / `CS_STD_SAMPLE(x)` | 按日期计算 sample std（`ddof=1`）；缺失值排除，常数截面为 0、单点截面自然为缺失 | local frame materializer | AlphaLoop `function_lib` 定义；显式区别于 canonical rolling `STD(x, window)` |
| WorldQuant 101（`wq101alpha` 归一化）：`IndNeutralize(x, IndClass.sector / industry / subindustry)` | `INDUSTRY_NEUTRALIZE(x, $industry_sector / $industry / $industry_subindustry)` | 论文定义「x 在每个组 g 内截面去均值」：每个日期内，x 减去同一行业标签下有限 x 的均值；x 非有限或行业标签缺失时结果为缺失；单只成组时结果为 0（与定义一致，不在算子内设最小组大小）。行业字段是 `provider: external` 的类别字段，只能作为第二参数出现，参与算术、比较或其他算子参数在 plan 期拒绝 | 行业标签由调用方经 `external_fields` 传入并放到 `$close` 的观测域上，不会扩出行情没有的键；pandas / NumPy 共用一个按（日期，组）分桶的 `bincount` 截面内核，无逐组 Python 回调。分组截面就是求值截面：小股票池内细分行业组会退化，选择求值股票池是调用方的责任 | 2026-11-12 真实数据：`cn_data` `$close`（2025-01-02..03-31，Qlib 返回 float32，oracle 同样先升 fp64）× ClickHouse `industry_membership` 申万 sw_l1 / sw_l2 / sw_l3 按日 as-of 标签，对独立 pandas `groupby([datetime, label]).transform("mean")` oracle：CSI300 17,078 键、csiall 288,460 键，三级 × pandas / NumPy 共 12 组均为 0 key diff / 0 NaN shape diff / max abs diff `0`；csiall 有 7,094 行无申万标签，正确输出缺失。同一数据上的退化量级：CSI300 内 sw_l3 组中位 1 只、21.8% 输出恰为 0，csiall 内 sw_l3 组中位 9 只、0.28% 为 0。合成面板另覆盖缺失键与求值域不同的 x，golden 基线固化单只组与缺失标签 |
<!-- semantic-mappings:end -->

## 已删除的兼容算子

`alphaloop_function_lib_v1` 删除后，逐个审计了它留下的兼容目标，删除了下面四个。调用它们的公式在
planning 期以 `unknown_operator` 失败，不会被静默换成别的定义；kernel 不为它们保留别名或自动改写。
旧 bundle 仍能通过 schema 校验，但不代表其中的公式都还能执行。要按原定义重算旧产物，把 kernel 固定在
`e83286a`：删除前的 main，仍注册这四个算子。

| 算子 | 删除原因 | 替代写法 |
|---|---|---|
| `TS_QUANTILE_FULL_DOMAIN(x, q)` | 在整个输入区间上计算一次分位数再广播，读取未来数据；一直是 `planned`，从未执行。留着会让人以为 kernel 打算实现它 | 没有替代。滚动分位数是 `TS_QUANTILE(x, p, q)`，截面分位数是 `CS_QUANTILE(x, q)`，两者都不是它的同义写法 |
| `WMA_EXP_DECAY_0P9(x, p)` | `WMA_EXP_DECAY(x, p, 0.9)` 的具名别名，不提供独立的执行能力 | `WMA_EXP_DECAY(x, p, 0.9)`，逐点相同：两者原本就共用一个实现 |
| `TS_PCTCHANGE_ZERO_FILL(x, p)` | 把缺失的涨跌幅报成 `0`，即"没有变化"；这是给单个算子打的缺失值补丁 | 没有等价写法：注册表不提供填补缺失值的算子。`TS_PCTCHANGE(x, p)` 在这些位置给出缺失；零分母在原变体里本来也是缺失，两者在那里一致。以后若需要填补，应作为通用的缺失值变换或策略引入，而不是恢复这个算子 |
| `RSI_EMA_SPAN(x, p)` | 语义确实不同于 Wilder `RSI`：gain / loss 用 pandas adjusted EWM 平均，`alpha = 2/(p+1)`。删除的原因是它只是一条声明式 lowering，能完整展开成现有原语，并且当前没有使用者 | 它自己的展开式 `(100 * EMA(MAX(DELTA(x, 1), 0), p)) / (EMA(MAX(DELTA(x, 1), 0), p) + EMA(MAX(0 - DELTA(x, 1), 0), p))`。原算子在 planning 前就改写成这个表达式，所以数值逐点相同，包括 EWM 在缺失行继续发射保留值。全程横盘时分母是 `0 / 0`，结果为缺失（不是 `0`，也不是 `50`）；canonical `RSI` 在全程横盘时为 `0` |

下面是它们在映射表中的原对账记录，原样保留。`RSI_EMA_SPAN` 一行也记录了 canonical `RSI` 与 TA-Lib 的对账。

| 来源 profile / 来源调用 | canonical 目标 | 关键语义 | 执行边界 | 验证 |
|---|---|---|---|---|
| AlphaLoop function_lib: `TS_PCTCHANGE(x, p)` | `TS_PCTCHANGE_ZERO_FILL(x, p)` | 先按 `pct_change(periods=p, fill_method=None)` 计算，再仅将缺失结果填为 `0`；**零分母得到的是 `inf` 而非缺失，填充够不着它**，随后由 `non_finite_output` 转为缺失——即零分母在本变体里仍是缺失 | 显式 local-frame compatibility variant，static plan 为 `hybrid`，不声称可直接下推标准 Qlib | 2026-08-12 CSI300：241,909 共同键，0 value diff / 0 NaN diff |
| AlphaLoop function_lib: `WMA(x, p)` | `WMA_EXP_DECAY_0P9(x, p)`（`WMA_EXP_DECAY(x, p, 0.9)` 的具名别名） | 有限窗口内 newest 权重为 `1`、每向前一条观测乘以 `0.9`；partial window 按实际存在的窗口长度归一化；`skip_available` 下 factual NaN 及其位置权重同时从分子、分母排除，但该事实行仍推进窗口；输出资格服从 run-wide `min_periods`。不复制来源 `rolling.apply` 的 NaN 算术传播副作用 | 显式 local-frame weight-compatibility variant；别名只冻结 `decay=0.9`，与通用 `WMA_EXP_DECAY` 共用一个归约实现；通用算子接受 `decay in (0, 1]`，canonical `WMA` 继续表示 Qlib 线性加权移动平均 | 2026-08-25 CSI300、`$close`、`p=20`、输出 2019-01-01..2025-12-31、history 2018-01-01、`instrument_observation_continuity`：509,509 共同键；别名与显式 `decay=0.9` 逐点完全相同。相对旧传播口径，在 506,769 个存量有限值上 max abs diff 为 `0`，新增 2,712 个输出（647 个缺口行、2,065 个缺口后输入已恢复的行），丢失 0；对来源 callback 的共同有限值 max abs diff `2.84e-14`，0 点超过 `1e-12`，且不存在内核缺失而来源有限的行。strict-window 测试另确认：run policy 要求完整有效窗口时，缺口及后续 `p-1` 个窗口仍因资格不足而缺失 |
| AlphaLoop function_lib: `RSI(x, p)` | `RSI_EMA_SPAN(x, p)` | 来源变体对 gain/loss 分别使用 pandas adjusted EWM 的 span 参数（`alpha = 2/(p+1)`，`min_periods=1`），再计算 `100 * gain / (gain + loss)`；EWM 播种后遇到 gain/loss 缺失会继续发射保留值，全上涨为 100、全下跌为 0、全横盘为缺失。canonical `RSI` 使用 classic Wilder 口径：从 run history boundary 起取前 `p` 个有效涨跌幅的简单均值播种，之后按 `alpha = 1/p` 递推；全横盘为 0 | 两者均在 planning 前声明式 lower；canonical 组合 `DELTA`、`MAX`、`RMA`、`IF` 与基础算术，来源变体组合 `DELTA`、`MAX`、`EMA` 与基础算术。`RMA` 是唯一新增递归矩阵原语，不增加 RSI 专用 evaluator 分支 | AlphaLoop 变体 2026-08-23 CSI300 同源对账：241,909 共同键，0 value diff / 0 NaN diff，max abs diff `2.84e-14`；canonical Wilder 与 TA-Lib 0.7.1 随机序列对账：4,082 共同有限值、0 NaN diff、max abs diff `1.42e-14`，全涨/全跌/横盘边界分别为 100/0/0；独立标量 oracle 另覆盖缺失恢复与 run-wide min-periods |

## Qlib rolling regression primitives

`qlib_daily_v1` 的 `Slope(x, p)`、`Rsquare(x, p)` 与 `Resi(x, p)` 已分别登记为
`TS_SLOPE`、`TS_RSQUARE`、`TS_RESI`。三者都以窗口内固定位置 `1..p` 作自变量；NaN 成员从回归中
排除，但存活成员保留各自位置，跨缺口的时间距不会被压缩。至少需要两个有效点；Slope 与 Rsquare
在当前行发射归约结果，Resi 还要求当前值有效。
Rsquare 另外复现 Qlib 对依变量标准差 `<= 2e-5` 的近常数屏蔽。默认路径继续委托 Qlib，
observation / policy-sensitive 路径统一使用矩阵化 sequence-regression 内核；Qlib 原生 kernel 与
独立 FP64 oracle 已覆盖缺失、退化自变量、近常数窗口与 partial history。

## Qlib 公式 profile 边界

`qlib_formula_v1` 读取用 Qlib 表达式语言写的公式，比如 `Ref($close, 1) / Corr($close, $volume, 10)`，
通常来自按 Qlib 示例提示的语言模型。它把每个 Qlib 函数改名为定义相同的 canonical 算子；上表中标为
`qlib_formula_v1` 的行列出了全部映射。匹配不区分大小写，所以 `REF`、`ref` 也会被接受。

profile 只负责这一步映射，即从来源写法到 canonical AST。映射后的 canonical 公式在哪里计算，与直接用
canonical 写的公式完全一样，由 planner、history policy 和后端能力决定是交给 Qlib 还是本地 materializer。
默认的 `provider_extended_window` 下，所有算子都有 Qlib 形式的公式（如上例 `DELAY(...) / TS_CORR(...)`）
仍会整体交给 Qlib，因此按 Qlib 的 float32 计算；要求本地物化的 policy（如 `instrument_observation_continuity`）
才走 pandas 或 NumPy。强制本地执行不属于 profile 的职责，如果将来需要，应作为独立的 execution policy。
名字里写 `formula`，是因为 profile 对齐的是 Qlib 的写法和算子定义，不是一次 Qlib 运行。

有些 Qlib 写法不需要 profile，因为共享的 normalizer 已经负责，并对所有公式生效：

- `Add`、`Sub`、`Mul`、`Div` 属于 source-call syntax，会被展开为中缀算术；
- `Max`、`Min`、`Rank`、`Mad` 只有首字母大写时才是滚动算子，而 `MAX`、`MIN`、`RANK` 是 canonical
  的逐元素或截面算子。不区分大小写的 profile 无法区分它们，所以由区分大小写的 normalizer 在任何
  profile 之前解析。

在表中记录的 2026-12-05 CSI300 对账里，`Div(Sub($close, $open), $open)` 与 `Mul(Sub($high, $low), 2)`
在全部 17,062 个键上与 Qlib 自己的 `Div` / `Sub` / `Mul` 一致（max rel diff `5.9e-8`）。

模型自己编的名字（`TS_DELTA`、`CS_RANK` 等）不是 Qlib 写法，不予接受。

## Profile 实现与调用

source profile 由
`factor_kernel.factors.expr.source_profiles` 实现，目前注册了两个：`gtja191_dolphindb_v1`（见 SMA 语义边界）和
`qlib_formula_v1`（见 Qlib 公式 profile 边界）。
调用方必须显式传入对应的 `source_profile`（或在 `FactorSpec.metadata` 中设置
`source_profile`，或在 bundle manifest 中声明）；直接提交 canonical 公式仍不会被改写。

`alphaloop_function_lib_v1` 原先把 AlphaLoop `function_lib` 的调用（`TS_PCTCHANGE`、`TS_MAD`、`LOG`、`WMA`、`STD`、`TS_SKEW`、
`TS_KURT`、`SKEW`、`KURT`、`RSI`、`SMA`、`PERCENTILE`）映射到兼容变体，现已连同全部 revision 一起删除。
仍声明它的产物会以 `Unknown source_profile` 失败；要复现这类产物，需要使用删除之前的 factor-kernel 提交。

profile 重写只作用于结构化的嵌套 call head，不会替换字段名、普通标识符或参数文本。ExecutionPlan
与评估结果会记录单次求值所选 profile 和实际命中的映射；cache manifest 则在
`source_profiles` 中累积记录复用同一规范化表达式缓存的显式 profile。profile 不参与 cache key：
完成 rewrite 后，相同的 canonical expression、语言与 run spec 必然复用同一份值缓存。新增其他
因子库时可注册新的版本化 profile，或将 `SourceProfile` 实例直接传给同一套入口。

同一来源语言版本可以有多个 additive mapping revision。名称字符串始终解析到 latest revision；
持久化 declaration 则以 `name + version + fingerprint` 精确解析原 revision。注册新 revision 时
`replace=True` 只更新 latest 别名，不删除历史内容，因此补充互不相关的算子映射无需制造新的
用户可见 profile 版本，也不会使旧 artifact 的 fingerprint 失效。additive revision 仍会生成新的
fingerprint，新旧 declaration 不可互换；已经注册的历史 revision 不能重新提升为 latest。同版本
revision 必须是**当前 latest mapping 集合的超集**，因此并行修改者需要先 rebase 再追加各自规则；
删除或替换规则等不兼容变化必须升级 profile version。

## 维护流程

新增或修改一条映射时：

1. 在 issue 中写明来源实现、权威基线、差异位置以及是否是数学差异；
2. 先在 registry 声明变体的签名、scope、window semantics 和 route；
3. 在 capability table 注册唯一的 materializer handler，禁止 planner / evaluator 双侧散落 allow-list；
4. 为 canonical 与 compatibility variant 分别补 unit、resolved-plan 和真实数据 reconciliation；
5. 更新本表、source-profile 映射版本及回测 manifest。测试读取英文版的表；中文版表格前两列里的代码须与英文版逐行一致，其余列可以意译。

这使本仓库可以通过显式具名的变体复现历史来源语义，同时保留独立演进的 canonical 算子体系和
未来市场/后端扩展空间。
