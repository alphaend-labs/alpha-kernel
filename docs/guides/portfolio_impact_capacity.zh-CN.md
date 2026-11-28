[English](portfolio_impact_capacity.md) | 简体中文

# ADV 冲击成本与容量分析

portfolio_v1 的 pandas 和 NumPy 实现共用同一成交协调器。公开 API 的 qlib_daily_v1 是独立的原生 Qlib 对照后端，不支持本项目的 ADV 冲击参数；启用时明确拒绝，不静默切换实现。

## 配置

以下是 eval.backtest 的增量配置，合并到已有 portfolio_v1 实验配置。资金、amount、费用均以人民币元计，不能用默认归一化资金 1.0 解释真实人民币容量。

```yaml
execution:
  impact_model: sqrt
  impact_coefficient: 0.01
  impact_exponent: 0.5
  adv_window: 20
  impact_max_bps: null
account:
  initial_cash: 10000000.0
capacity:
  enabled: true
  multipliers: [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
  max_participation_rate: 0.1
  max_impact_bps: 50.0
```

缺省 impact_model=disabled。系数是收益率单位，默认 exponent=0.5 为平方根模型：impact_bps = coefficient × participation**exponent × 10000。固定佣金、滑点、最低费用语义保持不变，冲击费用单独追加到 total_cost，不改变成交价格。

ADV 是执行日前 N 个交易日的原始成交额均值，排除当日和未来数据。调用者应提供完整交易日历覆盖的历史面板（包含预热期），不能先按持仓标的过滤。已有 adv_notional 列视为调用者提供的预计算输入，调用者负责保证窗口、单位与无前视一致。缺失日和无效成交额导致窗口缺失；开启模型时阻断该标的订单。Qlib loader 自动加载预热历史，评分日期裁剪保持原契约。

### ADV 预热校验规则

开启冲击模型（`impact_model != "disabled"`）时，回测与评估管线（包括 `evaluator`、`pipeline` 与 `backtest_api`）统一调用 `validate_portfolio_v1_adv_warmup` 执行防御性检查：
1. 确定首个执行日（`earliest_signal_date + trade_delay`）；
2. 校验市场日历在首个执行日之前是否存在至少 `adv_window` 个连续交易日；
3. 检查每个待执行标的是否在预热窗口内均具备连续有效交易数据（`amount > 0` 且无缺失）；
4. 若不足或存在标的缺失交易日，抛出清晰包含首个执行日、所需窗口、实际可用日期及标的的 `ValueError`，防止因预热不足导致隐式 universe 偏差。关闭冲击模型时保持原有宽松行为不变。

## 报告解释与诊断指标

启用冲击模型或 capacity.enabled 时，eval 管线选择 test（否则 valid/第一个可用 split）重新运行每档资金，输出 capacity_summary.json、capital_sensitivity.parquet 和 impact_cost_sensitivity.png。summary 记录 split、模型参数和记账口径；原始数据身份和完整配置可从所在 run 的 resolved_config 与 manifest 追溯。eval.plots.save_impact_cost_sensitivity 可关闭绘图，数据仍写入。

净收益使用期末 NAV / 初始资金 - 1，包含首日交易费用。total_cost 已包含 impact_cost，二者不可再次相加。

### 区分 ADV 数据不足与真实容量为零

容量分析明确区分“数据不完整”与“真实无容量”：
- **数据不完整（`capacity_status="unknown"`, `data_status="missing_adv"`）**：当存在缺失 ADV 导致订单被阻断时，说明回测面板未提供完整预热，此时不可将容量数值解读为 0；`max_capital` 与 `max_capital_multiplier` 输出为 `null`，并在 `no_adv_diagnostics`、`missing_adv_count`、`missing_adv_dates` 中输出诊断详情。
- **真实零容量（`capacity_status="zero"`, `data_status="complete"`）**：只有在数据覆盖完整、无缺 ADV 阻断，且即使在最低测试档位（如 0.1x）下依然违反参与率或冲击限制时，才判定策略真实容量为零，报告 `max_capital=0.0`。
- **可行档位（`capacity_status="constrained"` 或 `"unconstrained"`）**：全部档位均可行时标记为 `unconstrained`；若存在可行与超限边界，则在单调网格上进行二分细化，报告最大可行资金 `max_capital` 并标记为 `constrained`。

### 回测摘要与 no_adv_data 诊断输出

为了防止用户将 universe 缺失误读为冲击成本拖累，系统在回测摘要与诊断产物中输出标准化诊断：
1. `diagnostic_metrics.json`：
   - `top_no_adv_blocked_order_count`：因缺 ADV 被阻断的订单总数（关闭模型时为 0.0）。
   - `top_no_adv_blocked_day_count`：涉及缺少 ADV 阻断的交易日数（关闭模型时为 0.0）。
   - `top_no_adv_blocked_instrument_count`：涉及缺少 ADV 阻断的标的数（关闭模型时为 0.0）。
2. `capacity_summary.json` 与 `DailyBacktestResult.manifest`：
   - `no_adv_diagnostics` 对象：包含 `blocked_order_count`、`blocked_day_count`、`blocked_instrument_count`、`first_date`、`last_date`。关闭冲击模型时各计数值均为 0，开启时与底层成交记录严格一致。

## 验证

独立开启模型测试覆盖两种实现的买入/卖出轮换的逐位费用一致性、平方根公式、整手/部分成交、现金守恒、首日净收益、缺失日和容量边界。原有 13 个 forward_return reconciliation 场景和 fixture 保持不变。真实数据回放需要可用行情和完整预热期；单元测试不能代替生产容量校准。

容量摘要的缺 ADV 统计取最低的缺 ADV 资金档位单次回测，档位由 `diagnostics_capital_multiplier` 标识。订单数直接来自 fills，保留同日同标的的多笔订单，不跨档位累加；各档位统计仍在 sensitivity grid 中保留。pipeline 不使用另一档位的统计覆盖摘要。
