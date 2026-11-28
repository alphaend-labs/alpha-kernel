[English](daily_independent_slippage.md) | 简体中文

# 日频独立滑点与费用模式

公开日频 API 与研发 portfolio_v1 支持 cost_mode=legacy / separate_slippage。
默认 legacy 保留已有交易语义，新增模式必须显式选择。
本契约属于日频成本型滑点：不移动基础成交观察价，按实际成交额收取现金成本。
它不等于观察后执行器的价格型滑点，也不证明开盘价格可成交或输入时点可得。

## 费用规则

设实际成交额绝对值为 N，单边基础费率为 b，滑点为 s bps。
separate_slippage 的基础费为 max(N*b/10000, min_cost)，
独立滑点为 N*s/10000，总成本为基础费、独立滑点与现有冲击模型成本之和。
最低费只约束基础费；每个实际 fill 独立应用一次，零成交无费用。
部分成交按实际金额算费，不按原始委托金额。跨日重新下单产生新的 fill，最低费重新计算。
买卖基础费沿用现有合并费率，可能包含税费；commission_cost 字段继续承载此基础费，
不代表本次新增了独立佣金/印花税拆分。
单边费率未提供时，该侧只回退 commission_bps；滑点始终单列。

例如买入100万元，基础费5bps、独立滑点10bps、冲击关闭时，
基础费500元、滑点1000元、总成本1500元。1000元成交、最低费5元时，
相同滑点新增1元，总费6元。
现金1005元、价格10元、整手100股、最低费5元时，
零滑点可买一手；加5bps后该手需要1005.5元，因资金不足无法买入。
下单预算和实际 fill 使用同一费用函数，因此滑点会改变后续手数、持仓和成交路径。

legacy 的单边费率覆盖 commission_bps + slippage_bps；
只配一侧时另一侧回退该合计，两侧费用都记入 commission_cost。
未配任何单边费率时，手续费和滑点之和取最低费，补足部分记入 commission_cost；
最低费可能吸收小订单新增滑点。这些行为保留以精确复现历史交易。
cost_bps 为不含最低费补足及冲击的名义费率，不是实际全包费率。

冲击继续按现有 ADV 模型单独相加；固定滑点和冲击同时开启时，
调用方应校准它们代表的经济成本成分，避免将同一冲击来源计入两次。

## 公开 Python API（可直接运行）

以下合成平价行情仅用于验证费用链路：

~~~python
import pandas as pd
from factor_kernel.backtest_api import (
    DailyBacktestRequest,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
    run_daily_backtest,
)

dates = pd.bdate_range("2024-01-02", periods=4)
panel = pd.DataFrame(
    {
        "datetime": dates,
        "instrument": "SH600000",
        "open": 10.0,
        "close": 10.0,
        "volume": 1000000.0,
        "amount": 10000000.0,
        "trade_factor": 1.0,
    }
)
scores = panel.iloc[:-1][["datetime", "instrument"]].assign(score=1.0)
benchmark = panel.assign(instrument="SH000300")
request = DailyBacktestRequest(
    market_data=MarketDataSpec(provider_uri="/unused", market="csi300"),
    start_time="2024-01-02",
    end_time="2024-01-05",
    benchmark="SH000300",
    strategy=TopkDropoutStrategySpec(topk=1, n_drop=1),
    execution=DailyExecutionSpec(
        account=100000,
        buy_cost_rate=0.0005,
        sell_cost_rate=0.0015,
        min_cost=5,
        cost_mode="separate_slippage",
        slippage_bps=5,
    ),
    backend="portfolio_v1",
)
result = run_daily_backtest(
    request,
    scores,
    execution_panel=panel,
    benchmark_panel=benchmark,
)
assert result.raw_indicator.fills["slippage_cost"].sum() > 0
assert result.manifest["costs"]["cost_contract_version"] == "daily_cost/v2"
~~~

公开 buy_cost_rate/sell_cost_rate 是比例（0.0005即5bps）；slippage_bps 是bps。
公开 API 的默认滑点为0。legacy 模式传入非零滑点会报错，
须显式选择 separate_slippage。
qlib_daily_v1 拒绝新模式（包括零滑点），backend comparison 同样拒绝，
不能通过提高 Qlib open_cost/close_cost 冒充独立滑点。
qlib_reconcilable=false 表示该请求超出 Qlib 对账能力。

## 研发 YAML 与直接 typed 入口

完整配置见 [portfolio_independent_slippage.yaml](../reference/portfolio_independent_slippage.yaml)。
将其复制到输入目录，放入具有项目标准 schema 的 pred.parquet、
panel.parquet、benchmark.parquet，在该输入目录运行 model-bench --config portfolio_independent_slippage.yaml --stage eval。
公开 API 的 execution.slippage_bps 在研发 YAML 中对应
eval.backtest.costs.slippage_bps，不是 eval.backtest.execution.slippage_bps。

~~~yaml
eval:
  backtest:
    engine: portfolio_v1
    accounting_contract_version: 1
    costs:
      cost_mode: separate_slippage
      buy_cost_bps: 5
      sell_cost_bps: 15
      slippage_bps: 5
      min_cost: 5
~~~

研发新模式未写 `slippage_bps` 时默认为 0。legacy 仍使用 2 bps 的历史默认值。
YAML 同时配置任一单边费率和显式非零 `slippage_bps` 时，legacy 会报错。
需要将滑点独立相加时选 `separate_slippage`。复现 legacy 总费率时可省略滑点以保留历史回退值，或显式设为 0。
只设置一侧费率时，这两个写法会影响另一侧的回退费率。
直接 engine.run_portfolio_backtest 的滑点省略规则相同。
直接 ExecutionPolicy 的滑点默认仍为0，不使用研发 YAML 默认值。
框架 typed 入口 build_portfolio_backtest_input / run_portfolio_backtest_e2e
透传 cost_mode，执行上述同一费用规则。

kernel 自有 costs 子结构拒绝未知键，根 backtest 或 execution 中错放的费用键也拒绝。
配置解析、eval 校验和直接 typed 构建都做检查；其余 backtest 配置仍为原有宽松字典。
框架省略 engine 时按 layered 检查日频费用；separate_slippage 必须显式选择
portfolio_v1，其他引擎不能声明该模式。
非法模式、负数、NaN/Inf费用不得进入成交。

## 审计与兼容

公共结果 manifest.costs 与 eval 的 metrics/<split>_cost_manifest.json、
eval_stage_summary.json.costs.<split> 保存相同成本契约：
版本、模式、单位、实际成交额口径、最低费范围、名义cost_bps范围、
requested参数、每侧effective参数和覆盖项，以及冲击配置。
legacy 单边模式在费用清单中将有效滑点列为 0。省略滑点时，清单的 requested 参数仍记录历史默认值 2 bps。
未配置方向的通用合计回退列作基础费来源。
resolved_request.execution 和 eval_resolved_config.json 同时保留声明参数。
fills 保留 commission_cost/slippage_cost/impact_cost/total_cost，
总费进入现金、NAV和成本指标。

API版本仍为 backtest_request/v1，费用契约为 daily_cost/v1（legacy）
和 daily_cost/v2（separate_slippage）。新增请求字段、默认配置字段和成本清单
会改变完整 JSON 序列化和配置摘要哈希。alpha-loop 升级依赖后，基于完整日频请求序列化的 `request_fingerprint` 也会变化。
默认legacy的历史成交表不应变化；历史manifest原件不重写。
新模式零滑点只在其基础费用假设与旧运行相同时才应得到相同交易结果。
