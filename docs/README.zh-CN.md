[English](README.md) | 简体中文

# docs/

文档按用途分组。被 CI 强制的配置、artifact 与 stage 契约集中在 [specs/](../specs/)，稳定配置基座集中在 [packages/model-bench/configs/](../packages/model-bench/configs/README.zh-CN.md)。

| 目录 | 放什么 |
|---|---|
| [guides/](#指南) | 怎么用：面向任务的使用说明 |
| [reference/](#参考) | 查什么：配置参考、完整示例配置、语义映射、生成的目录 |
| [decisions/](decisions/README.md) | 为什么这样定：每项契约背后的决定 |
| [reports/](#报告) | 测过什么：对账和实验结果 |

`guides/` 和 `reference/` 下的文档都有英文和简体中文两版，第一行是语言切换链接。`generated/` 下的生成文档、决定页，以及 `reports/` 下除 `null_baselines` 以外的记录只有英文。

## 指南

入门与配置

- [usage.zh-CN.md](guides/usage.zh-CN.md)：从配置解析到 data、train、eval、pipeline 的端到端使用说明
- [data_usage.zh-CN.md](guides/data_usage.zh-CN.md)：数据输入、窗口构造、切分和可交易性过滤
- [config_ablation.zh-CN.md](guides/config_ablation.zh-CN.md)：声明式配置 ablation 的编排与比较校验
- [model_default_configs.zh-CN.md](guides/model_default_configs.zh-CN.md)：模型默认配置的组织方式

模型与数据契约

- [tabular_baselines.zh-CN.md](guides/tabular_baselines.zh-CN.md)：Ridge、XGBoost、LightGBM 与 AlphaLoop 兼容模型
- [cross_section_family.zh-CN.md](guides/cross_section_family.zh-CN.md)：截面模型 family
- [multi_task_family.zh-CN.md](guides/multi_task_family.zh-CN.md)：多任务和多 horizon family
- [checkpoint_trajectory_audit.zh-CN.md](guides/checkpoint_trajectory_audit.zh-CN.md)：验证指标在训练轨迹上是否一直有参考价值
- [alphaloop_compatible_profile.zh-CN.md](guides/alphaloop_compatible_profile.zh-CN.md)：AlphaLoop 兼容的扁平数据契约（`dataset.profile`，**非 split-safe**），用于跨仓对账
- [alphaloop_preprocessing_switches.zh-CN.md](guides/alphaloop_preprocessing_switches.zh-CN.md)：AlphaLoop 特征预处理开关（`train.tabular.feature_preprocess`）
- [strict_oos_profile.zh-CN.md](guides/strict_oos_profile.zh-CN.md)：严格样本外标签契约，按完整交易日历清除跨 split 标签

因子

- [factor_library.zh-CN.md](guides/factor_library.zh-CN.md)：因子库 artifact 与管理方式
- [factor_performance_api_v1.zh-CN.md](guides/factor_performance_api_v1.zh-CN.md)：因子评估 API
- [factor_matrix_harness.zh-CN.md](guides/factor_matrix_harness.zh-CN.md)：批量因子计算与矩阵化 harness
- [factor_neutralization.zh-CN.md](guides/factor_neutralization.zh-CN.md)：eval stage 与整库因子的行业、市值中性化

回测

- [portfolio_backtest_v1.zh-CN.md](guides/portfolio_backtest_v1.zh-CN.md)：持仓回测架构、交易约束与输出
- [daily_independent_slippage.zh-CN.md](guides/daily_independent_slippage.zh-CN.md)：日频费用模式与独立滑点
- [portfolio_impact_capacity.zh-CN.md](guides/portfolio_impact_capacity.zh-CN.md)：冲击成本与容量分析
- [post_open_execution.zh-CN.md](guides/post_open_execution.zh-CN.md)：观察后再交易的延迟执行
- [post_open_bundle.zh-CN.md](guides/post_open_bundle.zh-CN.md)：从离线证据构建观察后执行数据束

## 参考

- [portfolio_backtest_v1_config_reference.zh-CN.md](reference/portfolio_backtest_v1_config_reference.zh-CN.md)：持仓回测配置参考
- [portfolio_backtest_v1_full_config.yaml](reference/portfolio_backtest_v1_full_config.yaml)、[portfolio_independent_slippage.yaml](reference/portfolio_independent_slippage.yaml)：完整示例配置
- [operator_semantic_mappings.zh-CN.md](reference/operator_semantic_mappings.zh-CN.md)：跨来源算子语义映射
- [data_root_layout.zh-CN.md](reference/data_root_layout.zh-CN.md)：数据根目录下有什么
- [generated/dataset_catalog.zh-CN.md](generated/dataset_catalog.zh-CN.md)：生成的数据集目录
- [generated/operator_registry.zh-CN.md](generated/operator_registry.zh-CN.md)：生成的算子注册表

## 报告

- [技术报告](reports/technical_report.md)与[复现附录](reports/technical_report_appendix.md)（英文）
- [null_baselines.zh-CN.md](reports/null_baselines.zh-CN.md)：随机和空模型基线
- [qlib_daily_csi300_2021_reconciliation.md](reports/qlib_daily_csi300_2021_reconciliation.md)：使用 2021 年 CSI300 数据核对重构前后两个版本的回测产物
- [factor_neutralization_reconciliation.md](reports/factor_neutralization_reconciliation.md)：SPEC-0007 中性化对账基线

每篇文档可以独立阅读；需要确认长期不变量时，优先回到对应的 specs/ 文件和实现测试。
