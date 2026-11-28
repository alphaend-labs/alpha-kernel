[English](strict_oos_profile.md) | 简体中文

# 严格样本外数据集 profile

`strict_oos` profile 为对泄漏敏感的评估提供按切分清除的未来收益监督。维护中的示例是模板 `packages/model-bench/configs/templates/experiment/strict_oos_flat_csi300_1d.yaml`；缓存源、它们的 sha256 和输出名按 [AlphaLoop 兼容 profile](alphaloop_compatible_profile.zh-CN.md) 里的说明填写。

## 标签契约

对每个样本日期、horizon 和 `trade_delay`，标签使用所配置 Qlib provider 交易日历上、源面板日期范围内的位置。没有设置 provider URI 时，使用源面板中出现过的日期的有序并集。配置了 provider 路径但路径不存在，或者 Qlib 读不了这个 provider 路径，严格构建都会停止。如果面板缺了一整个交易日，退回面板日历时标签端点可能会移位。延迟后的基准日在 `trade_delay` 个日历位置之后，结束日在 `trade_delay + horizon` 个位置之后。两个目标日中任何一天缺收盘价，标签就不可用。实现不会跨过缺失的股票行去平移。

样本日期、延迟基准日和 horizon 结束日必须属于同一个 train、valid 或 test 切分。这样就去掉了会跨越切分边界的监督。目标结束日超出可用日历的标签不可用，这覆盖了 test 段的尾部。周末和长假的间隔用日历位置表示，而不是按自然日计算。

## 审计输出

流程摘要把 `feature_stats.strict_label_audit.calendar_source` 记为 `provider` 或 `panel`。它的 `calendar_fallback_reason` 在使用 provider 日历时为 `null`，没有设置 URI 时为 `provider_uri_not_configured`。配置了但不存在的路径会让严格构建停止，而不是产出一份回落的审计。

数据检查会根据保存的面板和当前的 provider 配置重新计算审计，然后把每个重新计算的标签和落盘的标签列逐一比对。它的 `strict_label_calendar_source` 和 `strict_label_calendar_fallback_reason` 描述的是这次重新计算，使用 provider 日历时为 `none`。要确认构建时用的是哪个日历，看流程摘要。两份审计都按切分边界和 horizon 报告跨界、清除和保留的样本数以及目标日期范围。缺失的目标行分成几类：股票最后一次出现在面板之后缺失的行、之后仍有观测的缺失行、缺收盘价，以及延迟基准价为零。缺行的类别描述的是面板里有没有数据，不判断经济原因是停牌还是调出成分股。

这个 profile 的对比组是 `strict_oos_flat_csi300_1d`。它解析出的 `contract_digest` 与 `alphaloop_compatible_flat_csi300_1d` 不同。对比输出同时给出 `dataset_profile` 和 `comparison_group`。
