[English](alphaloop_compatible_profile.md) | 简体中文

# AlphaLoop 兼容的扁平数据集 profile

`alphaloop_compatible` 数据集 profile 是基准侧复现 AlphaLoop 日频表格预处理契约的正式入口。它用于跨仓对账，以及两边必须使用相同的行、标签和特征归一化的实验。

## 契约

选择 `dataset.profile: alphaloop_compatible` 时（是顶层的 `dataset` 段，不在 `data` 下）：

1. 源特征面板按 `datetime, instrument` 排序。
2. 特征缺失填 0，正负无穷替换为 0，然后每个特征按日期做截面排名 `rank(pct=True) - 0.5`。
3. 日频标签用显式表达式 `Ref($close, -2) / Ref($close, -1) - 1` 从 Qlib 取得。标签行在分配切分之前按 `datetime, instrument` 连接。这样做是有意在完整序列上计算标签：train 和 valid 的最后两个交易日会用到下一个切分的价格，test 的最后几天会用到 `end_time` 之后的价格。因此这个 profile 按设计就不是 split-safe 的，不能与默认的 split-safe profile 放在同一个对比组。
4. 跳过交易状态过滤。这是有意的：兼容契约使用与 AlphaLoop 相同的原始面板股票范围。
5. 扁平数据集每个股票-日期一行，形状 `[N, 1, F]`；缺标签的行被丢弃，标为 `unused` 的行被排除。
6. 这个 profile 目前要求 `layout: single_asset`，面向日频表格模型。序列 / 截面布局仍用默认 profile。

这个 profile 是显式、需要主动选择的。已有配置除非选它，否则继续走默认数据集路径。共享的 provider 和股票范围属于兼容输入身份的一部分。源面板和映射则按内容钉住：profile 声明了 `data.source_feature_panel_sha256` 和 `data.source_feature_mapping_sha256`，所以它们的路径只是位置。放在别的路径上、字节完全相同的副本（另一台服务器、本地镜像）保持同样的 `contract_digest`，可以用 `--set data.source_feature_panel_path=...` 指过去；内容不同的文件会让数据阶段失败。改钉住的内容就意味着新建一个 profile。

## 示例

以模板 `packages/model-bench/configs/templates/experiment/alphaloop_compatible_flat_csi300_1d.yaml` 及其 profile 为起点：复制两份，把 `data.source_feature_panel_path` / `data.source_feature_mapping_path` 指向你某次因子库 run 缓存的面板和映射，把占位摘要换成这两个文件的 sha256，再把 `dataset.output_name` 和四个 `outputs.*` 路径里的 `<your-set>` 换成你这组因子的名字，免得不同 run 重建的数据集写进同一个文件。占位摘要全是 0，所以没改过的模板会在数据阶段直接失败，不会读到任何东西。profile 从 `${data_root}/...` 读 provider，从 `${factor_root}/...` 读两个缓存源；输出位置仍在 `${data_root}/...` 下。两个根都没有入库的默认值：设置 `ALPHA_KERNEL_DATA_ROOT` 和 `ALPHA_KERNEL_FACTOR_ROOT`（或者 `--set paths.data_root=... paths.factor_root=...`）。源文件由 `data.source_feature_panel_sha256` / `data.source_feature_mapping_sha256` 钉住，所以不论根指向哪里，字节不同数据阶段都会失败。

    uv run python -m model_bench.data.dataset \
      --config packages/model-bench/configs/templates/experiment/alphaloop_compatible_flat_csi300_1d.yaml

    uv run model-bench \
      --config packages/model-bench/configs/templates/experiment/alphaloop_compatible_flat_csi300_1d.yaml \
      --stage train

这份配置把特征面板、切分边界、LightGBM 参数和目标变换都写成显式的，这样对账 run 可以复现，不依赖隐藏的默认值。它还启用了仓库的契约锁，所以解析出的 run 同时记录完整的 `config_digest` 和语义上的 `contract_digest`。

## 验证

2026-09-24 的 153 因子 CSI300 对账 run：

- 正式基准数据集行数：717,315；
- test 行数：289,460；
- 正式 `lightgbm_alphaloop` 的 test 预测：289,460；
- AlphaLoop 打分行数：289,460；
- 预测键：完全一致；
- 预测相关系数：1.0；
- 平均绝对差和最大绝对差：0；
- 数据检查的 split-safe 状态：按设计为 `NOT_APPLICABLE`，跨界行仍然报告以供审计；
- 解析出的 contract digest：`d8d11c082850f3dec2aac7a06d76b755c99ef802`；
- 解析出的 config digest 前缀：`128155c5`。

一次性脚本 `scripts/run_alphaloop_flat_reconcile.py` 仍保留，作为独立的审计工具。后续 run 以上面的 profile / 配置路径为维护中的实现。


## 严格样本外 profile

需要因果监督时，用 `dataset.profile: strict_oos` 和 `packages/model-bench/configs/templates/experiment/strict_oos_flat_csi300_1d.yaml`。严格分支不改动 `alphaloop_compatible`，使用独立的契约名、对比组、输出名和 contract digest。

严格标签基于源面板里观察到的完整市场日历构建。对每只股票，延迟基准日和 horizon 结束日按日历位置选取。两个日期中任何一天缺这只股票的行，这个标签就不可用，所以停牌不能靠在这只股票剩下的行上平移而跳过。只有样本日、基准日和结束日属于同一个非 unused 切分时，标签才会保留。这清除了 train/valid 和 valid/test 边界上的监督，也去掉了 test 尾部目标日期不可用的标签。

数据流程摘要和数据检查报告包含每个切分边界的日历范围、交易延迟、horizon、跨界样本数、清除数、保留数和实际目标日期范围。消融对比行也给出 `dataset_profile` 和 `comparison_group`。

严格 profile 是对泄漏敏感的模型选择所维护的路径。已有的 AlphaLoop 对账输出保留它们历史上的兼容身份，应继续通过兼容配置读取。
