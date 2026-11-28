# Kronos 原始 K 线模型

本目录提供了一个与 model-bench 完全兼容的 Kronos 风格模型，专用于 `raw_kline_seq` family。

注意：这里的 `wrapper.py` 只负责“模型架构本身”的封装。
如果你要使用 Kronos 预训练权重做 zero-shot / finetune，相关配置化 pipeline 位于
`model_bench.training.kronos_pipeline`、`model_bench.training.kronos_datasets`
等平铺模块，并通过 `train.backend: kronos` 接入统一训练入口。

## 接口约定

- **输入**：`[B, T, C]`
- **输出**：`[B, K]`
- **预期的原始通道顺序**：`open, low, high, close, volume, amount`

与 `window_seq` 因子模型不同，本模型的输入通道来自**数据阶段的原始 K 线字段**（默认列顺序为 `open, low, high, close, volume, amount`），而非 Alpha158 等因子特征。模型包装器会在模型内部进行轻量级归一化处理：

- 价格类通道（open/low/high/close）以窗口内第一个时间步的收盘价为锚点，转换为相对值；
- 成交量类通道（volume/amount）先使用 `log1p` 变换，再在每个样本的时间维度上进行标准化。

## 架构

本实现是一个紧凑的监督学习适配版本，灵感来源于 Kronos：

1. `RawKlineNormalizer`：在保持原始数据不变的前提下，使模型输入在数值上更稳定。
2. `SoftKlineTokenizer`：对每个 K 线记录进行嵌入，并通过可学习的 codebook 进行软混合，在无需离线预训练的情况下近似实现了 tokenizer 的思想。
3. 因果 Transformer 编码器：对历史 token 序列进行建模。
4. 小型 MLP 头：将池化后的表示映射为 model-bench 所需的标签。

原始 Kronos 框架采用专门的分层 tokenizer，并在大规模原始 K 线序列上进行自回归预训练。本包装器保留了相同的**原始数据 family** 和方向性归纳偏置，同时能够直接在现有的 model-bench 监督训练循环中端到端训练。

## 配置

请在训练配置中设置：

- `train.model.family: raw_kline_seq`
- 数据配置中设置 `features.input_type: raw_kline`

具体示例请参考：

```text
packages/model-bench/configs/experiment/daily_raw_ohlcva_kronos_1d.yaml
