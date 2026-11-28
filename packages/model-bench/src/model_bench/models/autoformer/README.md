# Autoformer 模型文档

## 概述

Autoformer 是 NeurIPS 2021 论文 *「Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting」* 中提出的长序列预测模型。本目录实现针对 **model-bench** 的 **单资产滑动窗口** 任务适配版本：在 **多变量** 输入 `[B, T, F]` 上堆叠「序列分解 + Auto-Correlation 编码层」，经时间维池化后输出 `[B, K]`。

**核心设计：**

1. **序列分解（Series Decomposition）**：用移动平均提取 **趋势**，原序列减去趋势得到 **季节性** 分量；在编码层中交替分解，使模型更关注可预测的周期结构。
2. **Auto-Correlation**：在频域计算序列自相关，选取 top-k **时延** 对 Value 做加权平移聚合，以 **O(L log L)** 量级刻画周期依赖，替代标准自注意力的全连接点积形式。

**代码来源：** `AutoCorrelation` / `AutoCorrelationLayer` 照搬并改写自 [thuml/Autoformer](https://github.com/thuml/Autoformer) `layers/AutoCorrelation.py`（MIT，Copyright (c) 2021 THUML @ Tsinghua University）。序列分解与 Encoder 层的控制流来自同一仓库的 `layers/Autoformer_EncDec.py`。署名、许可证和改动范围见 [VENDOR.md](VENDOR.md)。

**说明：** 原始仓库面向「历史 L → 未来 H 步」预测（含 Encoder-Decoder）；本仓库为对齐 `window_seq` 契约，采用 **仅 Encoder + 全局池化 + 预测头** 的浓缩结构，与 Informer、iTransformer 等 wrapper 的接入方式一致。

---

## 数据输入 / 输出

### 输入

| 维度 | 符号 | 说明 |
|------|------|------|
| B | batch_size | 批次大小 |
| T | seq_len / lookback | 回看窗口长度（如 40） |
| F | input_dim | 特征维数（如 Alpha158 的 158） |

形状：**`[B, T, F]`**，`float32`。

### 输出

| 维度 | 符号 | 说明 |
|------|------|------|
| B | batch_size | 与输入一致 |
| K | output_dim | 预测目标个数（如 3 个 label：1d/5d/10d） |

形状：**`[B, K]`**。

---

## 模型结构（本仓库适配版）

```
输入 [B, T, F]
      │
      ▼
┌─────────────────────────┐
│  value_embed (Conv1d)   │  F → d_model，核 3、padding 1
│  [B, T, F] → [B, T, D]  │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  + 正弦位置编码          │  [1, T, D]
└──────────┬──────────────┘
           │
           ▼
┌──────────────────────────────────────────────┐
│           AutoformerEncoder                   │
│  重复 e_layers 次：                           │
│    AutoCorrelationLayer(Q,K,V)               │
│    → 残差 → SeriesDecomp₁                    │
│    → Conv1d FFN → SeriesDecomp₂              │
└──────────┬───────────────────────────────────┘
           │
           ▼
┌─────────────────────────┐
│  LayerNorm + mean(T)    │  [B, T, D] → [B, D]
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  head (MLP)             │  [B, D] → [B, K]
└──────────┬──────────────┘
           ▼
输出 [B, K]
```

---

## 核心组件说明

### 1. `SeriesDecomp` — 序列分解

对嵌入后的序列 `x ∈ R^{B×L×D}`，用 **对称填充 + AvgPool1d** 得到趋势 `moving_mean`，再令 `seasonal = x - moving_mean`。编码子层在注意力后与 FFN 后各做一次分解，与论文中「渐进分解」思想一致。

### 2. `AutoCorrelation` — 自相关机制

- 将 Q、K 在 **时间维** 上做 `rfft`，相乘后 `irfft` 得到时域上的相关强度 `corr`。
- **时延聚合**：在 `corr` 上选取 top-k 延迟，对 `V` 做 `torch.roll` 后的加权求和（训练 / 推理分支与官方实现一致）。

**关键超参：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `factor` | 1 | 控制 top-k ≈ `factor * log(L)` 的上界，越大保留的周期模式越多 |

### 3. `AutoformerEncoderLayer`

顺序为：`AutoCorrelation` 子层 → 残差 → `SeriesDecomp₁` → 两层 1×1 `Conv1d` FFN（带 GELU/ReLU）→ `SeriesDecomp₂`。

---

## `build_model` 与配置

```python
def build_model(model_config: dict[str, Any]) -> nn.Module
```

**`model_config["params"]` 可覆盖的默认值：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `d_model` | int | 128 | 隐藏维度 |
| `n_heads` | int | 8 | 多头数（须整除 `d_model`） |
| `e_layers` | int | 3 | 编码层数 |
| `d_ff` | int | 256 | FFN 中间通道 |
| `dropout` | float | 0.05 | Dropout |
| `activation` | str | gelu | gelu / relu / silu |
| `factor` | int | 1 | Auto-Correlation 的 top-k 规模因子 |
| `moving_avg` | int | 25 | 趋势滤波核大小；若大于 `seq_len` 会自动收缩为奇数且 ≤ seq_len |
| `head_dropout` | float | 0.0 | 预测头 Dropout |

---

## 训练 YAML 片段示例

```yaml
train:
  model:
    name: autoformer
    module_path: model_bench.models.autoformer
    family: window_seq
    build_fn: build_model
    output_dim: 3
    params:
      d_model: 128
      n_heads: 8
      e_layers: 3
      d_ff: 256
      dropout: 0.05
      activation: gelu
      factor: 1
      moving_avg: 25
      head_dropout: 0.0
```


---

## 文件结构

```
packages/model-bench/src/model_bench/models/autoformer/
├── __init__.py     # 导出 build_model
├── README.md       # 本文档
├── VENDOR.md       # 上游来源、MIT 署名与改动范围
└── wrapper.py      # MovingAverage1d, SeriesDecomp, AutoCorrelation,
                    #   AutoCorrelationLayer, AutoformerEncoderLayer,
                    #   AutoformerEncoder, AutoformerWindowModel, build_model
```

---



## 论文与引用

Wu, H., Xu, J., Wang, J., & Long, M. (2021). *Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting.* Advances in Neural Information Processing Systems (NeurIPS), 34.

**上游实现（MIT）：** [thuml/Autoformer](https://github.com/thuml/Autoformer)。Copyright (c) 2021 THUML @ Tsinghua University。详见 [VENDOR.md](VENDOR.md)。
