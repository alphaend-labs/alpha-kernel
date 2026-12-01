# Informer 模型文档

## 概述

依据 AAAI 2021 论文 *"Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting"* (Zhou et al.) 的模型结构自行重写，并适配 model-bench 的标准化输入/输出接口。

**代码来源：** 本仓代码由本仓开发者参考论文结构自行重写；文末所列仓库为参考实现。

**Informer主要核心创新：**

1. **ProbSparse self-attention** — 将标准 Transformer O(L²) 的自注意力复杂度降低为 O(L log L)，通过稀疏度度量 `M(q_i, K)` 筛选"活跃"query，懒惰 query 直接用 V 的均值替代
2. **Generative-style Decoder** — 通过 start-token 机制（已知序列尾部 + 零占位符）一次性生成完整预测序列，避免自回归误差累积

**model-bench 适配策略：**

- `pred_len` 锁定为 `output_dim`（即 horizon 个数 K），使每个 decoder 生成位置对应一个预测 horizon
- 输出改为逐位置标量投影 `Linear(d_model, 1)`，替代原来的 `Linear(d_model, K)` + mean-pool
- Encoder 使用 ProbSparse 和 Distilling。Decoder 使用带因果遮罩的完整自注意力

---

## 与原论文模型的对照

| 原论文组件 | 本实现 | 说明 |
|------|:--:|------|
| Value Embedding (Conv1d, kernel=3) | ✅ | 投影 F → d_model |
| Sinusoidal Positional Encoding | ✅ | 固定正弦编码 |
| Temporal Embedding (x_mark) | ⚠️ | 数据接口不提供时间戳，省略 |
| ProbSparse Self-Attention | ✅ | M = max−mean, top-u 选择 |
| Distilling (Conv1d+ELU+MaxPool) | ✅ | 逐层序列减半 |
| Encoder (e_layers + distilling) | ✅ | 最后一层不加 distilling |
| Start-token: label_len 已知 + pred_len 零占位符 | ✅ | 通过同一 Conv1d 嵌入 |
| Encoder/Decoder 独立 PE（分别从 0 开始） | ✅ | 与原论文一致 |
| Decoder: Masked ProbSparse + Cross-Attn + FFN | ⚠️ | Decoder 使用完整因果自注意力，保留 Cross-Attn、FFN 和 Pre-Norm |
| Causal Mask (上三角 -inf) | ✅ | 防止看到未来 |
| 输出投影 `Linear(d_model, c_out)` | ✅ | 逐位置投影 |
| 输出格式 `[B, pred_len, c_out]` | ⚠️ | 改为 `[B, K]`，pred_len=K，逐位置标量投影，不再 mean-pool |

**偏离说明：**

1. **Temporal Embedding 缺失** — model-bench 输入接口为 `[B, T, F]`，不传递时间戳信息（x_mark）。股票数据存在日历效应，但当前数据管线不提供该特征
2. **pred_len = output_dim** — decoder 生成位置数直接等于预测 horizon 数（K）。每个 decoder 位置通过 `Linear(d_model, 1)` 独立预测一个 horizon 的收益率，位置 0→label_1d, 位置 1→label_5d, 位置 2→label_10d。这替代了原论文 `pred_len` 为任意值的逐位置 K 维投影 + mean-pool 的方式，使每个生成位置具有明确的语义

---

## 数据输入/输出

### 输入

| 维度 | 符号 | 说明 |
|------|------|------|
| B | batch_size | 样本批次大小 |
| T | seq_len / lookback | 回看窗口长度（如 40 个交易日） |
| F | input_dim | 特征数量（Alpha158 = 158 个因子） |

形状：**`[B, T, F]`**，即 `(batch_size, lookback, num_features)` 的 float32 张量。

### 输出

| 维度 | 符号 | 说明 |
|------|------|------|
| B | batch_size | 同输入 batch |
| K | output_dim | 预测标签数（如 3 个 horizon：1d, 5d, 10d 未来收益率） |

形状：**`[B, K]`**，即 `(batch_size, num_labels)` 的 float32 张量。

---

## 模型结构

```
输入 [B, T, F]
      │
      ├──────────────────────────┐
      ▼                          ▼
┌──────────────┐   ┌──────────────────────────────┐
│ Encoder Path │   │       Decoder Path            │
└──────┬───────┘   └──────────────┬───────────────┘
       ▼                          ▼
┌──────────────────┐   ┌──────────────────────────────┐
│ Value Embedding  │   │  Start-token Construction     │
│ Conv1d(F→D)      │   │  dec_start = x[:,-Lt:,:]     │
│ [B,T,F] → [B,T,D]│   │  dec_ph = zeros(B,P,F)       │
└────────┬─────────┘   │  cat → [B, Lt+P, F]          │
         │             └──────────────┬───────────────┘
         ▼                            ▼
┌──────────────────┐   ┌──────────────────────────────┐
│ + Enc PE [0,T)   │   │  Value Embedding (shared)    │
│ sinusoidal       │   │  Conv1d(F→D)                 │
│ [B, T, D]        │   │  + Dec PE [0, Lt+P)          │
└────────┬─────────┘   │  [B, Lt+P, D]                │
         │             └──────────────┬───────────────┘
         ▼                            ▼
┌──────────────────┐   ┌──────────────────────────────┐
│ InformerEncoder  │   │  Causal Mask                 │
│                  │   │  triu(-inf), [Lt+P, Lt+P]    │
│ EncoderLayer 0   │   └──────────────┬───────────────┘
│ ProbSparse+FFN   │                  │
│      │           │                  ▼
│ DistilLayer 0    │   ┌──────────────────────────────────────┐
│ Conv1d+ELU+Pool  │   │         InformerDecoder              │
│ (序列减半)        │   │                                      │
│      │           │   │  DecoderLayer × d_layers             │
│ EncoderLayer 1   │   │  ┌────────────────────────────────┐  │
│      │           │   │  │ 1. Dense Causal Self-Attn      │  │
│ DistilLayer 1    │   │  │    + Pre-Norm + Residual       │  │
│ (序列再减半)      │   │  │                                │  │
│      │           │   │  │ 2. Cross-Attention             │  │
│ EncoderLayer 2   │   │  │    Q←decoder, K/V←encoder     │  │
│ (最后一层无dist)  │   │  │    + Pre-Norm + Residual       │  │
│                  │   │  │                                │  │
│ [B, L_enc, D]    │   │  │ 3. FFN (Linear→Act→Drop→Lin) │  │
└────────┬─────────┘   │  │    + Pre-Norm + Residual       │  │
         │             │  └────────────────────────────────┘  │
         └────cross───▶│  [B, Lt+P, D]                        │
                       └──────────────┬───────────────────────┘
                                      ▼
                       ┌──────────────────────────────┐
                       │  Per-position Projection     │
                       │  Linear(D, 1) on K positions │
                       │  [B, K, D] → [B, K, 1]       │
                       │  squeeze → [B, K]            │
                       │  位置 0→label_1d              │
                       │  位置 1→label_5d              │
                       │  位置 2→label_10d             │
                       └──────────────┬───────────────┘
                                      ▼
                                输出 [B, K]
```

---

## 组件详解

### 1. ProbSparseAttention — ProbSparse 自注意力

Informer 的核心创新。标准 self-attention 中，每个 query 与所有 key 计算内积，复杂度 O(L²)。ProbSparse 基于观察：少数 query 的注意力分布具有"尖锐"特征（信息量大），大多数 query 的注意力分布接近均匀（"懒惰"query）。

**稀疏度度量：**

```
M(q_i, K) = max_j(q_i · k_j / √d) − mean_j(q_i · k_j / √d)
```

- `M` 越大 → query 的注意力分布越"尖锐"，包含更多信息
- `M` 接近 0 → query 的注意力分布接近均匀（懒惰 query）

**计算流程：**

1. 训练时基于随机采样的 key 估计 M，评估时使用所有 key 计算 M
2. 选取 M 最大的 top-u 个 query（u = `factor · ln(L)`）
3. 仅对活跃 query 计算完整 attention（与所有 key 做点积 + softmax）
4. 懒惰 query 的输出直接用 V 的均值替代（相当于均匀加权）
5. 提供 `attn_mask` 时使用完整注意力，Decoder 的每个位置只关注遮罩允许的 key

**复杂度：** Encoder 训练时 O(L log L)，评估时完整稀疏度打分为 O(L²)。Decoder 的完整自注意力为 O(L²)

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `d_model` | int | 128 | 模型隐藏维度 |
| `n_heads` | int | 8 | 多头注意力头数 |
| `factor` | int | 5 | 采样/选择因子 c |
| `dropout` | float | 0.1 | Attention dropout |

---

### 2. CrossAttention — 标准多头交叉注意力

Decoder 中使用的标准 Multi-Head Cross-Attention。Query 来自 Decoder，Key/Value 来自 Encoder 输出。原论文中 cross-attention 使用标准 full attention（非 ProbSparse），本实现一致。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `d_model` | int | 128 | 模型隐藏维度 |
| `n_heads` | int | 8 | 多头注意力头数 |
| `dropout` | float | 0.1 | Attention dropout |

---

### 3. ConvDistilLayer — 序列蒸馏层

通过一维卷积 + 最大池化将序列长度减半，实现层次化特征提取。

```
Conv1d(kernel=3, padding=1) → ELU → MaxPool1d(kernel=3, stride=2, padding=1) → LayerNorm
```

- **输入：** `[B, L, D]`
- **输出：** `[B, ⌈L/2⌉, D]`

最后一层 EncoderLayer 之后不加 distilling。

---

### 4. InformerEncoderLayer — 编码器层

```
x → LayerNorm → ProbSparseAttention → Dropout → + x
  → LayerNorm → FFN(Linear→Act→Drop→Linear) → Dropout → + → output
```

Pre-Norm + 残差连接。FFN 中间维度为 `d_ff`。

| 参数 | 说明 |
|------|------|
| `d_model` | 隐藏维度 |
| `n_heads` | 注意力头数 |
| `d_ff` | FFN 中间层维度 |
| `dropout` | Dropout 概率 |
| `activation` | 激活函数 (gelu/relu/silu) |
| `factor` | ProbSparse 采样因子 |

---

### 5. InformerEncoder — 编码器堆叠

```
EncoderLayer_0 → DistilLayer_0 → EncoderLayer_1 → DistilLayer_1 → ... → EncoderLayer_{N-1}
```

---

### 6. InformerDecoderLayer — 解码器层

每个 layer 包含三个子层，全部采用 Pre-Norm + 残差连接：

```
1. Dense Causal Self-Attention:
   x → LayerNorm → attention with causal mask → Dropout → + x

2. Cross-Attention (Q←decoder, K/V←encoder):
   x → LayerNorm → CrossAttention(context=enc_output) → Dropout → + x

3. Feed-Forward Network:
   x → LayerNorm → Linear→Act→Drop→Linear → Dropout → + x
```

**Self-Attention 因果遮罩：** 上三角 -inf 矩阵，确保位置 i 只能关注位置 0..i。

**Cross-Attention：** Decoder 的每个位置直接访问 Encoder 输出的全部上下文。

| 参数 | 说明 |
|------|------|
| `d_model` | 隐藏维度 |
| `n_heads` | 注意力头数 |
| `d_ff` | FFN 中间层维度 |
| `dropout` | Dropout 概率 |
| `activation` | 激活函数 |
| `factor` | ProbSparse 采样因子 |

---

### 7. InformerDecoder — 解码器堆叠

将多个 `InformerDecoderLayer` 顺序堆叠。原论文中 Decoder 仅使用 1 层（`d_layers=1`）。

---

### 8. InformerModel — 完整模型

封装完整的 Informer pipeline。

**Start-token 机制：**

Decoder 接收拼接输入序列：

```
dec_input = [x_known, x_placeholder]

x_known:       输入 X 的最后 label_len 个时间步（真实特征值）
x_placeholder: K 个全零向量（每个对应一个预测 horizon）
```

两者通过同一 `Conv1d` 嵌入，加上各自独立的 Sinusoidal Positional Encoding（均从 0 开始，与原论文一致）。模型通过 causal mask 防止未来泄露，一次性生成 K 个位置的预测，每个位置独立预测一个 horizon 的收益率。

**输出投影：**

Decoder 输出的最后 K 个位置（K = `output_dim`，即 horizon 个数），逐位置应用 `Linear(d_model, 1)` 投影为标量。每个位置独立预测一个 horizon 的收益率：位置 0 → label_1d，位置 1 → label_5d，位置 2 → label_10d（以 K=3 为例）。这对应原论文的 `self.projection`，但将 `Linear(d_model, c_out)` 改为 `Linear(d_model, 1)` 以匹配逐 horizon 独立预测的语义。

**完整参数：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `seq_len` | int | — | 输入序列长度（lookback 窗口） |
| `input_dim` | int | — | 输入特征数（Alpha158 = 158） |
| `output_dim` | int | — | 输出标签数（horizon 数），同时也是 decoder 预测位置数 |
| `d_model` | int | 128 | 模型隐藏维度 |
| `n_heads` | int | 8 | 多头注意力头数（需整除 d_model） |
| `e_layers` | int | 3 | 编码器层数 |
| `d_layers` | int | 1 | 解码器层数 |
| `d_ff` | int | 256 | FFN 中间层维度 |
| `dropout` | float | 0.05 | Attention/FFN dropout |
| `activation` | str | "gelu" | 激活函数 (gelu/relu/silu) |
| `factor` | int | 5 | ProbSparse 采样因子 |
| `distil` | bool | True | 是否启用 Encoder 序列蒸馏 |
| `label_len` | int | seq_len//2 | Start-token 已知序列长度 |

---

## 前向传播流程

```
1. Encoder Embedding:
   x[B,T,F] → Conv1d → [B,T,D] + Enc PE[0,T) → enc_emb

2. Encoder:
   enc_emb → EncoderLayer₀ → DistilLayer₀ → EncoderLayer₁ → DistilLayer₁
           → EncoderLayer₂ → enc_output[B, L_enc, D]

3. Decoder Input (start-token):
   x[:,-label_len:,:] → dec_start[B, label_len, F]
   zeros[B, K, F] → dec_placeholder         （K = output_dim）
   cat → dec_input[B, label_len+K, F]

4. Decoder Embedding:
   dec_input → Conv1d → [B, Lt+K, D] + Dec PE[0, Lt+K) → dec_emb

5. Causal Mask:
   triu(-inf) → mask[Lt+K, Lt+K]

6. Decoder:
   dec_emb → DecoderLayer(self-attn masked, cross-attn with enc_output)
          → dec_output[B, Lt+K, D]

7. Output Projection:
   dec_output[:, -K:, :] → [B, K, D]
   Linear(D, 1) per position → [B, K, 1]
   squeeze(-1) → [B, K]
   位置 0 → label_1d_pred, 位置 1 → label_5d_pred, 位置 2 → label_10d_pred
```

**PE 生成与使用：**

```python
# Encoder PE: self.enc_pos_encoding  [1, seq_len, d_model]     → 位置 0..seq_len-1
# Decoder PE: self.dec_pos_encoding  [1, label_len+K, d_model]  → 位置 0..Lt+K-1
# 两者独立、均从 0 开始，与原论文一致（K = output_dim）
```


## 配置示例

```yaml
train:
  model:
    name: informer
    module_path: model_bench.models.informer
    family: window_seq
    build_fn: build_model
    input_key: X
    target_key: y
    output_dim: 3        # K 个 horizon；同时决定 decoder 预测位置数
    task_type: regression
    params:
      d_model: 128
      n_heads: 8
      e_layers: 3
      d_layers: 1        # Decoder 层数
      d_ff: 256
      dropout: 0.05
      activation: gelu
      factor: 5
      distil: true
      label_len: null     # null → 自动取 seq_len // 2 = 20

dataset:
  lookback: 40
  drop_nan_window: true
```

> **参数计算：** `label_len` 为 null 时自动设为 `seq_len // 2 = 20`。Decoder 输入总长 = `20 + K = 23`（K = output_dim = 3）。3 个 decoder 预测位置各通过 `Linear(128, 1)` 独立输出一个 horizon 的预测值，直接得到 `[B, 3]`。

---

## 文件结构

```
packages/model-bench/src/model_bench/models/informer/
├── __init__.py     # 导出 build_model
├── wrapper.py      # 完整模型实现
│                   #   - ProbSparseAttention (mask支持)
│                   #   - CrossAttention
│                   #   - ConvDistilLayer
│                   #   - InformerEncoderLayer / InformerEncoder
│                   #   - InformerDecoderLayer / InformerDecoder
│                   #   - InformerModel
│                   #   - build_model (model-bench 入口)
└── README.md       # 本文档
```

---

## 实现参考

- Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H., Zhang, W. (2021). *Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting.* AAAI 2021.
- 参考实现：[zhouhaoyi/Informer2020](https://github.com/zhouhaoyi/Informer2020)
- [论文](https://arxiv.org/abs/2012.07436)
