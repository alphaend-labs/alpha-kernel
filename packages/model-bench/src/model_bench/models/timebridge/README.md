# TimeBridge 模型文档

## 概述

依据 ICLR 2025 论文 *"TimeBridge: Non-Stationarity Matters for Long-term Time Series Forecasting"* (Liu et al.) 的模型结构自行重写，并适配 model-bench 的标准化输入/输出接口。

**代码来源：** 本仓代码由本仓开发者参考论文结构自行重写；文末所列仓库为参考实现。

**TimeBridge 核心创新：**

非平稳性（Non-Stationarity）在时间序列预测中具有**双重效应**：

| 时间尺度 | 非平稳性的影响 | 处理策略 |
|----------|--------------|----------|
| **短期** | 导致伪回归（spurious regression），模型学到虚假的局部相关性 | **消除**非平稳性 |
| **长期** | 揭示变量间的协整关系（cointegration），即多个非平稳序列之间的长期均衡 | **保留**非平稳性 |

基于此洞察，TimeBridge 设计了两套互补的注意力机制：

1. **Integrated Attention (IA)** — 对每只股票/因子的 patch 序列做去趋势处理后，用平稳化 Q/K 计算注意力权重，再作用到原始 V 上。消除短期伪回归，捕获稳定的局部时序依赖。
2. **Cointegrated Attention (CA)** — 不做去趋势，直接在不同因子之间做跨变量注意力。保留非平稳性以发现长期协整关系。

**model-bench 适配策略：**

- 将 F 个因子视为 "variates"（多变量），T 个时间步通过 patch embedding 转为 N 个 patch token，并叠加可学习的因子嵌入（`variate_embedding`）与时间 patch 位置编码（`patch_pos_embedding`）
- Integrated Attention 沿每个因子的 patch 维度（N）独立执行：`[B*F, N, D]` 时序注意力
- Patch Downsample 渐进减少 patch 数量，使每个 patch 聚合更长期的上下文
- Cointegrated Attention 沿因子维度（F）执行：`[B*N', F, D]` 跨因子注意力，不做去趋势
- 注意力池化（Attention Pooling）聚合变量和 patch 维度 + MLP Head 输出 `[B, K]`

---

## 与原论文模型的对照

| 原论文组件 | 本实现 | 说明 |
|------|:--:|------|
| Patch Embedding（非重叠分块 + 位置/因子嵌入） | ✅ | unfold + Linear(patch_len, d_model) + `variate_embedding` + `patch_pos_embedding` |
| Moving-Average Detrend（移动平均去趋势） | ✅ | 冻结权重 Conv1d，对称 padding，保序列长度 |
| Integrated Attention（Q/K 去趋势，V 原始） | ✅ | 逐因子独立执行，标准 MHA |
| IA + FFN Block（Pre-Norm 残差） | ✅ | LayerNorm → IA → Dropout → +residual → LayerNorm → FFN → Dropout → +residual |
| Patch Downsampling（线性重采样降采样） | ✅ | 沿 patch 维 Linear(input_n, target_n) + 残差通道投影 → LayerNorm |
| Cointegrated Attention（跨因子，无去趋势） | ✅ | 逐时间位置执行，标准 MHA |
| CA + FFN Block（Pre-Norm 残差） | ✅ | LayerNorm → CA → Dropout → +residual → LayerNorm → FFN → Dropout → +residual |
| 多层 TimeBridge Block（IA→DS→CA） | ✅ | 可配置 e_layers，渐进降采样 |
| 预测头（Flatten + Linear） | ✅ | Attention Pooling(F×N') + MLP Head |
| 输出格式 `[B, C, O]` | ⚠️ | 改为 `[B, K]`，注意力池化替代逐变量输出 |

**偏离说明：**

1. **输出格式 `[B, K]`** — 原论文输出 `[B, C, O]`（每变量独立预测），model-bench 需要统一的多因子预测向量。通过可学习的注意力池化（Attention Pooling）聚合 F 个因子和 N' 个 patch 的信息，再经 MLP Head 输出，让模型自适应决定各因子/时间位置的权重
2. **Patch 数较少与嵌入区分** — model-bench 默认 lookback=40，patch_len=4 产生 10 个 patch；在 `PatchDownsample` 中采用沿 patch 维的线性重采样（`Linear(input_n, target_n)`，无整除限制）以保留如 `10 -> 5 -> 2` 的渐进降采样层次，并在 `patch_embed` 后叠加 `variate_embedding` 与 `patch_pos_embedding` 区分不同因子通道与时间块位置

---

## 数据输入/输出

### 输入

| 维度 | 符号 | 说明 |
|------|------|------|
| B | batch_size | 样本批次大小 |
| T | seq_len / lookback | 回看窗口长度（如 40 个交易日） |
| F | input_dim | 特征/因子数量（Alpha158 = 158 个因子） |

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
      ▼
┌──────────────────────────┐
│  Transpose: [B, F, T]    │
│  unfold(patch_len):      │
│  [B, F, N, patch_len]    │  N = T / patch_len
└────────────┬─────────────┘
             ▼
┌───────────────────────────────────────┐
│  Patch Embedding + Embeddings         │
│  Linear(patch_len, D)                 │
│  + variate_embedding [1, F, 1, D]     │
│  + patch_pos_embedding [1, 1, N, D]   │
│  [B, F, N, D]                         │
└──────────────────┬────────────────────┘
             ▼
┌──────────────────────────┐
│  Reshape: [B*F, N, D]    │  合并 B 和 F 维度，逐因子独立处理
└────────────┬─────────────┘
             │
             ▼   ═══════════ TimeBridge Block × e_layers ═══════════
┌──────────────────────────────────────────────────────────────────┐
│                                                                  │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  1. Integrated Attention + FFN                              │ │
│  │     ┌───────────┐                                           │ │
│  │     │ MovingAvg │ → trend                                   │ │
│  │     │ Detrend   │   P' = P − trend (stationary)            │ │
│  │     └───────────┘                                           │ │
│  │     Q, K ← P' (stable)    V ← P (original, non-stationary) │ │
│  │     Attention(Q, K, V) + FFN → [B*F, N, D]                  │ │
│  └────────────────────────┬────────────────────────────────────┘ │
│                           ▼                                      │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  2. Patch Downsampling                                      │ │
│  │     [B*F, N, D] → Linear(N, N') along patch axis → base     │ │
│  │     LayerNorm(base + Dropout(Linear(D, D)(base)))           │ │
│  └────────────────────────┬────────────────────────────────────┘ │
│                           ▼                                      │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  3. Cointegrated Attention + FFN                             │ │
│  │     Reshape: [B*F, N', D] → [B, F, N', D]                  │ │
│  │            → [B*N', F, D]                                    │ │
│  │     Attention(Q←F, K←F, V←F)  [no detrend, cross-variate]  │ │
│  │     Reshape back: [B*F, N', D]                               │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                                                                  │
│  (虚线：下一个 Block 输入 N' 个 patch，继续 IA→DS→CA)            │
└──────────────────────────────────────────────────────────────────┘
             │
             ▼
┌──────────────────────────┐
│  Attention Pooling       │
│  [B*F, N_final, D]       │
│  → reshape [B, F*N_f, D] │
│  → pool_query(x) → scores │
│  → softmax → attn         │
│  → sum(attn * x) → [B, D] │
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│  MLP Head                │
│  Linear(D, D) → Act      │
│  → Dropout → Linear(D, K)│
│  [B, K]                  │
└──────────────────────────┘

输出 [B, K]
```

---

## 组件详解

### 1. MovingAvg1D — 移动平均去趋势

一维移动平均滤波器，用于 Integrated Attention 中的 patch 去趋势。

```
Conv1d(kernel=ma_kernel_size, padding=(kernel//2), padding_mode='replicate', groups=in_channels, bias=False)
```

- 卷积核权重固定为 `1/kernel_size`，`requires_grad=False`
- 对称 padding 保证输出长度等于输入长度
- `padding_mode='replicate'` 边界延拓

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `kernel_size` | int | 3 | 移动平均窗口大小 |

---

### 2. IntegratedAttention — 平稳化时序自注意力

逐因子（per-variate）的时序自注意力，核心是**用去趋势（平稳）的 Q/K 计算注意力权重，作用到原始 V 上**。

**动机：** 当两个因子都在上涨（共享趋势），标准 self-attention 会错误地赋给它们高注意力权重。去趋势后，只有真正相关的局部波动产生高注意力。

**计算流程：**

```
1. trend = MovingAvg1D(x)           # 计算沿 patch 维度的移动平均
2. stationary = x - trend           # 去趋势 → 平稳化序列
3. Q = W_q(stationary)              # Q 来自平稳序列
4. K = W_k(stationary)              # K 来自平稳序列
5. V = W_v(x)                       # V 来自原始（非平稳）序列
6. attn = softmax(Q·K^T / √d_k)     # 平稳注意力图 × 原始值
7. out = attn · V
8. out = LayerNorm(x + Dropout(out_proj(out)))
```

**关键：不需要去归一化（denormalization）步骤。** 因为 V 保留了原始的非平稳信息，注意力权重只决定"关注哪里"，不改变值的分布。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `d_model` | int | 128 | 模型隐藏维度 |
| `n_heads` | int | 8 | 多头注意力头数 |
| `dropout` | float | 0.1 | Attention dropout |
| `ma_kernel_size` | int | 3 | 去趋势移动平均核大小 |

---

### 3. CointegratedAttention — 保留非平稳性的跨因子注意力

跨因子（cross-variate）注意力，**不做任何去趋势处理**。

**动机：** 在截面维度（不同因子间），非平稳性是信息而非噪声。两个非平稳的因子序列可能存在协整关系——它们的某个线性组合是平稳的，这反映了因子间的长期均衡关系（如估值类因子和动量类因子的此消彼长）。

**计算流程：**

```
1. Q = W_q(x)                       # 来自原始（非平稳）序列
2. K = W_k(x)                       # 同上
3. V = W_v(x)                       # 同上
4. attn = softmax(Q·K^T / √d_k)     # 标准注意力，保留全部分布信息
5. out = attn · V
6. out = LayerNorm(x + Dropout(out_proj(out)))
```

在具体实现中，输入维度为 `[B*N', F, D]`——每个时间位置独立执行跨 F 个因子的注意力。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `d_model` | int | 128 | 模型隐藏维度 |
| `n_heads` | int | 8 | 多头注意力头数 |
| `dropout` | float | 0.1 | Attention dropout |

---

### 4. PatchDownsample — Patch 降采样

通过沿 patch 维度的线性重采样与残差通道投影减少 patch 数量，使每个下游 patch 聚合更长期的上下文信息。

```
x [B*F, N, D] → transpose → [B*F, D, N]
              → patch_proj: Linear(N, N') → transpose → base [B*F, N', D]
              → LayerNorm(base + Dropout(channel_proj(base)))
```

- 直接在时间 patch 维做 `N → N'` 线性映射，不要求 `N` 被 `N'` 整除（如 `10 → 5 → 2`）
- `channel_proj` + 残差连接增强降采样后的特征通道映射与表征变换能力

| 参数 | 类型 | 说明 |
|------|------|------|
| `d_model` | int | 模型隐藏维度 |
| `input_n` | int | 降采样前的 patch 数 |
| `target_n` | int | 降采样后的 patch 数 |
| `dropout` | float | Dropout 概率 |

---

### 5. FeedForward — 标准 FFN

与 Informer 一致的 Pre-Norm 残差 FFN：

```
x → LayerNorm → Linear(D, d_ff) → Activation → Dropout → Linear(d_ff, D) → Dropout → +x → output
```

---

### 6. TimeBridgeBlock — 完整 Block

一个 TimeBridge Block 包含三个子模块：

```
IABlock(IntegratedAttention + FFN) → PatchDownsample → CABlock(CointegratedAttention + FFN)
```

- **IABlock** 处理 `[B*F, N, D]` — 逐因子时序建模
- **PatchDownsample** 将 `N` 降为 `N'` — 聚合长期信息
- **CABlock** 处理 `[B*N', F, D]` — 跨因子协整建模

多个 Block 堆叠形成层次化表示：浅层 Block 关注短期的局部因子内模式，深层 Block（经过多次降采样后）关注长期的跨因子协整关系。

---

### 7. TimeBridgeModel — 完整模型

封装完整的 TimeBridge pipeline。

**有效层数自适应：** `e_layers` 是请求的 Block 数量，实际构建的 Block 数取决于 patch 能否继续降采样。每层按 `downsample_ratio` 缩小 patch 数；当 patch 数已降至 1 时自动停止添加 Block。可通过模型属性 `_effective_layers` 查看实际构建的层数。

**完整参数：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `seq_len` | int | — | 输入序列长度（lookback 窗口） |
| `input_dim` | int | — | 输入特征数（Alpha158 = 158） |
| `output_dim` | int | — | 输出标签数（horizon 数，如 3） |
| `d_model` | int | 128 | 模型隐藏维度 |
| `n_heads` | int | 8 | 多头注意力头数（需整除 d_model） |
| `e_layers` | int | 2 | 期望的 TimeBridge Block 层数（实际可能更少） |
| `d_ff` | int | 256 | FFN 中间层维度 |
| `dropout` | float | 0.1 | Attention/FFN dropout |
| `activation` | str | "gelu" | 激活函数 (gelu/relu/silu) |
| `patch_len` | int | 4 | Patch 长度（需整除 seq_len），决定 N = seq_len/patch_len |
| `downsample_ratio` | float | 0.5 | Patch 降采样比例因子 |
| `ma_kernel_size` | int | 3 | Integrated Attention 去趋势移动平均核大小 |

---

## 前向传播流程

```
1. Patch Embedding & Embeddings:
   x [B, T, F] → transpose → [B, F, T]
   → unfold(patch_len) → [B, F, N, patch_len]
   → Linear(patch_len, D) → [B, F, N, D]
   + variate_embedding [1, F, 1, D] + patch_pos_embedding [1, 1, N, D]
   → reshape → [B*F, N, D]

2. For each TimeBridgeBlock:
   a) Integrated Attention:
      trend = MovingAvg1D([B*F, N, D])
      stationary = input − trend
      Q/K ← W_qk(stationary), V ← W_v(input)
      [B*F, N, D] → IA → + FFN → [B*F, N, D]

   b) Patch Downsampling:
      [B*F, N, D] → patch_proj(transpose(1, 2)) → base [B*F, N', D]
      → LayerNorm(base + Dropout(channel_proj(base))) → [B*F, N', D]

   c) Cointegrated Attention:
      [B*F, N', D] → reshape → [B, F, N', D]
      → transpose → [B, N', F, D]
      → reshape → [B*N', F, D]
      → CA (cross-variate, NO detrend) + FFN → [B*N', F, D]
      → reshape → [B, N', F, D]
      → transpose → [B, F, N', D]
      → reshape → [B*F, N', D]

3. Attention Pooling:
   [B*F, N_final, D] → reshape → [B, F, N_final, D]
   → flatten variates & patches → [B, F*N_final, D]
   → scores = pool_query(x) → [B, F*N_final, 1]
   → attn = softmax(scores, dim=-1)
   → x = sum(attn * x) → [B, D]

4. Output Head:
   [B, D] → Linear(D, D) → GELU → Dropout → Linear(D, K) → [B, K]
```

---

## 配置示例

```yaml
train:
  model:
    name: timebridge
    module_path: model_bench.models.timebridge
    family: window_seq
    build_fn: build_model
    input_key: X
    target_key: y
    output_dim: 3              # K 个 horizon
    task_type: regression
    params:
      d_model: 128
      n_heads: 8
      e_layers: 2              # 期望 2 个 TimeBridge Block
      d_ff: 256
      dropout: 0.1
      activation: gelu
      patch_len: 4             # patch 长度（40/4=10 patches）
      downsample_ratio: 0.5    # 每层 patch 数减半
      ma_kernel_size: 3        # 去趋势移动平均窗口

dataset:
  lookback: 40
  drop_nan_window: true
```

> **参数计算（seq_len=40, patch_len=4）：** 初始 N = 40/4 = 10 个 patch。2 个 Block 后：10 → 5 → 2 个 patch（实际构建 2 层）。每个 patch 原始长度 4 天。

**不同 lookback / patch_len 组合示例：**

| seq_len | patch_len | 初始 N | Block 1 后 | Block 2 后 | 实际层数 |
|---------|-----------|--------|-----------|-----------|:-------:|
| 40 | 4 | 10 | 5 | 2 | 2 |
| 40 | 5 | 8 | 4 | 2 | 2 |
| 40 | 8 | 5 | 2 | 1 | 2 |
| 40 | 10 | 4 | 2 | 1 | 2 |
| 60 | 4 | 15 | 7 | 3 | 2 |
| 60 | 6 | 10 | 5 | 2 | 2 |

---

## 文件结构

```
packages/model-bench/src/model_bench/models/timebridge/
├── __init__.py     # 导出 build_model
├── wrapper.py      # 完整模型实现
│                   #   - MovingAvg1D (冻结权重的移动平均去趋势)
│                   #   - IntegratedAttention (Q/K 去趋势，V 原始)
│                   #   - CointegratedAttention (跨因子，无去趋势)
│                   #   - FeedForward (Pre-Norm 残差 FFN)
│                   #   - PatchDownsample (线性重采样降采样)
│                   #   - IABlock / CABlock (注意力 + FFN 组合块)
│                   #   - TimeBridgeBlock (IA → DS → CA 完整块)
│                   #   - TimeBridgeModel (完整模型)
│                   #   - build_model (model-bench 入口)
└── README.md       # 本文档
```

---

## 实现参考

- Liu, P., Wu, B., Hu, Y., Li, N., Dai, T., Bao, J., Xia, S. (2025). *TimeBridge: Non-Stationarity Matters for Long-term Time Series Forecasting.* ICLR 2025.
- [论文](https://arxiv.org/abs/2410.04442)
- 参考实现：[Hank0626/TimeBridge](https://github.com/Hank0626/TimeBridge)
