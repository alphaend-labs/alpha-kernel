"""Autoformer-style model for window-based forecasting.

AutoCorrelation and the series-decomposition encoder are adapted from
thuml/Autoformer (NeurIPS 2021). See VENDOR.md in this directory.

Copyright (c) 2021 THUML @ Tsinghua University
https://github.com/thuml/Autoformer
License: MIT

The window embedding, temporal mean pooling, and prediction head adapt that
encoder to the model-bench contract.

Input:  [B, T, F]  (batch, lookback, features)
Output: [B, K]     (batch, num_labels)
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

AUTOFORMER_DEFAULTS: dict[str, Any] = {
    "d_model": 128,
    "n_heads": 8,
    "e_layers": 3,
    "d_ff": 256,
    "dropout": 0.05,
    "activation": "gelu",
    "factor": 1,
    "moving_avg": 25,
    "head_dropout": 0.0,
}


def _build_activation(name: str) -> nn.Module:
    key = str(name).strip().lower()
    if key == "gelu":
        return nn.GELU()
    if key == "relu":
        return nn.ReLU()
    if key == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation={name!r}, expected gelu/relu/silu.")


def _sinusoidal_position_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    """固定正弦位置编码 [1, seq_len, d_model]（与 Informer wrapper 一致）。"""
    position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(1, seq_len, d_model)
    pe[0, :, 0::2] = torch.sin(position * div_term)
    pe[0, :, 1::2] = torch.cos(position * div_term)
    return pe


# ---------------------------------------------------------------------------
# Series decomposition（序列分解：趋势 + 季节性）
# Derived from thuml/Autoformer layers/Autoformer_EncDec.py
# (moving_avg / series_decomp).
# Copyright (c) 2021 THUML @ Tsinghua University. License: MIT.
# See VENDOR.md.
# ---------------------------------------------------------------------------


class MovingAverage1d(nn.Module):
    """沿时间维做移动平均以提取趋势分量（对齐官方 moving_avg 块）。"""

    def __init__(self, kernel_size: int, stride: int = 1) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.avg = nn.AvgPool1d(kernel_size=self.kernel_size, stride=self.stride, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D] — 在两端复制填充，保持池化后长度与 L 一致
        pad = (self.kernel_size - 1) // 2
        front = x[:, 0:1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, pad, 1)
        x_pad = torch.cat([front, x, end], dim=1)
        return self.avg(x_pad.transpose(1, 2)).transpose(1, 2)


class SeriesDecomp(nn.Module):
    """seasonal = x - trend，trend 由移动平均得到。"""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.moving_avg = MovingAverage1d(kernel_size, stride=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


# ---------------------------------------------------------------------------
# Auto-Correlation（基于周期的时延聚合）
# Derived from thuml/Autoformer layers/AutoCorrelation.py.
# Copyright (c) 2021 THUML @ Tsinghua University. License: MIT.
# See VENDOR.md.
# ---------------------------------------------------------------------------


class AutoCorrelation(nn.Module):
    """Auto-Correlation：频域发现周期依赖 + 时延聚合替代标准 self-attention。"""

    def __init__(
        self,
        mask_flag: bool = False,
        factor: int = 1,
        attention_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.factor = int(factor)
        self.mask_flag = bool(mask_flag)
        self.dropout = nn.Dropout(float(attention_dropout))

    @staticmethod
    def _top_k(length: int, factor: int) -> int:
        k = int(factor * max(math.log(max(length, 1)), 1e-6))
        return max(1, min(k, length))

    def time_delay_agg_training(self, values: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
        """训练阶段：按相关强度选 top-k 时延，对 V 做加权平移叠加。"""
        head = values.shape[1]
        channel = values.shape[2]
        length = values.shape[3]
        top_k = self._top_k(length, self.factor)

        mean_value = torch.mean(torch.mean(corr, dim=1), dim=1)  # [B, L]
        _, index = torch.topk(torch.mean(mean_value, dim=0), top_k, dim=-1)

        weights = torch.stack([mean_value[:, int(index[i])] for i in range(top_k)], dim=-1)
        tmp_corr = torch.softmax(weights, dim=-1)

        tmp_values = values
        delays_agg = torch.zeros_like(values, dtype=torch.float32)
        for i in range(top_k):
            lag = int(index[i])
            pattern = torch.roll(tmp_values, -lag, dims=-1)
            w = tmp_corr[:, i].view(-1, 1, 1, 1).expand(-1, head, channel, length)
            delays_agg = delays_agg + pattern * w
        return delays_agg

    def time_delay_agg_inference(self, values: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
        """推理阶段：与官方一致，用 gather 处理边界。"""
        batch = values.shape[0]
        head = values.shape[1]
        channel = values.shape[2]
        length = values.shape[3]
        top_k = self._top_k(length, self.factor)

        init_index = (
            torch.arange(length, device=values.device, dtype=torch.long)
            .view(1, 1, 1, -1)
            .expand(batch, head, channel, -1)
        )

        mean_value = torch.mean(torch.mean(corr, dim=1), dim=1)
        weights, delay = torch.topk(mean_value, top_k, dim=-1)
        tmp_corr = torch.softmax(weights, dim=-1)

        tmp_values = values.repeat(1, 1, 1, 2)
        delays_agg = torch.zeros_like(values, dtype=torch.float32)
        for i in range(top_k):
            tmp_delay = init_index + delay[:, i].view(batch, 1, 1, 1).expand(
                batch, head, channel, length
            )
            pattern = torch.gather(tmp_values, dim=-1, index=tmp_delay)
            w = tmp_corr[:, i].view(-1, 1, 1, 1).expand(-1, head, channel, length)
            delays_agg = delays_agg + pattern * w
        return delays_agg

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # queries/keys/values: [B, L, H, E]
        B, L, H, E = queries.shape
        _, S, _, _ = values.shape
        in_dtype = queries.dtype

        if L > S:
            zeros = torch.zeros(B, L - S, H, E, device=queries.device, dtype=queries.dtype)
            values = torch.cat([values, zeros], dim=1)
            keys = torch.cat([keys, zeros], dim=1)
        else:
            values = values[:, :L, :, :]
            keys = keys[:, :L, :, :]

        # 频域相关必须在 float32 上计算：AMP 下 half 时 cuFFT 要求长度为 2 的幂，
        # 而 model-bench 的 lookback（如 40）通常不是 2 的幂，否则会 RuntimeError。
        q_perm = queries.permute(0, 2, 3, 1).contiguous().float()
        k_perm = keys.permute(0, 2, 3, 1).contiguous().float()
        q_fft = torch.fft.rfft(q_perm, dim=-1)
        k_fft = torch.fft.rfft(k_perm, dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, n=L, dim=-1)

        v_perm = values.permute(0, 2, 3, 1).contiguous().float()
        if self.training:
            agg = self.time_delay_agg_training(v_perm, corr)
        else:
            agg = self.time_delay_agg_inference(v_perm, corr)
        out = agg.permute(0, 3, 1, 2).contiguous().to(dtype=in_dtype)

        if self.mask_flag and attn_mask is not None:
            pass

        out = self.dropout(out)
        return out, corr


class AutoCorrelationLayer(nn.Module):
    """多头 Auto-Correlation + 输出投影。"""

    def __init__(
        self,
        correlation: AutoCorrelation,
        d_model: int,
        n_heads: int,
        d_keys: int | None = None,
        d_values: int | None = None,
    ) -> None:
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.inner_correlation = correlation
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = int(n_heads)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        q = self.query_projection(queries).view(B, L, H, -1)
        k = self.key_projection(keys).view(B, S, H, -1)
        v = self.value_projection(values).view(B, S, H, -1)

        out, attn = self.inner_correlation(q, k, v, attn_mask)
        out = out.reshape(B, L, -1)
        return self.out_projection(out), attn


class AutoformerEncoderLayer(nn.Module):
    """Autoformer 编码层：Auto-Correlation → 分解 → FFN → 再分解。

    Control flow follows thuml/Autoformer ``EncoderLayer``
    (Copyright (c) 2021 THUML @ Tsinghua University, MIT). See VENDOR.md.
    """

    def __init__(
        self,
        attention: AutoCorrelationLayer,
        d_model: int,
        d_ff: int,
        moving_avg_kernel: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.attention = attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1, bias=False)
        self.decomp1 = SeriesDecomp(moving_avg_kernel)
        self.decomp2 = SeriesDecomp(moving_avg_kernel)
        self.dropout = nn.Dropout(float(dropout))
        self.act = F.relu if str(activation).lower() == "relu" else F.gelu

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        new_x, attn = self.attention(x, x, x, attn_mask)
        x = x + self.dropout(new_x)
        x, _ = self.decomp1(x)

        y = x
        y = self.dropout(self.act(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        res, _ = self.decomp2(x + y)
        return res, attn


class AutoformerEncoder(nn.Module):
    """堆叠若干 AutoformerEncoderLayer，末端 LayerNorm。"""

    def __init__(self, layers: list[AutoformerEncoderLayer], norm: nn.Module | None = None) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            x, _ = layer(x, attn_mask=attn_mask)
        if self.norm is not None:
            x = self.norm(x)
        return x


# ---------------------------------------------------------------------------
# model-bench 入口模型
# ---------------------------------------------------------------------------


class AutoformerWindowModel(nn.Module):
    """多变量窗口 [B,T,F] → Autoformer 编码器 → 时间维均值池化 → [B,K]。"""

    def __init__(
        self,
        seq_len: int,
        input_dim: int,
        output_dim: int,
        d_model: int = 128,
        n_heads: int = 8,
        e_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.05,
        activation: str = "gelu",
        factor: int = 1,
        moving_avg_kernel: int = 25,
        head_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if seq_len <= 0 or input_dim <= 0 or output_dim <= 0:
            raise ValueError("seq_len, input_dim, and output_dim must all be positive.")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        self.seq_len = int(seq_len)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.d_model = int(d_model)

        # 多变量嵌入：与 Informer wrapper 一致
        self.value_embed = nn.Conv1d(self.input_dim, int(d_model), kernel_size=3, padding=1)
        self.register_buffer(
            "pos_encoding",
            _sinusoidal_position_encoding(self.seq_len, int(d_model)),
            persistent=False,
        )

        ma_k = min(int(moving_avg_kernel), max(self.seq_len, 3))
        if ma_k % 2 == 0:
            ma_k = max(3, ma_k - 1)

        enc_layers: list[AutoformerEncoderLayer] = []
        for _ in range(int(e_layers)):
            inner = AutoCorrelation(
                mask_flag=False,
                factor=int(factor),
                attention_dropout=float(dropout),
            )
            attn = AutoCorrelationLayer(inner, d_model=int(d_model), n_heads=int(n_heads))
            enc_layers.append(
                AutoformerEncoderLayer(
                    attention=attn,
                    d_model=int(d_model),
                    d_ff=int(d_ff),
                    moving_avg_kernel=ma_k,
                    dropout=float(dropout),
                    activation=str(activation),
                )
            )
        self.encoder = AutoformerEncoder(enc_layers, norm=nn.LayerNorm(int(d_model)))

        self.head = nn.Sequential(
            nn.Linear(int(d_model), int(d_model)),
            _build_activation(activation),
            nn.Dropout(float(head_dropout)),
            nn.Linear(int(d_model), self.output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"AutoformerWindowModel expects [B, T, F], got shape={tuple(x.shape)}")
        if x.shape[1] != self.seq_len:
            raise ValueError(
                f"AutoformerWindowModel expects seq_len={self.seq_len}, got {int(x.shape[1])}"
            )
        if x.shape[2] != self.input_dim:
            raise ValueError(
                f"AutoformerWindowModel expects input_dim={self.input_dim}, got {int(x.shape[2])}"
            )

        h = self.value_embed(x.transpose(1, 2)).transpose(1, 2)
        h = h + self.pos_encoding[:, : h.shape[1], :]
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        return self.head(pooled)


def build_model(model_config: dict[str, Any]) -> nn.Module:
    """构建 model-bench 兼容的 Autoformer 风格模型。"""
    params = dict(AUTOFORMER_DEFAULTS)
    params.update(model_config.get("params", {}))

    ma_raw = int(params["moving_avg"])
    seq_len = int(model_config["seq_len"])
    ma_kernel = min(ma_raw, max(seq_len, 3))
    if ma_kernel % 2 == 0:
        ma_kernel = max(3, ma_kernel - 1)

    return AutoformerWindowModel(
        seq_len=seq_len,
        input_dim=int(model_config["input_dim"]),
        output_dim=int(model_config["output_dim"]),
        d_model=int(params["d_model"]),
        n_heads=int(params["n_heads"]),
        e_layers=int(params["e_layers"]),
        d_ff=int(params["d_ff"]),
        dropout=float(params["dropout"]),
        activation=str(params["activation"]),
        factor=int(params["factor"]),
        moving_avg_kernel=ma_kernel,
        head_dropout=float(params["head_dropout"]),
    )
