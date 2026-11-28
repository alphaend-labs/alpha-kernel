"""FEDformer-style model for window-based forecasting.

This wrapper adapts FEDformer ideas to model-bench's window_seq contract:
- Input:  [B, T, F]
- Output: [B, K]

Design highlights:
- Series decomposition (trend + seasonal) with moving average.
- Frequency enhanced mixing in Fourier domain (top-k dominant modes).
- Encoder-only adaptation with pooled representation for multi-horizon output.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

FEDFORMER_DEFAULTS: dict[str, Any] = {
    "d_model": 128,
    "e_layers": 3,
    "d_ff": 256,
    "dropout": 0.05,
    "activation": "gelu",
    "moving_avg": 25,
    "max_modes": 16,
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


class MovingAverage1d(nn.Module):
    """Moving average along time dimension for trend extraction."""

    def __init__(self, kernel_size: int, stride: int = 1) -> None:
        super().__init__()
        if kernel_size <= 0:
            raise ValueError("moving_avg kernel_size must be positive.")
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.avg = nn.AvgPool1d(kernel_size=self.kernel_size, stride=self.stride, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        pad = (self.kernel_size - 1) // 2
        front = x[:, 0:1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, pad, 1)
        x_pad = torch.cat([front, x, end], dim=1)
        return self.avg(x_pad.transpose(1, 2)).transpose(1, 2)


class SeriesDecomp(nn.Module):
    """seasonal = x - trend; trend from moving average."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.moving_avg = MovingAverage1d(kernel_size=kernel_size, stride=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


class FourierMixer(nn.Module):
    """Frequency-domain mixer that updates dominant Fourier modes only."""

    def __init__(self, d_model: int, max_modes: int) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError("d_model must be positive.")
        if max_modes <= 0:
            raise ValueError("max_modes must be positive.")
        self.d_model = int(d_model)
        self.max_modes = int(max_modes)
        # complex weight = wr + j * wi, one learnable gain per mode/channel
        self.wr = nn.Parameter(torch.randn(self.max_modes, self.d_model) * 0.02)
        self.wi = nn.Parameter(torch.randn(self.max_modes, self.d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        bsz, seq_len, d_model = x.shape
        if d_model != self.d_model:
            raise ValueError(f"FourierMixer expects d_model={self.d_model}, got {d_model}.")
        x_ft = torch.fft.rfft(x.float(), dim=1)  # [B, F, D], complex
        freq_len = x_ft.shape[1]
        modes = min(self.max_modes, freq_len)

        # Select top-k dominant frequencies by average amplitude.
        energy = x_ft.abs().mean(dim=(0, 2))  # [F]
        idx = torch.topk(energy, k=modes, dim=0).indices

        out_ft = torch.zeros_like(x_ft)
        selected = x_ft[:, idx, :]  # [B, modes, D]
        weight = torch.complex(self.wr[:modes], self.wi[:modes])  # [modes, D]
        out_ft[:, idx, :] = selected * weight.unsqueeze(0)
        out = torch.fft.irfft(out_ft, n=seq_len, dim=1)
        return out.to(dtype=x.dtype)


class FEDformerEncoderLayer(nn.Module):
    """One FEDformer-style encoder layer with decomposition + Fourier mixing."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float,
        activation: str,
        moving_avg: int,
        max_modes: int,
    ) -> None:
        super().__init__()
        self.fourier = FourierMixer(d_model=d_model, max_modes=max_modes)
        self.dropout = nn.Dropout(float(dropout))
        self.decomp1 = SeriesDecomp(kernel_size=moving_avg)
        self.decomp2 = SeriesDecomp(kernel_size=moving_avg)

        self.ffn = nn.Sequential(
            nn.Linear(int(d_model), int(d_ff)),
            _build_activation(activation),
            nn.Dropout(float(dropout)),
            nn.Linear(int(d_ff), int(d_model)),
            nn.Dropout(float(dropout)),
        )
        self.norm = nn.LayerNorm(int(d_model))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seasonal, trend1 = self.decomp1(x)
        mixed = self.fourier(seasonal)
        seasonal = seasonal + self.dropout(mixed)
        seasonal = self.norm(seasonal)

        seasonal2, trend2 = self.decomp2(seasonal + self.ffn(seasonal))
        trend = trend1 + trend2
        return seasonal2, trend


class FEDformerWindowModel(nn.Module):
    """FEDformer-style encoder-only model for model-bench."""

    def __init__(
        self,
        seq_len: int,
        input_dim: int,
        output_dim: int,
        d_model: int = 128,
        e_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.05,
        activation: str = "gelu",
        moving_avg: int = 25,
        max_modes: int = 16,
        head_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if seq_len <= 0 or input_dim <= 0 or output_dim <= 0:
            raise ValueError("seq_len, input_dim, and output_dim must all be positive.")
        if d_model <= 0 or e_layers <= 0 or d_ff <= 0:
            raise ValueError("d_model, e_layers, and d_ff must all be positive.")
        if max_modes <= 0:
            raise ValueError("max_modes must be positive.")

        self.seq_len = int(seq_len)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)

        self.input_proj = nn.Linear(self.input_dim, int(d_model))
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.seq_len, int(d_model)))
        self.input_norm = nn.LayerNorm(int(d_model))

        resolved_moving_avg = min(int(moving_avg), self.seq_len)
        if resolved_moving_avg % 2 == 0:
            resolved_moving_avg = max(1, resolved_moving_avg - 1)
        self.layers = nn.ModuleList(
            [
                FEDformerEncoderLayer(
                    d_model=int(d_model),
                    d_ff=int(d_ff),
                    dropout=float(dropout),
                    activation=str(activation),
                    moving_avg=resolved_moving_avg,
                    max_modes=int(max_modes),
                )
                for _ in range(int(e_layers))
            ]
        )

        self.head = nn.Sequential(
            nn.Linear(int(d_model), int(d_model)),
            _build_activation(activation),
            nn.Dropout(float(head_dropout)),
            nn.Linear(int(d_model), self.output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"FEDformerWindowModel expects [B, T, F], got {tuple(x.shape)}")
        if x.shape[1] != self.seq_len:
            raise ValueError(
                f"FEDformerWindowModel expects seq_len={self.seq_len}, got {int(x.shape[1])}."
            )
        if x.shape[2] != self.input_dim:
            raise ValueError(
                f"FEDformerWindowModel expects input_dim={self.input_dim}, got {int(x.shape[2])}."
            )

        h = self.input_proj(x)
        h = self.input_norm(h + self.pos_embedding)

        trend_acc = torch.zeros_like(h)
        seasonal = h
        for layer in self.layers:
            seasonal, trend = layer(seasonal)
            trend_acc = trend_acc + trend

        encoded = seasonal + trend_acc
        pooled = encoded.mean(dim=1)
        return self.head(pooled)


def build_model(model_config: dict[str, Any]) -> nn.Module:
    """Build a model-bench-compatible FEDformer-style model."""
    params = dict(FEDFORMER_DEFAULTS)
    params.update(model_config.get("params", {}))
    return FEDformerWindowModel(
        seq_len=int(model_config["seq_len"]),
        input_dim=int(model_config["input_dim"]),
        output_dim=int(model_config["output_dim"]),
        d_model=int(params["d_model"]),
        e_layers=int(params["e_layers"]),
        d_ff=int(params["d_ff"]),
        dropout=float(params["dropout"]),
        activation=str(params["activation"]),
        moving_avg=int(params["moving_avg"]),
        max_modes=int(params["max_modes"]),
        head_dropout=float(params["head_dropout"]),
    )
