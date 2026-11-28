"""Kronos-style model for raw K-line sequence forecasting.

This module follows the model-bench model contract:

Input:  [B, T, C]  (raw K-line channels, default OHLCVA)
Output: [B, K]     (configured label horizons)

The implementation is intentionally lightweight and self-contained. It borrows
Kronos' two key ideas for raw K-line data, namely instance-wise K-line token
embedding and causal autoregressive sequence modeling, while exposing the same
``build_model(config)`` interface as the other vendored wrappers.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

KRONOS_DEFAULTS: dict[str, Any] = {
    "d_model": 128,
    "n_heads": 8,
    "e_layers": 3,
    "d_ff": 256,
    "dropout": 0.05,
    "activation": "gelu",
    "norm_first": False,
    "head_dropout": 0.0,
    "pooling": "last",
    "codebook_size": 64,
    "token_temperature": 1.0,
    "price_indices": [0, 1, 2, 3],
    "volume_indices": [4, 5],
    "close_index": 3,
    "eps": 1.0e-6,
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


def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Return a bool mask where True means future positions are hidden."""
    return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)


class RawKlineNormalizer(nn.Module):
    """Normalize raw K-line values inside the model while preserving data artifacts."""

    def __init__(
        self,
        input_dim: int,
        price_indices: list[int],
        volume_indices: list[int],
        close_index: int,
        eps: float = 1.0e-6,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.price_indices = [idx for idx in price_indices if 0 <= int(idx) < self.input_dim]
        self.volume_indices = [idx for idx in volume_indices if 0 <= int(idx) < self.input_dim]
        self.close_index = int(close_index)
        self.eps = float(eps)
        if not 0 <= self.close_index < self.input_dim:
            raise ValueError(
                f"close_index={close_index} is out of range for input_dim={input_dim}."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.float().clone()

        if self.price_indices:
            anchor = x[:, :1, self.close_index].abs().clamp_min(self.eps).unsqueeze(-1)
            price = x[..., self.price_indices] / anchor - 1.0
            out[..., self.price_indices] = price

        if self.volume_indices:
            volume = torch.log1p(x[..., self.volume_indices].clamp_min(0.0))
            mean = volume.mean(dim=1, keepdim=True)
            std = volume.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.eps)
            out[..., self.volume_indices] = (volume - mean) / std

        return out


class SoftKlineTokenizer(nn.Module):
    """Continuous approximation of Kronos-style K-line tokenization."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        codebook_size: int,
        temperature: float,
    ) -> None:
        super().__init__()
        self.value_proj = nn.Linear(int(input_dim), int(d_model))
        self.codebook = nn.Parameter(torch.empty(int(codebook_size), int(d_model)))
        self.temperature = float(temperature)
        nn.init.normal_(self.codebook, mean=0.0, std=1.0 / math.sqrt(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.value_proj(x)
        distances = torch.cdist(h, self.codebook.unsqueeze(0).expand(h.shape[0], -1, -1))
        weights = torch.softmax(-distances / max(self.temperature, 1.0e-6), dim=-1)
        quantized = weights @ self.codebook
        return h + quantized


class KronosRawKlineModel(nn.Module):
    """Supervised Kronos-style encoder for model-bench raw_kline_seq models."""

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
        norm_first: bool = False,
        head_dropout: float = 0.0,
        pooling: str = "last",
        codebook_size: int = 64,
        token_temperature: float = 1.0,
        price_indices: list[int] | None = None,
        volume_indices: list[int] | None = None,
        close_index: int = 3,
        eps: float = 1.0e-6,
    ) -> None:
        super().__init__()
        if seq_len <= 0 or input_dim <= 0 or output_dim <= 0:
            raise ValueError("seq_len, input_dim, and output_dim must all be positive.")
        if d_model <= 0 or n_heads <= 0 or e_layers <= 0 or d_ff <= 0:
            raise ValueError("d_model, n_heads, e_layers, and d_ff must all be positive.")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        self.seq_len = int(seq_len)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.pooling = str(pooling).strip().lower()
        if self.pooling not in {"last", "mean"}:
            raise ValueError("pooling must be one of: last, mean.")

        self.normalizer = RawKlineNormalizer(
            input_dim=self.input_dim,
            price_indices=list(price_indices or [0, 1, 2, 3]),
            volume_indices=list(volume_indices or [4, 5]),
            close_index=int(close_index),
            eps=float(eps),
        )
        self.tokenizer = SoftKlineTokenizer(
            input_dim=self.input_dim,
            d_model=int(d_model),
            codebook_size=int(codebook_size),
            temperature=float(token_temperature),
        )
        self.position_embedding = nn.Parameter(torch.zeros(1, self.seq_len, int(d_model)))
        self.pre_norm = nn.LayerNorm(int(d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=int(d_model),
            nhead=int(n_heads),
            dim_feedforward=int(d_ff),
            dropout=float(dropout),
            activation=str(activation).strip().lower(),
            batch_first=True,
            norm_first=bool(norm_first),
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=int(e_layers))
        self.head = nn.Sequential(
            nn.Linear(int(d_model), int(d_model)),
            _build_activation(activation),
            nn.Dropout(float(head_dropout)),
            nn.Linear(int(d_model), self.output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"KronosRawKlineModel expects [B, T, C], got shape={tuple(x.shape)}")
        if x.shape[1] != self.seq_len:
            raise ValueError(
                f"KronosRawKlineModel expects seq_len={self.seq_len}, got {int(x.shape[1])}"
            )
        if x.shape[2] != self.input_dim:
            raise ValueError(
                f"KronosRawKlineModel expects input_dim={self.input_dim}, got {int(x.shape[2])}"
            )

        h = self.normalizer(x)
        h = self.tokenizer(h)
        h = self.pre_norm(h + self.position_embedding)
        h = self.encoder(h, mask=_causal_mask(self.seq_len, x.device))
        if self.pooling == "mean":
            pooled = h.mean(dim=1)
        else:
            pooled = h[:, -1, :]
        return self.head(pooled)


def build_model(model_config: dict[str, Any]) -> nn.Module:
    """Build a model-bench-compatible Kronos-style raw K-line model."""
    params = dict(KRONOS_DEFAULTS)
    params.update(model_config.get("params", {}))

    return KronosRawKlineModel(
        seq_len=int(model_config["seq_len"]),
        input_dim=int(model_config["input_dim"]),
        output_dim=int(model_config["output_dim"]),
        d_model=int(params["d_model"]),
        n_heads=int(params["n_heads"]),
        e_layers=int(params["e_layers"]),
        d_ff=int(params["d_ff"]),
        dropout=float(params["dropout"]),
        activation=str(params["activation"]),
        norm_first=bool(params["norm_first"]),
        head_dropout=float(params["head_dropout"]),
        pooling=str(params["pooling"]),
        codebook_size=int(params["codebook_size"]),
        token_temperature=float(params["token_temperature"]),
        price_indices=[int(idx) for idx in params["price_indices"]],
        volume_indices=[int(idx) for idx in params["volume_indices"]],
        close_index=int(params["close_index"]),
        eps=float(params["eps"]),
    )
