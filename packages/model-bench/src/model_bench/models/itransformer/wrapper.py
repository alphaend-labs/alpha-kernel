"""A minimal iTransformer-style model for window-based forecasting."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

ITRANSFORMER_DEFAULTS: dict[str, Any] = {
    "d_model": 128,
    "n_heads": 8,
    "e_layers": 3,
    "d_ff": 256,
    "dropout": 0.1,
    "activation": "gelu",
    "norm_first": False,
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


class ITransformerModel(nn.Module):
    """Treat variates as tokens and apply Transformer across variates."""

    def __init__(
        self,
        seq_len: int,
        input_dim: int,
        output_dim: int,
        d_model: int = 128,
        n_heads: int = 8,
        e_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.1,
        activation: str = "gelu",
        norm_first: bool = False,
        head_dropout: float = 0.0,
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
        self.temporal_proj = nn.Linear(self.seq_len, int(d_model))
        self.variate_embedding = nn.Parameter(torch.zeros(1, self.input_dim, int(d_model)))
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
            raise ValueError(f"ITransformerModel expects [B, T, F], got shape={tuple(x.shape)}")
        if x.shape[1] != self.seq_len:
            raise ValueError(
                f"ITransformerModel expects seq_len={self.seq_len}, got {int(x.shape[1])}"
            )
        if x.shape[2] != self.input_dim:
            raise ValueError(
                f"ITransformerModel expects input_dim={self.input_dim}, got {int(x.shape[2])}"
            )

        variate_tokens = x.transpose(1, 2)  # [B, F, T]
        h = self.temporal_proj(variate_tokens)  # [B, F, D]
        h = self.pre_norm(h + self.variate_embedding)
        h = self.encoder(h)  # [B, F, D]
        pooled = h.mean(dim=1)  # [B, D]
        return self.head(pooled)  # [B, K]


def build_model(model_config: dict[str, Any]) -> nn.Module:
    """Build a model-bench-compatible iTransformer model."""
    params = dict(ITRANSFORMER_DEFAULTS)
    params.update(model_config.get("params", {}))

    return ITransformerModel(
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
    )
