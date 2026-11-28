"""A lightweight Crossformer-style model for window-based forecasting."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

CROSSFORMER_DEFAULTS: dict[str, Any] = {
    "d_model": 128,
    "n_heads": 8,
    "e_layers": 2,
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


def _resolve_transformer_activation(name: str):
    key = str(name).strip().lower()
    if key in {"gelu", "relu"}:
        return key
    if key == "silu":
        return F.silu
    raise ValueError(f"Unsupported activation={name!r}, expected gelu/relu/silu.")


class CrossformerModel(nn.Module):
    """Crossformer-style encoder for model-bench window_seq models."""

    def __init__(
        self,
        seq_len: int,
        input_dim: int,
        output_dim: int,
        d_model: int = 128,
        n_heads: int = 8,
        e_layers: int = 2,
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
        self.d_model = int(d_model)

        self.input_norm = nn.LayerNorm(self.input_dim)
        self.time_input_proj = nn.Linear(self.input_dim, self.d_model)
        self.variate_input_proj = nn.Linear(self.seq_len, self.d_model)
        self.time_pos_embedding = nn.Parameter(torch.zeros(1, self.seq_len, self.d_model))
        self.variate_pos_embedding = nn.Parameter(torch.zeros(1, self.input_dim, self.d_model))

        transformer_activation = _resolve_transformer_activation(activation)

        time_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(d_ff),
            dropout=float(dropout),
            activation=transformer_activation,
            batch_first=True,
            norm_first=bool(norm_first),
        )
        variate_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(d_ff),
            dropout=float(dropout),
            activation=transformer_activation,
            batch_first=True,
            norm_first=bool(norm_first),
        )
        self.temporal_encoder = nn.TransformerEncoder(time_layer, num_layers=int(e_layers))
        self.variate_encoder = nn.TransformerEncoder(variate_layer, num_layers=int(e_layers))
        self.head = nn.Sequential(
            nn.Linear(2 * self.d_model, self.d_model),
            _build_activation(activation),
            nn.Dropout(float(head_dropout)),
            nn.Linear(self.d_model, self.output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"CrossformerModel expects [B, T, F], got shape={tuple(x.shape)}")
        if x.shape[1] != self.seq_len:
            raise ValueError(
                f"CrossformerModel expects seq_len={self.seq_len}, got {int(x.shape[1])}"
            )
        if x.shape[2] != self.input_dim:
            raise ValueError(
                f"CrossformerModel expects input_dim={self.input_dim}, got {int(x.shape[2])}"
            )

        h = self.input_norm(x)

        # Stage-1 temporal mixing across time tokens.
        time_tokens = self.time_input_proj(h) + self.time_pos_embedding
        time_encoded = self.temporal_encoder(time_tokens)  # [B, T, D]
        time_summary = time_encoded.mean(dim=1)  # [B, D]

        # Stage-2 cross-variate mixing across feature tokens.
        variate_tokens = h.transpose(1, 2)  # [B, F, T]
        variate_tokens = self.variate_input_proj(variate_tokens) + self.variate_pos_embedding
        variate_encoded = self.variate_encoder(variate_tokens)  # [B, F, D]
        variate_summary = variate_encoded.mean(dim=1)  # [B, D]

        fused = torch.cat([time_summary, variate_summary], dim=-1)
        return self.head(fused)


def build_model(model_config: dict[str, Any]) -> nn.Module:
    """Build a model-bench-compatible Crossformer model."""
    params = dict(CROSSFORMER_DEFAULTS)
    params.update(model_config.get("params", {}))

    return CrossformerModel(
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
