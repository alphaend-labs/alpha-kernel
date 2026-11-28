"""Cross-section Transformer with temporal and inter-stock attention."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

CROSS_SECTION_TRANSFORMER_DEFAULTS: dict[str, Any] = {
    "d_model": 128,
    "n_heads": 8,
    "temporal_layers": 2,
    "stock_layers": 2,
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


class CrossSectionTransformerModel(nn.Module):
    """Temporal encoder followed by stock-axis self-attention.

    The model consumes aligned panels ``[B, S, T, F]`` and returns per-stock
    predictions ``[B, S, K]``.  ``valid_mask`` is optional but recommended so
    padded stock slots do not contribute as attention keys.
    """

    def __init__(
        self,
        seq_len: int,
        input_dim: int,
        output_dim: int,
        num_stocks: int,
        d_model: int = 128,
        n_heads: int = 8,
        temporal_layers: int = 2,
        stock_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        activation: str = "gelu",
        norm_first: bool = False,
        head_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if seq_len <= 0 or input_dim <= 0 or output_dim <= 0 or num_stocks <= 0:
            raise ValueError("seq_len, input_dim, output_dim, and num_stocks must be positive.")
        if d_model <= 0 or n_heads <= 0 or temporal_layers <= 0 or stock_layers <= 0 or d_ff <= 0:
            raise ValueError(
                "d_model, n_heads, temporal_layers, stock_layers, and d_ff must be positive."
            )
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        self.seq_len = int(seq_len)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.num_stocks = int(num_stocks)
        self.d_model = int(d_model)

        self.input_proj = nn.Linear(self.input_dim, self.d_model)
        self.time_embedding = nn.Parameter(torch.zeros(1, 1, self.seq_len, self.d_model))
        self.stock_embedding = nn.Parameter(torch.zeros(1, self.num_stocks, 1, self.d_model))
        self.pre_norm = nn.LayerNorm(self.d_model)

        temporal_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(d_ff),
            dropout=float(dropout),
            activation=str(activation).strip().lower(),
            batch_first=True,
            norm_first=bool(norm_first),
        )
        self.temporal_encoder = nn.TransformerEncoder(
            temporal_layer,
            num_layers=int(temporal_layers),
        )

        stock_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(d_ff),
            dropout=float(dropout),
            activation=str(activation).strip().lower(),
            batch_first=True,
            norm_first=bool(norm_first),
        )
        self.stock_encoder = nn.TransformerEncoder(stock_layer, num_layers=int(stock_layers))

        self.head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            _build_activation(activation),
            nn.Dropout(float(head_dropout)),
            nn.Linear(self.d_model, self.output_dim),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                f"CrossSectionTransformerModel expects [B, S, T, F], got shape={tuple(x.shape)}"
            )
        batch_size, stock_size, seq_len, input_dim = x.shape
        if stock_size != self.num_stocks:
            raise ValueError(
                f"CrossSectionTransformerModel expects num_stocks={self.num_stocks}, "
                f"got {int(stock_size)}"
            )
        if seq_len != self.seq_len:
            raise ValueError(
                f"CrossSectionTransformerModel expects seq_len={self.seq_len}, got {int(seq_len)}"
            )
        if input_dim != self.input_dim:
            raise ValueError(
                f"CrossSectionTransformerModel expects input_dim={self.input_dim}, "
                f"got {int(input_dim)}"
            )
        if valid_mask is not None and tuple(valid_mask.shape) != (batch_size, stock_size):
            raise ValueError(
                "CrossSectionTransformerModel valid_mask must have shape [B, S] matching X."
            )

        h = self.input_proj(x)
        h = self.pre_norm(h + self.time_embedding + self.stock_embedding[:, :stock_size])

        h = h.reshape(batch_size * stock_size, seq_len, self.d_model)
        h = self.temporal_encoder(h)
        h = h.reshape(batch_size, stock_size, seq_len, self.d_model)

        h = h.permute(0, 2, 1, 3).reshape(batch_size * seq_len, stock_size, self.d_model)
        key_padding_mask = None
        if valid_mask is not None:
            key_padding_mask = ~valid_mask.bool()
            key_padding_mask = key_padding_mask[:, None, :].expand(batch_size, seq_len, stock_size)
            key_padding_mask = key_padding_mask.reshape(batch_size * seq_len, stock_size)
        h = self.stock_encoder(h, src_key_padding_mask=key_padding_mask)
        h = h.reshape(batch_size, seq_len, stock_size, self.d_model).permute(0, 2, 1, 3)

        pooled = h[:, :, -1, :]
        return self.head(pooled)


def build_model(model_config: dict[str, Any]) -> nn.Module:
    """Build a cross-section Transformer model."""
    params = dict(CROSS_SECTION_TRANSFORMER_DEFAULTS)
    params.update(model_config.get("params", {}))

    return CrossSectionTransformerModel(
        seq_len=int(model_config["seq_len"]),
        input_dim=int(model_config["input_dim"]),
        output_dim=int(model_config["output_dim"]),
        num_stocks=int(model_config["num_stocks"]),
        d_model=int(params["d_model"]),
        n_heads=int(params["n_heads"]),
        temporal_layers=int(params["temporal_layers"]),
        stock_layers=int(params["stock_layers"]),
        d_ff=int(params["d_ff"]),
        dropout=float(params["dropout"]),
        activation=str(params["activation"]),
        norm_first=bool(params["norm_first"]),
        head_dropout=float(params["head_dropout"]),
    )
