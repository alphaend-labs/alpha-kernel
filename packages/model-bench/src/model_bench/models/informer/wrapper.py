"""Informer model adapted for model-bench horizon prediction.

Model based on "Informer: Beyond Efficient Transformer for Long
Sequence Time-Series Forecasting" (Zhou et al., AAAI 2021):

  Encoder: ProbSparse self-attention + distilling
  Decoder: Causal self-attention + cross-attention + FFN

Adaptation for model-bench [B, K] interface:
  - pred_len is locked to output_dim so each decoder position
    corresponds to one prediction horizon (1d, 5d, 10d, ...).
  - Per-position scalar projection replaces the per-position K-dim
    projection + mean-pool, giving each horizon its own output path.

Input:  [B, T, F]  (batch, lookback, features)
Output: [B, K]     (batch, num_labels)
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

INFORMER_DEFAULTS: dict[str, Any] = {
    "d_model": 128,
    "n_heads": 8,
    "e_layers": 3,
    "d_layers": 1,
    "d_ff": 256,
    "dropout": 0.05,
    "activation": "gelu",
    "factor": 5,
    "distil": True,
    "label_len": None,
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


def _create_causal_mask(size: int, device: torch.device) -> torch.Tensor:
    """Causal mask [size, size] with -inf in upper triangle (no peeking at future)."""
    return torch.triu(
        torch.full((size, size), float("-inf"), device=device),
        diagonal=1,
    )


def _sinusoidal_position_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    """Fixed sinusoidal position encoding [1, seq_len, d_model]."""
    position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(1, seq_len, d_model)
    pe[0, :, 0::2] = torch.sin(position * div_term)
    pe[0, :, 1::2] = torch.cos(position * div_term)
    return pe


# ---------------------------------------------------------------------------
# ProbSparse self-attention (core contribution of Informer)
# ---------------------------------------------------------------------------


class ProbSparseAttention(nn.Module):
    """ProbSparse self-attention: only compute full dot-product for top-u queries.

    Each query's sparsity: M(q_i, K) = max_j(q_i·k_j/√d) − mean_j(q_i·k_j/√d).
    Active queries (high M) get full attention and lazy queries use mean(V).
    Evaluation scores sparsity against every key. An explicit mask uses
    dense attention so each query depends only on its allowed keys.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        factor: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_k = int(d_model) // int(n_heads)
        self.factor = int(factor)

        self.W_q = nn.Linear(self.d_model, self.d_model)
        self.W_k = nn.Linear(self.d_model, self.d_model)
        self.W_v = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.dropout = nn.Dropout(float(dropout))

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, D = x.shape

        Q = self.W_q(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)  # [B,H,L,Dk]
        K = self.W_k(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.d_k)

        if attn_mask is not None:
            scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
            scores = scores + attn_mask.to(dtype=scores.dtype)
            attn = self.dropout(torch.softmax(scores, dim=-1))
            out = torch.matmul(attn, V)
            return self.out_proj(out.transpose(1, 2).reshape(B, L, D))

        n_top = max(min(int(self.factor * math.log(L)), L), 1)

        # Sample keys for sparsity measurement
        n_sample = min(int(self.factor * math.ceil(math.log(L))), L)
        n_sample = max(n_sample, n_top)

        if self.training and n_sample < L:
            idx = torch.randperm(L, device=x.device)[:n_sample]
            K_sample = K[:, :, idx, :]
            QK_sample = torch.matmul(Q, K_sample.transpose(-2, -1)) * scale
        else:
            QK_sample = torch.matmul(Q, K.transpose(-2, -1)) * scale

        # M = max − mean
        M = QK_sample.max(dim=-1).values - QK_sample.mean(dim=-1)  # [B, H, L]

        _, top_idx = torch.topk(M, n_top, dim=-1)  # [B, H, n_top]

        # Gather active queries
        idx_expand = top_idx.unsqueeze(-1).expand(-1, -1, -1, self.d_k)
        Q_top = torch.gather(Q, 2, idx_expand)  # [B, H, n_top, Dk]

        # Full attention for active queries
        scores = torch.matmul(Q_top, K.transpose(-2, -1)) * scale

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        V_top = torch.matmul(attn, V)  # [B, H, n_top, Dk]

        # Lazy queries → mean(V)
        V_mean = V.mean(dim=2, keepdim=True).expand(-1, -1, L, -1)
        out = V_mean.clone()
        out.scatter_(2, idx_expand, V_top)

        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(out)


# ---------------------------------------------------------------------------
# Standard multi-head cross-attention (used in decoder)
# ---------------------------------------------------------------------------


class CrossAttention(nn.Module):
    """Standard multi-head cross-attention: Q from decoder, K/V from encoder."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_k = int(d_model) // int(n_heads)

        self.W_q = nn.Linear(self.d_model, self.d_model)
        self.W_k = nn.Linear(self.d_model, self.d_model)
        self.W_v = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        B, Lq, D = x.shape
        Lkv = context.shape[1]

        Q = self.W_q(x).view(B, Lq, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(context).view(B, Lkv, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(context).view(B, Lkv, self.n_heads, self.d_k).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, Lq, D)
        return self.out_proj(out)


# ---------------------------------------------------------------------------
# Distilling layer — halves sequence length
# ---------------------------------------------------------------------------


class ConvDistilLayer(nn.Module):
    """Conv1d + ELU + MaxPool distilling that halves the sequence length."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=int(d_model),
            out_channels=int(d_model),
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.norm = nn.LayerNorm(int(d_model))
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        self.activation = nn.ELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.pool(self.activation(self.conv(x)))
        x = x.transpose(1, 2)
        x = self.norm(x)
        return x


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------


class InformerEncoderLayer(nn.Module):
    """One encoder layer: ProbSparse attention → FFN, pre-norm + residual."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        factor: int = 5,
    ) -> None:
        super().__init__()
        self.attention = ProbSparseAttention(
            d_model=d_model,
            n_heads=n_heads,
            factor=factor,
            dropout=dropout,
        )
        self.dropout1 = nn.Dropout(float(dropout))
        self.norm1 = nn.LayerNorm(int(d_model))

        self.ffn = nn.Sequential(
            nn.Linear(int(d_model), int(d_ff)),
            _build_activation(activation),
            nn.Dropout(float(dropout)),
            nn.Linear(int(d_ff), int(d_model)),
        )
        self.dropout2 = nn.Dropout(float(dropout))
        self.norm2 = nn.LayerNorm(int(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = x + self.dropout1(self.attention(h))

        o = self.norm2(h)
        o = h + self.dropout2(self.ffn(o))
        return o


class InformerEncoder(nn.Module):
    """Stack of encoder layers with optional distilling between layers."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        e_layers: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        factor: int = 5,
        distil: bool = True,
    ) -> None:
        super().__init__()
        self.distil = bool(distil)
        self.layers = nn.ModuleList()
        self.distil_layers = nn.ModuleList()

        for i in range(int(e_layers)):
            self.layers.append(
                InformerEncoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    activation=activation,
                    factor=factor,
                )
            )
            if self.distil and i < int(e_layers) - 1:
                self.distil_layers.append(ConvDistilLayer(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if self.distil and i < len(self.distil_layers):
                x = self.distil_layers[i](x)
        return x


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------


class InformerDecoderLayer(nn.Module):
    """One decoder layer: Causal self-attn → Cross-attn → FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        factor: int = 5,
    ) -> None:
        super().__init__()
        self.self_attention = ProbSparseAttention(
            d_model=d_model,
            n_heads=n_heads,
            factor=factor,
            dropout=dropout,
        )
        self.dropout1 = nn.Dropout(float(dropout))
        self.norm1 = nn.LayerNorm(int(d_model))

        self.cross_attention = CrossAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.dropout2 = nn.Dropout(float(dropout))
        self.norm2 = nn.LayerNorm(int(d_model))

        self.ffn = nn.Sequential(
            nn.Linear(int(d_model), int(d_ff)),
            _build_activation(activation),
            nn.Dropout(float(dropout)),
            nn.Linear(int(d_ff), int(d_model)),
        )
        self.dropout3 = nn.Dropout(float(dropout))
        self.norm3 = nn.LayerNorm(int(d_model))

    def forward(
        self,
        x: torch.Tensor,
        enc_output: torch.Tensor,
        self_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Causal self-attention
        h = self.norm1(x)
        h = x + self.dropout1(self.self_attention(h, attn_mask=self_attn_mask))

        # Cross-attention: Q from decoder, K/V from encoder
        h2 = self.norm2(h)
        h = h + self.dropout2(self.cross_attention(h2, enc_output))

        # FFN
        h3 = self.norm3(h)
        h = h + self.dropout3(self.ffn(h3))
        return h


class InformerDecoder(nn.Module):
    """Stack of decoder layers."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_layers: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        factor: int = 5,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                InformerDecoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    activation=activation,
                    factor=factor,
                )
                for _ in range(int(d_layers))
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        enc_output: torch.Tensor,
        self_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, enc_output, self_attn_mask)
        return x


# ---------------------------------------------------------------------------
# Informer model
# ---------------------------------------------------------------------------


class InformerModel(nn.Module):
    """Informer adapted for model-bench horizon prediction.

    Architecture adapted from Zhou et al., AAAI 2021:

    1. Value embedding (Conv1d) + sinusoidal positional encoding
       (temporal embedding omitted — data interface carries no x_mark)
    2. Encoder: ProbSparse self-attention + distilling (progressive halving)
    3. Decoder input (start-token): last ``label_len`` time steps of X +
       ``output_dim`` zero placeholders, both embedded through the same Conv1d.
       Encoder/decoder each use their own PE starting from 0 (per the paper).
    4. Decoder: Causal self-attention + cross-attention + FFN
    5. Output projection: per-position ``Linear(d_model, 1)`` applied to each
       of the ``output_dim`` decoder positions, producing one scalar per
       prediction horizon (e.g. label_1d, label_5d, label_10d).

    The key adaptation: pred_len is locked to output_dim so each decoder
    prediction slot has a clear semantic meaning — position i predicts
    horizon i.  No mean-pool indirection is needed.

    Input:  [B, T, F]
    Output: [B, K]
    """

    def __init__(
        self,
        seq_len: int,
        input_dim: int,
        output_dim: int,
        d_model: int = 128,
        n_heads: int = 8,
        e_layers: int = 3,
        d_layers: int = 1,
        d_ff: int = 256,
        dropout: float = 0.05,
        activation: str = "gelu",
        factor: int = 5,
        distil: bool = True,
        label_len: int = 20,
    ) -> None:
        super().__init__()
        if seq_len <= 0 or input_dim <= 0 or output_dim <= 0:
            raise ValueError("seq_len, input_dim, and output_dim must all be positive.")
        if d_model <= 0 or n_heads <= 0 or e_layers <= 0 or d_ff <= 0:
            raise ValueError("d_model, n_heads, e_layers, and d_ff must all be positive.")
        if d_layers <= 0:
            raise ValueError("d_layers must be positive.")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if label_len <= 0 or label_len > seq_len:
            raise ValueError(f"label_len must be in (0, {seq_len}], got {label_len}.")

        self.seq_len = int(seq_len)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.d_model = int(d_model)
        self.label_len = int(label_len)
        # pred_len is locked to output_dim: each decoder position = one horizon
        self.pred_len = int(output_dim)

        # Value embedding (Conv1d, per paper Section 3.2)
        self.value_embed = nn.Conv1d(self.input_dim, int(d_model), kernel_size=3, padding=1)

        # Separate sinusoidal positional encodings (per paper: each side starts from 0)
        self.register_buffer(
            "enc_pos_encoding",
            _sinusoidal_position_encoding(self.seq_len, int(d_model)),
            persistent=False,
        )
        self.register_buffer(
            "dec_pos_encoding",
            _sinusoidal_position_encoding(self.label_len + self.output_dim, int(d_model)),
            persistent=False,
        )

        # Encoder
        self.encoder = InformerEncoder(
            d_model=int(d_model),
            n_heads=int(n_heads),
            e_layers=int(e_layers),
            d_ff=int(d_ff),
            dropout=float(dropout),
            activation=str(activation),
            factor=int(factor),
            distil=bool(distil),
        )

        # Decoder
        self.decoder = InformerDecoder(
            d_model=int(d_model),
            n_heads=int(n_heads),
            d_layers=int(d_layers),
            d_ff=int(d_ff),
            dropout=float(dropout),
            activation=str(activation),
            factor=int(factor),
        )

        # Per-position scalar projection: each decoder output position
        # independently predicts one horizon label via Linear(d_model, 1).
        self.projection = nn.Linear(int(d_model), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"InformerModel expects [B, T, F], got shape={tuple(x.shape)}")
        if x.shape[1] != self.seq_len:
            raise ValueError(f"InformerModel expects seq_len={self.seq_len}, got {int(x.shape[1])}")
        if x.shape[2] != self.input_dim:
            raise ValueError(
                f"InformerModel expects input_dim={self.input_dim}, got {int(x.shape[2])}"
            )

        B = x.shape[0]

        # ---- Encoder ----
        enc_emb = self.value_embed(x.transpose(1, 2)).transpose(1, 2)  # [B,T,D]
        enc_emb = enc_emb + self.enc_pos_encoding[:, : self.seq_len, :]
        enc_output = self.encoder(enc_emb)  # [B, L_enc, D]

        # ---- Decoder input (start-token, per paper Section 3.3) ----
        dec_start = x[:, -self.label_len :, :]  # [B, label_len, F]
        dec_placeholder = torch.zeros(
            B,
            self.pred_len,
            self.input_dim,
            device=x.device,
            dtype=x.dtype,
        )
        dec_input_x = torch.cat([dec_start, dec_placeholder], dim=1)
        # [B, label_len + pred_len, F]

        dec_emb = self.value_embed(dec_input_x.transpose(1, 2)).transpose(1, 2)
        dec_emb = dec_emb + self.dec_pos_encoding[:, : dec_emb.shape[1], :]

        dec_mask = _create_causal_mask(self.label_len + self.pred_len, device=x.device)

        # ---- Decoder ----
        dec_output = self.decoder(dec_emb, enc_output, dec_mask)
        # [B, label_len + pred_len, D]

        # ---- Output: per-position scalar projection → [B, K] ----
        # Each of the K decoder output positions independently predicts
        # one horizon label via Linear(d_model, 1).
        dec_pred = dec_output[:, -self.output_dim :, :]  # [B, K, D]
        return self.projection(dec_pred).squeeze(-1)  # [B, K]


# ---------------------------------------------------------------------------
# model-bench entrypoint
# ---------------------------------------------------------------------------


def build_model(model_config: dict[str, Any]) -> nn.Module:
    """Build a model-bench-compatible Informer model.

    pred_len is locked to output_dim so each decoder prediction position
    maps to one horizon label.  The ``pred_len`` config key is no longer
    exposed — set ``output_dim`` instead.
    """
    params = dict(INFORMER_DEFAULTS)
    params.update(model_config.get("params", {}))

    seq_len = int(model_config["seq_len"])
    output_dim = int(model_config["output_dim"])

    label_len = params.get("label_len")
    if label_len is None:
        label_len = seq_len // 2

    return InformerModel(
        seq_len=seq_len,
        input_dim=int(model_config["input_dim"]),
        output_dim=output_dim,
        d_model=int(params["d_model"]),
        n_heads=int(params["n_heads"]),
        e_layers=int(params["e_layers"]),
        d_layers=int(params["d_layers"]),
        d_ff=int(params["d_ff"]),
        dropout=float(params["dropout"]),
        activation=str(params["activation"]),
        factor=int(params["factor"]),
        distil=bool(params["distil"]),
        label_len=int(label_len),
    )
