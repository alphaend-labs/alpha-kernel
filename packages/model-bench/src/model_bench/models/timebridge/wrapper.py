"""TimeBridge model adapted for model-bench horizon prediction."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

TIMEBRIDGE_DEFAULTS: dict[str, Any] = {
    "d_model": 128,
    "n_heads": 8,
    "e_layers": 2,
    "d_ff": 256,
    "dropout": 0.1,
    "activation": "gelu",
    "patch_len": 4,
    "downsample_ratio": 0.5,
    "ma_kernel_size": 3,
}


# ---------------------------------------------------------------------------
# Moving average for patch detrending
# ---------------------------------------------------------------------------


class MovingAvg1D(nn.Module):
    """1D moving average with symmetric padding, preserving sequence length."""

    def __init__(self, kernel_size: int = 3) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        if self.kernel_size < 1:
            raise ValueError("kernel_size must be >= 1")
        padding = self.kernel_size // 2

        # Conv1d applied per channel independently
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=self.kernel_size,
            stride=1,
            padding=padding,
            padding_mode="replicate",
            bias=False,
            groups=1,
        )
        with torch.no_grad():
            self.conv.weight.fill_(1.0 / self.kernel_size)
        self.conv.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D] — compute per-dimension moving average along L
        B, L, D = x.shape
        x_t = x.transpose(1, 2).reshape(B * D, 1, L)
        trend = self.conv(x_t)
        trend = trend.reshape(B, D, L).transpose(1, 2)  # [B, L, D]
        return trend


# ---------------------------------------------------------------------------
# Integrated Attention — detrended Q/K, original V
# ---------------------------------------------------------------------------


class IntegratedAttention(nn.Module):
    """Per-variate temporal self-attention with detrended Q/K.

    Q, K are computed from detrended (stationary) patches.
    V uses the original (non-stationary) patches.
    This produces a stationary attention map applied to original values,
    eliminating short-term spurious correlations without denormalization.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        ma_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_k = self.d_model // self.n_heads

        self.W_q = nn.Linear(self.d_model, self.d_model)
        self.W_k = nn.Linear(self.d_model, self.d_model)
        self.W_v = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.dropout = nn.Dropout(float(dropout))
        self.norm = nn.LayerNorm(self.d_model)
        self.detrend = MovingAvg1D(kernel_size=int(ma_kernel_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D] — per-variate temporal patches
        residual = x

        # Detrend: moving average along the patch (L) dimension
        trend = self.detrend(x)  # [B, L, D]
        stationary = x - trend  # [B, L, D]

        # Project Q/K from stationary, V from original
        B, L, D = x.shape
        Q = self.W_q(stationary).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(stationary).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)

        # Standard scaled dot-product attention
        scale = 1.0 / math.sqrt(self.d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)  # [B, H, L, Dk]
        out = out.transpose(1, 2).contiguous().view(B, L, D)  # [B, L, D]
        out = self.out_proj(out)
        out = self.norm(residual + self.dropout(out))
        return out


# ---------------------------------------------------------------------------
# Cointegrated Attention — cross-variate, no detrend
# ---------------------------------------------------------------------------


class CointegratedAttention(nn.Module):
    """Cross-variate attention preserving non-stationarity.

    Operates across the variate (feature) dimension at each temporal
    patch position.  No detrending is applied — the raw non-stationary
    values are kept so that long-run cointegration relationships
    (e.g. linear combinations that are stationary) are discoverable.
    """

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
        self.d_k = self.d_model // self.n_heads

        self.W_q = nn.Linear(self.d_model, self.d_model)
        self.W_k = nn.Linear(self.d_model, self.d_model)
        self.W_v = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.dropout = nn.Dropout(float(dropout))
        self.norm = nn.LayerNorm(self.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, F, D] — all variates at one time position
        residual = x
        B, F, D = x.shape

        Q = self.W_q(x).view(B, F, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, F, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, F, self.n_heads, self.d_k).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)  # [B, H, F, Dk]
        out = out.transpose(1, 2).contiguous().view(B, F, D)  # [B, F, D]
        out = self.out_proj(out)
        out = self.norm(residual + self.dropout(out))
        return out


# ---------------------------------------------------------------------------
# Feed-Forward Network
# ---------------------------------------------------------------------------


def _build_activation(name: str) -> nn.Module:
    key = str(name).strip().lower()
    if key == "gelu":
        return nn.GELU()
    if key == "relu":
        return nn.ReLU()
    if key == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation={name!r}, expected gelu/relu/silu.")


class FeedForward(nn.Module):
    """Two-layer MLP with residual connection."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(d_model), int(d_ff)),
            _build_activation(activation),
            nn.Dropout(float(dropout)),
            nn.Linear(int(d_ff), int(d_model)),
        )
        self.dropout = nn.Dropout(float(dropout))
        self.norm = nn.LayerNorm(int(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.dropout(self.net(x)))


# ---------------------------------------------------------------------------
# Patch Downsampling
# ---------------------------------------------------------------------------


class PatchDownsample(nn.Module):
    """Linear patch-axis resampling with residual channel projection.

    Given [B, N, D], maps N → target_n via a linear projection along the patch
    dimension, then applies a residual channel projection and LayerNorm.
    Supports arbitrary input_n > target_n without divisibility constraints.
    """

    def __init__(
        self,
        d_model: int,
        input_n: int,
        target_n: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if target_n <= 0:
            raise ValueError(f"target_n must be positive, got {target_n}")
        if input_n <= target_n:
            raise ValueError(f"input_n ({input_n}) must be > target_n ({target_n})")
        self.d_model = int(d_model)
        self.input_n = int(input_n)
        self.target_n = int(target_n)
        self.patch_proj = nn.Linear(self.input_n, self.target_n)
        self.channel_proj = nn.Linear(self.d_model, self.d_model)
        self.dropout = nn.Dropout(float(dropout))
        self.norm = nn.LayerNorm(self.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D]
        if x.ndim != 3:
            raise ValueError(f"PatchDownsample expects [B, N, D], got shape={tuple(x.shape)}")
        if x.shape[1] != self.input_n:
            raise ValueError(f"PatchDownsample expects N={self.input_n}, got {x.shape[1]}")
        if x.shape[2] != self.d_model:
            raise ValueError(f"PatchDownsample expects d_model={self.d_model}, got {x.shape[2]}")
        base = self.patch_proj(x.transpose(1, 2)).transpose(1, 2)  # [B, target_n, D]
        return self.norm(base + self.dropout(self.channel_proj(base)))


# ---------------------------------------------------------------------------
# IA + FFN block (per-variate temporal)
# ---------------------------------------------------------------------------


class IABlock(nn.Module):
    """Integrated Attention + FFN with pre-norm residual."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        ma_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.ia = IntegratedAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            ma_kernel_size=ma_kernel_size,
        )
        self.ffn = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ia(x)
        x = self.ffn(x)
        return x


# ---------------------------------------------------------------------------
# CA + FFN block (cross-variate)
# ---------------------------------------------------------------------------


class CABlock(nn.Module):
    """Cointegrated Attention + FFN with pre-norm residual."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.ca = CointegratedAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.ffn = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ca(x)
        x = self.ffn(x)
        return x


# ---------------------------------------------------------------------------
# Full TimeBridge block: IA → Downsample → CA
# ---------------------------------------------------------------------------


class TimeBridgeBlock(nn.Module):
    """One TimeBridge block: Integrated Attention → Downsample → Cointegrated Attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        input_n: int,
        target_n: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        ma_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.ia_block = IABlock(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
            ma_kernel_size=ma_kernel_size,
        )
        self.downsample = PatchDownsample(
            d_model=d_model,
            input_n=int(input_n),
            target_n=int(target_n),
            dropout=dropout,
        )
        self.ca_block = CABlock(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
        )

    def forward(self, x: torch.Tensor, *, n_variates: int) -> tuple[torch.Tensor, int]:
        # x: [B*F, N, D]
        BxF, N, D = x.shape

        # 1) Integrated Attention (per-variate temporal)
        x = self.ia_block(x)  # [B*F, N, D]

        # 2) Patch Downsampling
        x = self.downsample(x)  # [B*F, N', D]
        N_down = x.shape[1]

        # 3) Cointegrated Attention (cross-variate)
        B = BxF // n_variates
        x = x.reshape(B, n_variates, N_down, D)  # [B, F, N', D]
        x = x.transpose(1, 2).reshape(B * N_down, n_variates, D)  # [B*N', F, D]
        x = self.ca_block(x)  # [B*N', F, D]
        x = x.reshape(B, N_down, n_variates, D)  # [B, N', F, D]
        x = x.transpose(1, 2).reshape(B * n_variates, N_down, D)  # [B*F, N', D]

        return x, int(N_down)


# ---------------------------------------------------------------------------
# TimeBridge Model
# ---------------------------------------------------------------------------


class TimeBridgeModel(nn.Module):
    """TimeBridge adapted for model-bench horizon prediction.

    Architecture follows Liu et al., ICLR 2025 with factor-bench adaptations:

    1. Patch Embedding — non-overlapping patches → linear projection to D,
       plus learnable variate and temporal patch positional embeddings
    2. Stacked TimeBridge blocks, each:
       a. Integrated Attention — detrended Q/K, original V, per-variate
       b. Patch Downsampling — linear patch-axis resampling with residual channel projection
       c. Cointegrated Attention — cross-variate, no detrend, preserves cointegration
    3. Attention pooling over variates and patches → MLP head → [B, K]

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
        e_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        activation: str = "gelu",
        patch_len: int = 8,
        downsample_ratio: float = 0.5,
        ma_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if seq_len <= 0 or input_dim <= 0 or output_dim <= 0:
            raise ValueError("seq_len, input_dim, and output_dim must all be positive.")
        if d_model <= 0 or n_heads <= 0 or e_layers <= 0 or d_ff <= 0:
            raise ValueError("d_model, n_heads, e_layers, and d_ff must all be positive.")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if patch_len <= 0 or seq_len % patch_len != 0:
            raise ValueError(f"patch_len ({patch_len}) must evenly divide seq_len ({seq_len}).")

        self.seq_len = int(seq_len)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.d_model = int(d_model)
        self.patch_len = int(patch_len)
        self.n_patches = self.seq_len // self.patch_len

        # Compute patch counts through progressive downsampling.
        # Each block scales the patch count until we reach 1.
        ds_ratio = float(downsample_ratio)
        if not math.isfinite(ds_ratio) or ds_ratio <= 0.0 or ds_ratio >= 1.0:
            raise ValueError(
                f"downsample_ratio must be finite and in (0, 1), got {downsample_ratio}"
            )
        patch_counts = [self.n_patches]

        for _ in range(int(e_layers)):
            cur = patch_counts[-1]
            if cur <= 1:
                break  # cannot downsample further
            nxt = max(int(cur * ds_ratio), 1)
            if nxt >= cur:
                nxt = max(cur - 1, 1)
            patch_counts.append(nxt)

        # Build only as many blocks as we have valid (input_n > target_n) pairs
        valid_pairs = []
        for i in range(len(patch_counts) - 1):
            if patch_counts[i] > patch_counts[i + 1]:
                valid_pairs.append((patch_counts[i], patch_counts[i + 1]))
        self._effective_layers = len(valid_pairs)

        # Patch embedding + learnable variate and patch positional embeddings
        self.patch_embed = nn.Linear(int(patch_len), int(d_model))
        self.variate_embedding = nn.Parameter(torch.empty(1, self.input_dim, 1, self.d_model))
        self.patch_pos_embedding = nn.Parameter(torch.empty(1, 1, self.n_patches, self.d_model))
        nn.init.normal_(self.variate_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.patch_pos_embedding, mean=0.0, std=0.02)

        # TimeBridge blocks
        self.blocks = nn.ModuleList()
        for input_n, target_n in valid_pairs:
            self.blocks.append(
                TimeBridgeBlock(
                    d_model=int(d_model),
                    n_heads=int(n_heads),
                    d_ff=int(d_ff),
                    input_n=int(input_n),
                    target_n=int(target_n),
                    dropout=float(dropout),
                    activation=str(activation),
                    ma_kernel_size=int(ma_kernel_size),
                )
            )

        self.final_patches = int(patch_counts[-1])

        # Attention pooling: learned query attends over (variates × patches) positions
        self.pool_query = nn.Linear(int(d_model), 1)

        # Output head
        self.head = nn.Sequential(
            nn.Linear(int(d_model), int(d_model)),
            _build_activation(str(activation)),
            nn.Dropout(float(dropout)),
            nn.Linear(int(d_model), int(output_dim)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"TimeBridgeModel expects [B, T, F], got shape={tuple(x.shape)}")
        if x.shape[1] != self.seq_len:
            raise ValueError(
                f"TimeBridgeModel expects seq_len={self.seq_len}, got {int(x.shape[1])}"
            )
        if x.shape[2] != self.input_dim:
            raise ValueError(
                f"TimeBridgeModel expects input_dim={self.input_dim}, got {int(x.shape[2])}"
            )

        B, T, F = x.shape

        # ---- 1. Patch Embedding ----
        # [B, T, F] → transpose to [B, F, T]
        x = x.transpose(1, 2)  # [B, F, T]
        # Non-overlapping patches: [B, F, T] → [B, F, N, patch_len]
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)
        # x: [B, F, N, patch_len]
        x = self.patch_embed(x)  # [B, F, N, D]
        x = x + self.variate_embedding + self.patch_pos_embedding

        B_f, F_var = B, int(F)
        N_patches = x.shape[2]
        D_model = x.shape[3]

        # Flatten B and F for per-variate processing
        x = x.reshape(B_f * F_var, N_patches, D_model)  # [B*F, N, D]

        # ---- 2. TimeBridge blocks ----
        for block in self.blocks:
            x, _ = block(x, n_variates=F_var)  # [B*F, N', D]

        N_final = x.shape[1]  # final number of patches

        # ---- 3. Attention pooling + prediction ----
        # Reshape to separate B and F: [B*F, N', D] → [B, F, N', D]
        x = x.reshape(B_f, F_var, N_final, D_model)
        # Flatten variate and patch dims: [B, F*N', D]
        x = x.reshape(B_f, F_var * N_final, D_model)
        # Learned attention over (variate, patch) positions
        scores = self.pool_query(x).squeeze(-1)  # [B, F*N']
        attn = torch.softmax(scores, dim=-1)  # [B, F*N']
        x = torch.sum(x * attn.unsqueeze(-1), dim=1)  # [B, D]
        return self.head(x)  # [B, K]


# ---------------------------------------------------------------------------
# model-bench entrypoint
# ---------------------------------------------------------------------------


def build_model(model_config: dict[str, Any]) -> nn.Module:
    """Build a model-bench-compatible TimeBridge model.

    The model uses ``seq_len``, ``input_dim``, and ``output_dim`` from the
    resolved dataset metadata.  Other hyperparameters are passed via
    ``params`` in the YAML config.
    """
    params = dict(TIMEBRIDGE_DEFAULTS)
    params.update(model_config.get("params", {}))

    return TimeBridgeModel(
        seq_len=int(model_config["seq_len"]),
        input_dim=int(model_config["input_dim"]),
        output_dim=int(model_config["output_dim"]),
        d_model=int(params["d_model"]),
        n_heads=int(params["n_heads"]),
        e_layers=int(params["e_layers"]),
        d_ff=int(params["d_ff"]),
        dropout=float(params["dropout"]),
        activation=str(params["activation"]),
        patch_len=int(params["patch_len"]),
        downsample_ratio=float(params["downsample_ratio"]),
        ma_kernel_size=int(params["ma_kernel_size"]),
    )
