"""Multi-task baseline model with a shared Transformer encoder and per-horizon heads."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from model_bench.training.schemas import label_col_to_horizon

MULTI_TASK_BASELINE_DEFAULTS: dict[str, Any] = {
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


class MultiTaskTransformerModel(nn.Module):
    """Shared Transformer encoder with per-horizon prediction heads.

    Horizon keys are derived dynamically from ``label_cols`` (e.g.
    ``["label_1d", "label_5d", "label_10d"]`` → ``["1d", "5d", "10d"]``).
    When ``label_cols`` is omitted the model falls back to ``["1d", "5d", "10d"]``.

    The model returns a ``dict[str, Tensor]`` keyed by horizon strings for
    consumption by the ``multi_task`` adapter family.
    """

    def __init__(
        self,
        seq_len: int,
        input_dim: int,
        label_cols: list[str] | None = None,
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
        if seq_len <= 0 or input_dim <= 0:
            raise ValueError("seq_len and input_dim must both be positive.")
        if d_model <= 0 or n_heads <= 0 or e_layers <= 0 or d_ff <= 0:
            raise ValueError("d_model, n_heads, e_layers, and d_ff must all be positive.")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        self.seq_len = int(seq_len)
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)

        # Shared backbone -----------------------------------------------------------
        self.input_proj = nn.Linear(self.input_dim, int(d_model))
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.seq_len, int(d_model)))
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

        # --------------------------------------------------------------------------
        # Per-horizon heads
        # --------------------------------------------------------------------------
        act_fn = _build_activation(activation)
        head_drop = nn.Dropout(float(head_dropout))

        # Derive horizon keys from label_cols so heads match the dataset config.
        if label_cols:
            self.task_order: list[str] = [
                label_col_to_horizon(col, i) for i, col in enumerate(label_cols)
            ]
        else:
            self.task_order = ["1d", "5d", "10d"]

        self.heads = nn.ModuleDict(
            {
                key: nn.Sequential(
                    nn.Linear(int(d_model), int(d_model)),
                    act_fn,
                    head_drop,
                    nn.Linear(int(d_model), 1),
                )
                for key in self.task_order
            }
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(
                f"MultiTaskTransformerModel expects [B, T, F], got shape={tuple(x.shape)}"
            )
        if x.shape[1] != self.seq_len:
            raise ValueError(
                f"MultiTaskTransformerModel expects seq_len={self.seq_len}, got {int(x.shape[1])}"
            )
        if x.shape[2] != self.input_dim:
            raise ValueError(
                f"MultiTaskTransformerModel expects input_dim={self.input_dim}, "
                f"got {int(x.shape[2])}"
            )

        # Shared backbone ---------------------------------------------------------
        h = self.input_proj(x)  # [B, T, D]
        h = self.pre_norm(h + self.pos_embedding)
        h = self.encoder(h)  # [B, T, D]
        pooled = h[:, -1, :]  # [B, D]  (last time-step representation)

        # Per-horizon heads -------------------------------------------------------
        return {key: head(pooled) for key, head in self.heads.items()}


# ----------------------------------------------------------------------
# model-bench entry point
# ----------------------------------------------------------------------
def build_model(model_config: dict[str, Any]) -> nn.Module:
    """Build a multi-task vanilla Transformer model.

    Expects the standard resolved model config injected by
    :func:`model_bench.training.model_loader.build_model_from_config`.
    """
    params = dict(MULTI_TASK_BASELINE_DEFAULTS)
    params.update(model_config.get("params", {}))

    return MultiTaskTransformerModel(
        seq_len=int(model_config["seq_len"]),
        input_dim=int(model_config["input_dim"]),
        label_cols=model_config.get("label_cols"),
        d_model=int(params["d_model"]),
        n_heads=int(params["n_heads"]),
        e_layers=int(params["e_layers"]),
        d_ff=int(params["d_ff"]),
        dropout=float(params["dropout"]),
        activation=str(params["activation"]),
        norm_first=bool(params["norm_first"]),
        head_dropout=float(params["head_dropout"]),
    )
