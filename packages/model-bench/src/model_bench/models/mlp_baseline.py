"""A lightweight window-based MLP baseline for training smoke tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn


class WindowMLPBaseline(nn.Module):
    """Flatten [B, T, F] inputs and predict multi-horizon regression targets."""

    def __init__(
        self,
        seq_len: int,
        input_dim: int,
        output_dim: int,
        hidden_dims: Sequence[int],
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if seq_len <= 0 or input_dim <= 0 or output_dim <= 0:
            raise ValueError("seq_len, input_dim, and output_dim must all be positive.")

        flat_dim = int(seq_len) * int(input_dim)
        dims = [flat_dim, *[int(dim) for dim in hidden_dims], int(output_dim)]

        layers: list[nn.Module] = []
        for in_dim, out_dim in zip(dims[:-2], dims[1:-1], strict=False):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
        layers.append(nn.Linear(dims[-2], dims[-1]))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"WindowMLPBaseline expects [B, T, F], got shape={tuple(x.shape)}")
        return self.network(x.reshape(x.shape[0], -1))


def build_model(model_config: dict[str, Any]) -> nn.Module:
    """Build the baseline model from the resolved training config."""
    params = model_config.get("params", {})
    hidden_dims = params.get("hidden_dims", [256, 128])
    dropout = float(params.get("dropout", 0.1))

    return WindowMLPBaseline(
        seq_len=int(model_config["seq_len"]),
        input_dim=int(model_config["input_dim"]),
        output_dim=int(model_config["output_dim"]),
        hidden_dims=hidden_dims,
        dropout=dropout,
    )
