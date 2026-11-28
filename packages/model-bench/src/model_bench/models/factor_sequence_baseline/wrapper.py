"""CNN + LSTM baseline for generic factor sequence windows."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class FactorSeqCNNLSTM(nn.Module):
    """1D CNN + LSTM regression head for generic factor windows [B, T, F]."""

    def __init__(self, seq_len: int, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.conv = nn.Sequential(
            nn.Conv1d(self.input_dim, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.01),
        )
        self.lstm = nn.LSTM(input_size=64, hidden_size=64, num_layers=1, batch_first=True)
        self.head = nn.Linear(64, self.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"FactorSeqCNNLSTM expects [B, T, F], got shape {tuple(x.shape)}.")
        if x.shape[1] != self.seq_len:
            raise ValueError(
                f"FactorSeqCNNLSTM expects seq_len={self.seq_len}, got {int(x.shape[1])}."
            )
        if x.shape[2] != self.input_dim:
            raise ValueError(
                f"FactorSeqCNNLSTM expects input_dim={self.input_dim}, got {int(x.shape[2])}."
            )
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(h)
        return self.head(out[:, -1, :])


def build_model(config: dict[str, Any]) -> nn.Module:
    """Build a generic factor sequence CNN+LSTM baseline from model config."""
    params = dict(config.get("params", {}) or {})
    input_dim = int(config.get("input_dim", params.pop("input_dim", 0)))
    output_dim = int(config.get("output_dim", params.pop("output_dim", 1)))
    seq_len = int(config.get("seq_len", params.pop("seq_len", 0)))
    if seq_len <= 0:
        raise ValueError("FactorSeqCNNLSTM requires a positive seq_len.")
    if input_dim <= 0:
        raise ValueError("FactorSeqCNNLSTM requires a positive input_dim.")
    if output_dim <= 0:
        raise ValueError("FactorSeqCNNLSTM requires a positive output_dim.")
    return FactorSeqCNNLSTM(seq_len=seq_len, input_dim=input_dim, output_dim=output_dim)
