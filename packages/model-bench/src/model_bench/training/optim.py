"""Optimizer and scheduler builders."""

from __future__ import annotations

import torch


def build_optimizer(model: torch.nn.Module, train_config: dict):
    """Build the optimizer for the training run."""
    optimizer_cfg = train_config.get("optimizer", {})
    name = str(optimizer_cfg.get("name", "adam")).strip().lower()
    lr = float(train_config["lr"])
    weight_decay = float(train_config.get("weight_decay", 0.0))

    if name == "adam":
        betas_cfg = optimizer_cfg.get("betas", [0.9, 0.999])
        betas = (float(betas_cfg[0]), float(betas_cfg[1]))
        eps = float(optimizer_cfg.get("eps", 1.0e-8))
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
        )

    raise ValueError(f"Unsupported optimizer: {name}")


def build_scheduler(optimizer, train_config: dict):
    """Build an optional LR scheduler."""
    scheduler_cfg = train_config.get("scheduler", {})
    name = str(scheduler_cfg.get("name", "none")).strip().lower()

    if name in {"none", "", "null"}:
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(scheduler_cfg.get("t_max", train_config["max_epochs"])),
            eta_min=float(scheduler_cfg.get("eta_min", 0.0)),
        )
    raise ValueError(f"Unsupported scheduler: {name}")
