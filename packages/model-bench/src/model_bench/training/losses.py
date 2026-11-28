"""Unified training loss definitions."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .correlation import mean_group_ic_torch


class BaseLoss:
    """Base callable loss wrapper."""

    name = "base"

    def __call__(self, outputs: dict[str, Any], batch: dict[str, Any]) -> torch.Tensor:
        raise NotImplementedError


class MSELoss(BaseLoss):
    name = "mse"

    def __call__(self, outputs: dict[str, Any], batch: dict[str, Any]) -> torch.Tensor:
        return F.mse_loss(outputs["pred"], batch["y"])


class MAELoss(BaseLoss):
    name = "mae"

    def __call__(self, outputs: dict[str, Any], batch: dict[str, Any]) -> torch.Tensor:
        return F.l1_loss(outputs["pred"], batch["y"])


class HuberLoss(BaseLoss):
    name = "huber"

    def __init__(self, delta: float = 1.0) -> None:
        self.delta = float(delta)

    def __call__(self, outputs: dict[str, Any], batch: dict[str, Any]) -> torch.Tensor:
        return F.huber_loss(outputs["pred"], batch["y"], delta=self.delta)


class ICLoss(BaseLoss):
    name = "ic"

    def __init__(self, eps: float = 1.0e-8, min_group_size: int = 2) -> None:
        self.eps = float(eps)
        self.min_group_size = int(min_group_size)

    def __call__(self, outputs: dict[str, Any], batch: dict[str, Any]) -> torch.Tensor:
        return _safe_ic_term(
            preds=outputs["pred"],
            targets=batch["y"],
            group_keys=batch["datetime"],
            eps=self.eps,
            min_group_size=self.min_group_size,
        )


class ICMSELoss(BaseLoss):
    name = "ic_mse"

    def __init__(
        self,
        ic_weight: float = 1.0,
        mse_weight: float = 1.0,
        eps: float = 1.0e-8,
        min_group_size: int = 2,
    ) -> None:
        self.ic_weight = float(ic_weight)
        self.mse_weight = float(mse_weight)
        self.eps = float(eps)
        self.min_group_size = int(min_group_size)

    def __call__(self, outputs: dict[str, Any], batch: dict[str, Any]) -> torch.Tensor:
        pred = outputs["pred"].float()
        target = batch["y"].float()
        ic_term = _safe_ic_term(
            preds=pred,
            targets=target,
            group_keys=batch["datetime"],
            eps=self.eps,
            min_group_size=self.min_group_size,
        )
        mse_term = F.mse_loss(pred, target)
        return self.ic_weight * ic_term + self.mse_weight * mse_term


class CrossEntropyLoss(BaseLoss):
    name = "cross_entropy"

    def __call__(self, outputs: dict[str, Any], batch: dict[str, Any]) -> torch.Tensor:
        logits = outputs["logits"] if "logits" in outputs else outputs["pred"]
        target = batch["y"].long().view(-1)
        return F.cross_entropy(logits, target)


def build_loss(loss_config: dict[str, Any]) -> BaseLoss:
    """Build a unified loss object from config."""
    name = str(loss_config.get("name", "mse")).strip().lower()
    if name == "mse":
        return MSELoss()
    if name == "mae":
        return MAELoss()
    if name == "huber":
        return HuberLoss(delta=float(loss_config.get("delta", 1.0)))
    if name == "ic":
        return ICLoss(
            eps=float(loss_config.get("eps", 1.0e-8)),
            min_group_size=int(loss_config.get("min_group_size", 2)),
        )
    if name == "ic_mse":
        return ICMSELoss(
            ic_weight=float(loss_config.get("ic_weight", 1.0)),
            mse_weight=float(loss_config.get("mse_weight", 1.0)),
            eps=float(loss_config.get("eps", 1.0e-8)),
            min_group_size=int(loss_config.get("min_group_size", 2)),
        )
    if name in {"cross_entropy", "ce"}:
        return CrossEntropyLoss()
    raise ValueError(f"Unsupported loss: {name}")


def _safe_ic_term(
    preds: torch.Tensor,
    targets: torch.Tensor,
    group_keys: list[str] | tuple[str, ...],
    eps: float,
    min_group_size: int,
) -> torch.Tensor:
    """Return a numerically stable IC loss term for a single batch."""
    pred = preds.float()
    target = targets.float()
    try:
        return -mean_group_ic_torch(
            preds=pred,
            targets=target,
            group_keys=group_keys,
            eps=eps,
            min_group_size=min_group_size,
        )
    except ValueError:
        # If a batch degenerates to constant cross-sectional predictions,
        # keep training alive and let the non-IC terms or future batches recover.
        return pred.sum() * 0.0
