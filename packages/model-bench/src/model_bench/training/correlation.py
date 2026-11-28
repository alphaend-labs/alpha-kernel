"""Cross-sectional correlation helpers for IC-style objectives and metrics."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence

import numpy as np
import torch


def columnwise_group_ic_torch(
    preds: torch.Tensor,
    targets: torch.Tensor,
    group_keys: Sequence[str],
    eps: float = 1.0e-8,
    min_group_size: int = 2,
) -> torch.Tensor:
    """Compute mean cross-sectional Pearson IC for each target column."""
    preds = preds.to(dtype=torch.float32)
    targets = targets.to(dtype=torch.float32)

    if preds.ndim == 1:
        preds = preds.unsqueeze(-1)
    if targets.ndim == 1:
        targets = targets.unsqueeze(-1)
    if preds.shape != targets.shape:
        raise ValueError(
            f"IC correlation requires matching shapes, got {tuple(preds.shape)} and {tuple(targets.shape)}."
        )
    if preds.shape[0] != len(group_keys):
        raise ValueError(
            "IC correlation requires one group key per sample: "
            f"{preds.shape[0]} samples vs {len(group_keys)} keys."
        )

    group_map: OrderedDict[str, list[int]] = OrderedDict()
    for idx, key in enumerate(group_keys):
        group_map.setdefault(str(key), []).append(idx)

    sum_corr = torch.zeros(preds.shape[1], device=preds.device, dtype=preds.dtype)
    count_corr = torch.zeros(preds.shape[1], device=preds.device, dtype=preds.dtype)

    for indices in group_map.values():
        if len(indices) < int(min_group_size):
            continue

        index_tensor = torch.as_tensor(indices, device=preds.device, dtype=torch.long)
        pred_group = preds.index_select(0, index_tensor)
        target_group = targets.index_select(0, index_tensor)

        pred_centered = pred_group - pred_group.mean(dim=0, keepdim=True)
        target_centered = target_group - target_group.mean(dim=0, keepdim=True)

        pred_norm = torch.sqrt((pred_centered**2).sum(dim=0))
        target_norm = torch.sqrt((target_centered**2).sum(dim=0))
        valid = (pred_norm > eps) & (target_norm > eps)
        if not torch.any(valid):
            continue

        corr = torch.zeros_like(pred_norm)
        corr[valid] = (pred_centered[:, valid] * target_centered[:, valid]).sum(dim=0) / (
            pred_norm[valid] * target_norm[valid]
        )
        sum_corr = sum_corr + corr
        count_corr = count_corr + valid.to(dtype=preds.dtype)

    if not torch.any(count_corr > 0):
        raise ValueError(
            "Unable to compute IC: no valid datetime groups were found. "
            "IC-based training expects at least one cross-sectional group with "
            f"{min_group_size}+ samples."
        )

    mean_corr = torch.full_like(sum_corr, float("nan"))
    valid_cols = count_corr > 0
    mean_corr[valid_cols] = sum_corr[valid_cols] / count_corr[valid_cols]
    return mean_corr


def mean_group_ic_torch(
    preds: torch.Tensor,
    targets: torch.Tensor,
    group_keys: Sequence[str],
    eps: float = 1.0e-8,
    min_group_size: int = 2,
) -> torch.Tensor:
    """Compute the mean IC across all valid target columns."""
    columnwise = columnwise_group_ic_torch(
        preds=preds,
        targets=targets,
        group_keys=group_keys,
        eps=eps,
        min_group_size=min_group_size,
    )
    valid = torch.isfinite(columnwise)
    if not torch.any(valid):
        raise ValueError("No valid IC columns were produced.")
    return columnwise[valid].mean()


def columnwise_group_ic_numpy(
    preds: np.ndarray,
    targets: np.ndarray,
    group_keys: Sequence[str],
    eps: float = 1.0e-8,
    min_group_size: int = 2,
) -> np.ndarray:
    """Numpy wrapper for group-wise IC computation."""
    preds_t = torch.as_tensor(preds, dtype=torch.float32)
    targets_t = torch.as_tensor(targets, dtype=torch.float32)
    result = columnwise_group_ic_torch(
        preds=preds_t,
        targets=targets_t,
        group_keys=group_keys,
        eps=eps,
        min_group_size=min_group_size,
    )
    return result.detach().cpu().numpy()
