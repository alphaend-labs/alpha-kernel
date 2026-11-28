"""Training loops for vendored Kronos tokenizer and predictor finetuning."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .kronos_common import seed_everything
from .kronos_datasets import FeaturePanelWindowDataset
from .kronos_provider import build_random_predictor_from_config, build_random_tokenizer_from_config


def _should_show_progress(show_progress: bool) -> bool:
    return bool(show_progress and sys.stderr.isatty())


def train_kronos_tokenizer_on_feature_panel(
    *,
    modules,
    feature_panel_df,
    tokenizer_path: str | Path,
    output_dir: str | Path,
    lookback_window: int,
    predict_window: int,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    clip: float,
    seed: int,
    device: str,
    max_train_windows: int | None,
    max_val_windows: int | None,
    use_pretrained: bool,
    logger: Any,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Finetune the vendored Kronos tokenizer on a multi-instrument feature panel."""
    seed_everything(seed)
    train_dataset = FeaturePanelWindowDataset(
        feature_panel_df,
        split_name="train",
        lookback_window=lookback_window,
        predict_window=predict_window,
        clip=clip,
        max_windows=max_train_windows,
        seed=seed,
    )
    val_dataset = FeaturePanelWindowDataset(
        feature_panel_df,
        split_name="valid",
        lookback_window=lookback_window,
        predict_window=predict_window,
        clip=clip,
        max_windows=max_val_windows,
        seed=seed + 1,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError(
            "Tokenizer finetune dataset is empty. Check split sizes and window settings."
        )

    if use_pretrained:
        tokenizer = modules.KronosTokenizer.from_pretrained(str(tokenizer_path))
    else:
        tokenizer = build_random_tokenizer_from_config(
            modules=modules, reference_path=tokenizer_path
        )
    tokenizer = tokenizer.to(device)

    optimizer = torch.optim.AdamW(
        tokenizer.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    total_train_steps = max(len(train_loader) * max(int(epochs), 1), 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_train_steps,
        eta_min=float(learning_rate) * 0.1,
    )

    best_val_loss = float("inf")
    best_output_dir = Path(output_dir)
    best_output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    tokenizer.save_pretrained(str(best_output_dir))
    saved_checkpoint = True
    progress_enabled = _should_show_progress(show_progress)
    logger.info(
        "Tokenizer scheduler: cosine_annealing | steps=%d | lr=%.3e | eta_min=%.3e",
        total_train_steps,
        float(learning_rate),
        float(learning_rate) * 0.1,
    )

    for epoch in range(1, int(epochs) + 1):
        tokenizer.train()
        train_losses: list[float] = []
        encountered_non_finite = False
        train_iter = tqdm(
            train_loader,
            total=len(train_loader),
            desc=f"Tokenizer train {epoch}/{int(epochs)}",
            unit="batch",
            leave=False,
            dynamic_ncols=True,
            disable=not progress_enabled,
        )
        for batch_x, _ in train_iter:
            batch_x = batch_x.to(device, non_blocking=True)
            (z_pre, z_full), bsq_loss, _, _ = tokenizer(batch_x)
            recon_pre = F.mse_loss(z_pre, batch_x)
            recon_full = F.mse_loss(z_full, batch_x)
            loss = (recon_pre + recon_full + bsq_loss) / 2.0

            if not bool(torch.isfinite(loss).item()):
                logger.warning(
                    "Tokenizer encountered non-finite loss; stopping finetune early for this run. "
                    "recon_pre=%s recon_full=%s bsq_loss=%s",
                    float(recon_pre.detach().cpu())
                    if bool(torch.isfinite(recon_pre).item())
                    else "NaN",
                    float(recon_full.detach().cpu())
                    if bool(torch.isfinite(recon_full).item())
                    else "NaN",
                    float(bsq_loss.detach().cpu())
                    if bool(torch.isfinite(bsq_loss).item())
                    else "NaN",
                )
                encountered_non_finite = True
                break

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tokenizer.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()
            train_losses.append(float(loss.item()))
            if progress_enabled:
                train_iter.set_postfix(loss=f"{float(loss.item()):.4f}")

        tokenizer.eval()
        val_losses: list[float] = []
        if not encountered_non_finite:
            val_iter = tqdm(
                val_loader,
                total=len(val_loader),
                desc=f"Tokenizer valid {epoch}/{int(epochs)}",
                unit="batch",
                leave=False,
                dynamic_ncols=True,
                disable=not progress_enabled,
            )
            with torch.no_grad():
                for batch_x, _ in val_iter:
                    batch_x = batch_x.to(device, non_blocking=True)
                    (_, z_full), _, _, _ = tokenizer(batch_x)
                    val_loss = F.mse_loss(z_full, batch_x)
                    val_losses.append(float(val_loss.item()))
                    if progress_enabled:
                        val_iter.set_postfix(loss=f"{float(val_loss.item()):.4f}")

        avg_train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        avg_val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
            }
        )
        logger.info(
            "Tokenizer epoch %d/%d | train_loss=%.6f | val_loss=%.6f",
            epoch,
            int(epochs),
            avg_train_loss,
            avg_val_loss,
        )
        if np.isfinite(avg_val_loss) and avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            tokenizer.save_pretrained(str(best_output_dir))
            saved_checkpoint = True

        if encountered_non_finite:
            break

    if not saved_checkpoint:
        logger.warning(
            "Tokenizer did not produce a finite validation improvement; saving final weights to %s",
            best_output_dir,
        )
        tokenizer.save_pretrained(str(best_output_dir))
        best_val_loss = float(history[-1]["val_loss"]) if history else float("nan")

    resolved_best_val_loss = best_val_loss if np.isfinite(best_val_loss) else float("nan")
    return {
        "best_val_loss": resolved_best_val_loss,
        "train_windows": len(train_dataset),
        "val_windows": len(val_dataset),
        "history": history,
        "best_model_path": str(best_output_dir),
    }


def train_kronos_predictor_on_feature_panel(
    *,
    modules,
    feature_panel_df,
    tokenizer_model_path: str | Path,
    predictor_path: str | Path,
    output_dir: str | Path,
    lookback_window: int,
    predict_window: int,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    clip: float,
    seed: int,
    device: str,
    max_train_windows: int | None,
    max_val_windows: int | None,
    use_pretrained_predictor: bool,
    logger: Any,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Finetune the vendored Kronos predictor on a multi-instrument feature panel."""
    seed_everything(seed)
    train_dataset = FeaturePanelWindowDataset(
        feature_panel_df,
        split_name="train",
        lookback_window=lookback_window,
        predict_window=predict_window,
        clip=clip,
        max_windows=max_train_windows,
        seed=seed,
    )
    val_dataset = FeaturePanelWindowDataset(
        feature_panel_df,
        split_name="valid",
        lookback_window=lookback_window,
        predict_window=predict_window,
        clip=clip,
        max_windows=max_val_windows,
        seed=seed + 1,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError(
            "Predictor finetune dataset is empty. Check split sizes and window settings."
        )

    tokenizer = modules.KronosTokenizer.from_pretrained(str(tokenizer_model_path)).to(device)
    tokenizer.eval()
    if use_pretrained_predictor:
        predictor = modules.Kronos.from_pretrained(str(predictor_path))
    else:
        predictor = build_random_predictor_from_config(
            modules=modules, reference_path=predictor_path
        )
    predictor = predictor.to(device)

    optimizer = torch.optim.AdamW(
        predictor.parameters(),
        lr=float(learning_rate),
        betas=(0.9, 0.95),
        weight_decay=float(weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(learning_rate),
        steps_per_epoch=max(len(train_loader), 1),
        epochs=max(int(epochs), 1),
        pct_start=0.03,
        div_factor=10,
    )

    best_val_loss = float("inf")
    best_output_dir = Path(output_dir)
    best_output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    saved_checkpoint = False
    progress_enabled = _should_show_progress(show_progress)

    for epoch in range(1, int(epochs) + 1):
        predictor.train()
        train_losses: list[float] = []
        train_iter = tqdm(
            train_loader,
            total=len(train_loader),
            desc=f"Predictor train {epoch}/{int(epochs)}",
            unit="batch",
            leave=False,
            dynamic_ncols=True,
            disable=not progress_enabled,
        )
        for batch_x, batch_stamp in train_iter:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_stamp = batch_stamp.to(device, non_blocking=True)
            with torch.no_grad():
                token_seq_0, token_seq_1 = tokenizer.encode(batch_x, half=True)

            token_in = [token_seq_0[:, :-1], token_seq_1[:, :-1]]
            token_out = [token_seq_0[:, 1:], token_seq_1[:, 1:]]
            logits = predictor(token_in[0], token_in[1], batch_stamp[:, :-1, :])
            loss, _, _ = predictor.head.compute_loss(
                logits[0],
                logits[1],
                token_out[0],
                token_out[1],
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), max_norm=3.0)
            optimizer.step()
            scheduler.step()
            train_losses.append(float(loss.item()))
            if progress_enabled:
                train_iter.set_postfix(loss=f"{float(loss.item()):.4f}")

        predictor.eval()
        val_losses: list[float] = []
        val_iter = tqdm(
            val_loader,
            total=len(val_loader),
            desc=f"Predictor valid {epoch}/{int(epochs)}",
            unit="batch",
            leave=False,
            dynamic_ncols=True,
            disable=not progress_enabled,
        )
        with torch.no_grad():
            for batch_x, batch_stamp in val_iter:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_stamp = batch_stamp.to(device, non_blocking=True)
                token_seq_0, token_seq_1 = tokenizer.encode(batch_x, half=True)
                token_in = [token_seq_0[:, :-1], token_seq_1[:, :-1]]
                token_out = [token_seq_0[:, 1:], token_seq_1[:, 1:]]
                logits = predictor(token_in[0], token_in[1], batch_stamp[:, :-1, :])
                loss, _, _ = predictor.head.compute_loss(
                    logits[0],
                    logits[1],
                    token_out[0],
                    token_out[1],
                )
                val_losses.append(float(loss.item()))
                if progress_enabled:
                    val_iter.set_postfix(loss=f"{float(loss.item()):.4f}")

        avg_train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        avg_val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
            }
        )
        logger.info(
            "Predictor epoch %d/%d | train_loss=%.6f | val_loss=%.6f",
            epoch,
            int(epochs),
            avg_train_loss,
            avg_val_loss,
        )
        if np.isfinite(avg_val_loss) and avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            predictor.save_pretrained(str(best_output_dir))
            saved_checkpoint = True

    if not saved_checkpoint:
        logger.warning(
            "Predictor did not produce a finite validation improvement; saving final weights to %s",
            best_output_dir,
        )
        predictor.save_pretrained(str(best_output_dir))
        best_val_loss = float(history[-1]["val_loss"]) if history else float("nan")

    return {
        "best_val_loss": best_val_loss,
        "train_windows": len(train_dataset),
        "val_windows": len(val_dataset),
        "history": history,
        "best_model_path": str(best_output_dir),
    }


__all__ = [
    "train_kronos_predictor_on_feature_panel",
    "train_kronos_tokenizer_on_feature_panel",
]
