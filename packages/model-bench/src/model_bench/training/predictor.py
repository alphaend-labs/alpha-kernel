"""Prediction helpers for exporting standardized parquet artifacts."""

from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd
import torch

from .schemas import validate_prediction_frame


def predict_to_frame(
    model: torch.nn.Module,
    loader,
    adapter,
    device: torch.device,
    split: str,
    model_name: str,
    run_id: str,
    label_cols: list[str],
    logger: logging.Logger | None = None,
    progress_log_interval: int = 0,
) -> pd.DataFrame:
    """Run inference and return a standardized long-format prediction frame."""
    model.eval()
    frames: list[pd.DataFrame] = []
    total_batches = _safe_len(loader)
    total_samples = 0
    start_time = time.monotonic()
    with torch.no_grad():
        for batch_idx, raw_batch in enumerate(loader, start=1):
            batch = adapter.prepare_batch(raw_batch, device=device)
            outputs = adapter.forward(model, batch)
            frame = adapter.to_prediction_frame(
                outputs=outputs,
                batch=batch,
                split=split,
                model_name=model_name,
                run_id=run_id,
                label_cols=label_cols,
            )
            frames.append(frame)
            batch_size = _infer_batch_size(batch)
            total_samples += batch_size
            _maybe_log_prediction_progress(
                logger=logger,
                split=split,
                batch_idx=batch_idx,
                total_batches=total_batches,
                total_samples=total_samples,
                start_time=start_time,
                interval=int(progress_log_interval),
            )

    if not frames:
        return pd.DataFrame(
            columns=pd.Index(
                [
                    "datetime",
                    "instrument",
                    "split",
                    "horizon",
                    "pred",
                    "target",
                    "model_name",
                    "run_id",
                ]
            )
        )

    prediction_df = pd.concat(frames, ignore_index=True)
    validate_prediction_frame(prediction_df)
    return prediction_df


def _maybe_log_prediction_progress(
    *,
    logger: logging.Logger | None,
    split: str,
    batch_idx: int,
    total_batches: int | None,
    total_samples: int,
    start_time: float,
    interval: int,
) -> None:
    if logger is None or not _should_log_progress(batch_idx, total_batches, interval):
        return
    elapsed = max(time.monotonic() - start_time, 1.0e-12)
    samples_per_sec = total_samples / elapsed
    eta = _format_eta(_estimate_remaining_seconds(batch_idx, total_batches, elapsed))
    total_display = str(total_batches) if total_batches is not None else "?"
    pct_display = f" | progress={batch_idx / total_batches:.1%}" if total_batches else ""
    logger.info(
        "Predict progress | split=%s | batch=%d/%s%s | samples=%d | %.1f samples/s | eta=%s",
        split,
        batch_idx,
        total_display,
        pct_display,
        total_samples,
        samples_per_sec,
        eta,
    )


def _infer_batch_size(batch: dict[str, Any]) -> int:
    value = batch.get("X")
    if value is not None and hasattr(value, "shape") and value.shape:
        return int(value.shape[0])
    return 0


def _safe_len(obj: Any) -> int | None:
    try:
        value = len(obj)
    except TypeError:
        return None
    return int(value)


def _should_log_progress(
    batch_idx: int,
    total_batches: int | None,
    interval: int,
) -> bool:
    if interval <= 0:
        return False
    if batch_idx % interval == 0:
        return True
    return total_batches is not None and batch_idx == total_batches


def _estimate_remaining_seconds(
    batch_idx: int,
    total_batches: int | None,
    elapsed: float,
) -> float | None:
    if total_batches is None or batch_idx <= 0:
        return None
    remaining_batches = max(total_batches - batch_idx, 0)
    return elapsed * remaining_batches / batch_idx


def _format_eta(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"
