"""PyTorch training loop for model-bench."""

from __future__ import annotations

import time
from contextlib import nullcontext
from typing import Any

import numpy as np
import pandas as pd
import torch

from model_bench.core.context import RunContext

from .io import load_checkpoint, save_checkpoint
from .metrics import compute_metric_dict
from .predictor import predict_to_frame
from .schemas import validate_batch_dict


class TorchTrainer:
    """Minimal PyTorch trainer using adapters and standardized artifacts."""

    def __init__(
        self,
        model: torch.nn.Module,
        adapter,
        loss_fn,
        metrics: list,
        optimizer,
        scheduler,
        train_config: dict[str, Any],
        ctx: RunContext,
        device: torch.device,
        label_cols: list[str],
        model_name: str,
    ) -> None:
        self.model = model.to(device)
        self.adapter = adapter
        self.loss_fn = loss_fn
        self.metrics = metrics
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_config = train_config
        self.ctx = ctx
        self.device = device
        self.label_cols = list(label_cols)
        self.model_name = model_name
        self.primary_metric = str(train_config.get("primary_metric", "loss"))
        self.patience = int(train_config.get("patience", 5))
        self.grad_clip_norm = train_config.get("grad_clip_norm")
        self.progress_log_interval = max(0, int(train_config.get("progress_log_interval", 0)))
        self.use_amp = bool(train_config.get("amp", False)) and device.type == "cuda"
        self.scaler = _build_grad_scaler(device_type=device.type, enabled=self.use_amp)

        checkpointing_cfg = train_config.get("checkpointing", {})
        self.retain_epoch_checkpoints = bool(checkpointing_cfg.get("retain_epochs", False))
        self.epoch_checkpoint_interval = int(checkpointing_cfg.get("interval", 1))
        self.epoch_checkpoint_include_optimizer = bool(
            checkpointing_cfg.get("include_optimizer_state", False)
        )

        self.best_checkpoint_path = ctx.paths.checkpoints_dir / "best.pt"
        self.last_checkpoint_path = ctx.paths.checkpoints_dir / "last.pt"
        self.epoch_checkpoints_dir = ctx.paths.checkpoints_dir / "epochs"
        self.epoch_checkpoint_paths: list[str] = []

    def fit(self, train_loader, valid_loader) -> dict[str, Any]:
        """Run the training loop and persist checkpoints."""
        max_epochs = int(self.train_config["max_epochs"])
        best_metric = float("inf")
        best_epoch = -1
        best_val_record: dict[str, Any] | None = None
        wait = 0
        stopped_epoch = 0
        train_history: list[dict[str, Any]] = []
        val_history: list[dict[str, Any]] = []

        for epoch in range(1, max_epochs + 1):
            stopped_epoch = epoch
            train_stats = self._run_train_epoch(
                train_loader,
                epoch=epoch,
                max_epochs=max_epochs,
            )
            valid_stats = self._run_valid_epoch(
                valid_loader,
                epoch=epoch,
                max_epochs=max_epochs,
            )

            train_history.append({"epoch": epoch, **train_stats})
            val_history.append({"epoch": epoch, **valid_stats})

            self._save_checkpoint(
                path=self.last_checkpoint_path,
                epoch=epoch,
                metric_value=valid_stats.get(self.primary_metric, valid_stats["loss"]),
                is_best=False,
            )

            current_metric = float(valid_stats.get(self.primary_metric, valid_stats["loss"]))
            improved = current_metric < best_metric
            if improved:
                best_metric = current_metric
                best_epoch = epoch
                best_val_record = {"epoch": epoch, **valid_stats}
                wait = 0
                self._save_checkpoint(
                    path=self.best_checkpoint_path,
                    epoch=epoch,
                    metric_value=current_metric,
                    is_best=True,
                )
            else:
                wait += 1

            self._maybe_save_epoch_checkpoint(
                epoch=epoch,
                metric_value=current_metric,
                validation_metrics=valid_stats,
            )

            metric_display_parts = []
            for metric_name in ["ic", "mse", "mae", "rmse"]:
                if metric_name in valid_stats:
                    metric_display_parts.append(
                        f"{metric_name}={float(valid_stats[metric_name]):.6f}"
                    )
            metric_display = " | ".join(metric_display_parts)

            self.ctx.logger.info(
                "Epoch %d/%d | train_loss=%.6f | valid_loss=%.6f | %s=%.6f%s%s",
                epoch,
                max_epochs,
                float(train_stats["loss"]),
                float(valid_stats["loss"]),
                self.primary_metric,
                current_metric,
                " | " if metric_display else "",
                metric_display,
            )

            if self.scheduler is not None:
                self.scheduler.step()

            if wait >= self.patience:
                self.ctx.logger.info(
                    "Early stopping triggered at epoch %d (patience=%d).",
                    epoch,
                    self.patience,
                )
                break

        return {
            "best_epoch": best_epoch,
            "best_metric": best_metric,
            "primary_metric": self.primary_metric,
            "best_val_metrics": best_val_record or {},
            "stopped_epoch": stopped_epoch,
            "train_history": train_history,
            "val_history": val_history,
            "best_checkpoint_path": str(self.best_checkpoint_path),
            "last_checkpoint_path": str(self.last_checkpoint_path),
            "epoch_checkpoint_paths": list(self.epoch_checkpoint_paths),
        }

    def predict(self, loader, split: str) -> pd.DataFrame:
        """Generate a standardized prediction frame for the given split."""
        return predict_to_frame(
            model=self.model,
            loader=loader,
            adapter=self.adapter,
            device=self.device,
            split=split,
            model_name=self.model_name,
            run_id=self.ctx.run_id,
            label_cols=self.label_cols,
            logger=self.ctx.logger,
            progress_log_interval=self.progress_log_interval,
        )

    def load_checkpoint_state(self, path: str) -> dict[str, Any]:
        """Load a saved checkpoint into the current model instance."""
        checkpoint = load_checkpoint(path, map_location=str(self.device))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        return checkpoint

    def load_best_checkpoint(self) -> dict[str, Any]:
        """Restore the best checkpoint tracked during fit()."""
        return self.load_checkpoint_state(str(self.best_checkpoint_path))

    def _run_train_epoch(self, loader, *, epoch: int, max_epochs: int) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        start_time = time.monotonic()
        total_batches = _safe_len(loader)

        for batch_idx, raw_batch in enumerate(loader, start=1):
            validate_batch_dict(raw_batch)
            batch = self.adapter.prepare_batch(raw_batch, device=self.device)
            batch_size = int(self.adapter.extract_targets(batch).shape[0])

            self.optimizer.zero_grad(set_to_none=True)
            with _autocast_context(device_type=self.device.type, enabled=self.use_amp):
                outputs = self.adapter.forward(self.model, batch)
                loss = self.loss_fn(outputs, batch)

            self.scaler.scale(loss).backward()
            if self.grad_clip_norm is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=float(self.grad_clip_norm),
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            self._maybe_log_loop_progress(
                phase="train",
                epoch=epoch,
                max_epochs=max_epochs,
                batch_idx=batch_idx,
                total_batches=total_batches,
                total_samples=total_samples,
                total_loss=total_loss,
                start_time=start_time,
            )

        avg_loss = total_loss / max(total_samples, 1)
        return {"loss": avg_loss}

    def _run_valid_epoch(self, loader, *, epoch: int, max_epochs: int) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        preds_list: list[np.ndarray] = []
        targets_list: list[np.ndarray] = []
        datetime_list: list[str] = []
        start_time = time.monotonic()
        total_batches = _safe_len(loader)

        with torch.no_grad():
            for batch_idx, raw_batch in enumerate(loader, start=1):
                validate_batch_dict(raw_batch)
                batch = self.adapter.prepare_batch(raw_batch, device=self.device)
                outputs = self.adapter.forward(self.model, batch)
                loss = self.loss_fn(outputs, batch)

                pred = self.adapter.extract_predictions(outputs).detach().cpu().numpy()
                target = self.adapter.extract_targets(batch).detach().cpu().numpy()
                preds_list.append(pred)
                targets_list.append(target)
                datetime_list.extend([str(item) for item in batch["datetime"]])

                batch_size = int(self.adapter.extract_targets(batch).shape[0])
                total_loss += float(loss.item()) * batch_size
                total_samples += batch_size
                self._maybe_log_loop_progress(
                    phase="valid",
                    epoch=epoch,
                    max_epochs=max_epochs,
                    batch_idx=batch_idx,
                    total_batches=total_batches,
                    total_samples=total_samples,
                    total_loss=total_loss,
                    start_time=start_time,
                )

        avg_loss = total_loss / max(total_samples, 1)
        if preds_list:
            preds = np.concatenate(preds_list, axis=0)
            targets = np.concatenate(targets_list, axis=0)
            metric_dict = compute_metric_dict(
                preds=preds,
                targets=targets,
                metrics=self.metrics,
                label_cols=self.label_cols,
                metadata={"datetime": datetime_list},
            )
        else:
            metric_dict = {}
        return {"loss": avg_loss, **metric_dict}

    def _maybe_save_epoch_checkpoint(
        self,
        *,
        epoch: int,
        metric_value: float,
        validation_metrics: dict[str, float],
    ) -> None:
        if not self.retain_epoch_checkpoints:
            return
        if epoch % self.epoch_checkpoint_interval != 0:
            return

        path = self.epoch_checkpoints_dir / f"epoch_{epoch:04d}.pt"
        self._save_checkpoint(
            path=path,
            epoch=epoch,
            metric_value=metric_value,
            is_best=False,
            include_optimizer_state=self.epoch_checkpoint_include_optimizer,
            diagnostic_only=True,
            validation_metrics=validation_metrics,
        )
        self.epoch_checkpoint_paths.append(str(path))

    def _save_checkpoint(
        self,
        path,
        epoch: int,
        metric_value: float,
        is_best: bool,
        *,
        include_optimizer_state: bool = True,
        diagnostic_only: bool = False,
        validation_metrics: dict[str, float] | None = None,
    ) -> None:
        payload = {
            "epoch": int(epoch),
            "metric_value": float(metric_value),
            "is_best": bool(is_best),
            "model_name": self.model_name,
            "run_id": self.ctx.run_id,
            "config_digest": self.ctx.config_digest,
            "diagnostic_only": bool(diagnostic_only),
            "model_state_dict": self.model.state_dict(),
        }
        if validation_metrics is not None:
            payload["validation_metrics"] = {
                str(name): float(value) for name, value in validation_metrics.items()
            }
        if include_optimizer_state:
            payload["optimizer_state_dict"] = self.optimizer.state_dict()
        if include_optimizer_state and self.scheduler is not None:
            payload["scheduler_state_dict"] = self.scheduler.state_dict()
        save_checkpoint(payload, str(path))

    def _maybe_log_loop_progress(
        self,
        *,
        phase: str,
        epoch: int,
        max_epochs: int,
        batch_idx: int,
        total_batches: int | None,
        total_samples: int,
        total_loss: float,
        start_time: float,
    ) -> None:
        if not _should_log_progress(batch_idx, total_batches, self.progress_log_interval):
            return
        elapsed = max(time.monotonic() - start_time, 1.0e-12)
        avg_loss = total_loss / max(total_samples, 1)
        samples_per_sec = total_samples / elapsed
        eta = _format_eta(_estimate_remaining_seconds(batch_idx, total_batches, elapsed))
        total_display = str(total_batches) if total_batches is not None else "?"
        pct_display = f" | progress={batch_idx / total_batches:.1%}" if total_batches else ""
        self.ctx.logger.info(
            "%s progress | epoch=%d/%d | batch=%d/%s%s | samples=%d | "
            "avg_loss=%.6f | %.1f samples/s | eta=%s",
            phase.capitalize(),
            epoch,
            max_epochs,
            batch_idx,
            total_display,
            pct_display,
            total_samples,
            avg_loss,
            samples_per_sec,
            eta,
        )


def resolve_torch_device(runtime_cfg: dict[str, Any]) -> torch.device:
    """Resolve the torch device from runtime config."""
    requested = str(runtime_cfg.get("device", "auto")).strip().lower()
    if requested in {"auto", ""}:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _is_mps_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cpu":
        return torch.device("cpu")
    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available.")
        return torch.device(requested)
    if requested == "mps":
        if not _is_mps_available():
            raise ValueError(
                "MPS was requested but is not available. "
                "Requires Apple Silicon and a PyTorch build with MPS support."
            )
        return torch.device("mps")
    raise ValueError(f"Unsupported runtime.device: {requested}")


def _is_mps_available() -> bool:
    """Check whether the PyTorch MPS backend is usable on this machine."""
    backend = getattr(torch.backends, "mps", None)
    if backend is None:
        return False
    is_available = getattr(backend, "is_available", None)
    return bool(is_available()) if callable(is_available) else False


def _build_grad_scaler(device_type: str, enabled: bool):
    """Create a GradScaler compatible with the installed torch version."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device_type, enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _autocast_context(device_type: str, enabled: bool):
    """Return an autocast context manager compatible with the installed torch version."""
    if not enabled:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device_type, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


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
