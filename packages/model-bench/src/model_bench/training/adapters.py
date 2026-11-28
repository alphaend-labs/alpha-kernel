"""Model family adapters for training and prediction normalization."""

from __future__ import annotations

import inspect
from typing import Any, cast

import pandas as pd
import torch

from .schemas import label_col_to_horizon


class BaseModelAdapter:
    """Base adapter protocol for model families."""

    family = "base"

    def validate_model(self, model: torch.nn.Module) -> None:
        """Validate that the model is compatible with this adapter."""
        if not isinstance(model, torch.nn.Module):
            raise TypeError("model must be an instance of torch.nn.Module")

    def prepare_batch(
        self,
        batch: dict[str, Any],
        device: torch.device,
    ) -> dict[str, Any]:
        """Move tensor inputs to the target device while preserving metadata."""
        prepared = dict(batch)
        for key in ["X", "y"]:
            prepared[key] = batch[key].to(device, non_blocking=True)
        return prepared

    def forward(self, model: torch.nn.Module, batch: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def extract_targets(self, batch: dict[str, Any]) -> torch.Tensor:
        return batch["y"]

    def extract_predictions(self, outputs: dict[str, Any]) -> torch.Tensor:
        pred = outputs.get("pred")
        if pred is None:
            raise ValueError("Adapter outputs must contain the key 'pred'.")
        return cast(torch.Tensor, pred)

    def to_prediction_frame(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        split: str,
        model_name: str,
        run_id: str,
        label_cols: list[str],
    ) -> pd.DataFrame:
        raise NotImplementedError


class WindowSeqAdapter(BaseModelAdapter):
    """Adapter for models consuming [B, T, F] and predicting [B, K]."""

    family = "window_seq"

    def forward(self, model: torch.nn.Module, batch: dict[str, Any]) -> dict[str, Any]:
        raw_outputs = model(batch["X"])
        return _normalize_outputs(raw_outputs)

    def to_prediction_frame(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        split: str,
        model_name: str,
        run_id: str,
        label_cols: list[str],
    ) -> pd.DataFrame:
        return _to_standard_prediction_frame(
            pred=self.extract_predictions(outputs).detach().cpu(),
            target=self.extract_targets(batch).detach().cpu(),
            batch=batch,
            split=split,
            model_name=model_name,
            run_id=run_id,
            label_cols=label_cols,
            adapter_name=self.__class__.__name__,
        )


class ClassificationSeqAdapter(WindowSeqAdapter):
    """Adapter for sequence classifiers returning class logits [B, C]."""

    family = "classification_seq"

    def forward(self, model: torch.nn.Module, batch: dict[str, Any]) -> dict[str, Any]:
        raw_outputs = model(batch["X"])
        normalized = _normalize_outputs(raw_outputs)
        logits = normalized["pred"]
        if logits.ndim != 2:
            raise ValueError(
                f"{self.__class__.__name__} expects logits with shape [B, C], "
                f"got {tuple(logits.shape)}."
            )
        return {"logits": logits, "pred": torch.argmax(logits, dim=-1, keepdim=True).float()}

    def extract_targets(self, batch: dict[str, Any]) -> torch.Tensor:
        return batch["y"].long()


class RawKlineSeqAdapter(BaseModelAdapter):
    """Adapter for raw K-line sequence models consuming [B, T, C].

    The data stage is responsible for building ``X`` from raw market columns in
    the canonical order open, low, high, close, volume, amount. The adapter keeps
    the trainer contract unchanged and only validates the tensor shape.
    """

    family = "raw_kline_seq"

    def prepare_batch(
        self,
        batch: dict[str, Any],
        device: torch.device,
    ) -> dict[str, Any]:
        prepared = super().prepare_batch(batch=batch, device=device)
        x = prepared["X"]
        if x.ndim != 3:
            raise ValueError(
                f"{self.__class__.__name__} expects X with shape [B, T, C], got ndim={x.ndim}."
            )
        if x.shape[-1] <= 0:
            raise ValueError(
                f"{self.__class__.__name__} expects a non-empty raw K-line channel dimension."
            )
        prepared["X"] = x.contiguous()
        return prepared

    def forward(self, model: torch.nn.Module, batch: dict[str, Any]) -> dict[str, Any]:
        raw_outputs = model(batch["X"])
        return _normalize_outputs(raw_outputs)

    def to_prediction_frame(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        split: str,
        model_name: str,
        run_id: str,
        label_cols: list[str],
    ) -> pd.DataFrame:
        return _to_standard_prediction_frame(
            pred=self.extract_predictions(outputs).detach().cpu(),
            target=self.extract_targets(batch).detach().cpu(),
            batch=batch,
            split=split,
            model_name=model_name,
            run_id=run_id,
            label_cols=label_cols,
            adapter_name=self.__class__.__name__,
        )


class MultiTaskAdapter(BaseModelAdapter):
    """Adapter for multi-task models that use a shared backbone with separate heads per task.

    Model contract
    --------------
    - ``forward(x)`` must return a ``dict[str, Tensor]`` where keys are horizon
      strings (``"1d"``, ``"5d"``, ``"10d"``) and values are ``[B, task_dim]``
      tensors (typically ``[B, 1]``).
    - Optionally set ``model.task_order`` to a list of horizon strings defining
      the canonical stacking order.  When absent the adapter falls back to
      ``sorted(raw_dict.keys())``.

    The adapter stacks per-task predictions into a single ``[B, K]`` tensor so
    that downstream losses, metrics, and prediction frames work identically to
    the ``window_seq`` family.
    """

    family = "multi_task"

    def __init__(self, label_cols: list[str] | None = None) -> None:
        self._label_cols: list[str] = list(label_cols) if label_cols else []

    def validate_model(self, model: torch.nn.Module) -> None:
        super().validate_model(model)
        task_order = getattr(model, "task_order", None)
        if task_order is not None and not isinstance(task_order, (list, tuple)):
            raise TypeError(
                f"model.task_order must be a list or tuple of task key strings, "
                f"got {type(task_order).__name__}."
            )

    def forward(self, model: torch.nn.Module, batch: dict[str, Any]) -> dict[str, Any]:
        raw = model(batch["X"])
        if isinstance(raw, torch.Tensor):
            # Tensor fallback: behave like window_seq (single-head model
            # wrapped in multi_task config — still works).
            return _normalize_outputs(raw)
        if isinstance(raw, dict):
            return _stack_multi_task_dict(raw, model, self._label_cols)
        return _normalize_outputs(raw)

    def to_prediction_frame(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        split: str,
        model_name: str,
        run_id: str,
        label_cols: list[str],
    ) -> pd.DataFrame:
        return _to_standard_prediction_frame(
            pred=self.extract_predictions(outputs).detach().cpu(),
            target=self.extract_targets(batch).detach().cpu(),
            batch=batch,
            split=split,
            model_name=model_name,
            run_id=run_id,
            label_cols=label_cols,
            adapter_name=self.__class__.__name__,
        )


class CrossSectionAdapter(BaseModelAdapter):
    """Adapter for models consuming [B, S, T, F] and predicting [B, S, K]."""

    family = "cross_section"

    def prepare_batch(
        self,
        batch: dict[str, Any],
        device: torch.device,
    ) -> dict[str, Any]:
        prepared = dict(batch)
        x = batch["X"].to(device, non_blocking=True)
        panel_y = batch["y"].to(device, non_blocking=True)
        valid_mask = batch["valid_mask"].to(device, non_blocking=True)
        if x.ndim != 4:
            raise ValueError(
                f"{self.__class__.__name__} expects X with shape [B, S, T, F], got ndim={x.ndim}."
            )
        if panel_y.ndim != 3:
            raise ValueError(
                f"{self.__class__.__name__} expects y with shape [B, S, K], "
                f"got ndim={panel_y.ndim}."
            )
        if valid_mask.shape != x.shape[:2]:
            raise ValueError("Cross-section valid_mask must match X's [B, S] dimensions.")

        flat_mask = valid_mask.reshape(-1)
        if not bool(flat_mask.any().item()):
            raise ValueError("Cross-section batch contains no valid stock slots.")

        prepared["X"] = x.contiguous()
        prepared["panel_y"] = panel_y.contiguous()
        prepared["valid_mask"] = valid_mask
        prepared["flat_valid_mask"] = flat_mask
        prepared["y"] = panel_y.reshape(-1, panel_y.shape[-1])[flat_mask].contiguous()
        prepared["instrument"], prepared["datetime"], prepared["split"] = _flatten_panel_metadata(
            instruments=batch["instrument"],
            datetimes=batch["datetime"],
            splits=batch["split"],
            valid_mask=valid_mask.detach().cpu(),
        )
        return prepared

    def forward(self, model: torch.nn.Module, batch: dict[str, Any]) -> dict[str, Any]:
        if "valid_mask" in inspect.signature(model.forward).parameters:
            raw_outputs = model(batch["X"], valid_mask=batch["valid_mask"])
        else:
            raw_outputs = model(batch["X"])
        normalized = _normalize_outputs(raw_outputs)
        pred_panel = normalized["pred"]
        if pred_panel.ndim == 2:
            pred_panel = pred_panel.unsqueeze(-1)
        if pred_panel.ndim != 3:
            raise ValueError(
                f"{self.__class__.__name__} expects model output [B, S, K] or [B, S], "
                f"got shape {tuple(pred_panel.shape)}."
            )
        if pred_panel.shape[:2] != batch["valid_mask"].shape:
            raise ValueError(
                "Cross-section model output must share [B, S] dimensions with valid_mask."
            )
        target_dim = int(batch["y"].shape[-1])
        if pred_panel.shape[-1] != target_dim:
            raise ValueError(
                f"Cross-section output_dim mismatch: expected {target_dim}, "
                f"got {pred_panel.shape[-1]}."
            )
        pred = pred_panel.reshape(-1, pred_panel.shape[-1])[batch["flat_valid_mask"]]
        return {"pred": pred.contiguous()}

    def to_prediction_frame(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        split: str,
        model_name: str,
        run_id: str,
        label_cols: list[str],
    ) -> pd.DataFrame:
        return _to_standard_prediction_frame(
            pred=self.extract_predictions(outputs).detach().cpu(),
            target=self.extract_targets(batch).detach().cpu(),
            batch=batch,
            split=split,
            model_name=model_name,
            run_id=run_id,
            label_cols=label_cols,
            adapter_name=self.__class__.__name__,
        )


def build_adapter(family: str, label_cols: list[str] | None = None) -> BaseModelAdapter:
    """Build the adapter corresponding to a model family."""
    family = str(family).strip().lower()
    if family == "window_seq":
        return WindowSeqAdapter()
    if family == "classification_seq":
        return ClassificationSeqAdapter()
    if family == "raw_kline_seq":
        return RawKlineSeqAdapter()
    if family == "multi_task":
        if not label_cols:
            raise ValueError(
                "multi_task family requires label_cols to map task outputs "
                "to the canonical label column order."
            )
        return MultiTaskAdapter(label_cols=label_cols)
    if family == "cross_section":
        return CrossSectionAdapter()
    raise ValueError(f"Unsupported model family: {family}")


def _stack_multi_task_dict(
    raw_dict: dict[str, torch.Tensor],
    model: torch.nn.Module,
    label_cols: list[str],
) -> dict[str, Any]:
    """Stack per-task dict outputs into a single ``[B, K]`` prediction tensor.

    The stacking order is determined by ``label_cols``: each ``label_col`` is
    mapped to a horizon string (e.g. ``"label_5d"`` → ``"5d"``) and looked up
    in *raw_dict*.  When *label_cols* is empty the adapter falls back to
    ``model.task_order`` or ``sorted(raw_dict.keys())``.
    """
    if label_cols:
        ordered_keys: list[str] = []
        for col in label_cols:
            horizon = label_col_to_horizon(col, fallback_idx=len(ordered_keys))
            if horizon not in raw_dict:
                available = sorted(raw_dict.keys())
                raise KeyError(
                    f"Multi-task model output is missing horizon key {horizon!r} "
                    f"(derived from label column {col!r}). "
                    f"Available keys: {available}. "
                    "Ensure the model's forward() returns a dict whose keys match "
                    "the horizons in the dataset label columns."
                )
            ordered_keys.append(horizon)
    else:
        task_order = getattr(model, "task_order", None)
        if task_order is not None:
            ordered_keys = list(cast(Any, task_order))
        else:
            ordered_keys = sorted(raw_dict.keys())

    missing = [k for k in ordered_keys if k not in raw_dict]
    if missing:
        available = sorted(raw_dict.keys())
        raise KeyError(
            f"Multi-task model output is missing keys: {missing}. Available keys: {available}."
        )

    stacked = torch.cat([raw_dict[k] for k in ordered_keys], dim=-1)
    return {"pred": stacked}


def _to_standard_prediction_frame(
    pred: torch.Tensor,
    target: torch.Tensor,
    batch: dict[str, Any],
    split: str,
    model_name: str,
    run_id: str,
    label_cols: list[str],
    adapter_name: str,
) -> pd.DataFrame:
    if pred.ndim != 2 or target.ndim != 2:
        raise ValueError(f"{adapter_name} expects predictions and targets with shape [B, K].")
    if pred.shape != target.shape:
        raise ValueError(
            f"Prediction/target shape mismatch: pred={tuple(pred.shape)}, "
            f"target={tuple(target.shape)}."
        )

    rows: list[dict[str, Any]] = []
    for batch_idx in range(pred.shape[0]):
        for target_idx, label_col in enumerate(label_cols):
            rows.append(
                {
                    "datetime": batch["datetime"][batch_idx],
                    "instrument": batch["instrument"][batch_idx],
                    "split": split,
                    "horizon": label_col_to_horizon(label_col, target_idx),
                    "pred": float(pred[batch_idx, target_idx].item()),
                    "target": float(target[batch_idx, target_idx].item()),
                    "model_name": model_name,
                    "run_id": run_id,
                }
            )
    return pd.DataFrame(rows)


def _flatten_panel_metadata(
    instruments: list[list[str]],
    datetimes: list[str],
    splits: list[str],
    valid_mask: torch.Tensor,
) -> tuple[list[str], list[str], list[str]]:
    flat_instruments: list[str] = []
    flat_datetimes: list[str] = []
    flat_splits: list[str] = []
    for batch_idx, date_value in enumerate(datetimes):
        split_value = str(splits[batch_idx])
        for stock_idx, instrument in enumerate(instruments[batch_idx]):
            if bool(valid_mask[batch_idx, stock_idx].item()):
                flat_instruments.append(str(instrument))
                flat_datetimes.append(str(date_value))
                flat_splits.append(split_value)
    return flat_instruments, flat_datetimes, flat_splits


def _normalize_outputs(raw_outputs: Any) -> dict[str, Any]:
    """Normalize common model return styles to {'pred': tensor}."""
    if isinstance(raw_outputs, torch.Tensor):
        return {"pred": raw_outputs}

    if isinstance(raw_outputs, dict):
        for key in ["pred", "preds", "output", "outputs"]:
            value = raw_outputs.get(key)
            if isinstance(value, torch.Tensor):
                return {"pred": value}
        raise ValueError("Model output dict does not contain a tensor prediction field.")

    raise TypeError(
        "Unsupported model output type. Expected torch.Tensor or dict[str, torch.Tensor]."
    )
