"""Dynamic loading for vendored models."""

from __future__ import annotations

import importlib
from copy import deepcopy
from typing import Any


def load_model_builder(module_path: str, build_fn: str = "build_model"):
    """Import a builder function from a vendored model module."""
    try:
        module = importlib.import_module(module_path)
    except ImportError as exc:
        raise ImportError(f"Failed to import model module: {module_path}") from exc

    if not hasattr(module, build_fn):
        raise AttributeError(f"Module {module_path!r} does not define {build_fn!r}.")
    builder = getattr(module, build_fn)
    if not callable(builder):
        raise TypeError(f"{module_path}.{build_fn} is not callable.")
    return builder


def build_model_from_config(
    model_config: dict[str, Any],
    dataset_meta: dict[str, Any],
):
    """Resolve derived model fields and build the vendored model."""
    resolved = deepcopy(model_config)
    resolved.setdefault("params", {})
    resolved["seq_len"] = int(dataset_meta["seq_len"])
    resolved["input_dim"] = int(dataset_meta["input_dim"])
    configured_output_dim = resolved.get("output_dim")
    dataset_output_dim = int(dataset_meta["output_dim"])
    task_type = str(dataset_meta.get("task_type", "regression")).strip().lower()
    configured_task_type = model_config.get("task_type")
    if configured_task_type is not None:
        configured_task_type = str(configured_task_type).strip().lower()
        if configured_task_type and configured_task_type != task_type:
            raise ValueError(
                "model.task_type must match dataset task type: "
                f"{configured_task_type} != {task_type}"
            )
    if task_type == "classification":
        if dataset_output_dim != 1:
            raise ValueError(
                "Classification datasets must have exactly one label column; "
                f"got {dataset_output_dim}."
            )
        expected_output_dim = dataset_meta.get("num_classes")
        if expected_output_dim is None:
            raise ValueError(
                "Classification dataset metadata must include num_classes, inferred from "
                "class_names or integer labels."
            )
        expected_output_dim = int(expected_output_dim)
    else:
        expected_output_dim = dataset_output_dim
    if configured_output_dim is not None and int(configured_output_dim) != expected_output_dim:
        raise ValueError(
            f"model.output_dim must match {task_type} output dimension: "
            f"{configured_output_dim} != {expected_output_dim}"
        )
    resolved["output_dim"] = int(
        configured_output_dim if configured_output_dim is not None else expected_output_dim
    )
    resolved["feature_cols"] = list(dataset_meta["feature_cols"])
    resolved["label_cols"] = list(dataset_meta["label_cols"])
    resolved["dataset_layout"] = str(dataset_meta.get("dataset_layout", "single_asset"))
    if "num_stocks" in dataset_meta:
        resolved["num_stocks"] = int(dataset_meta["num_stocks"])
        resolved["cross_section_size"] = int(dataset_meta["num_stocks"])

    builder = load_model_builder(
        module_path=str(resolved["module_path"]),
        build_fn=str(resolved.get("build_fn", "build_model")),
    )
    model = builder(resolved)
    return model, resolved
