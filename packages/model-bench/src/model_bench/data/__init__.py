"""Data module for model-bench.

Avoid importing ``dataset`` at package import time so that
``python -m model_bench.data.dataset`` does not trigger a runpy double-import warning.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .dataset import build_feature_panel, build_window_dataset, run_data_pipeline

__all__ = [
    "build_feature_panel",
    "build_window_dataset",
    "run_data_pipeline",
]


def __getattr__(name: str) -> Any:
    """Lazy re-exports from ``dataset`` for ``from model_bench.data import ...``."""
    if name in __all__:
        from . import dataset as _dataset

        return getattr(_dataset, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
