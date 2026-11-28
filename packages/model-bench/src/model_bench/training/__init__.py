"""Training stage scaffold."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .pipeline import run_train_pipeline

__all__ = ["run_train_pipeline"]


def __getattr__(name: str) -> Any:
    if name == "run_train_pipeline":
        from .pipeline import run_train_pipeline

        return run_train_pipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
