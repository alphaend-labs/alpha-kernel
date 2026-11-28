"""Evaluation stage scaffold."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .pipeline import run_eval_pipeline

__all__ = ["run_eval_pipeline"]


def __getattr__(name: str) -> Any:
    if name == "run_eval_pipeline":
        from .pipeline import run_eval_pipeline

        return run_eval_pipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
