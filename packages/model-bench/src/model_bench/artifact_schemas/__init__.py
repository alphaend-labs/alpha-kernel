"""Packaged JSON Schemas for model_bench's own artifacts (SPEC-0004).

Each package ships the schemas for the artifacts it produces. Run manifests are
written by ``core.stages`` and the training/evaluation pipelines, so their schema
belongs here rather than in ``factor_kernel`` -- the kernel must never carry a
``model_bench`` contract, which is the same one-way rule
``packages/factor-kernel/tests/test_no_upward_imports.py`` guards in code.

The validation helpers themselves are shared, imported from
``factor_kernel.artifact_schemas``.
"""

from __future__ import annotations

import json
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from factor_kernel.artifact_schemas import (
    SchemaValidationError,  # noqa: F401  (re-export: one error type for both packages)
)

__all__ = [
    "STAGE_SUMMARY_SCHEMA",
    "SchemaValidationError",
    "load_schema",
    "schema_path",
    "validate_instance",
]

STAGE_SUMMARY_SCHEMA = "stage_summary.schema.json"


def schema_path(name: str) -> Path:
    """Return the filesystem path of a packaged schema."""
    path = Path(str(files("model_bench.artifact_schemas").joinpath(name)))
    if not path.is_file():
        raise FileNotFoundError(f"Unknown artifact schema: {name}")
    return path


@cache
def load_schema(name: str) -> dict[str, Any]:
    return json.loads(schema_path(name).read_text(encoding="utf-8"))


def validate_instance(schema_name: str, instance: dict[str, Any], *, label: str) -> None:
    """Validate one instance against a schema packaged with model_bench."""
    from jsonschema import Draft202012Validator

    validator = Draft202012Validator(load_schema(schema_name))
    failures = [
        f"  {label}.{'.'.join(str(part) for part in error.absolute_path)}: {error.message}"
        for error in validator.iter_errors(instance)
    ]
    if failures:
        raise SchemaValidationError(
            f"{label} violates {schema_name} ({len(failures)} problems):\n" + "\n".join(failures)
        )
