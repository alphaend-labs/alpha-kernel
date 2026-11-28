"""Packaged JSON Schemas for factor-library artifacts (SPEC-0006).

These used to live in a repo-root ``schemas/`` directory, which meant they were
not shipped with the package: AlphaLoop consumes ``factor-kernel`` as a git
subdirectory dependency and never received them, and the writers in this package
could not validate their own output because the files might not be on disk. The
only enforcement point was a test in the outer repo.

Packaging them here follows the same package-data pattern as
``factor_kernel.registry``, and lets ``factor_library`` / ``unified_factor_catalog``
validate at write time -- the contract is now checked where the artifact is
produced, not only in CI.

Structural checks live in the schemas; relational ones (duplicate ``factor_id``,
``expression_hash`` matching its content) stay in ``validate_factor_bundle`` and
``validate_unified_factor_catalog``. JSON Schema cannot express the latter, and
forcing it to would produce something complex and still incomplete.
"""

from __future__ import annotations

import json
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

__all__ = [
    "BUNDLE_SCHEMA",
    "FACTOR_SCHEMA",
    "UNIFIED_CATALOG_SCHEMA",
    "SchemaValidationError",
    "load_schema",
    "schema_path",
    "validate_instance",
    "validate_instances",
]

FACTOR_SCHEMA = "factor.schema.json"
BUNDLE_SCHEMA = "bundle.schema.json"
UNIFIED_CATALOG_SCHEMA = "unified_factor_catalog.schema.json"


class SchemaValidationError(ValueError):
    """Raised when an artifact does not satisfy its packaged JSON Schema."""


def schema_path(name: str) -> Path:
    """Return the filesystem path of a packaged schema, e.g. ``factor.schema.json``."""
    path = Path(str(files("factor_kernel.artifact_schemas").joinpath(name)))
    if not path.is_file():
        raise FileNotFoundError(f"Unknown artifact schema: {name}")
    return path


@cache
def load_schema(name: str) -> dict[str, Any]:
    """Load a packaged schema. Cached: writers validate in loops."""
    return json.loads(schema_path(name).read_text(encoding="utf-8"))


def validate_instances(
    schema_name: str,
    instances: list[dict[str, Any]],
    *,
    label: str,
    max_reported: int = 10,
) -> None:
    """Validate many instances against one packaged schema.

    Reports up to ``max_reported`` failures at once rather than stopping at the
    first: when a producer drifts, it usually drifts for every record, and
    seeing one error per run makes that look like a single bad row.
    """
    from jsonschema import Draft202012Validator

    validator = Draft202012Validator(load_schema(schema_name))
    failures = [
        f"  {label}[{index}].{'.'.join(str(part) for part in error.absolute_path)}: {error.message}"
        for index, instance in enumerate(instances)
        for error in validator.iter_errors(instance)
    ]
    if failures:
        shown = "\n".join(failures[:max_reported])
        omitted = len(failures) - max_reported
        suffix = f"\n  ... and {omitted} more" if omitted > 0 else ""
        raise SchemaValidationError(
            f"{label} violates {schema_name} ({len(failures)} problems):\n{shown}{suffix}"
        )


def validate_instance(schema_name: str, instance: dict[str, Any], *, label: str) -> None:
    """Validate a single instance against a packaged schema."""
    validate_instances(schema_name, [instance], label=label)
