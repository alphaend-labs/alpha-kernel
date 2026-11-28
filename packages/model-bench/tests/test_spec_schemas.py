"""SPEC-0006: the factor-library JSON Schemas must constrain real artifacts.

The schemas started out with no runtime consumer at all, and had already
drifted: every factor from a non-canonical source carries
`parser_status="pending_translation"`, which the enum did not list.

They are now packaged in `factor_kernel.artifact_schemas` and enforced at write
time inside `sync_public_factor_bundle` / `write_unified_factor_catalog`. These
tests cover the same ground from the outside -- they build real bundles from the
packaged formula sources (no Qlib data needed) and re-validate every record, so
a producer that stops validating is caught here too.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from factor_kernel.artifact_schemas import (
    BUNDLE_SCHEMA,
    FACTOR_SCHEMA,
    SchemaValidationError,
    load_schema,
    schema_path,
    validate_instances,
)
from factor_kernel.data import factor_library as fl
from factor_kernel.factors import source_profile_declaration
from repo_env import REPO_ROOT

# Sources with packaged formula definitions -- no market data required.
OFFLINE_FACTOR_SETS = ("wq101", "gtja191", "talib")

SCHEMAS_DIR = schema_path(FACTOR_SCHEMA).parent
KERNEL_SRC = REPO_ROOT / "packages/factor-kernel/src/factor_kernel"


def assert_valid(schema: dict[str, Any], instances: list[dict[str, Any]], label: str) -> None:
    validator = Draft202012Validator(schema)
    failures = [
        f"{label}[{index}].{'.'.join(str(part) for part in error.absolute_path)}: {error.message}"
        for index, instance in enumerate(instances)
        for error in validator.iter_errors(instance)
    ]

    assert not failures, "\n".join(failures[:20])


@pytest.fixture(scope="module")
def synced_bundles(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Path]]:
    library_root = tmp_path_factory.mktemp("factor_library") / "lib"
    bundles: dict[str, dict[str, Path]] = {}
    for factor_set in OFFLINE_FACTOR_SETS:
        fl.sync_public_factor_bundle(
            factor_set=factor_set,
            config={"factor_library": {"root_dir": str(library_root)}},
        )
        bundles[factor_set] = fl.bundle_paths(library_root, factor_set)
    return bundles


@pytest.mark.spec("SPEC-0006")
@pytest.mark.parametrize("factor_set", OFFLINE_FACTOR_SETS)
def test_produced_factor_records_match_factor_schema(
    factor_set: str,
    synced_bundles: dict[str, dict[str, Path]],
) -> None:
    payload = json.loads(synced_bundles[factor_set]["factors_path"].read_text(encoding="utf-8"))
    factors = payload["factors"]

    assert factors, f"{factor_set} produced no factors"
    assert_valid(load_schema(FACTOR_SCHEMA), factors, f"{factor_set}.factors")


@pytest.mark.spec("SPEC-0006")
@pytest.mark.parametrize("factor_set", OFFLINE_FACTOR_SETS)
def test_produced_bundle_meta_matches_bundle_schema(
    factor_set: str,
    synced_bundles: dict[str, dict[str, Path]],
) -> None:
    bundle = json.loads(synced_bundles[factor_set]["bundle_meta_path"].read_text(encoding="utf-8"))

    assert_valid(load_schema(BUNDLE_SCHEMA), [bundle], f"{factor_set}.bundle")


@pytest.mark.spec("SPEC-0006")
def test_pending_translation_is_a_recognized_parser_status() -> None:
    # Regression guard for the drift this test module found: non-canonical
    # sources (DolphinDB, TA-Lib) are parked at pending_translation, and the
    # coverage report counts that status explicitly.
    schema = load_schema(FACTOR_SCHEMA)

    assert "pending_translation" in schema["properties"]["parser_status"]["enum"]


@pytest.mark.spec("SPEC-0006")
def test_bundle_schema_accepts_a_complete_source_profile_declaration() -> None:
    declaration = source_profile_declaration("alphaloop_function_lib_v1").to_dict()
    profile_schema = load_schema(BUNDLE_SCHEMA)["properties"]["source_profile"]

    Draft202012Validator(profile_schema).validate(declaration)
    assert not Draft202012Validator(profile_schema).is_valid({"name": declaration["name"]})


@pytest.mark.spec("SPEC-0006")
def test_every_schema_is_valid_draft_2020_12() -> None:
    for path in sorted(SCHEMAS_DIR.glob("*.schema.json")):
        Draft202012Validator.check_schema(json.loads(path.read_text(encoding="utf-8")))


@pytest.mark.spec("SPEC-0006")
def test_every_packaged_schema_is_declared_by_a_constant() -> None:
    """No schema may sit in the package without a name the code uses.

    `panel_manifest.schema.json` and `quality_report.schema.json` were shipped
    for years describing artifacts nothing produced -- the dead-spec pattern this
    whole effort exists to remove. They were deleted; this keeps the set closed.
    """
    import factor_kernel.artifact_schemas as pkg

    declared = {
        value
        for name, value in vars(pkg).items()
        if name.endswith("_SCHEMA") and isinstance(value, str)
    }
    present = {path.name for path in SCHEMAS_DIR.glob("*.schema.json")}

    assert present == declared, (
        f"packaged schemas {sorted(present)} do not match the declared constants "
        f"{sorted(declared)} in factor_kernel.artifact_schemas"
    )


@pytest.mark.spec("SPEC-0006")
def test_every_packaged_schema_has_a_producer() -> None:
    """Each schema constant must be referenced outside artifact_schemas itself.

    A constant that only the schema package mentions means the schema is not
    actually validating anything.
    """
    import factor_kernel.artifact_schemas as pkg

    sources = [
        path.read_text(encoding="utf-8")
        for path in KERNEL_SRC.rglob("*.py")
        if "artifact_schemas" not in path.parts
    ]
    unused = [
        name
        for name, value in vars(pkg).items()
        if name.endswith("_SCHEMA")
        and isinstance(value, str)
        and not any(name in source for source in sources)
    ]

    assert not unused, (
        f"schema constants with no producer in factor_kernel: {unused}. "
        "Wire a writer to validate against it, or delete the schema."
    )


@pytest.mark.spec("SPEC-0006")
def test_write_time_validation_rejects_a_violating_factor(tmp_path: Path, monkeypatch) -> None:
    """The point of packaging the schemas: the producer enforces them itself.

    Previously nothing stopped a bad bundle from reaching disk -- the only check
    lived in this test file, i.e. after the fact.
    """

    def fake_extract(factor_set: str, config: dict[str, Any]):
        return [
            {
                "factor_id": "demo_001",
                "qlib_name": "DemoA",
                "expression": "RANK($close)",
            }
        ], {"source": "qlib", "factor_set": "alpha158", "num_factors": 1}

    monkeypatch.setattr(fl, "_extract_factor_definitions", fake_extract)
    monkeypatch.setattr(fl, "_parser_status", lambda *_, **__: "not_a_valid_status")

    with pytest.raises(SchemaValidationError, match="parser_status"):
        fl.sync_public_factor_bundle(
            factor_set="alpha158",
            config={"factor_library": {"root_dir": str(tmp_path / "lib")}},
        )


@pytest.mark.spec("SPEC-0006")
def test_schemas_are_packaged_not_repo_relative() -> None:
    # The move exists so AlphaLoop (which consumes factor-kernel as a git
    # subdirectory dependency) receives them, and so the writers can self-check.
    assert not (REPO_ROOT / "schemas").exists(), "repo-root schemas/ should no longer exist"
    assert schema_path(FACTOR_SCHEMA).is_file()
    assert "factor_kernel" in schema_path(FACTOR_SCHEMA).parts


@pytest.mark.spec("SPEC-0006")
def test_validate_instances_reports_many_failures_at_once() -> None:
    # A drifting producer usually drifts for every record; reporting one error
    # per run would make a systemic problem look like a single bad row.
    bad = [{"factor_id": ""} for _ in range(25)]

    with pytest.raises(SchemaValidationError) as excinfo:
        validate_instances(FACTOR_SCHEMA, bad, label="demo")

    message = str(excinfo.value)
    assert "and " in message and "more" in message
