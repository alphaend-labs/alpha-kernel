"""SPEC-0004: executable stage contracts and artifact version stamps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from jsonschema import Draft202012Validator

from model_bench.artifact_schemas import STAGE_SUMMARY_SCHEMA, load_schema
from model_bench.core.artifact_spec import (
    ARTIFACT_SPEC_KEY,
    DATASET_NAN_POLICY_KEY,
    FEATURE_PANEL_SPEC,
    PREDICTION_FRAME_SPEC,
    STAGE_SUMMARY_SPEC,
    WINDOW_DATASET_SPEC,
    read_json_artifact_spec,
    read_npz_artifact_spec,
    read_parquet_artifact_spec,
    stamp_npz_payload,
    write_parquet_with_spec,
    write_stage_summary,
)
from model_bench.core.stage_spec import (
    STAGE_SPECS,
    ArtifactRef,
    StageContractError,
    StageSpec,
    check_produces,
    check_requires,
)
from repo_env import PROJECT_ROOT

pytestmark = pytest.mark.spec("SPEC-0004")


class FakePaths:
    def __init__(self, root: Path) -> None:
        self.predictions_dir = root / "predictions"
        self.metrics_dir = root / "metrics"
        self.manifests_dir = root / "manifests"


class FakeContext:
    """Minimal stand-in for RunContext: the contracts only touch config + paths."""

    def __init__(self, root: Path, config: dict[str, Any]) -> None:
        self.config = config
        self.paths = FakePaths(root)


# --------------------------------------------------------------------------
# Contract checking
# --------------------------------------------------------------------------


def test_missing_input_fails_at_the_stage_boundary(tmp_path: Path) -> None:
    ctx = FakeContext(tmp_path, {"outputs": {"dataset_path": str(tmp_path / "absent.npz")}})

    with pytest.raises(StageContractError) as excinfo:
        check_requires(STAGE_SPECS["train"], ctx)

    message = str(excinfo.value)
    assert "window dataset" in message
    assert "absent.npz" in message
    # The hint is the point: the old failure surfaced inside numpy/pandas.
    assert "Run the data stage first" in message


def test_present_input_passes(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.npz"
    dataset_path.write_bytes(b"")
    ctx = FakeContext(tmp_path, {"outputs": {"dataset_path": str(dataset_path)}})

    check_requires(STAGE_SPECS["train"], ctx)


def test_unset_config_path_is_not_a_requirement(tmp_path: Path) -> None:
    # Nothing to check is not an error; validate_train_config owns "must be set".
    ctx = FakeContext(tmp_path, {"outputs": {}})

    check_requires(STAGE_SPECS["train"], ctx)


def test_templated_output_path_is_skipped(tmp_path: Path) -> None:
    # High-frequency outputs are templated per date and expanded downstream.
    ctx = FakeContext(tmp_path, {"outputs": {"dataset_path": "/data/{date}/dataset.npz"}})

    check_requires(STAGE_SPECS["train"], ctx)


def test_removed_highfreq_data_source_is_an_error(tmp_path: Path) -> None:
    from model_bench.core.stages import run_data_stage

    ctx = FakeContext(tmp_path, {"data": {"source": "highfreq"}, "outputs": {}})
    with pytest.raises(ValueError, match="highfreq-final"):
        run_data_stage(ctx)


def test_eval_requirements_follow_input_run_dir(tmp_path: Path) -> None:
    other_run = tmp_path / "other_run"
    (other_run / "predictions").mkdir(parents=True)
    ctx = FakeContext(
        tmp_path,
        {"eval": {"input_run_dir": str(other_run), "prediction_splits": ["test"]}},
    )

    with pytest.raises(StageContractError, match="test_predictions.parquet"):
        check_requires(STAGE_SPECS["eval"], ctx)

    (other_run / "predictions" / "test_predictions.parquet").write_bytes(b"")
    check_requires(STAGE_SPECS["eval"], ctx)


def test_skipped_stage_is_exempt_from_produces(tmp_path: Path) -> None:
    ctx = FakeContext(tmp_path, {})
    spec = StageSpec(
        name="demo",
        produces=(ArtifactRef(name="never written", resolve=lambda c: [tmp_path / "absent.json"]),),
    )

    check_produces(spec, ctx, {"status": "skipped"})

    with pytest.raises(StageContractError, match="without producing"):
        check_produces(spec, ctx, {"status": "completed"})


@pytest.mark.parametrize("stage", ["train", "eval"])
def test_disabled_stages_do_not_apply(stage: str, tmp_path: Path) -> None:
    ctx = FakeContext(tmp_path, {stage: {"enabled": False}})

    assert STAGE_SPECS[stage].applies(ctx) is False


@pytest.mark.parametrize("stage", ["train", "eval"])
def test_enabled_stages_apply(stage: str, tmp_path: Path) -> None:
    ctx = FakeContext(tmp_path, {stage: {"enabled": True}})

    assert STAGE_SPECS[stage].applies(ctx) is True


def test_pipeline_has_no_spec_of_its_own() -> None:
    # It composes the leaf stages, which are checked when it dispatches them.
    assert "pipeline" not in STAGE_SPECS


# --------------------------------------------------------------------------
# Artifact version stamps
# --------------------------------------------------------------------------


def test_parquet_stamp_round_trips_without_changing_the_data(tmp_path: Path) -> None:
    frame = pd.DataFrame({"datetime": ["2024-01-02"], "instrument": ["SH600000"], "pred": [0.1]})
    path = tmp_path / "predictions.parquet"

    write_parquet_with_spec(frame, path, PREDICTION_FRAME_SPEC)

    assert read_parquet_artifact_spec(path) == PREDICTION_FRAME_SPEC
    # Existing readers must be unaffected: the stamp is schema metadata, not a column.
    reloaded = pd.read_parquet(path)
    pd.testing.assert_frame_equal(reloaded, frame)
    assert ARTIFACT_SPEC_KEY not in reloaded.columns


def test_unstamped_parquet_reads_as_none(tmp_path: Path) -> None:
    path = tmp_path / "legacy.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(path, index=False)

    assert read_parquet_artifact_spec(path) is None


def test_npz_stamp_round_trips(tmp_path: Path) -> None:
    dataset = {"X": np.zeros((2, 3, 1)), "y": np.zeros((2, 1))}
    stamped = stamp_npz_payload(dataset, WINDOW_DATASET_SPEC)
    path = tmp_path / "dataset.npz"
    np.savez_compressed(path, **stamped)

    loaded = np.load(path, allow_pickle=True)
    assert read_npz_artifact_spec({key: loaded[key] for key in loaded.files}) == WINDOW_DATASET_SPEC
    # The original payload must not be mutated in place.
    assert ARTIFACT_SPEC_KEY not in dataset


def test_npz_dataset_policy_metadata_round_trips() -> None:
    stamped = stamp_npz_payload(
        {"X": np.zeros(1)},
        WINDOW_DATASET_SPEC,
        metadata={
            DATASET_NAN_POLICY_KEY: {
                "drop_nan_window": True,
                "drop_nan_features": False,
                "drop_nan_labels": True,
            }
        },
    )

    assert json.loads(str(stamped[DATASET_NAN_POLICY_KEY].item())) == {
        "drop_nan_features": False,
        "drop_nan_labels": True,
        "drop_nan_window": True,
    }


def test_unstamped_npz_reads_as_none() -> None:
    assert read_npz_artifact_spec({"X": np.zeros(1)}) is None


def test_stage_summary_is_stamped_and_valid(tmp_path: Path) -> None:
    write_stage_summary(
        tmp_path, "train_stage_summary.json", {"stage": "train", "status": "completed"}
    )
    path = tmp_path / "train_stage_summary.json"

    assert read_json_artifact_spec(path) == STAGE_SUMMARY_SPEC

    schema = load_schema(STAGE_SUMMARY_SCHEMA)
    Draft202012Validator(schema).validate(json.loads(path.read_text(encoding="utf-8")))


def test_pipeline_summary_shape_is_valid(tmp_path: Path) -> None:
    # pipeline_summary.json nests per-stage results and has no top-level
    # stage/status; the schema must accept that shape too.
    write_stage_summary(
        tmp_path,
        "pipeline_summary.json",
        {"data": {"stage": "data", "status": "completed"}},
    )

    schema = load_schema(STAGE_SUMMARY_SCHEMA)
    payload = json.loads((tmp_path / "pipeline_summary.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(payload)


def test_stage_summary_schema_rejects_stage_without_status() -> None:
    schema = load_schema(STAGE_SUMMARY_SCHEMA)
    validator = Draft202012Validator(schema)

    assert not validator.is_valid({"artifact_spec": STAGE_SUMMARY_SPEC, "stage": "train"})
    assert not validator.is_valid({"stage": "train", "status": "completed"})


def test_feature_panel_spec_constant_is_wired_into_the_data_stage() -> None:
    from model_bench.data import dataset as data_stage

    assert data_stage.FEATURE_PANEL_SPEC == FEATURE_PANEL_SPEC
    assert data_stage.WINDOW_DATASET_SPEC == WINDOW_DATASET_SPEC


def test_every_packaged_model_bench_schema_has_a_producer() -> None:
    """Same no-orphans rule as SPEC-0006, for this package's own schemas."""
    import model_bench.artifact_schemas as pkg
    from model_bench.artifact_schemas import schema_path

    declared = {
        value
        for name, value in vars(pkg).items()
        if name.endswith("_SCHEMA") and isinstance(value, str)
    }
    schemas_dir = schema_path(STAGE_SUMMARY_SCHEMA).parent
    present = {path.name for path in schemas_dir.glob("*.schema.json")}

    assert present == declared

    sources = [
        path.read_text(encoding="utf-8")
        for path in (PROJECT_ROOT / "src/model_bench").rglob("*.py")
        if "artifact_schemas" not in path.parts
    ]
    unused = [
        name
        for name, value in vars(pkg).items()
        if name.endswith("_SCHEMA")
        and isinstance(value, str)
        and not any(name in source for source in sources)
    ]

    assert not unused, f"schema constants with no producer: {unused}"
