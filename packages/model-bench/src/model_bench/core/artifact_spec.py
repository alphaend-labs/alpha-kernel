"""Version stamps for on-disk artifacts (SPEC-0002 / SPEC-0003 / SPEC-0004).

Stages talk to each other only through files, and until now those files carried
no statement of which contract they were written against. An old panel meeting a
newer validator failed with "missing column", which points at the symptom rather
than the cause.

Every artifact now carries an ``artifact_spec`` stamp of the form
``"<name>/v<major>"``. The stamp is metadata, never data:

- parquet: a key in the pyarrow schema's key/value metadata, so ``pd.read_parquet``
  is unaffected and every existing reader keeps working;
- npz: an extra 0-d array member, alongside the ``_lazy_load_dataset`` flag the
  lazy loader already adds -- consumers address dataset members by name;
- JSON manifests: a top-level key.

Bump the major when a change would make an older reader wrong, not merely when
columns are added.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ARTIFACT_SPEC_KEY = "artifact_spec"

FEATURE_PANEL_SPEC = "feature_panel/v1"
WINDOW_DATASET_SPEC = "window_dataset/v1"
DATASET_NAN_POLICY_KEY = "dataset_nan_policy"
PREDICTION_FRAME_SPEC = "prediction_frame/v1"
STAGE_SUMMARY_SPEC = "stage_summary/v1"

__all__ = [
    "ARTIFACT_SPEC_KEY",
    "DATASET_NAN_POLICY_KEY",
    "FEATURE_PANEL_SPEC",
    "PREDICTION_FRAME_SPEC",
    "STAGE_SUMMARY_SPEC",
    "WINDOW_DATASET_SPEC",
    "read_json_artifact_spec",
    "read_npz_artifact_spec",
    "read_parquet_artifact_spec",
    "stamp_mapping",
    "stamp_npz_payload",
    "write_parquet_with_spec",
    "write_stage_summary",
]


def write_parquet_with_spec(df: pd.DataFrame, path: str | Path, spec: str) -> None:
    """Write a parquet file carrying ``spec`` in its schema metadata."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    table = pa.Table.from_pandas(df, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[ARTIFACT_SPEC_KEY.encode()] = spec.encode()
    pq.write_table(table.replace_schema_metadata(metadata), out_path)


def read_parquet_artifact_spec(path: str | Path) -> str | None:
    """Return the artifact spec stamped on a parquet file, if any."""
    import pyarrow.parquet as pq

    metadata = pq.read_schema(Path(path)).metadata or {}
    raw = metadata.get(ARTIFACT_SPEC_KEY.encode())
    return raw.decode("utf-8") if raw is not None else None


def stamp_npz_payload(
    dataset: dict[str, Any],
    spec: str,
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a copy of an npz payload carrying ``spec`` and JSON metadata."""
    stamped = dict(dataset)
    stamped[ARTIFACT_SPEC_KEY] = np.array(spec)
    for key, value in (metadata or {}).items():
        stamped[key] = np.array(json.dumps(value, sort_keys=True))
    return stamped


def read_npz_artifact_spec(dataset: dict[str, Any]) -> str | None:
    """Return the artifact spec of a loaded npz payload, if any."""
    value = dataset.get(ARTIFACT_SPEC_KEY)
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return str(value.item() if value.ndim == 0 else value[0])
    return str(value)


def stamp_mapping(payload: dict[str, Any], spec: str) -> dict[str, Any]:
    """Return a copy of a JSON payload carrying ``spec`` as a top-level key."""
    return {ARTIFACT_SPEC_KEY: spec, **payload}


def read_json_artifact_spec(path: str | Path) -> str | None:
    """Return the artifact spec of a JSON manifest, if any."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    value = payload.get(ARTIFACT_SPEC_KEY)
    return str(value) if value is not None else None


def write_stage_summary(manifests_dir: str | Path, filename: str, payload: dict[str, Any]) -> None:
    """Write a stage manifest, stamped with its artifact spec.

    Takes the directory rather than a ``RunContext`` so the training and
    evaluation pipelines can use it without importing ``core.stages``, which
    imports them back.
    """
    from model_bench.artifact_schemas import STAGE_SUMMARY_SCHEMA, validate_instance

    out_dir = Path(manifests_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamped = stamp_mapping(payload, STAGE_SUMMARY_SPEC)
    # Round-trip through JSON first: manifests carry numpy scalars and Paths that
    # `default=str` coerces on write, so validating the raw dict would check a
    # different document than the one that lands on disk.
    document = json.loads(json.dumps(stamped, ensure_ascii=False, default=str))
    validate_instance(STAGE_SUMMARY_SCHEMA, document, label=filename)
    with (out_dir / filename).open("w", encoding="utf-8") as fh:
        json.dump(document, fh, ensure_ascii=False, indent=2)
