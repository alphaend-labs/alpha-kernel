"""The internal overlay stays confined to ``configs/internal/`` (internal #410).

``packages/model-bench/configs/internal/`` holds configs bound to private artifacts
(the cache-source profiles pinned to one internal factor-library run, and the agent
factor-set experiments built from internal factor libraries). It is left out
of the public repository, where ``configs/templates/`` carries the same configs with
placeholders. Two rules keep that split honest:

* an internal config and its template differ only in the source paths and pins and in
  the output identity (``dataset.output_name`` and the ``outputs.*`` paths);
* the identifiers of the private artifacts appear nowhere outside the overlay.

The identifiers are read from the overlay itself (the run directory in each source path,
and each pinned digest), so this file names none of them; without the overlay, as in the
public repository, the check is skipped.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from model_bench.core.config import resolve_config
from repo_env import CONFIG_ROOT, REPO_ROOT

INTERNAL = CONFIG_ROOT / "internal"
TEMPLATES = CONFIG_ROOT / "templates"
SOURCE_KEYS = (
    "source_feature_panel_path",
    "source_feature_mapping_path",
    "source_feature_panel_sha256",
    "source_feature_mapping_sha256",
)
OUTPUT_KEYS = ("feature_panel_path", "feature_mapping_path", "dataset_path", "report_path")
PLACEHOLDER_DIGEST = "0" * 64
RUN_DIR = re.compile(r"/runs/([^/]+)/")
SCANNED_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".md", ".toml", ".sh", ".txt"}

PAIRS = sorted(path.relative_to(TEMPLATES).as_posix() for path in TEMPLATES.glob("*/*.yaml"))


def _without_sources(config: dict) -> dict:
    config = {
        **config,
        "data": dict(config["data"]),
        "dataset": dict(config["dataset"]),
        "outputs": dict(config["outputs"]),
        "runtime": dict(config["runtime"]),
    }
    for key in SOURCE_KEYS:
        config["data"].pop(key)
    config["dataset"].pop("output_name")
    for key in OUTPUT_KEYS:
        config["outputs"].pop(key)
    for key in ("contract_digest", "config_digest", "config_path", "resolved_at"):
        config["runtime"].pop(key, None)
    config["runtime"].pop("config_root_sources", None)
    return config


def _private_identifiers() -> set[str]:
    """Run directories, pinned digests and factor sets the internal configs are bound to."""
    found: set[str] = set()
    for path in INTERNAL.glob("*/*.yaml"):
        config = resolve_config(path, validate=False)
        agent = config.get("agent20") or {}
        if agent.get("factors_csv"):
            found.add(Path(str(agent["factors_csv"])).stem)
        if agent.get("reference_compare_run_dir"):
            found.update(Path(str(agent["reference_compare_run_dir"])).parts[-2:])
        data = config["data"]
        for key in ("source_feature_panel_path", "source_feature_mapping_path"):
            found.update(RUN_DIR.findall(str(data.get(key) or "")))
        for key in ("source_feature_panel_sha256", "source_feature_mapping_sha256"):
            digest = data.get(key)
            if digest and digest != PLACEHOLDER_DIGEST:
                found.add(digest)
    return found


def test_every_template_has_a_cache_source_shape() -> None:
    assert PAIRS
    for relative in PAIRS:
        config = resolve_config(TEMPLATES / relative)
        data = config["data"]
        assert data["source_feature_panel_sha256"] == PLACEHOLDER_DIGEST
        assert data["source_feature_mapping_sha256"] == PLACEHOLDER_DIGEST
        assert "<your-run>" in data["source_feature_panel_path"]
        assert "<your-run>" in data["source_feature_mapping_path"]
        assert "<your-set>" in config["dataset"]["output_name"]
        for key in OUTPUT_KEYS:
            assert "<your-set>" in config["outputs"][key], key


@pytest.mark.parametrize("relative", PAIRS)
def test_internal_config_differs_from_its_template_only_in_sources(relative: str) -> None:
    internal = INTERNAL / relative
    if not internal.is_file():
        pytest.skip("internal overlay not present")
    assert _without_sources(resolve_config(internal)) == _without_sources(
        resolve_config(TEMPLATES / relative)
    )


def test_private_identifiers_stay_inside_the_overlay() -> None:
    if not INTERNAL.is_dir():
        pytest.skip("internal overlay not present")
    identifiers = _private_identifiers()
    assert identifiers, "the overlay should pin at least one private artifact"
    found = {}
    for path in REPO_ROOT.rglob("*"):
        relative = path.relative_to(REPO_ROOT)
        parts = relative.parts
        if (
            not path.is_file()
            or path.suffix not in SCANNED_SUFFIXES
            or parts[0] in {".git", ".venv", "notebooks", "artifacts"}
            or "__pycache__" in parts
            or path.is_relative_to(INTERNAL)
        ):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        hits = sorted(token for token in identifiers if token in text)
        if hits:
            found[relative.as_posix()] = hits
    assert not found, found
