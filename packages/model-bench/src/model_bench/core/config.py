"""Config loading, merging, and override resolution."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from factor_kernel.config_tree import (
    _resolve_extends,  # noqa: F401  (re-export for backward compatibility)
    config_root_sources,
    deep_merge,
    expand_config_roots,
    load_config_tree,
    resolve_config_roots,
)

from .config_contract import (
    CANONICAL_CONFIG_ROOTS,  # noqa: F401  (re-export: the digest constant lives with the contract)
    compute_contract_digest,
    digest_view,
    record_listing_age_basis,
    validate_contract,
    validate_locked_contract,
)
from .config_spec import validate_config


def parse_overrides(overrides: list[str] | None) -> dict[str, Any]:
    """Parse CLI style ``key=value`` overrides into a dict."""
    parsed: dict[str, Any] = {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Invalid override: {item!r}, expected key=value")
        key, raw_value = item.split("=", 1)
        value = yaml.safe_load(raw_value)
        set_nested_value(parsed, key.strip(), value)
    return parsed


def set_nested_value(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    """Assign a dotted-path key into a nested dictionary."""
    parts = [part for part in dotted_key.split(".") if part]
    if not parts:
        raise ValueError("Override key cannot be empty.")

    cursor = config
    for part in parts[:-1]:
        node = cursor.get(part)
        if not isinstance(node, dict):
            node = {}
            cursor[part] = node
        cursor = node
    cursor[parts[-1]] = value


def apply_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply nested overrides to a config dict."""
    return deep_merge(config, overrides)


def _ensure_default_sections(config: dict[str, Any]) -> dict[str, Any]:
    """Populate optional top-level sections used by the config-driven framework."""
    out = deepcopy(config)
    out.setdefault("experiment", {})
    out.setdefault("runtime", {})
    out.setdefault("artifacts", {})
    out.setdefault("contract", {})
    out.setdefault("train", {})
    out.setdefault("eval", {})

    out["experiment"].setdefault("name", None)
    out["experiment"].setdefault("tags", [])
    out["runtime"].setdefault("seed", 42)
    out["runtime"].setdefault("log_level", "INFO")
    out["runtime"].setdefault("device", "auto")
    out["runtime"].setdefault("stage", "pipeline")
    out["artifacts"].setdefault("root_dir", "artifacts")
    out["artifacts"].setdefault("run_name", None)
    out["artifacts"].setdefault("save_resolved_config", True)
    out["contract"].setdefault("name", None)
    out["contract"].setdefault("schema_version", "1")
    out["contract"].setdefault("enforce", False)
    out["contract"].setdefault("comparison_group", None)
    out["train"].setdefault("enabled", False)
    out["eval"].setdefault("enabled", False)
    return out


def compute_config_digest(config: dict[str, Any]) -> str:
    """Compute a stable digest for the resolved config."""
    payload = digest_view(config)
    runtime = payload.get("runtime", {})
    if isinstance(runtime, dict):
        runtime = deepcopy(runtime)
        runtime.pop("config_digest", None)
        runtime.pop("resolved_at", None)
        runtime.pop("config_path", None)
        runtime.pop("contract_digest", None)
        runtime.pop("config_roots", None)
        runtime.pop("config_root_sources", None)
        payload["runtime"] = runtime

    # The contract describes comparison metadata and is summarized separately.
    # Keep it out of the historical run identity so adding the optional section
    # does not change config_digest for existing configs.
    payload.pop("contract", None)

    dumped = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(dumped.encode("utf-8")).hexdigest()


def resolve_config(
    config_path: str | Path,
    overrides: list[str] | None = None,
    stage: str | None = None,
    validate: bool = True,
    contract_variation_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Resolve a runtime config from YAML plus CLI overrides.

    ``validate`` runs the structural spec in ``core.config_spec`` over the
    fully-resolved config, so a mistyped ``--set`` key fails here instead of
    silently landing in ``resolved_config.yaml``. Validation is non-mutating;
    pass ``validate=False`` only to inspect a config that is known to be
    structurally invalid.
    """
    resolved = load_config_tree(config_path)
    resolved = _ensure_default_sections(resolved)

    if stage:
        resolved["runtime"]["stage"] = stage

    if overrides:
        resolved = apply_overrides(resolved, parse_overrides(overrides))
        resolved = _ensure_default_sections(resolved)

    root_values = resolve_config_roots(resolved, override_keys=_override_keys(overrides))
    # Record which root each placeholder named before expanding: digests map every path back
    # through that record, which stays unambiguous when two roots share a directory.
    root_sources = config_root_sources(resolved)
    resolved = expand_config_roots(resolved, root_values)
    used_roots = {name: value for name, value in root_values.items() if value is not None}
    if used_roots:
        resolved["runtime"]["config_roots"] = used_roots
    if root_sources:
        resolved["runtime"]["config_root_sources"] = root_sources

    resolved["runtime"]["config_path"] = str(Path(config_path).resolve())
    resolved["runtime"]["resolved_at"] = _now_iso()
    if validate:
        validate_contract(resolved)
        validate_config(resolved, source=config_path)
        validate_locked_contract(
            config_path,
            resolved,
            overrides,
            allowed_paths=contract_variation_paths,
            config_roots=root_values,
        )

    runtime = resolved["runtime"]
    if not runtime.get("config_digest") and runtime["stage"] in {"data", "pipeline"}:
        record_listing_age_basis(resolved)

    resolved["runtime"]["contract_digest"] = compute_contract_digest(resolved)
    resolved["runtime"]["config_digest"] = compute_config_digest(resolved)
    if not resolved["experiment"].get("name"):
        resolved["experiment"]["name"] = Path(config_path).stem
    return resolved


def _override_keys(overrides: list[str] | None) -> list[str]:
    return [item.split("=", 1)[0].strip() for item in overrides or [] if "=" in item]


def load_runtime_config(
    config_path: str | Path,
    overrides: list[str] | None = None,
    stage: str | None = None,
    validate: bool = True,
    contract_variation_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Backward-compatible alias for resolving a runtime config."""
    return resolve_config(
        config_path=config_path,
        overrides=overrides,
        stage=stage,
        validate=validate,
        contract_variation_paths=contract_variation_paths,
    )


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()
