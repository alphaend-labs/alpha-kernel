"""Semantic experiment-contract helpers.

A resolved config has two identities:

* the full config digest, which identifies every runtime setting;
* the contract digest, which identifies the data, target, split, filtering and
  evaluation semantics that must stay fixed across a model comparison.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from factor_kernel.config_tree import (
    CONFIG_ROOTS,
    canonicalize_config_roots,
    expand_config_roots,
    load_config_tree,
    load_yaml_config,
    resolve_config_roots,
)

from .execution_reference_config import (
    execution_reference_contract_enforced,
    resolve_execution_reference_config,
    validate_execution_reference_identity,
)

DAILY_ACCOUNT_CONTRACT_VERSION = 1

# Digests are computed on the config with every path under a configured ``${root}`` moved to the
# root's canonical value, so the same config digests identically on every machine, and a config
# rewritten from a literal ``/shared/stockbenchmark/...`` path to ``${data_root}/...`` keeps the
# digest it always had. The canonical value is the historical server root; it is a digest
# constant, not a default location: an unset root still fails (internal #419).
CANONICAL_CONFIG_ROOTS: dict[str, str] = {
    "data_root": "/shared/stockbenchmark",
    "factor_root": "/shared/factors",
}


def digest_view(config: dict[str, Any]) -> dict[str, Any]:
    """Return the machine-independent form of a resolved config that digests are computed on.

    Paths under the roots recorded in ``runtime.config_roots`` are moved to
    ``CANONICAL_CONFIG_ROOTS``, each by the root its placeholder named
    (``runtime.config_root_sources``) when that was recorded, and by path prefix otherwise
    (literal paths, configs resolved before the record existed). The root keys themselves
    (``paths.data_root``) are dropped:
    a root is a location, not part of the run identity. A config without recorded roots is
    returned unchanged apart from that drop, so existing digests are untouched.
    """
    runtime = config.get("runtime")
    roots = runtime.get("config_roots") if isinstance(runtime, dict) else None
    sources = runtime.get("config_root_sources") if isinstance(runtime, dict) else None
    view = canonicalize_config_roots(
        config, dict(roots or {}), CANONICAL_CONFIG_ROOTS, dict(sources or {})
    )
    for root in CONFIG_ROOTS:
        *parents, leaf = root.config_key.split(".")
        chain: list[Any] = [view]
        for part in parents:
            node = chain[-1].get(part) if isinstance(chain[-1], dict) else None
            chain.append(node)
        if not isinstance(chain[-1], dict) or leaf not in chain[-1]:
            continue
        chain[-1].pop(leaf)
        # A section that held nothing but the root key (a fragment extending only
        # defaults/paths/data_root.yaml) must digest like a config without the section.
        for depth in range(len(parents), 0, -1):
            if chain[depth]:
                break
            del chain[depth - 1][parents[depth - 1]]
    return view


LISTING_AGE_BASIS = "listing_date_trading_sessions_lower_bound_v1"


def _uses_listing_age_filter(config: dict[str, Any]) -> bool:
    trading_filter = config.get("trading_filter") or {}
    data = config.get("data") or {}
    dataset = config.get("dataset") or {}
    return (
        bool(trading_filter.get("enabled", False))
        and bool(trading_filter.get("drop_new_listing", True))
        and not bool(data.get("rebuild_from_feature_panel_cache", False))
        and str(dataset.get("profile", "")).strip().lower() != "alphaloop_compatible"
    )


def record_listing_age_basis(config: dict[str, Any]) -> bool:
    """Record the rule for a fresh resolution or a new data build."""
    runtime = config["runtime"]
    previous = runtime.get("listing_age_basis")
    if _uses_listing_age_filter(config):
        runtime["listing_age_basis"] = LISTING_AGE_BASIS
    else:
        runtime.pop("listing_age_basis", None)
    return runtime.get("listing_age_basis") != previous


CONTRACT_SECTIONS: tuple[str, ...] = (
    "data",
    "features",
    "preprocess",
    "labels",
    "trading_filter",
    "reference",
    "dataset",
    "split",
    "eval.horizons",
    "eval.prediction_splits",
    "eval.metrics",
    "eval.load_feature_panel",
    "eval.backtest",
    "eval.neutralization",
)

# Opt-in stages only enter the contract payload once they are switched on, so
# every config written before the stage existed keeps its contract digest and an
# explicit ``enabled: false`` digests like an absent section.
OPTIONAL_CONTRACT_SECTIONS: tuple[str, ...] = ("eval.neutralization",)

# A comparison profile freezes the same semantic sections that contribute to
# its contract digest. Profiles may add narrower or broader paths explicitly,
# but the default keeps the lock policy in one place.
DEFAULT_LOCKED_PATHS: tuple[str, ...] = CONTRACT_SECTIONS + ("contract.comparison_group",)

# Execution backends change implementation details only. They must not split
# semantic comparison groups or make an enforced profile impossible to run.
# The exposure panel path is a storage location like eval.feature_panel_path;
# the exposure names / kinds / transforms carry the semantics.
# A ClickHouse server address says where to read, not what: it comes from CH_HOST
# on each machine and may move without changing a run's semantics (internal #466).
NON_SEMANTIC_CONTRACT_PATHS: tuple[str, ...] = (
    "eval.backtest.execution.execution_backend",
    "eval.neutralization.exposure_panel_path",
    "reference.clickhouse.host",
    "reference.clickhouse.host_env",
    "eval.backtest.reference.clickhouse.host",
    "eval.backtest.reference.clickhouse.host_env",
)


class ConfigLockError(ValueError):
    """Raised when a child config changes a locked profile value."""


class AblationValidationError(ValueError):
    """Raised when a batch ablation changes undeclared config fields."""


@dataclass(frozen=True)
class AblationSpec:
    """Declare the config paths a batch ablation is allowed to vary."""

    name: str
    varied_paths: tuple[str, ...]
    ignored_paths: tuple[str, ...] = (
        "experiment",
        "runtime",
        "artifacts",
        "contract",
        "outputs",
    )

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("AblationSpec.name must be non-empty.")
        if not self.varied_paths or not all(
            isinstance(path, str) and path.strip() for path in self.varied_paths
        ):
            raise ValueError("AblationSpec.varied_paths must be non-empty path strings.")
        if not all(isinstance(path, str) and path.strip() for path in self.ignored_paths):
            raise ValueError("AblationSpec.ignored_paths must contain path strings.")


@dataclass(frozen=True)
class AblationReport:
    """Observed differences after a batch ablation consistency check."""

    name: str
    config_count: int
    varied_paths: tuple[str, ...]
    observed_varied_paths: tuple[str, ...]


def _flatten_config(value: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(value, dict):
        return {prefix: value}
    flattened: dict[str, Any] = {}
    if not value and prefix:
        flattened[prefix] = {}
    for key, child in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        flattened.update(_flatten_config(child, path))
    return flattened


def _path_matches(path: str, prefixes: tuple[str, ...]) -> bool:
    return any(path == prefix or path.startswith(f"{prefix}.") for prefix in prefixes)


def _value_key(config: dict[str, Any], path: str) -> str:
    if path not in config:
        return "<missing>"
    return json.dumps(config[path], sort_keys=True, ensure_ascii=False, default=str)


def validate_ablation_group(
    configs: Sequence[dict[str, Any]],
    spec: AblationSpec,
) -> AblationReport:
    """Check that a resolved config batch differs only as declared.

    Runtime identity and artifact metadata are ignored by default. Every other
    difference must be under ``spec.varied_paths``; the declared paths must
    also produce at least one observed difference so a silently ineffective
    ablation is reported immediately.
    """
    if len(configs) < 2:
        raise AblationValidationError("An ablation group requires at least two configs.")

    flattened = [_flatten_config(config) for config in configs]
    all_paths = set().union(*(config.keys() for config in flattened))
    changed_paths = {
        path for path in all_paths if len({_value_key(config, path) for config in flattened}) > 1
    }
    unexpected = sorted(
        path
        for path in changed_paths
        if not _path_matches(path, spec.varied_paths)
        and not _path_matches(path, spec.ignored_paths)
    )
    if unexpected:
        joined = ", ".join(unexpected)
        raise AblationValidationError(
            f"Ablation {spec.name!r} changes undeclared config paths: {joined}."
        )

    observed = tuple(
        sorted(path for path in changed_paths if _path_matches(path, spec.varied_paths))
    )
    if not observed:
        joined = ", ".join(spec.varied_paths)
        raise AblationValidationError(
            f"Ablation {spec.name!r} declares {joined}, but none differs across configs."
        )
    return AblationReport(spec.name, len(configs), spec.varied_paths, observed)


def _get_path(config: dict[str, Any], dotted_path: str) -> Any:
    value: Any = config
    for part in dotted_path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _iter_config_layers(
    config_path: str | Path,
    stack: tuple[Path, ...] = (),
) -> list[tuple[Path, dict[str, Any]]]:
    """Return config layers in the same parent-first order as extends."""
    path = Path(config_path).resolve()
    if path in stack:
        chain = " -> ".join(str(item) for item in stack + (path,))
        raise ConfigLockError(f"Circular config extends detected: {chain}")

    raw = load_yaml_config(path)
    extends = raw.get("extends", [])
    if isinstance(extends, (str, Path)):
        extends = [extends]

    layers: list[tuple[Path, dict[str, Any]]] = []
    for ref in extends:
        parent = Path(ref)
        if not parent.is_absolute():
            parent = (path.parent / parent).resolve()
        layers.extend(_iter_config_layers(parent, stack + (path,)))
    layers.append((path, raw))
    return layers


def _find_enforced_profile(config_path: str | Path) -> Path | None:
    """Find the one layer that establishes an enforced comparison contract."""
    matches: list[Path] = []
    seen: set[Path] = set()
    for path, layer in _iter_config_layers(config_path):
        contract = layer.get("contract")
        if isinstance(contract, dict) and contract.get("enforce", False) and path not in seen:
            seen.add(path)
            matches.append(path)

    if len(matches) > 1:
        joined = ", ".join(str(path) for path in matches)
        raise ConfigLockError(
            f"An extends chain may contain only one enforced comparison profile; found: {joined}."
        )
    return matches[0] if matches else None


def _locked_paths(profile: dict[str, Any]) -> tuple[str, ...]:
    contract = profile.get("contract", {})
    configured = contract.get("locked_paths") if isinstance(contract, dict) else None
    if configured is None:
        return DEFAULT_LOCKED_PATHS
    if (
        not configured
        or not isinstance(configured, list)
        or not all(isinstance(path, str) and path.strip() for path in configured)
    ):
        raise ConfigLockError(
            "contract.locked_paths must be a non-empty list of non-empty strings."
        )
    return tuple(path.strip() for path in configured)


def _is_non_semantic_path(path: str) -> bool:
    return any(
        path == excluded or path.startswith(f"{excluded}.")
        for excluded in NON_SEMANTIC_CONTRACT_PATHS
    )


def _path_is_locked(path: str, locked_paths: tuple[str, ...]) -> bool:
    if _is_non_semantic_path(path):
        return False
    return any(path == locked or path.startswith(f"{locked}.") for locked in locked_paths)


# These locations are non-semantic only when a declared content hash protects
# the effective input. Unpinned legacy files keep path-sensitive identities.
_REFERENCE_FILE_HASHES = {
    "eval.backtest.reference.path": ("path", "sha256"),
    "eval.backtest.reference.highfreq_config_path": (
        "highfreq_config_path",
        "highfreq_connection_sha256",
    ),
    "eval.backtest.reference.instrument_code_map_path": (
        "instrument_code_map_path",
        "instrument_code_map_sha256",
    ),
}


# Feature-panel cache sources (``data.rebuild_from_feature_panel_cache``): with a valid sha256 the
# file's bytes are the input identity, so the path is only a location and may differ between
# machines; without one the path keeps its historical, path-sensitive role (internal #420).
DATA_SOURCE_FILE_HASHES: dict[str, str] = {
    "data.source_feature_panel_path": "data.source_feature_panel_sha256",
    "data.source_feature_mapping_path": "data.source_feature_mapping_sha256",
}


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _data_source_path_is_relocatable(
    path: str, profile: dict[str, Any], config: dict[str, Any]
) -> bool:
    digest_path = DATA_SOURCE_FILE_HASHES.get(path)
    if digest_path is None:
        return False
    baseline = _get_path(profile, digest_path)
    current = _get_path(config, digest_path)
    return (
        _valid_sha256(baseline) and _valid_sha256(current) and baseline.lower() == current.lower()
    )


def _reference_path_is_relocatable(
    path: str, profile: dict[str, Any], config: dict[str, Any]
) -> bool:
    if _data_source_path_is_relocatable(path, profile, config):
        return True
    binding = _REFERENCE_FILE_HASHES.get(path)
    if binding is None:
        return False
    location, digest = binding
    baseline = resolve_execution_reference_config(profile)
    current = resolve_execution_reference_config(config)
    return (
        isinstance(baseline, dict)
        and isinstance(current, dict)
        and bool(baseline.get(location))
        and bool(current.get(location))
        and _valid_sha256(baseline.get(digest))
        and _valid_sha256(current.get(digest))
        and baseline[digest].lower() == current[digest].lower()
    )


def _reference_lock_view(config: dict[str, Any]) -> dict[str, Any]:
    effective = resolve_execution_reference_config(config)
    if effective is None:
        return config
    view = deepcopy(config)
    view["eval"]["backtest"]["reference"] = effective
    return view


def _execution_reference_payload(config: dict[str, Any]) -> dict[str, Any] | None:
    effective = resolve_execution_reference_config(config)
    if effective is None:
        return None
    payload = _remove_non_semantic_fields(deepcopy(effective), "eval.backtest.reference")
    for location, digest in _REFERENCE_FILE_HASHES.values():
        if payload.get(location) and _valid_sha256(payload.get(digest)):
            payload.pop(location)
            payload[digest] = payload[digest].lower()
    return payload


# Every declared content hash is hex and compares case-insensitively, in the lock check as in the
# contract payload and the runtime checks.
_HASH_FIELD_PATHS = frozenset(DATA_SOURCE_FILE_HASHES.values()) | frozenset(
    f"eval.backtest.reference.{digest}" for _, digest in _REFERENCE_FILE_HASHES.values()
)


def _same_locked_value(path: str, left: Any, right: Any) -> bool:
    if path in _HASH_FIELD_PATHS and _valid_sha256(left) and _valid_sha256(right):
        return left.lower() == right.lower()
    return _same_value(left, right)


def _same_value(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True, ensure_ascii=False, default=str) == json.dumps(
        right,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def validate_locked_contract(
    config_path: str | Path,
    config: dict[str, Any],
    overrides: list[str] | None = None,
    allowed_paths: Sequence[str] | None = None,
    config_roots: Mapping[str, str | None] | None = None,
) -> None:
    """Enforce semantic values established by an enforced profile.

    ``config`` is already expanded, so the profile baseline is expanded with the same
    ``${root}`` values (``config_roots``, the ones ``resolve_config`` used, CLI roots
    included); without them the profile's own tree and the environment decide.

    The profile itself is allowed to compose and override defaults. Once the
    profile layer is reached, descendants may only vary non-semantic runtime,
    artifact, and model settings. Legacy configs without an enforced contract
    remain unchanged.
    """
    profile_path = _find_enforced_profile(config_path)
    if profile_path is None:
        return

    profile = load_config_tree(profile_path)
    if config_roots is None:
        config_roots = resolve_config_roots(profile)
    profile = expand_config_roots(profile, config_roots)
    locked_paths = _locked_paths(profile)
    allowed_paths = tuple(path.strip() for path in allowed_paths or () if path.strip())
    override_paths = [item.split("=", 1)[0].strip() for item in overrides or []]
    forbidden_overrides = [
        path
        for path in override_paths
        if _path_is_locked(path, locked_paths)
        and not _path_is_locked(path, allowed_paths)
        and not _reference_path_is_relocatable(path, profile, config)
    ]
    # The legacy top-level connection is outside CONTRACT_SECTIONS, but once
    # an eval reader consumes its fallback it contributes to the effective
    # reference contract. Check this alias before the profile-self fast path.
    fallback_overrides = [
        path
        for path in override_paths
        if (path == "clickhouse" or path.startswith("clickhouse."))
        and not _path_is_locked(path, allowed_paths)
    ]
    if fallback_overrides:
        profile_reference = _flatten_config(
            _execution_reference_payload(profile), "eval.backtest.reference"
        )
        config_reference = _flatten_config(
            _execution_reference_payload(config), "eval.backtest.reference"
        )
        if any(
            path.startswith("eval.backtest.reference.clickhouse.")
            and _path_is_locked(path, locked_paths)
            and not _path_is_locked(path, allowed_paths)
            and not _same_value(profile_reference.get(path), config_reference.get(path))
            for path in profile_reference.keys() | config_reference.keys()
        ):
            forbidden_overrides.extend(fallback_overrides)
    if forbidden_overrides:
        joined = ", ".join(forbidden_overrides)
        raise ConfigLockError(
            f"Enforced profile {profile_path} locks {joined}; create or select a new "
            "profile instead of overriding semantic fields."
        )

    # Resolving the profile itself is the baseline-establishment step. Only a
    # descendant config needs a value comparison.
    if Path(config_path).resolve() == profile_path:
        return

    profile_flat = _flatten_config(_reference_lock_view(profile))
    config_flat = _flatten_config(_reference_lock_view(config))
    all_paths = set(profile_flat) | set(config_flat)
    mismatches = sorted(
        path
        for path in all_paths
        if _path_is_locked(path, locked_paths)
        and not _path_is_locked(path, allowed_paths)
        and not _reference_path_is_relocatable(path, profile, config)
        and not _same_locked_value(path, profile_flat.get(path), config_flat.get(path))
    )
    if mismatches:
        joined = ", ".join(mismatches)
        raise ConfigLockError(
            f"Config {Path(config_path).resolve()} changes locked profile fields: {joined}. "
            "Move semantic changes into a new enforced profile."
        )


def _remove_non_semantic_fields(value: Any, prefix: str = "") -> Any:
    if not isinstance(value, dict):
        return deepcopy(value)
    result: dict[str, Any] = {}
    for key, child in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if _is_non_semantic_path(path):
            continue
        result[key] = _remove_non_semantic_fields(child, path)
    return result


def _optional_section_is_active(value: Any) -> bool:
    return isinstance(value, dict) and bool(value.get("enabled", False))


def contract_payload(config: dict[str, Any]) -> dict[str, Any]:
    """Return the stable, model-independent comparison payload."""
    payload: dict[str, Any] = {}
    for path in CONTRACT_SECTIONS:
        value = _get_path(config, path)
        if path in OPTIONAL_CONTRACT_SECTIONS and not _optional_section_is_active(value):
            continue
        payload[path] = _remove_non_semantic_fields(value, path)
    listing_age_basis = (config.get("runtime") or {}).get("listing_age_basis")
    if listing_age_basis is not None and _uses_listing_age_filter(config):
        payload["trading_filter"]["listing_age_basis"] = listing_age_basis
    backtest = payload.get("eval.backtest")
    if isinstance(backtest, dict):
        version = backtest.get("accounting_contract_version")
        execution = backtest.get("execution", {})
        # A child can inherit the marker while overriding the engine. Match
        # the historical payload in both cases, without rewriting unmarked snapshots.
        if (
            type(version) is int
            and version == DAILY_ACCOUNT_CONTRACT_VERSION
            and isinstance(execution, dict)
        ):
            del backtest["accounting_contract_version"]
            backtest["execution"] = execution
            execution.setdefault("accounting_profile", "qlib_daily")
    if (
        isinstance(backtest, dict)
        and str(backtest.get("engine", "")).strip().lower() == "portfolio_v1"
    ):
        execution = backtest.get("execution")
        if isinstance(execution, dict) and "limit_gate_mode" in execution:
            execution["limit_gate_mode"] = str(execution["limit_gate_mode"]).strip().lower()
        costs = backtest.get("costs")
        if isinstance(costs, dict) and "cost_mode" in costs:
            costs["cost_mode"] = str(costs["cost_mode"]).strip().lower()
    data = payload.get("data")
    if isinstance(data, dict):
        for path, digest_path in DATA_SOURCE_FILE_HASHES.items():
            location, digest = path.split(".", 1)[1], digest_path.split(".", 1)[1]
            if digest in data and data[digest] is None:
                # An explicit ``null`` pin digests like no pin.
                data.pop(digest)
            elif data.get(location) and _valid_sha256(data.get(digest)):
                data.pop(location)
                data[digest] = data[digest].lower()
    effective_reference = _execution_reference_payload(config)
    if effective_reference is not None:
        # Include inherited source/mapping settings rather than only local YAML.
        # Existing configs without the opt-in keep their historical payload.
        payload["eval.backtest"]["reference"] = effective_reference
    contract = config.get("contract", {})
    if isinstance(contract, dict):
        payload["contract"] = {
            "name": contract.get("name"),
            "schema_version": contract.get("schema_version", "1"),
        }
    return payload


def compute_contract_digest(config: dict[str, Any]) -> str:
    """Compute the digest used to compare runs on one semantic contract."""
    dumped = json.dumps(
        contract_payload(digest_view(config)),
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha1(dumped.encode("utf-8")).hexdigest()


def validate_contract(config: dict[str, Any]) -> None:
    """Validate semantic invariants for an explicitly enforced contract."""
    if not execution_reference_contract_enforced(config):
        return
    contract = config["contract"]

    name = str(contract.get("name") or "").strip()
    if not name:
        raise ValueError("contract.name is required when contract.enforce=true.")

    validate_execution_reference_identity(resolve_execution_reference_config(config), enforce=True)

    labels = config.get("labels", {})
    horizons = labels.get("horizons") if isinstance(labels, dict) else None
    label_cols = labels.get("label_cols") if isinstance(labels, dict) else None
    if isinstance(horizons, list) and isinstance(label_cols, list):
        if len(horizons) != len(label_cols):
            raise ValueError(
                "labels.horizons and labels.label_cols must have the same length "
                "under an enforced experiment contract."
            )

    train = config.get("train", {})
    model = train.get("model", {}) if isinstance(train, dict) else {}
    output_dim = model.get("output_dim") if isinstance(model, dict) else None
    backend = str(train.get("backend", "pytorch")).strip().lower()
    task_type = (
        str(model.get("task_type", "regression")).strip().lower()
        if isinstance(model, dict)
        else "regression"
    )
    if (
        train.get("enabled", False)
        and backend == "pytorch"
        and task_type != "classification"
        and output_dim is not None
        and isinstance(label_cols, list)
        and int(output_dim) != len(label_cols)
    ):
        raise ValueError(
            "train.model.output_dim must equal len(labels.label_cols) under an "
            "enforced experiment contract."
        )

    eval_cfg = config.get("eval", {})
    neutralization = eval_cfg.get("neutralization", {}) if isinstance(eval_cfg, dict) else {}
    if (
        _optional_section_is_active(neutralization)
        and not str(neutralization.get("exposure_digest") or "").strip()
    ):
        raise ValueError(
            "eval.neutralization.exposure_digest is required when neutralization is enabled "
            "under an enforced experiment contract: the panel path is only a location, the "
            "digest is what binds the exposure content to the comparison group."
        )

    data = config.get("data", {})
    if isinstance(data, dict) and data.get("rebuild_from_feature_panel_cache"):
        for path, digest_path in DATA_SOURCE_FILE_HASHES.items():
            location, digest = path.split(".", 1)[1], digest_path.split(".", 1)[1]
            if data.get(location) and not _valid_sha256(data.get(digest)):
                raise ValueError(
                    f"{digest_path} is required when {path} is set under an enforced "
                    "experiment contract: the path is only a location, the sha256 of the file "
                    "is what binds its content to the comparison group. The data stage records "
                    "the observed value under feature_stats.source_artifacts in "
                    "manifests/data_stage_summary.json."
                )

    trading_filter = config.get("trading_filter", {})
    reference = config.get("reference", {})
    if (
        isinstance(trading_filter, dict)
        and trading_filter.get("enabled")
        and trading_filter.get("flag_source", "reference") == "reference"
        and isinstance(reference, dict)
        and not reference.get("enabled", False)
    ):
        raise ValueError(
            "trading_filter.flag_source='reference' requires reference.enabled=true "
            "under an enforced experiment contract."
        )
