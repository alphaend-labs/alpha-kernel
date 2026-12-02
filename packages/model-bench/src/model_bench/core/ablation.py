"""Declarative planning and materialization for config ablations."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from factor_kernel.config_tree import CONFIG_ROOTS, config_root_sources, expand_config_roots

from .config import compute_config_digest, resolve_config, set_nested_value
from .config_contract import (
    LISTING_AGE_BASIS,
    AblationSpec,
    AblationValidationError,
    compute_contract_digest,
    contract_payload,
    record_listing_age_basis,
    validate_ablation_group,
    validate_contract,
    validate_locked_contract,
)
from .config_spec import validate_config
from .execution_reference_config import resolve_execution_reference_config

_DEFAULT_IGNORED_PATHS = ("experiment", "runtime", "artifacts", "contract", "outputs")
_ABLATION_PLAN_SCHEMA_VERSION = "1"
_LISTING_AGE_FILTER_GATES = (
    "trading_filter.enabled",
    "trading_filter.drop_new_listing",
    "data.rebuild_from_feature_panel_cache",
    "dataset.profile",
)
_PLAN_FIELDS = frozenset(
    {
        "schema_version",
        "name",
        "base_config",
        "mode",
        "fixed_overrides",
        "ignored_paths",
        "dimensions",
    }
)
_DIMENSION_FIELDS = frozenset({"name", "paths", "values"})


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _path_matches(path: str, prefixes: Sequence[str]) -> bool:
    return any(path == prefix or path.startswith(f"{prefix}.") for prefix in prefixes)


_MISSING = object()


def _get_path(config: Mapping[str, Any], dotted_path: str) -> Any:
    cursor: Any = config
    for part in dotted_path.split("."):
        if not isinstance(cursor, Mapping) or part not in cursor:
            return _MISSING
        cursor = cursor[part]
    return cursor


def _remove_path(config: dict[str, Any], dotted_path: str) -> None:
    cursor: Any = config
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        if not isinstance(cursor, dict) or part not in cursor:
            return
        cursor = cursor[part]
    if isinstance(cursor, dict):
        cursor.pop(parts[-1], None)


def _forget_root_sources(config: dict[str, Any], paths: Sequence[str]) -> None:
    """Drop the recorded ``${root}`` sources of ``paths`` and everything below them.

    A value replaced after expansion (an assignment, a namespaced output) no longer comes from
    the placeholder that was recorded for its location; a stale record would map it by the wrong
    root, which a path under both of two nested roots cannot reveal. Placeholders the new value
    itself carries are recorded again by the caller.
    """
    runtime = config.get("runtime")
    sources = runtime.get("config_root_sources") if isinstance(runtime, dict) else None
    if not sources:
        return
    kept = {
        where: root
        for where, root in sources.items()
        if not any(where == path or where.startswith((path + ".", path + "[")) for path in paths)
    }
    if kept:
        runtime["config_root_sources"] = kept
    else:
        runtime.pop("config_root_sources")


def _namespace_run_outputs(config: dict[str, Any], run_dir: Path) -> None:
    """Place materialized run-owned data artifacts under that run's directory.

    Existing path basenames are retained for readable logs and compatibility,
    while the parent directory becomes unique per materialized run. Templated
    paths are left untouched because their downstream stage owns expansion.
    """
    outputs = config.get("outputs")
    if not isinstance(outputs, dict):
        return

    namespace = run_dir / "outputs"
    for key in ("dataset_path", "feature_panel_path", "feature_mapping_path", "report_path"):
        raw_path = outputs.get(key)
        if raw_path is None:
            continue
        path_value = str(raw_path)
        if not path_value or "{" in path_value or "}" in path_value:
            continue
        outputs[key] = str(namespace / Path(path_value).name)
        _forget_root_sources(config, [f"outputs.{key}"])


def _remove_contract_payload_path(payload: dict[str, Any], path: str) -> None:
    # Contract sections use dotted keys at the root, e.g. "eval.backtest".
    for section in list(payload):
        if section == path or section.startswith(path + "."):
            payload.pop(section)
        elif path.startswith(section + ".") and isinstance(payload[section], dict):
            _remove_path(payload[section], path[len(section) + 1 :])


def _varies_listing_age_filter(paths: Sequence[str]) -> bool:
    return any(
        gate == path or gate.startswith(path + ".")
        for gate in _LISTING_AGE_FILTER_GATES
        for path in paths
    )


def _common_contract_digest(config: dict[str, Any], varied_paths: Sequence[str]) -> str:
    effective = resolve_execution_reference_config(config)
    comparable = deepcopy(config)
    if _varies_listing_age_filter(varied_paths):
        # The declared setting already identifies this difference between variants.
        comparable["runtime"].pop("listing_age_basis", None)
    if effective is None:
        # Preserve the common-contract identities of plans predating this opt-in.
        for path in varied_paths:
            _remove_path(comparable, path)
        return compute_contract_digest(comparable)

    # Validate/resolve the complete config before projecting dimensions. Removing
    # a local path first leaves orphan hashes or silently inherits another source.
    reference_roots = ("reference", "eval.backtest.reference", "clickhouse")
    for path in varied_paths:
        if not any(
            path == root or path.startswith(root + ".") or root.startswith(path + ".")
            for root in reference_roots
        ):
            # Keep pre-existing normalization of unrelated optional stages, e.g.
            # removing neutralization.enabled makes that entire stage inactive.
            _remove_path(comparable, path)
    payload = contract_payload(comparable)
    local = config["eval"]["backtest"]["reference"]
    global_reference = config.get("reference") or {}
    if "clickhouse" in local and local["clickhouse"] is None:
        # Explicit null clears the nested connection before top-level fallback.
        global_reference = {k: v for k, v in global_reference.items() if k != "clickhouse"}
    projected_paths = set(varied_paths)

    def leaves(value: Any, prefix: str = "") -> list[str]:
        if not isinstance(value, dict) or not value:
            return [prefix]
        return [
            leaf
            for key, child in value.items()
            for leaf in leaves(child, f"{prefix}.{key}" if prefix else str(key))
        ]

    for leaf in leaves(effective):
        if _get_path(local, leaf) is not _MISSING:
            continue
        inherited = _get_path(global_reference, leaf)
        # A declared global field can replace a top-level fallback even when
        # absent in this variant. Project both sides, unless local null clears
        # the whole nested connection and makes that global field ineffective.
        global_connection_cleared = (
            leaf.startswith("clickhouse.") and local.get("clickhouse", _MISSING) is None
        )
        if _path_matches("reference." + leaf, varied_paths) and not global_connection_cleared:
            projected_paths.add("eval.backtest.reference." + leaf)
        elif leaf.startswith("clickhouse.") and not any(
            effective.get(k) for k in ("path", "dataset_store", "highfreq_config_path")
        ):
            if inherited is _MISSING and _path_matches(leaf, varied_paths):
                projected_paths.add("eval.backtest.reference." + leaf)
    for path in projected_paths:
        _remove_contract_payload_path(payload, path)
    return hashlib.sha1(_canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AblationDimension:
    """One independently varied dimension, optionally coupling several paths."""

    name: str
    values: tuple[Mapping[str, Any], ...]
    paths: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("AblationDimension.name must be non-empty.")
        if not self.values:
            raise ValueError("AblationDimension.values must be non-empty.")

        normalized: list[dict[str, Any]] = []
        expected_paths: tuple[str, ...] | None = None
        for assignment in self.values:
            if not isinstance(assignment, Mapping) or not assignment:
                raise ValueError(
                    "AblationDimension.values must contain non-empty path/value mappings."
                )
            current_paths = tuple(sorted(str(path).strip() for path in assignment))
            if any(not path for path in current_paths):
                raise ValueError("AblationDimension paths must be non-empty strings.")
            if expected_paths is None:
                expected_paths = current_paths
            elif current_paths != expected_paths:
                raise ValueError(
                    f"AblationDimension {self.name!r} must use the same paths for every value."
                )
            normalized.append(
                {str(path).strip(): deepcopy(value) for path, value in assignment.items()}
            )

        object.__setattr__(self, "values", tuple(normalized))
        object.__setattr__(self, "paths", expected_paths or ())

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "paths": list(self.paths),
            "values": [deepcopy(dict(value)) for value in self.values],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AblationDimension:
        if not isinstance(payload, Mapping):
            raise ValueError("Ablation dimension must be a mapping.")
        unknown = sorted(str(key) for key in payload if key not in _DIMENSION_FIELDS)
        if unknown:
            raise ValueError(f"Unknown ablation dimension field(s): {', '.join(unknown)}")
        missing = sorted({"name", "values"} - set(payload))
        if missing:
            raise ValueError(f"Ablation dimension missing required field(s): {', '.join(missing)}")
        raw_name = payload["name"]
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("Ablation dimension name must be a non-empty string.")
        raw_values = payload["values"]
        if not isinstance(raw_values, Sequence) or isinstance(raw_values, (str, bytes)):
            raise ValueError("Ablation dimension values must be a sequence.")
        dimension = cls(name=raw_name, values=tuple(raw_values))
        if "paths" in payload:
            raw_paths = payload["paths"]
            if not isinstance(raw_paths, Sequence) or isinstance(raw_paths, (str, bytes)):
                raise ValueError("Ablation dimension paths must be a sequence.")
            declared_paths = tuple(str(path).strip() for path in raw_paths)
            if declared_paths != dimension.paths:
                raise ValueError(f"Ablation dimension {raw_name!r} paths do not match its values.")
        return dimension


@dataclass(frozen=True)
class AblationRun:
    """One materialized run and its reproducibility metadata."""

    run_id: str
    label: str
    assignments: dict[str, Any]
    config_digest: str
    contract_digest: str
    common_contract_digest: str
    resolved_config: dict[str, Any] = field(repr=False, compare=False)
    # Manifest serialization keeps this relative; reloaders also expose the
    # absolute path for adapters that launch an external process.
    resolved_config_path: str | None = None
    resolved_config_abs_path: str | None = field(default=None, repr=False, compare=False)

    @property
    def resolved_config_file(self) -> Path | None:
        if self.resolved_config_abs_path is not None:
            return Path(self.resolved_config_abs_path)
        if self.resolved_config_path is not None:
            return Path(self.resolved_config_path)
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "label": self.label,
            "assignments": deepcopy(self.assignments),
            "config_digest": self.config_digest,
            "contract_digest": self.contract_digest,
            "common_contract_digest": self.common_contract_digest,
            "resolved_config": self.resolved_config_path,
            "status": "planned",
        }


@dataclass(frozen=True)
class AblationManifest:
    """Serializable plan and run inventory produced before execution."""

    plan_name: str
    plan_digest: str
    base_config: str
    mode: str
    dimensions: tuple[dict[str, Any], ...]
    varied_paths: tuple[str, ...]
    common_contract_digest: str
    runs: tuple[AblationRun, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1",
            "plan_name": self.plan_name,
            "plan_digest": self.plan_digest,
            "base_config": self.base_config,
            "mode": self.mode,
            "dimensions": [deepcopy(item) for item in self.dimensions],
            "varied_paths": list(self.varied_paths),
            "common_contract_digest": self.common_contract_digest,
            "runs": [run.to_dict() for run in self.runs],
        }

    def write_json(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        return output_path

    @classmethod
    def from_json(cls, path: str | Path) -> AblationManifest:
        manifest_path = Path(path).resolve()
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise AblationValidationError("Ablation manifest root must be a mapping.")

        runs: list[AblationRun] = []
        for item in payload.get("runs", []):
            if not isinstance(item, Mapping):
                raise AblationValidationError("Each manifest run must be a mapping.")
            raw_config_path = item.get("resolved_config")
            if not raw_config_path:
                raise AblationValidationError(
                    f"Run {item.get('run_id', '<unknown>')} has no resolved config path."
                )
            config_path = Path(str(raw_config_path))
            if not config_path.is_absolute():
                config_path = manifest_path.parent / config_path
            config_path = config_path.resolve()
            if not config_path.exists():
                raise AblationValidationError(
                    f"Resolved config for run {item.get('run_id', '<unknown>')} does not exist: "
                    f"{config_path}"
                )
            resolved_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            if not isinstance(resolved_config, dict):
                raise AblationValidationError(
                    f"Resolved config for run {item.get('run_id', '<unknown>')} must be a mapping."
                )
            run_id = str(item["run_id"])
            expected_config_digest = str(item["config_digest"])
            actual_config_digest = compute_config_digest(resolved_config)
            if actual_config_digest != expected_config_digest:
                raise AblationValidationError(
                    f"Resolved config for run {run_id} does not match manifest config_digest."
                )
            expected_contract_digest = str(item["contract_digest"])
            actual_contract_digest = compute_contract_digest(resolved_config)
            if actual_contract_digest != expected_contract_digest:
                raise AblationValidationError(
                    f"Resolved config for run {run_id} does not match manifest contract_digest."
                )
            runs.append(
                AblationRun(
                    run_id=run_id,
                    label=str(item["label"]),
                    assignments=deepcopy(dict(item.get("assignments", {}))),
                    config_digest=expected_config_digest,
                    contract_digest=expected_contract_digest,
                    common_contract_digest=str(item["common_contract_digest"]),
                    resolved_config=resolved_config,
                    resolved_config_path=str(config_path.relative_to(manifest_path.parent)),
                    resolved_config_abs_path=str(config_path),
                )
            )

        return cls(
            plan_name=str(payload["plan_name"]),
            plan_digest=str(payload["plan_digest"]),
            base_config=str(payload["base_config"]),
            mode=str(payload["mode"]),
            dimensions=tuple(deepcopy(payload.get("dimensions", []))),
            varied_paths=tuple(str(path) for path in payload.get("varied_paths", [])),
            common_contract_digest=str(payload["common_contract_digest"]),
            runs=tuple(runs),
        )


@dataclass(frozen=True)
class AblationPlan:
    """Describe a reproducible one-factor or Cartesian config ablation."""

    name: str
    base_config: str | Path
    dimensions: tuple[AblationDimension, ...]
    mode: Literal["one_factor_at_a_time", "cartesian"] = "one_factor_at_a_time"
    fixed_overrides: tuple[str, ...] = ()
    ignored_paths: tuple[str, ...] = _DEFAULT_IGNORED_PATHS

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("AblationPlan.name must be non-empty.")
        if not self.dimensions:
            raise ValueError("AblationPlan.dimensions must be non-empty.")
        if self.mode not in {"one_factor_at_a_time", "cartesian"}:
            raise ValueError(f"Unsupported ablation mode: {self.mode!r}.")

        names = [dimension.name for dimension in self.dimensions]
        if len(names) != len(set(names)):
            raise ValueError("AblationDimension names must be unique within a plan.")
        all_paths = [path for dimension in self.dimensions for path in dimension.paths]
        if len(all_paths) != len(set(all_paths)):
            raise ValueError(
                "A path may belong to only one ablation dimension; couple it in one dimension."
            )
        if any(_path_matches(path, self.ignored_paths) for path in all_paths):
            raise ValueError("Runtime, artifact, and other ignored metadata cannot be ablated.")

        object.__setattr__(self, "base_config", Path(self.base_config).resolve())
        object.__setattr__(self, "dimensions", tuple(self.dimensions))
        object.__setattr__(self, "fixed_overrides", tuple(self.fixed_overrides))
        object.__setattr__(self, "ignored_paths", tuple(self.ignored_paths))

    @property
    def varied_paths(self) -> tuple[str, ...]:
        return tuple(sorted(path for dimension in self.dimensions for path in dimension.paths))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _ABLATION_PLAN_SCHEMA_VERSION,
            "name": self.name,
            "base_config": str(self.base_config),
            "mode": self.mode,
            "fixed_overrides": list(self.fixed_overrides),
            "ignored_paths": list(self.ignored_paths),
            "dimensions": [dimension.to_dict() for dimension in self.dimensions],
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        base_dir: str | Path | None = None,
    ) -> AblationPlan:
        if not isinstance(payload, Mapping):
            raise ValueError("Ablation plan must be a mapping.")
        unknown = sorted(str(key) for key in payload if key not in _PLAN_FIELDS)
        if unknown:
            raise ValueError(f"Unknown ablation plan field(s): {', '.join(unknown)}")
        missing = sorted({"schema_version", "name", "base_config", "dimensions"} - set(payload))
        if missing:
            raise ValueError(f"Ablation plan missing required field(s): {', '.join(missing)}")
        schema_version = payload["schema_version"]
        if schema_version != _ABLATION_PLAN_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported ablation plan schema_version: {schema_version!r}; "
                f"expected {_ABLATION_PLAN_SCHEMA_VERSION!r}."
            )
        raw_name = payload["name"]
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("Ablation plan name must be a non-empty string.")
        raw_base_config_value = payload["base_config"]
        if (
            not isinstance(raw_base_config_value, (str, Path))
            or not str(raw_base_config_value).strip()
        ):
            raise ValueError("Ablation plan base_config must be a non-empty path.")
        raw_base_config = Path(str(raw_base_config_value))
        if base_dir is not None and not raw_base_config.is_absolute():
            raw_base_config = Path(base_dir) / raw_base_config
        raw_dimensions = payload["dimensions"]
        if not isinstance(raw_dimensions, Sequence) or isinstance(raw_dimensions, (str, bytes)):
            raise ValueError("Ablation plan dimensions must be a sequence.")
        for index, dimension in enumerate(raw_dimensions):
            if not isinstance(dimension, Mapping):
                raise ValueError(f"Ablation dimension at index {index} must be a mapping.")
        for field_name in ("fixed_overrides", "ignored_paths"):
            if field_name in payload:
                raw_values = payload[field_name]
                if not isinstance(raw_values, Sequence) or isinstance(raw_values, (str, bytes)):
                    raise ValueError(f"Ablation plan {field_name} must be a sequence.")
                if any(not isinstance(value, str) or not value.strip() for value in raw_values):
                    raise ValueError(f"Ablation plan {field_name} must contain non-empty strings.")
        raw_mode = payload.get("mode", "one_factor_at_a_time")
        if not isinstance(raw_mode, str):
            raise ValueError("Ablation plan mode must be a string.")
        return cls(
            name=raw_name,
            base_config=raw_base_config,
            dimensions=tuple(AblationDimension.from_dict(item) for item in raw_dimensions),
            mode=raw_mode,
            fixed_overrides=tuple(str(item) for item in payload.get("fixed_overrides", ())),
            ignored_paths=tuple(
                str(item) for item in payload.get("ignored_paths", _DEFAULT_IGNORED_PATHS)
            ),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> AblationPlan:
        plan_path = Path(path).resolve()
        if plan_path.suffix.lower() == ".json":
            payload = json.loads(plan_path.read_text(encoding="utf-8"))
        elif plan_path.suffix.lower() in {".yaml", ".yml"}:
            payload = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
        else:
            raise ValueError("Ablation plan must use .json, .yaml, or .yml.")
        return cls.from_dict(payload, base_dir=plan_path.parent)

    @property
    def plan_digest(self) -> str:
        # Hash the resolved content rather than the checkout-specific source path.
        # This keeps run identities stable when the config tree is copied elsewhere.
        payload = self.to_dict()
        # Root overrides only say where the data lives; the digest is root-independent, and
        # they are needed to resolve a base written with ${root} placeholders.
        base = resolve_config(self.base_config, overrides=self._root_overrides())
        if base["runtime"]["stage"] == "pipeline":
            record_listing_age_basis(base)
        payload["base_config"] = {"resolved_config_digest": compute_config_digest(base)}
        # A plan can activate filtering in a variant or override even if its base
        # config does not, so include the rule in those plans' resume identity.
        override_paths = [item.split("=", 1)[0].strip() for item in self.fixed_overrides]
        if _varies_listing_age_filter([*self.varied_paths, *override_paths]):
            payload["listing_age_basis"] = LISTING_AGE_BASIS
        return hashlib.sha1(_canonical_json(payload).encode("utf-8")).hexdigest()

    def _root_overrides(self) -> list[str]:
        root_keys = {root.config_key for root in CONFIG_ROOTS}
        return [item for item in self.fixed_overrides if item.split("=", 1)[0].strip() in root_keys]

    def _assignments(
        self, base_config: Mapping[str, Any] | None = None
    ) -> list[tuple[str, dict[str, Any]]]:
        candidates: list[tuple[str, dict[str, Any]]] = [("baseline", {})]
        if self.mode == "one_factor_at_a_time":
            for dimension in self.dimensions:
                for index, value in enumerate(dimension.values, start=1):
                    candidates.append((f"{dimension.name}[{index}]", dict(value)))
        else:
            for choices in itertools.product(*(dimension.values for dimension in self.dimensions)):
                assignment: dict[str, Any] = {}
                labels: list[str] = []
                for dimension, value in zip(self.dimensions, choices, strict=True):
                    assignment.update(value)
                    index = dimension.values.index(value) + 1
                    labels.append(f"{dimension.name}[{index}]")
                candidates.append(("+".join(labels), assignment))

        unique: list[tuple[str, dict[str, Any]]] = []
        seen: set[str] = set()
        for label, assignment in candidates:
            if base_config is not None:
                assignment = {
                    path: value
                    for path, value in assignment.items()
                    if _get_path(base_config, path) != value
                }
            key = _canonical_json(assignment)
            if key not in seen:
                seen.add(key)
                unique.append((label, assignment))
        return unique

    def materialize(
        self,
        output_dir: str | Path | None = None,
        *,
        force: bool = False,
    ) -> AblationManifest:
        """Resolve, validate, and optionally write every planned run.

        A different plan cannot overwrite an existing output directory unless
        force is explicit. This protects resumable execution state from
        accidental cross-plan reuse.
        """
        base = resolve_config(
            self.base_config,
            overrides=list(self.fixed_overrides),
            contract_variation_paths=self.varied_paths,
        )
        base_roots = dict(base["runtime"].get("config_roots") or {})
        missing_paths = [path for path in self.varied_paths if _get_path(base, path) is _MISSING]
        if missing_paths:
            raise AblationValidationError(
                f"Ablation {self.name!r} references paths missing from the resolved base: "
                + ", ".join(missing_paths)
            )

        plan_digest = self.plan_digest
        resolved_configs: list[dict[str, Any]] = []
        run_specs: list[tuple[str, str, dict[str, Any]]] = []
        for label, assignment in self._assignments(base):
            config = deepcopy(base)
            for path, value in assignment.items():
                set_nested_value(config, path, deepcopy(value))
            # The base is already expanded; this expands placeholders an assignment introduces,
            # with the roots the base was resolved with. The assigned locations lose the sources
            # recorded for the base, and get back only those of placeholders they now carry.
            _forget_root_sources(config, list(assignment))
            sources = {
                **(config["runtime"].get("config_root_sources") or {}),
                **config_root_sources(config),
            }
            config = expand_config_roots(config, base_roots)
            if sources:
                config["runtime"]["config_root_sources"] = sources
            run_id = hashlib.sha1(
                _canonical_json({"plan": plan_digest, "assignment": assignment}).encode("utf-8")
            ).hexdigest()[:12]
            config["experiment"]["name"] = f"{self.name}__{label}"
            config["artifacts"]["run_name"] = run_id
            validate_contract(config)
            validate_config(config, source=self.base_config)
            validate_locked_contract(
                self.base_config,
                config,
                allowed_paths=self.varied_paths,
                config_roots=base_roots,
            )
            if config["runtime"]["stage"] == "pipeline":
                record_listing_age_basis(config)
            config["runtime"]["contract_digest"] = compute_contract_digest(config)
            config["runtime"]["config_digest"] = compute_config_digest(config)
            resolved_configs.append(config)
            run_specs.append((run_id, label, assignment))

        report = validate_ablation_group(
            resolved_configs,
            AblationSpec(
                name=self.name,
                varied_paths=self.varied_paths,
                ignored_paths=self.ignored_paths,
            ),
        )
        common_digests = {
            _common_contract_digest(config, report.observed_varied_paths)
            for config in resolved_configs
        }
        if len(common_digests) != 1:
            raise AblationValidationError(
                f"Ablation {self.name!r} does not share one comparable contract after "
                "removing declared paths."
            )
        common_contract_digest = next(iter(common_digests))

        output_path = Path(output_dir).resolve() if output_dir is not None else None
        if output_path is not None:
            manifest_path = output_path / "manifest.json"
            state_path = output_path / "execution.json"
            existing_digest: str | None = None
            if manifest_path.exists():
                try:
                    existing_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                    raw_existing_digest = existing_payload.get("plan_digest")
                    if isinstance(raw_existing_digest, str) and raw_existing_digest:
                        existing_digest = raw_existing_digest
                except (OSError, json.JSONDecodeError) as error:
                    if not force:
                        raise AblationValidationError(
                            f"Cannot safely reuse existing ablation output {output_path}; "
                            "use a new directory or pass force=True."
                        ) from error
            elif state_path.exists() and not force:
                raise AblationValidationError(
                    f"Ablation output {output_path} has execution state but no manifest; "
                    "use a new directory or pass force=True."
                )

            if existing_digest != plan_digest and (manifest_path.exists() or state_path.exists()):
                if not force:
                    raise AblationValidationError(
                        f"Ablation output {output_path} belongs to a different plan_digest; "
                        "use a new directory or pass force=True."
                    )
                if state_path.exists():
                    suffix = existing_digest[:8] if existing_digest else "replaced"
                    archived_state = output_path / f"execution.{suffix}.json"
                    counter = 2
                    while archived_state.exists():
                        archived_state = output_path / f"execution.{suffix}.{counter}.json"
                        counter += 1
                    state_path.replace(archived_state)
        runs: list[AblationRun] = []
        for (run_id, label, assignment), config in zip(run_specs, resolved_configs, strict=True):
            resolved_path: Path | None = None
            manifest_path: str | None = None
            if output_path is not None:
                run_dir = output_path / "runs" / run_id
                run_dir.mkdir(parents=True, exist_ok=True)
                _namespace_run_outputs(config, run_dir)
                config["runtime"]["contract_digest"] = compute_contract_digest(config)
                config["runtime"]["config_digest"] = compute_config_digest(config)
                resolved_path = run_dir / "resolved_config.yaml"
                manifest_path = str(resolved_path.relative_to(output_path))
                config["runtime"]["config_path"] = str(resolved_path)
                resolved_path.write_text(
                    yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
            runs.append(
                AblationRun(
                    run_id=run_id,
                    label=label,
                    assignments=deepcopy(assignment),
                    config_digest=config["runtime"]["config_digest"],
                    contract_digest=config["runtime"]["contract_digest"],
                    common_contract_digest=common_contract_digest,
                    resolved_config=config,
                    resolved_config_path=manifest_path,
                    resolved_config_abs_path=str(resolved_path) if resolved_path else None,
                )
            )

        manifest = AblationManifest(
            plan_name=self.name,
            plan_digest=plan_digest,
            base_config=str(self.base_config),
            mode=self.mode,
            dimensions=tuple(dimension.to_dict() for dimension in self.dimensions),
            varied_paths=report.observed_varied_paths,
            common_contract_digest=common_contract_digest,
            runs=tuple(runs),
        )
        if output_path is not None:
            manifest.write_json(output_path / "manifest.json")
        return manifest
