"""Pure configuration rules for opt-in daily execution reference inputs."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from typing import Any

REFERENCE_FIELDS = {
    "path",
    "sha256",
    "price_basis",
    "version",
    "dataset_store",
    "highfreq_config_path",
    "highfreq_connection_sha256",
    "clickhouse",
    "instrument_code_map_path",
    "instrument_code_map_sha256",
    "load_instrument_code_map",
    "instrument_code_map",
    "require_legacy_bse_resolved",
}
_SOURCE_FIELDS = {"path", "dataset_store", "highfreq_config_path", "clickhouse"}
_CONTENT_HASHES = (
    ("path", "sha256"),
    ("instrument_code_map_path", "instrument_code_map_sha256"),
    ("highfreq_config_path", "highfreq_connection_sha256"),
)


def execution_reference_contract_enforced(config: dict[str, Any]) -> bool:
    """Read the contract flag with a useful error for malformed sections."""
    contract = config.get("contract")
    if contract is None:
        return False
    if not isinstance(contract, dict):
        raise ValueError("contract must be a mapping or null.")
    return bool(contract.get("enforce", False))


def validate_execution_reference_config(
    reference: dict[str, Any] | None, *, partial: bool = False
) -> None:
    if reference is None:
        return
    if not isinstance(reference, dict):
        raise ValueError("backtest.reference must be a mapping or null.")
    if unknown := set(reference) - REFERENCE_FIELDS:
        raise ValueError(f"Unknown backtest.reference settings: {sorted(unknown)}")
    if reference.get("price_basis", "raw") != "raw":
        raise ValueError("backtest.reference.price_basis must be raw.")
    if reference.get("path") and any(
        reference.get(key) for key in ("dataset_store", "highfreq_config_path", "clickhouse")
    ):
        raise ValueError("Reference file and dataset source settings are mutually exclusive.")
    for key in ("load_instrument_code_map", "require_legacy_bse_resolved"):
        if key in reference and not isinstance(reference[key], bool):
            raise ValueError(f"backtest.reference.{key} must be boolean.")
    if reference.get("version") is not None and not isinstance(reference["version"], str):
        raise ValueError("backtest.reference.version must be an informational string.")
    if reference.get("clickhouse") is not None and not isinstance(reference["clickhouse"], dict):
        raise ValueError("backtest.reference.clickhouse must be a mapping or null.")
    for location, digest in _CONTENT_HASHES:
        value = reference.get(digest)
        if value is not None and (
            (not partial and not reference.get(location))
            or not isinstance(value, str)
            or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None
        ):
            raise ValueError(f"Reference {digest} requires {location} and a 64-digit SHA-256.")
    if (
        reference.get("instrument_code_map_path")
        and reference.get("instrument_code_map") is not None
    ):
        raise ValueError(
            "Reference instrument_code_map_path and instrument_code_map are mutually exclusive."
        )


def validate_execution_reference_identity(
    reference: dict[str, Any] | None, *, enforce: bool
) -> None:
    """Require verifiable file identities when a comparison contract is enforced."""
    validate_execution_reference_config(reference)
    if reference is None or not enforce:
        return
    for location, digest in _CONTENT_HASHES:
        # A store never consumes the highfreq connection, including for mappings.
        if location == "highfreq_config_path" and reference.get("dataset_store"):
            continue
        if reference.get(location) and not reference.get(digest):
            raise ValueError(
                f"eval.backtest.reference.{digest} is required with {location} "
                "under an enforced experiment contract; a location does not bind content."
            )
    records = reference.get("instrument_code_map")
    if records is not None:
        try:
            json.dumps(records, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "An enforced reference instrument_code_map must contain JSON-serializable "
                "records; use records or a hashed mapping file instead of runtime objects."
            ) from exc
        if (
            not isinstance(records, (list, tuple))
            or not records
            or any(
                not isinstance(row, dict)
                or any(
                    not isinstance(row.get(key), str) or not row[key].strip()
                    for key in ("vendor_code", "instrument")
                )
                for row in records
            )
        ):
            raise ValueError(
                "An enforced reference instrument_code_map must be a nonempty sequence "
                "of records with nonempty vendor_code/instrument strings."
            )
    if (
        reference.get("path")
        and reference.get("load_instrument_code_map", False)
        and not reference.get("instrument_code_map_path")
        and reference.get("instrument_code_map") is None
    ):
        raise ValueError(
            "An enforced file reference cannot load an unpinned instrument code map "
            "from a live or dataset source; supply hashed instrument_code_map_path "
            "or inline instrument_code_map records."
        )


def _merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(left)
    for key, value in right.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def resolve_execution_reference_config(config: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve only reader fields; missing/null is off, an empty mapping opts in.

    Explicit sources replace conflicting inherited source classes; ClickHouse
    accepts an empty overlay to select the inherited/default connection.
    Null clears the corresponding inherited value; existing connector fallback
    rules still apply (e.g. dataset_store=null can select configured ClickHouse).
    Booleans require true/false, not null. File mode never enables network mapping
    merely because a data-stage default enables it.
    """
    eval_config = config.get("eval")
    if not isinstance(eval_config, dict):
        return None
    backtest = eval_config.get("backtest")
    if not isinstance(backtest, dict):
        return None
    local = backtest.get("reference")
    # An override may pin a path inherited from the global reference. Check
    # cross-field bindings only after the effective source has been assembled.
    validate_execution_reference_config(local, partial=True)
    if local is None:
        return None
    global_reference = config.get("reference") or {}
    if not isinstance(global_reference, dict):
        raise ValueError("Global reference must be a mapping when inherited by backtest.reference.")
    inherited = {
        key: deepcopy(value) for key, value in global_reference.items() if key in REFERENCE_FIELDS
    }
    selected = next(
        (
            key
            for key in ("path", "dataset_store", "highfreq_config_path", "clickhouse")
            if local.get(key) or (key == "clickhouse" and isinstance(local.get(key), dict))
        ),
        None,
    )
    if selected:
        for key in _SOURCE_FIELDS - {selected}:
            inherited.pop(key, None)
        # A partial ClickHouse overlay keeps the inherited connection defaults.
        # A different source class cannot retain a stale file-only identity.
        if selected != "highfreq_config_path":
            inherited.pop("highfreq_connection_sha256", None)
        if selected != "path":
            inherited.pop("sha256", None)
            inherited.pop("version", None)
    if "highfreq_config_path" in local and not local["highfreq_config_path"]:
        inherited.pop("highfreq_connection_sha256", None)
    if "path" in local and not local["path"]:
        inherited.pop("sha256", None)
    if local.get("instrument_code_map") is not None:
        inherited.pop("instrument_code_map_path", None)
        inherited.pop("instrument_code_map_sha256", None)
    elif local.get("instrument_code_map_path"):
        inherited.pop("instrument_code_map", None)
    if "instrument_code_map_path" in local and not local["instrument_code_map_path"]:
        inherited.pop("instrument_code_map_sha256", None)
    effective = _merge(inherited, local)
    if effective.get("path") and "load_instrument_code_map" not in local:
        effective["load_instrument_code_map"] = False
    # Materialize the top-level fallback so the saved effective configuration
    # and semantic contract describe the actual connection overlay.
    if not any(effective.get(k) for k in ("path", "dataset_store", "highfreq_config_path")):
        top = config.get("clickhouse")
        if isinstance(top, dict) and top:
            effective["clickhouse"] = _merge(top, effective.get("clickhouse") or {})
    validate_execution_reference_config(effective)
    return effective
